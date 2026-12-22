"""Pool shards: tar files of sampled blocks (`.bin` + `.json` per block), sealed at `pack_bytes`, evicted oldest first
unless a list in `pins/` names them.

Layout under `<root>/pool/<worker>/`:

    manifest.json              sealed shards, newest last, per refresh id the next block index to draw, and the number of
                               blocks in shards that were replaced
    shard-<refresh>-<seq>.tar  one sealed shard
    .open-<seq>.tar            the shard being written (never read by trainers)
    writer.lock

The blocks of a read may share a context: the surroundings from a coarser level, stored once as `.ctx` and named in the
metadata of each of these blocks (`context.member`). A read is never split over two shards.

Blocks are compressed with the codec named in their metadata. Shards of earlier versions hold uncompressed `.npy` files
and are still read.

Several fillers can run at once, each in its own `<worker>` directory with an equal share of `pool_bytes`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path

import numcodecs
import numpy as np

from ..cache.fsutil import LockFile, atomic_write_json, read_json
from .pins import pinned_names


def block_codec(name: str, level: int):
    """Blosc with bit shuffle and the named compressor (zstd, lz4, ...), or None for "none"."""
    return None if name == "none" else numcodecs.Blosc(cname=name, clevel=level, shuffle=numcodecs.Blosc.BITSHUFFLE)


def encode_block(block: np.ndarray, codec) -> tuple[bytes, dict]:
    x = np.ascontiguousarray(block)
    data = x.tobytes() if codec is None else bytes(codec.encode(x))
    return data, {"codec": None if codec is None else codec.get_config(), "dtype": x.dtype.str, "shape": list(x.shape)}


def decode_block(data: bytes, meta: dict) -> np.ndarray:
    raw = data if meta["codec"] is None else numcodecs.get_codec(dict(meta["codec"])).decode(data)
    return np.frombuffer(raw, dtype=np.dtype(meta["dtype"])).reshape(meta["shape"])


class PoolPinnedError(RuntimeError):
    """The pool is at its cap and every shard in it is pinned."""


class ShardWriter:
    def __init__(self, root: str | os.PathLike, max_bytes: int, shard_bytes: int, refresh_id: int = 0,
                 codec=None):
        self.codec = codec
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.shard_bytes = int(shard_bytes)
        self.refresh_id = refresh_id
        self.lock = LockFile(self.root / "writer.lock")
        if not self.lock.acquire():
            raise RuntimeError(f"{self.root} already has a pool writer: {self.lock.holder()}")
        self.manifest_path = self.root / "manifest.json"
        m = read_json(self.manifest_path, {"shards": []}) or {"shards": []}
        self.shards = [s for s in m["shards"] if (self.root / s["name"]).exists()]
        for stale in self.root.glob(".open-*.tar"):
            stale.unlink(missing_ok=True)
        self.seq = max((int(s["name"].split("-")[2].split(".")[0]) for s in self.shards), default=-1) + 1
        self._tar = None
        self._tmp: Path | None = None
        self._bytes = 0
        self._n = 0
        self._datasets: dict[str, int] = {}
        self._geometries: dict[str, int] = {}
        self._context_bytes = 0
        self._tissue: dict[str, list[int]] = {}  # dataset -> blocks per tenth of tissue share
        # refresh id -> {next_index, failed}, as of the last sealed shard. Evicted shards leave the shard list, so the
        # position in the block sequence is kept here and not derived from that list.
        self.progress: dict[str, dict[str, int]] = {k: dict(v) for k, v in m.get("progress", {}).items()}
        key = str(refresh_id)
        if key not in self.progress:
            self.progress[key] = {"next_index": self._next_index_from_shards(), "failed": 0}
        self._known = dict(self.progress[key])  # includes outcomes since the last sealed shard
        self.retired = int(m.get("retired_blocks", 0))  # blocks in shards that were replaced so far
        self._write_manifest()

    def _next_index_from_shards(self) -> int:
        """For manifests written before the index was stored: one past the largest index still in the shards."""
        best, blocks = -1, 0
        for s in self.shards:
            if s.get("refresh") == self.refresh_id:
                blocks += s["blocks"]
                best = max([best] + [m["key"][3] for m in read_shard_meta(self.root / s["name"]) if len(m.get("key", [])) == 4])
        return max(best + 1, blocks)

    @property
    def next_index(self) -> int:
        """One past the highest block index with a known outcome (written or failed)."""
        return self._known["next_index"]

    @property
    def failed(self) -> int:
        return self._known["failed"]

    def outcome(self, index: int, failed: bool = False) -> None:
        """Record that block `index` was read, before it is added, or that it failed. Saved when a shard is sealed."""
        self._known["next_index"] = max(self._known["next_index"], index + 1)
        self._known["failed"] += int(failed)

    @property
    def sealed_bytes(self) -> int:
        return sum(s["bytes"] for s in self.shards)

    def _write_manifest(self) -> None:
        atomic_write_json(self.manifest_path, {"shards": self.shards, "bytes": self.sealed_bytes, "progress": self.progress,
                                               "retired_blocks": self.retired, "max_bytes": self.max_bytes,
                                               "updated": time.time()})
        self.lock.heartbeat()

    @property
    def replaces(self) -> int:
        """Blocks that would be deleted to make room for the next block; 0 while there is room."""
        if self._tar is not None or self.sealed_bytes + self.shard_bytes <= self.max_bytes or not self.shards:
            return 0
        return self.shards[0]["blocks"]

    def _evict_for(self, incoming: int) -> None:
        if self.sealed_bytes + self._bytes + incoming <= self.max_bytes:
            return
        pinned = pinned_names(self.root.parent)
        while self.sealed_bytes + self._bytes + incoming > self.max_bytes:
            victim = next((s for s in self.shards if f"{self.root.name}/{s['name']}" not in pinned), None)
            if victim is None:
                if not self.shards:
                    return
                raise PoolPinnedError(f"{self.root}: {self.sealed_bytes} bytes of pinned shards leave no room under "
                                      f"{self.max_bytes} bytes")
            self.shards.remove(victim)
            self.retired += victim["blocks"]
            self._write_manifest()
            (self.root / victim["name"]).unlink(missing_ok=True)

    def add(self, block: np.ndarray, meta: dict) -> None:
        self.add_read([(*encode_block(block, self.codec), meta)])

    def add_read(self, blocks: list[tuple[bytes, dict, dict]], context: tuple[bytes, dict] | None = None) -> None:
        """Write blocks that `encode_block` has compressed, which other threads can do ahead of time: (data, how, meta).
        `context` is the compressed context of all of them and its metadata."""
        about = {"context": {**context[1], "member": f"{self._n:06d}.ctx"}} if context else {}
        for i, (data, how, meta) in enumerate(blocks):
            self._put(data, {**meta, **how, **about}, context[0] if context and i == 0 else None)
        if self._bytes >= self.shard_bytes:
            self.seal()

    def _put(self, data: bytes, meta: dict, context: bytes | None) -> None:
        js = json.dumps(meta, sort_keys=True).encode()
        size = len(data) + len(js) + 2048 + (len(context) + 1024 if context else 0)  # with tar headers
        if self._tar is None:
            self._evict_for(self.shard_bytes)
            self._tmp = self.root / f".open-{self.seq:06d}.tar"
            self._tar = tarfile.open(self._tmp, "w")
        members = [("bin", data), ("json", js)] + ([("ctx", context)] if context else [])
        for ext, payload in members:
            name = f"{self._n:06d}.{ext}"
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = int(time.time())
            self._tar.addfile(info, io.BytesIO(payload))
        self._n += 1
        self._bytes += size
        name = meta.get("dataset", "")
        self._datasets[name] = self._datasets.get(name, 0) + 1
        if meta.get("geometry"):
            self._geometries[meta["geometry"]] = self._geometries.get(meta["geometry"], 0) + 1
        if meta.get("tissue_fraction") is not None:
            self._tissue.setdefault(name, [0] * 10)[min(int(meta["tissue_fraction"] * 10), 9)] += 1
        self._context_bytes += len(context) if context else 0

    def seal(self) -> None:
        if self._tar is None:
            if self._known != self.progress[str(self.refresh_id)]:  # only failures since the last shard
                self.progress[str(self.refresh_id)] = dict(self._known)
                self._write_manifest()
            return
        self._tar.close()
        with open(self._tmp, "rb+") as f:
            os.fsync(f.fileno())
        name = f"shard-{self.refresh_id:04d}-{self.seq:06d}.tar"
        os.replace(self._tmp, self.root / name)
        self.shards.append({"name": name, "bytes": (self.root / name).stat().st_size, "blocks": self._n,
                            "datasets": self._datasets, "geometries": self._geometries, "tissue": self._tissue,
                            "context_bytes": self._context_bytes,
                            "sealed": time.time(), "refresh": self.refresh_id})
        self.seq += 1
        self._tar, self._tmp, self._bytes, self._n = None, None, 0, 0
        self._datasets, self._geometries, self._tissue, self._context_bytes = {}, {}, {}, 0
        self.progress[str(self.refresh_id)] = dict(self._known)
        self._write_manifest()

    def close(self) -> None:
        self.seal()
        self.lock.release()


def list_shards(pool_root: str | os.PathLike) -> list[Path]:
    """All sealed shards of every filler under a pool root, oldest first."""
    out = []
    for m in sorted(Path(pool_root).glob("*/manifest.json")):
        for s in (read_json(m, {"shards": []}) or {"shards": []})["shards"]:
            out.append((s["sealed"], m.parent / s["name"]))
    return [p for _, p in sorted(out)]


def read_shard(path: str | os.PathLike, context: bool = False) -> list[tuple[np.ndarray, dict]]:
    """Load every block of a shard. Returns [] if the shard was evicted meanwhile. With `context`, the metadata of a block
    that has one holds it as `context.voxels`."""
    blocks: dict[str, dict] = {}
    around: dict[str, bytes] = {}
    try:
        with tarfile.open(path, "r") as tar:
            for member in tar:
                stem, ext = member.name.rsplit(".", 1)
                if ext == "ctx" and not context:
                    continue
                payload = tar.extractfile(member).read()
                if ext == "bin":
                    blocks.setdefault(stem, {})["data"] = payload
                elif ext == "npy":  # earlier versions
                    blocks.setdefault(stem, {})["x"] = np.load(io.BytesIO(payload), allow_pickle=False)
                elif ext == "json":
                    blocks.setdefault(stem, {})["meta"] = json.loads(payload)
                elif ext == "ctx":
                    around[member.name] = payload
    except FileNotFoundError:
        return []
    out = []
    voxels: dict[str, np.ndarray] = {}  # decoded once for all blocks of a read
    for _, b in sorted(blocks.items()):
        c = b.get("meta", {}).get("context")
        if context and c:
            if c["member"] not in voxels:
                voxels[c["member"]] = decode_block(around[c["member"]], c)
            c["voxels"] = voxels[c["member"]]
        if "meta" in b and ("x" in b or "data" in b):
            out.append((b["x"] if "x" in b else decode_block(b["data"], b["meta"]), b["meta"]))
    return out


def read_shard_meta(path: str | os.PathLike) -> list[dict]:
    """The metadata of every block of a shard, without reading the blocks. [] if the shard is gone."""
    try:
        with tarfile.open(path, "r") as tar:
            return [json.loads(tar.extractfile(m).read()) for m in tar if m.name.endswith(".json")]
    except FileNotFoundError:
        return []


def record_usage(pool_root: str | os.PathLike, run: str, samples: int) -> None:
    """Note how many samples a run has drawn from the pool, for the filler (`storage.min_crops_per_block`)."""
    path = Path(pool_root) / "usage" / f"{run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {"samples": int(samples), "time": time.time()})


def samples_drawn(pool_root: str | os.PathLike) -> int:
    """Samples drawn by all runs that read the changing pool."""
    return sum((read_json(p, {}) or {}).get("samples", 0) for p in Path(pool_root).glob("usage/*.json"))


def pool_digest(pool_root: str | os.PathLike) -> dict:
    """What a run could read at this moment: refresh ids, and a hash over the names of all sealed shards."""
    names, refresh = [], set()
    for m in sorted(Path(pool_root).glob("*/manifest.json")):
        for s in (read_json(m, {"shards": []}) or {"shards": []})["shards"]:
            names.append(f"{m.parent.name}/{s['name']}:{s['sealed']}")
            refresh.add(s.get("refresh", 0))
    return {"refresh_ids": sorted(refresh), "shards": len(names),
            "sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}


def pool_stats(pool_root: str | os.PathLike) -> dict:
    total, n, blocks, failed, context, per = 0, 0, 0, 0, 0, {}
    tissue: dict[str, list[int]] = {}
    for m in Path(pool_root).glob("*/manifest.json"):
        d = read_json(m, {"shards": []}) or {"shards": []}
        failed += sum(p.get("failed", 0) for p in d.get("progress", {}).values())
        for s in d["shards"]:
            total += s["bytes"]
            n += 1
            blocks += s["blocks"]
            context += s.get("context_bytes", 0)
            for k, v in s.get("datasets", {}).items():
                per[k] = per.get(k, 0) + v
            for k, h in s.get("tissue", {}).items():
                tissue[k] = [a + b for a, b in zip(tissue.get(k, [0] * 10), h)]
    share = {k: {"blocks_per_tenth": h, "half_or_more": round(sum(h[5:]) / sum(h), 3)} for k, h in tissue.items()}
    return {"shards": n, "blocks": blocks, "bytes": total, "context_bytes": context, "failed_reads": failed,
            "blocks_per_dataset": per, "tissue_share": share}
