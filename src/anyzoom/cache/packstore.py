"""An append-only, size-capped object cache made of large pack files.

Shared scratch on ORCD caps inodes (about 1 M per user tree), and 2 TB of 3 MB chunks would be ~700,000 files. So
objects are appended to pack files of `pack_bytes` (512 MiB by default), each with a JSON index written when the pack
is sealed. A 2 TB cache is then about 4,000 packs and 8,000 files. The index holds offset, length and CRC-32 of each object,
and every read is checked against them: on a shared file system, another node can see a file grow before its content arrives.

One process writes (`PackWriter`, the data-transfer-node job); any number read (`PackReader`). Readers see sealed
packs only, through `manifest.json`, which the writer replaces atomically. When the cache would exceed its cap the
writer deletes whole packs, oldest first (FIFO), which matches the rolling use of the block pool: what was fetched
longest ago goes first. A reader holding an evicted pack open keeps reading it (POSIX unlink semantics); a lookup
that finds the pack gone refreshes the manifest and reports a miss.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path

from .fsutil import LockFile, atomic_write_json, read_json


def intact(data: bytes | None, length: int, crc: int | None = None) -> bool:
    """Whether a read returned the object that was stored. Packs written before the checksum was added have none."""
    return data is not None and len(data) == length and (crc is None or zlib.crc32(data) == crc)


def object_id(key: str) -> str:
    """Short stable id for a cache key (URL plus byte range)."""
    return hashlib.blake2b(key.encode(), digest_size=16).hexdigest()


class WriterLockError(RuntimeError):
    pass


class _Base:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.packs_dir = self.root / "packs"
        self.manifest_path = self.root / "manifest.json"

    def _dat(self, name: str) -> Path:
        return self.packs_dir / f"{name}.dat"

    def _idx(self, name: str) -> Path:
        return self.packs_dir / f"{name}.idx.json"


class PackReader(_Base):
    """Read-only view of a pack cache, refreshed from the manifest at most every `refresh_s` seconds."""

    def __init__(self, root: str | os.PathLike, refresh_s: float = 5.0, max_open: int = 64):
        super().__init__(root)
        self.refresh_s = refresh_s
        self.max_open = max_open
        self._index: dict[str, tuple[str, int, int, int | None]] = {}
        self._loaded: dict[str, list[str]] = {}
        self._files: OrderedDict[str, object] = OrderedDict()
        self._manifest_mtime = -1.0
        self._checked = 0.0
        self._lock = threading.Lock()
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._checked < self.refresh_s:
            return
        self._checked = now
        try:
            mtime = self.manifest_path.stat().st_mtime
        except FileNotFoundError:
            return
        if not force and mtime == self._manifest_mtime:
            return
        manifest = read_json(self.manifest_path, {"packs": []})
        names = [p["name"] for p in manifest.get("packs", [])]
        with self._lock:
            for gone in set(self._loaded) - set(names):
                for oid in self._loaded.pop(gone):
                    self._index.pop(oid, None)
                f = self._files.pop(gone, None)
                if f is not None:
                    f.close()
            for name in names:
                if name in self._loaded:
                    continue
                idx = read_json(self._idx(name))
                if idx is None:
                    continue
                for oid, (off, length, *crc) in idx.items():
                    self._index[oid] = (name, off, length, crc[0] if crc else None)
                self._loaded[name] = list(idx)
            self._manifest_mtime = mtime

    def __contains__(self, key: str) -> bool:
        return object_id(key) in self._index

    def __len__(self) -> int:
        return len(self._index)

    def _file(self, name: str):
        f = self._files.get(name)
        if f is None:
            f = open(self._dat(name), "rb")
            self._files[name] = f
            while len(self._files) > self.max_open:
                self._files.popitem(last=False)[1].close()
        else:
            self._files.move_to_end(name)
        return f

    def get(self, key: str) -> bytes | None:
        self.refresh()
        hit = self._index.get(object_id(key))
        if hit is None:
            return None
        name, off, length, crc = hit
        try:
            with self._lock:
                f = self._file(name)
            data = os.pread(f.fileno(), length, off)
            return data if intact(data, length, crc) else None
        except FileNotFoundError:
            self.refresh(force=True)
            return None

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        self._files.clear()


class PackWriter(_Base):
    """The single writer of a pack cache. Thread-safe; holds `writer.lock` while open."""

    def __init__(self, root: str | os.PathLike, max_bytes: int, pack_bytes: int = 512 * 2**20,
                 seal_idle_s: float = 30.0, stale_lock_s: float = 300.0):
        super().__init__(root)
        if pack_bytes * 2 > max_bytes:
            raise ValueError("pack_bytes must be at most half of max_bytes")
        self.max_bytes = int(max_bytes)
        self.pack_bytes = int(pack_bytes)
        self.seal_idle_s = seal_idle_s
        self.packs_dir.mkdir(parents=True, exist_ok=True)
        self.lock = LockFile(self.root / "writer.lock", stale_s=stale_lock_s)
        if not self.lock.acquire():
            raise WriterLockError(f"{self.root} already has a writer: {self.lock.holder()}")
        self._mutex = threading.RLock()
        manifest = read_json(self.manifest_path, {"packs": []})
        self._packs: list[dict] = [p for p in manifest.get("packs", []) if self._dat(p["name"]).exists()]
        self._index: dict[str, tuple[str, int, int, int | None]] = {}
        for p in self._packs:
            for oid, (off, length, *crc) in (read_json(self._idx(p["name"])) or {}).items():
                self._index[oid] = (p["name"], off, length, crc[0] if crc else None)
        self._remove_orphans()
        nums = [int(p["name"].split("-")[1]) for p in self._packs]
        self._next = max(nums, default=-1) + 1
        self._open_name: str | None = None
        self._open_file = None
        self._open_index: dict[str, list[int]] = {}
        self._open_bytes = 0
        self._last_put = time.monotonic()
        self.evicted_bytes = 0
        self._write_manifest()

    # ----- bookkeeping -------------------------------------------------------------------------------------------
    def _remove_orphans(self) -> None:
        """Delete pack files that no manifest entry names (an unsealed pack from a killed writer)."""
        keep = {p["name"] for p in self._packs}
        for path in self.packs_dir.glob("pack-*"):
            name = path.name.split(".")[0]
            if name not in keep:
                path.unlink(missing_ok=True)

    @property
    def sealed_bytes(self) -> int:
        return sum(p["bytes"] for p in self._packs)

    @property
    def total_bytes(self) -> int:
        return self.sealed_bytes + self._open_bytes

    def _write_manifest(self) -> None:
        atomic_write_json(self.manifest_path, {
            "packs": self._packs, "total_bytes": self.sealed_bytes, "max_bytes": self.max_bytes,
            "updated": time.time(), "writer": self.lock.ident})
        self.lock.heartbeat()

    def _evict_for(self, incoming: int) -> None:
        while self._packs and self.total_bytes + incoming > self.max_bytes:
            victim = self._packs.pop(0)
            name = victim["name"]
            for oid, (owner, *_) in list(self._index.items()):
                if owner == name:
                    del self._index[oid]
            self._write_manifest()  # readers stop using it before the files go
            self._idx(name).unlink(missing_ok=True)
            self._dat(name).unlink(missing_ok=True)
            self.evicted_bytes += victim["bytes"]
        if self.total_bytes + incoming > self.max_bytes:
            raise RuntimeError(f"object of {incoming} bytes does not fit in a cache of {self.max_bytes} bytes")

    def _open_pack(self) -> None:
        self._open_name = f"pack-{self._next:08d}"
        self._next += 1
        self._open_file = open(self._dat(self._open_name), "wb")
        self._open_index = {}
        self._open_bytes = 0

    def seal(self) -> None:
        with self._mutex:
            if self._open_file is None:
                return
            self._open_file.flush()
            os.fsync(self._open_file.fileno())
            self._open_file.close()
            name = self._open_name
            if self._open_index:
                atomic_write_json(self._idx(name), self._open_index)
                for oid, entry in self._open_index.items():
                    self._index[oid] = (name, *entry)
                self._packs.append({"name": name, "bytes": self._open_bytes, "entries": len(self._open_index),
                                    "sealed": time.time()})
                self._write_manifest()
            else:
                self._dat(name).unlink(missing_ok=True)
            self._open_file = None
            self._open_name = None
            self._open_index = {}
            self._open_bytes = 0

    def maybe_seal(self) -> None:
        """Seal the open pack if nothing was added for `seal_idle_s`, so readers see recent objects."""
        with self._mutex:
            if self._open_file is not None and time.monotonic() - self._last_put > self.seal_idle_s:
                self.seal()
            self.lock.heartbeat()

    # ----- public API ------------------------------------------------------------------------------------------
    def __contains__(self, key: str) -> bool:
        oid = object_id(key)
        return oid in self._index or oid in self._open_index

    def put(self, key: str, data: bytes) -> bool:
        """Store `data` under `key` unless already present. Returns True when stored."""
        oid = object_id(key)
        with self._mutex:
            if oid in self._index or oid in self._open_index:
                return False
            self._evict_for(len(data))
            if self._open_file is None:
                self._open_pack()
            off = self._open_bytes
            self._open_file.write(data)
            self._open_index[oid] = [off, len(data), zlib.crc32(data)]
            self._open_bytes += len(data)
            self._last_put = time.monotonic()
            if self._open_bytes >= self.pack_bytes:
                self.seal()
            return True

    def get(self, key: str) -> bytes | None:
        oid = object_id(key)
        with self._mutex:
            if oid in self._open_index:
                self._open_file.flush()
                off, length, crc = self._open_index[oid]
                with open(self._dat(self._open_name), "rb") as f:
                    data = os.pread(f.fileno(), length, off)
                return data if intact(data, length, crc) else None
            hit = self._index.get(oid)
        if hit is None:
            return None
        name, off, length, crc = hit
        try:
            with open(self._dat(name), "rb") as f:
                data = os.pread(f.fileno(), length, off)
            return data if intact(data, length, crc) else None
        except FileNotFoundError:
            return None

    def stats(self) -> dict:
        return {"packs": len(self._packs), "objects": len(self._index) + len(self._open_index),
                "bytes": self.total_bytes, "max_bytes": self.max_bytes, "evicted_bytes": self.evicted_bytes}

    def close(self) -> None:
        with self._mutex:
            self.seal()
            self.lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def cache_stats(root: str | os.PathLike) -> dict:
    m = read_json(Path(root) / "manifest.json", {"packs": []}) or {"packs": []}
    return {"packs": len(m.get("packs", [])), "objects": sum(p.get("entries", 0) for p in m.get("packs", [])),
            "bytes": m.get("total_bytes", 0), "max_bytes": m.get("max_bytes"), "updated": m.get("updated"),
            "writer": m.get("writer")}
