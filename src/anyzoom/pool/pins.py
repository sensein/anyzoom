"""Pinned shard lists: a fixed training set out of the pool.

`anyzoom pin` writes `<root>/pool/pins/<name>.json`, which names sealed shards. The filler never evicts a shard named in
that directory, and pinned shards count toward the pool cap. A run with `data.shard_list` reads these shards only.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import tarfile
import time
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from ..cache.fsutil import atomic_write_bytes, atomic_write_json, read_json


def pins_dir(pool_root: str | os.PathLike) -> Path:
    return Path(pool_root) / "pins"


def pinned_names(pool_root: str | os.PathLike) -> set[str]:
    """Every pinned shard as `<worker>/<shard>`, over all lists of a pool."""
    out: set[str] = set()
    for p in pins_dir(pool_root).glob("*.json"):
        out |= {s["path"] for s in (read_json(p) or {}).get("shards", [])}
    return out


def write_pin(pool_root: str | os.PathLike, name: str, shards: int = 0, check: bool = False, workers: int = 0,
              log=print, data=None, crops: int = 2000, exclude: list[str] | None = None,
              tissue_scale: dict[str, list[float]] | None = None, where=None) -> Path:
    """Pin the newest `shards` sealed shards of the pool (0: all). A list is never changed once written.

    With `check`, every block is read, and those without the data that their tissue mask promises (`faults.py`) are named in
    the list and left out of training. With `data`, the section of the config, the list also names `crops` validation crops
    (`validation.py`). Blocks of assets that match a pattern in `exclude` are named as left out, for data that are to stay in the
    pool but not in this list. `tissue_scale` says by what factors (z, y, x) the tissue of matching assets was expanded, for
    blocks that were stored before this was known; the loader then divides their voxel sizes. `where`: see `validation.choose`.
    """
    root = Path(pool_root)
    out = pins_dir(root) / f"{name}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose another name, because runs are identified by its content")
    found = []
    for m in sorted(root.glob("*/manifest.json")):
        for s in (read_json(m) or {}).get("shards", []):
            found.append({"path": f"{m.parent.name}/{s['name']}", "bytes": s["bytes"], "blocks": s["blocks"],
                          "refresh": s.get("refresh", 0), "sealed": s["sealed"], "geometries": s.get("geometries", {})})
    found.sort(key=lambda s: (s["sealed"], s["path"]))
    found = found[-shards:] if shards else found
    if not found:
        raise ValueError(f"no sealed shards in {root}")
    out.parent.mkdir(parents=True, exist_ok=True)
    more = check or data or exclude or tissue_scale
    held = out.with_name(f"{name}.checking.json") if more else out  # keeps the shards in the pool meanwhile
    atomic_write_json(held, {"version": 1, "created": time.time(), "shards": found})
    gone = [s["path"] for s in found if not (root / s["path"]).exists()]
    if gone:  # evicted between reading the manifest and writing the list
        held.unlink()
        raise RuntimeError(f"{len(gone)} shards were evicted meanwhile; run the command again")
    if more:
        from ..validation import choose
        from .faults import find_blank
        pin = {"version": 1, "created": time.time(), "shards": found}
        try:
            index = _scan(root, held)
            if check:
                pin["left_out"], pin["check"] = find_blank(root, index, workers, log)
            if exclude:
                pin["excluded"] = _exclude(index, exclude, pin.setdefault("left_out", {}))
            if tissue_scale:
                pin["tissue_scale"] = {p: [float(f) for f in v] for p, v in tissue_scale.items()}
                pin["rescaled"] = _matches(index, tissue_scale)
            if data:  # regions are set apart by the positions that the source states, so the scale comes afterwards
                pin["validation"], pin["validation_summary"] = choose(index, pin.get("left_out", {}), data, crops, where)
                for c in pin["validation"]:
                    c["meta"] = rescaled(c["meta"], pin.get("tissue_scale", {}))
            atomic_write_json(out, pin)
        finally:
            held.unlink()
    return out


def derive_pin(pool_root: str | os.PathLike, name: str, spec: dict, data, log=print) -> Path:
    """A list over the shards of an older one, with regions of its own (`validation.Rules`), stores left out by name, and new
    crops. Blocks are not read again: what the older list leaves out is left out here too. `spec` is the content of a file such as
    configs/pins/pilot-v2.yaml."""
    from ..validation import Rules, choose
    root = Path(pool_root)
    base, out = pins_dir(root) / f"{spec['base']}.json", pins_dir(root) / f"{name}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose another name, because runs are identified by its content")
    old = json.loads(base.read_text())
    if old.get("tissue_scale"):
        raise ValueError(f"{base}: has tissue_scale, but regions refer to the positions that the source states")
    listed = []
    for r in spec["regions"]:
        for n in range(r["n"][0], r["n"][1] + 1) if "n" in r else [""]:
            listed.append({**{k: v for k, v in r.items() if k != "n"}, "id": r["id"].format(n=n),
                           "patterns": [p.format(n=n) for p in r["patterns"]]})
    rules = Rules.of(listed, spec.get("shared"))
    index = [[Path(path).relative_to(root).as_posix(), offset, size, meta]
             for blocks in read_index(root, base, lambda *_: True).values() for path, offset, size, meta in blocks]
    log(f"{len(index)} blocks in {base.name}")
    pin = {"version": 1, "created": time.time(), "base": {"name": spec["base"], "sha256": file_sha256(base)},
           "shards": old["shards"], "left_out": {p: list(v) for p, v in old.get("left_out", {}).items()}, "regions": listed,
           "shared": spec.get("shared", []),
           "excluded_because": spec.get("exclude", {})}
    pin["excluded"] = _exclude(index, list(spec.get("exclude", {})), pin["left_out"]) if spec.get("exclude") else {}
    crops = spec["crops"]
    for key, role in (("validation", "validation"), ("heldout_region", "heldout")):
        pin[key], pin[f"{key}_summary"] = choose(index, pin["left_out"], data, crops[role],
                                                 lambda m, role=role: rules.region_of(m, role), crops["least"])
    atomic_write_json(out, pin)
    _keep_index(out, _blocks(root, base))  # the same shards: the first run need not scan them while it holds a GPU
    return out


def rescaled(meta: dict, scales: dict[str, list[float]]) -> dict:
    """The metadata of a block with the voxel sizes and positions of the original tissue. Of several patterns that match,
    the longest holds."""
    hits = [p for p in scales if fnmatchcase(meta.get("asset", ""), p)]
    if not hits:
        return meta
    f = scales[max(hits, key=len)]

    def divided(m: dict) -> dict:
        return {**m, **{k: [x / s for x, s in zip(m[k], f)] for k in ("voxel_um", "origin_um") if k in m}}
    out = {**divided(meta), "tissue_scale": [a * b for a, b in zip(meta.get("tissue_scale", (1, 1, 1)), f)]}
    return {**out, "context": divided(meta["context"])} if meta.get("context") else out


def _matches(index: list[list], patterns) -> dict[str, int]:
    """The number of blocks of matching assets for each pattern; none is an error."""
    names = Counter(b[3].get("asset", "") for b in index)
    count = {p: sum(n for a, n in names.items() if fnmatchcase(a, p)) for p in patterns}
    if missing := [p for p, n in count.items() if not n]:
        raise ValueError(f"no block matches {missing}; assets are named like {index[0][3].get('asset')!r}")
    return count


def _exclude(index: list[list], patterns: list[str], left_out: dict[str, list[int]]) -> dict[str, int]:
    """Add the blocks of matching assets to `left_out`. Returns the number of matching blocks per pattern; none is an error."""
    count = _matches(index, patterns)
    named = {(p, o) for p, v in left_out.items() for o in v}
    for path, offset, _, meta in index:
        hits = [p for p in patterns if fnmatchcase(meta.get("asset", ""), p)]
        if hits and (path, offset) not in named:
            left_out.setdefault(path, []).append(offset)
    return count


def check_pool(pool_root: str | os.PathLike, shards: int = 0, workers: int = 0, log=print, data=None,
               crops: int = 2000) -> dict:
    """What `write_pin(check=True)` would leave out of the newest `shards` shards (0: all), and with `data` the validation
    crops it would choose from them, without writing a list."""
    from ..validation import choose
    from .faults import find_blank
    from .shards import list_shards
    root = Path(pool_root)
    found = [p.relative_to(root).as_posix() for p in list_shards(root)][-shards:]
    index: list[list] = []
    for path in found:
        with contextlib.suppress(FileNotFoundError):  # evicted meanwhile
            index += _scan_shard(root, path)
    blank, summary = find_blank(root, index, workers, log)
    return {"shards": len(found), **summary, **({"validation": choose(index, blank, data, crops)[1]} if data else {})}


def file_sha256(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scan(root: Path, shard_list: Path) -> list[list]:
    """[shard path, data offset, data bytes, metadata] of every block, in list order. The metadata of a context gets the
    place of its data as `at`."""
    return [b for s in json.loads(shard_list.read_text())["shards"] for b in _scan_shard(root, s["path"])]


def _scan_shard(root: Path, path: str) -> list[list]:
    with tarfile.open(root / path, "r:") as tar:
        data: dict[str, tuple[int, int]] = {}
        around: dict[str, tuple[int, int]] = {}
        found = []
        for m in tar:
            stem, ext = m.name.rsplit(".", 1)
            if ext == "bin":
                data[stem] = (m.offset_data, m.size)
            elif ext == "json" and stem in data:
                found.append([path, *data[stem], json.loads(tar.extractfile(m).read())])
            elif ext == "ctx":
                around[m.name] = (m.offset_data, m.size)
        for block in found:
            if block[3].get("context"):
                block[3]["context"]["at"] = around[block[3]["context"]["member"]]
    return found


class Blocks:
    """The blocks of one geometry as (path, offset, bytes, metadata), like a list. The metadata are kept as JSON text in one
    piece: loader workers share the memory of their parent only until they touch it, and reading a Python object touches it, so
    with one dictionary per block every worker slowly made its own copy of the whole index."""

    def __init__(self, blocks: list[tuple]):
        paths = sorted({b[0] for b in blocks})
        number = {p: i for i, p in enumerate(paths)}
        self.paths = np.array(paths)
        self.places = np.array([(number[p], o, n) for p, o, n, _ in blocks], np.int64).reshape(-1, 3)
        text = [json.dumps(b[3]).encode() for b in blocks]
        self.ends = np.cumsum([0, *map(len, text)])
        self.text = np.frombuffer(b"".join(text), np.uint8)

    def __len__(self) -> int:
        return len(self.places)

    def __getitem__(self, i: int) -> tuple[str, int, int, dict]:
        if not 0 <= i < len(self):
            raise IndexError(i)
        path, offset, size = self.places[i].tolist()
        return str(self.paths[path]), offset, size, json.loads(self.text[self.ends[i]:self.ends[i + 1]].tobytes())


def _keep_index(shard_list: Path, blocks: list[list]) -> None:
    saved = {"shard_list_sha256": file_sha256(shard_list), "blocks": blocks}
    try:
        atomic_write_bytes(shard_list.with_suffix(".index.gz"), gzip.compress(json.dumps(saved).encode(), 1))
    except OSError:
        pass  # a list in a read-only place; the next start scans again


def _blocks(root: Path, shard_list: Path) -> list[list]:
    """All blocks in the shards of a list, from the scan kept next to it or from a new one."""
    cache = shard_list.with_suffix(".index.gz")
    if cache.is_file():
        try:
            saved = json.loads(gzip.decompress(cache.read_bytes()))
            if saved["shard_list_sha256"] == file_sha256(shard_list):
                return saved["blocks"]
        except (OSError, EOFError, ValueError, KeyError):
            pass
    blocks = _scan(root, shard_list)
    _keep_index(shard_list, blocks)
    return blocks


def read_index(pool_root: str | os.PathLike, shard_list: str | os.PathLike, usable) -> dict[str, list[tuple]]:
    """Where each usable block is: geometry -> [(shard path, data offset, data bytes, metadata)], in list order.

    `usable(shape, meta)` decides whether training may use a block; blocks that the list leaves out are not used either.
    The scan of all shards is kept next to the list, so that restarts and other processes do not repeat it; the rules are
    applied to the metadata every time.
    """
    root, shard_list = Path(pool_root), Path(shard_list)
    missing = [s["path"] for s in json.loads(shard_list.read_text())["shards"] if not (root / s["path"]).exists()]
    if missing:
        raise FileNotFoundError(f"{shard_list} names {len(missing)} shards that are not in {root}, e.g. {missing[0]}")
    blocks = _blocks(root, shard_list)
    out: dict[str, list[tuple]] = {}
    pin = json.loads(shard_list.read_text())
    left_out, scales = {(p, o) for p, v in pin.get("left_out", {}).items() for o in v}, pin.get("tissue_scale", {})
    for path, offset, size, meta in blocks:
        if (path, offset) not in left_out and usable(meta["shape"], meta):
            out.setdefault(meta["geometry"], []).append((str(root / path), offset, size, rescaled(meta, scales)))
    return out


def read_at(path: str, offset: int, size: int) -> bytes:
    """Part of a file. The system is told not to keep it in memory: a block is not read again for a whole pass over the list,
    and these copies fill the memory of a job up to its limit."""
    with open(path, "rb") as f:
        data = os.pread(f.fileno(), size, offset)
        if hasattr(os, "posix_fadvise"):  # not on macOS
            os.posix_fadvise(f.fileno(), offset, size, os.POSIX_FADV_DONTNEED)
        return data
