"""The tissue set aside for validation (`configs/validation.yaml`), and the choice of the fixed crops that runs are scored on.

`anyzoom pin` chooses the crops and writes them into the shard list, so every run on a list is scored on the same crops. The
loaders train on no block that `set_aside` names, whether or not a list holds crops.
"""

from __future__ import annotations

import functools
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import yaml

from .data.shapes import ORIENTATIONS, draw_region, max_zoom

_REPO = Path(__file__).resolve().parents[2] / "configs" / "validation.yaml"
_WHEEL = Path(__file__).resolve().parent / "validation.yaml"  # placed there when a wheel is built
TOUCHES = 0.1  # share of a block's extent in the box from which it is not trained on
INSIDE = 0.9  # least share of a scored crop's extent in the box


@dataclass(frozen=True)
class Region:
    id: str
    dandiset: str
    patterns: tuple[str, ...]
    box_mm: dict[str, list[float]] = field(default_factory=dict)
    max_voxel_um: float = float("inf")

    def share(self, meta: dict, origin=(0, 0, 0), size=None) -> float:
        """Share of the extent of a block, or of a part of it given in voxels, that lies in the box: the least over the axes."""
        out = 1.0
        for name, (low, high) in self.box_mm.items():
            i = "zyx".index(name)
            v = meta["voxel_um"][i]
            a = meta["origin_um"][i] + (origin[i] - 0.5) * v
            n = (size or meta["shape"][-3:])[i] * v
            out = min(out, max(0.0, min(a + n, 1000 * high) - max(a, 1000 * low)) / n)
        return out


@functools.cache
def regions() -> tuple[Region, ...]:
    listed = yaml.safe_load(_path().read_text())["validation"]
    return tuple(Region(**{**r, "patterns": tuple(r["patterns"])}) for r in listed)


def _path() -> Path:
    return _REPO if _REPO.is_file() else _WHEEL


def sha256() -> str:
    return hashlib.sha256(_path().read_bytes()).hexdigest()


@functools.lru_cache(maxsize=2**16)
def _region(asset: str) -> Region | None:
    dandiset, _, path = asset.removeprefix("dandi:").partition("/")
    return next((r for r in regions() if r.dandiset == dandiset and any(fnmatchcase(path, p) for p in r.patterns)), None)


def region_of(meta: dict) -> Region | None:
    """The validation region that a block may belong to, by its asset and voxel size."""
    r = _region(str(meta.get("asset", "")))
    return r if r and max(meta["voxel_um"]) <= r.max_voxel_um else None


def set_aside(meta: dict) -> bool:
    """Whether a block is kept out of training."""
    r = region_of(meta)
    return r is not None and r.share(meta) > TOUCHES


def _crop(meta: dict, region: Region, g, zoom, seed) -> tuple[list[int], list[int]] | None:
    """A place for one crop inside the region, as the origin and the size of its source voxels, thin axis first."""
    order = ORIENTATIONS[meta["thin_axis"] or "z"]
    shape = [meta["shape"][-3:][i] for i in order]
    if any(n < c for n, c in zip(shape, g.crop)) or max_zoom(shape, g.crop) < zoom[0]:
        return None
    rng = np.random.default_rng(seed)
    for _ in range(50):
        origin, size = draw_region(shape, g.crop, zoom, rng)
        at, n = [0, 0, 0], [0, 0, 0]
        for k, ax in enumerate(order):
            at[ax], n[ax] = origin[k], size[k]
        if region.share(meta, at, n) >= INSIDE:
            return origin, size
    return None


def choose(index: list[list], left_out: dict[str, list[int]], data, count: int, where=None) -> tuple[list[dict], dict]:
    """`count` crops from an index of blocks (`pins._scan`), one per block and as equal in number as possible for every
    combination of dataset, geometry and level, and a summary. The choice depends on the blocks only, not on their order.
    `where` gives the region of a block from which crops may be taken, in place of the tissue set aside for validation."""
    where = where or region_of
    from .pool.faults import misplaced
    skip = {(p, o) for p, v in left_out.items() for o in v}
    geometries = {g.name: g for g in data.geometries}
    aside, groups = Counter(), {}
    for path, offset, size, meta in index:
        if (r := where(meta)) is None or r.share(meta) <= TOUCHES:
            continue
        aside[meta["dataset"]] += 1
        g, tissue = geometries.get(meta["geometry"]), meta.get("tissue_fraction")
        if g is None or (path, offset) in skip or misplaced(meta) or (tissue is not None and tissue < 0.5):
            continue
        name = hashlib.blake2b(repr((meta.get("key"), meta.get("part"), meta.get("asset"), meta.get("origin_vox"))).encode(),
                               digest_size=8).hexdigest()
        groups.setdefault((meta["dataset"], meta["geometry"], meta["level"]), []).append((name, path, offset, size, meta))
    for g in groups.values():
        g.sort(key=lambda b: b[:3])
    chosen = []
    queues = {k: iter(groups[k]) for k in sorted(groups)}
    while queues and len(chosen) < count:
        for k in list(queues):
            for name, path, offset, size, meta in queues[k]:
                g = geometries[meta["geometry"]]
                place = _crop(meta, where(meta), g, data.zoom, int(name, 16))
                if place:
                    chosen.append({"path": path, "offset": offset, "bytes": size, "crop": list(g.crop), "origin": place[0],
                                   "region": place[1], "meta": {k: v for k, v in meta.items() if k != "context"}})
                    break
            else:
                del queues[k]
            if len(chosen) == count:
                break
    summary = {"set_aside": dict(aside), "crops": len(chosen), "of_blocks": sum(map(len, groups.values()))}
    for key in ("dataset", "geometry", "level"):
        n = Counter(str(c["meta"][key]) for c in chosen)
        summary[f"crops_by_{key}"] = dict(sorted(n.items()))
    return chosen, summary
