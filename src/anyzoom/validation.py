"""The tissue set aside for validation (`configs/validation.yaml`), and the choice of the fixed crops that runs are scored on.

`anyzoom pin` chooses the crops and writes them into the shard list, so every run on a list is scored on the same crops. The
loaders train on no block that `set_aside` names, whether or not a list holds crops.

A list can bring regions of its own (`Rules`), written from a file such as `configs/pins/pilot-v2.yaml`. They then hold in
place of `configs/validation.yaml`, so older lists keep their blocks.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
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
AGAIN = 4  # most crops of one block in a list
LEAST_KEPT = 0.1  # least share of a block outside a blanked box for which it is trained on


@dataclass(frozen=True)
class Region:
    id: str
    dandiset: str
    patterns: tuple[str, ...]
    box_mm: dict[str, list[float]] = field(default_factory=dict)
    max_voxel_um: float = float("inf")
    role: str = "validation"  # heldout: scored apart and never trained on; gap: beside such a region, used for nothing
    # Blocks that reach into the box are trained on, with the voxels of the box and of a gap around it set to 0 (no data). The gap
    # is the larger of `gap_mm` and `gap_voxels` voxels of the level.
    blank: bool = False
    gap_mm: float = 0.0
    gap_voxels: int = 0
    # Names that the file gives its axes, in stored order. Blocks keep the stored order, whatever its names, and call it z, y, x.
    axes: str = "zyx"

    def __post_init__(self):
        if self.role not in ("validation", "heldout", "gap") or (self.blank and len(self.box_mm) != 1):
            raise ValueError(f"region {self.id}: unknown role {self.role!r}, or blank without exactly one range in box_mm")

    def blanked(self, meta: dict) -> tuple[int, int, int]:
        """The axis, and the first and last + 1 voxel along it, of the part of a block (or a context) that is set to 0."""
        ((name, (low, high)),) = self.box_mm.items()
        i = self.axes.index(name)
        v, first, n = meta["voxel_um"][i], meta["origin_um"][i], meta["shape"][-3:][i]
        gap = max(1000 * self.gap_mm, self.gap_voxels * v)
        # voxel j reaches from first + (j - 0.5) v to first + (j + 0.5) v
        a = math.floor((1000 * low - gap - first) / v - 0.5 + 1e-6) + 1
        b = math.ceil((1000 * high + gap - first) / v + 0.5 - 1e-6)
        a, b = min(max(a, 0), n), min(max(b, 0), n)
        return i, a, max(a, b)

    def share(self, meta: dict, origin=(0, 0, 0), size=None) -> float:
        """Share of the extent of a block, or of a part of it given in voxels, that lies in the box: the least over the axes."""
        out = 1.0
        for name, (low, high) in self.box_mm.items():
            i = self.axes.index(name)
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


class Shared:
    """Tissue that several scans of one specimen show. It is given as a box in one of them, and blanked in all the others.

    `spec`: `scans`, each with its `id`, `pattern`, stored `axes`, and the `matrix` from its axes in stored order to a common
    space (three rows of four: a matrix without unit, then an offset in units of `unit_um`); `tissue`, each with its `id`, its
    `scan`, and `box_mm` with a range for every axis; and the gap around it: `error_mm`, the error of the matrices, plus the
    larger of `gap_mm` and `gap_voxels` voxels of the level."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.scans = {s["id"]: s for s in spec["scans"]}
        self._boxes: dict[str, list] = {}

    def _place(self, scan: str) -> tuple[np.ndarray, np.ndarray]:
        m = np.asarray(self.scans[scan]["matrix"], float)
        return m[:, :3], m[:, 3] * self.spec["unit_um"]

    def _of(self, asset: str) -> list:
        """The boxes for the blocks of an asset: a matrix and an offset to the axes of the box, and its two corners, in um."""
        if asset not in self._boxes:
            name = asset.removeprefix("dandi:")
            here = next((i for i, s in self.scans.items() if fnmatchcase(name, s["pattern"])), None)
            out = []
            for t in self.spec["tissue"] if here else []:
                if t["scan"] == here:
                    continue  # a region of its own
                (a, p), (b, q) = self._place(here), self._place(t["scan"])
                back = np.linalg.inv(b)
                corners = np.array([t["box_mm"][n] for n in self.scans[t["scan"]]["axes"]], float) * 1000
                out.append((back @ a, back @ (p - q), corners[:, 0], corners[:, 1]))
            self._boxes[asset] = out
        return self._boxes[asset]

    def reaches(self, meta: dict, places: list[np.ndarray]) -> list:
        """The boxes with their gaps that a grid of places may touch. `places` are the positions along the three axes in um."""
        found = self._of(str(meta.get("asset", "")))
        if not found:
            return []
        s, ends, out = self.spec, np.array([[x[0], x[-1]] for x in places]), []
        gap = 1000 * s["error_mm"] + max(1000 * s["gap_mm"], s["gap_voxels"] * max(meta["voxel_um"]))
        for m, off, low, high in found:
            reach = m[:, :, None] * ends  # (axis of the box, axis of the block, end)
            if (off + reach.max(2).sum(1) >= low - gap).all() and (off + reach.min(2).sum(1) <= high + gap).all():
                out.append((m, off, low - gap, high + gap))
        return out

    def inside(self, meta: dict, places: list[np.ndarray]) -> np.ndarray | None:
        """Which places of a grid lie in a box or its gap. None: no place."""
        out = None
        for m, off, low, high in self.reaches(meta, places):
            hit = np.ones([len(x) for x in places], bool)
            for k in range(3):
                a, b, c = (m[k, j] * np.asarray(places[j]) for j in range(3))
                q = off[k] + a[:, None, None] + b[None, :, None] + c[None, None]
                hit &= (q >= low[k]) & (q <= high[k])
            if hit.any():
                out = hit if out is None else out | hit
        return out


def _centers(meta: dict, points: int = 0) -> list[np.ndarray]:
    """Positions of the voxels along each axis in um, or of `points` places spread evenly over the block."""
    out = []
    for o, v, n in zip(meta["origin_um"], meta["voxel_um"], meta["shape"][-3:]):
        out.append(o + v * ((np.arange(points) + 0.5) / points * n - 0.5 if points else np.arange(n)))
    return out


class Rules:
    """Which tissue is kept apart from training. The first region whose patterns match an asset holds, and `shared` for all."""

    def __init__(self, listed: tuple[Region, ...], shared: list[dict] | None = None):
        self.regions = listed
        self.shared = [Shared(s) for s in shared or []]
        self._found: dict[str, Region | None] = {}

    @classmethod
    def of(cls, listed: list[dict], shared: list[dict] | None = None) -> Rules:
        return cls(tuple(Region(**{**r, "patterns": tuple(r["patterns"])}) for r in listed), shared)

    def _in_shared(self, meta: dict, places: list[np.ndarray]) -> np.ndarray | None:
        hits = [h for s in self.shared if (h := s.inside(meta, places)) is not None]
        return functools.reduce(np.logical_or, hits) if hits else None

    def blanked_at(self, meta: dict, points: int) -> np.ndarray:
        """Which of `points` places per axis, spread evenly over a block, `blank` sets to 0."""
        places = _centers(meta, points)
        out = self._in_shared(meta, places)
        out = np.zeros([points] * 3, bool) if out is None else out
        r = self.region_of(meta)
        if r is not None and r.blank:
            i, a, b = r.blanked(meta)
            j = (places[i] - meta["origin_um"][i]) / meta["voxel_um"][i] + 0.5  # in voxels from the edge of the block
            out |= ((j > a) & (j < b)).reshape([-1 if k == i else 1 for k in range(3)])
        return out

    def region_of(self, meta: dict, role: str = "") -> Region | None:
        """The region that a block may belong to, by its asset and voxel size; with `role`, only one of that role."""
        asset = str(meta.get("asset", ""))
        if asset not in self._found:
            dandiset, _, path = asset.removeprefix("dandi:").partition("/")
            self._found[asset] = next((r for r in self.regions if r.dandiset == dandiset
                                       and any(fnmatchcase(path, p) for p in r.patterns)), None)
        r = self._found[asset]
        return r if r and max(meta["voxel_um"]) <= r.max_voxel_um and role in ("", r.role) else None

    def set_aside(self, meta: dict) -> bool:
        """Whether a block is kept out of training."""
        r = self.region_of(meta)
        if r is not None and not r.blank and r.share(meta) > TOUCHES:
            return True
        return self.kept(meta) < LEAST_KEPT

    def kept(self, meta: dict) -> float:
        """The share of a block that `blank` leaves as it is."""
        voxels = _centers(meta) if self.shared else []
        if any(s.reaches(meta, voxels) for s in self.shared):
            share = float(self.blanked_at(meta, 16).mean())
            if share == 0 and self._in_shared(meta, voxels) is not None:
                share = 1e-6  # less than the places can show
            return 1 - share
        r = self.region_of(meta)
        if r is None or not r.blank:
            return 1.0
        i, a, b = r.blanked(meta)
        return 1 - (b - a) / meta["shape"][-3:][i]

    def blank(self, block: np.ndarray, meta: dict) -> np.ndarray:
        """A block, or a context with the `asset` of its block, with the blanked part of its region and shared tissue set to 0."""
        if self.shared and (hit := self._in_shared(meta, _centers(meta))) is not None:
            block = np.where(hit, block.dtype.type(0), block)
        r = self.region_of(meta)
        if r is None or not r.blank:
            return block
        i, a, b = r.blanked(meta)
        if a == b:
            return block
        block = np.array(block)
        block[(..., *(slice(a, b) if k == i else slice(None) for k in range(3)))] = 0
        return block


@functools.cache
def _listed() -> Rules:
    return Rules(regions())


def region_of(meta: dict) -> Region | None:
    """The validation region of `configs/validation.yaml` that a block may belong to, by its asset and voxel size."""
    return _listed().region_of(meta)


def set_aside(meta: dict) -> bool:
    """Whether a block is kept out of training by `configs/validation.yaml`."""
    return _listed().set_aside(meta)


def rules_of(shard_list: str | Path) -> Rules:
    """The rules of a shard list: its own, or those of `configs/validation.yaml`."""
    found = json.loads(Path(shard_list).read_text()) if shard_list else {}
    return _listed() if found.get("regions") is None else Rules.of(found["regions"], found.get("shared"))


def octave(crop: dict) -> int:
    """n of a crop of a list whose voxels, by the geometric mean of their sides, measure from 2^n up to 2^(n+1) um."""
    v = [crop["meta"]["voxel_um"][i] for i in ORIENTATIONS[crop["meta"]["thin_axis"] or "z"]]
    return math.floor(sum(math.log2(x * r / c) for x, r, c in zip(v, crop["region"], crop["crop"])) / 3 + 1e-9)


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


def choose(index: list[list], left_out: dict[str, list[int]], data, count: int, where=None,
           least: int = 0) -> tuple[list[dict], dict]:
    """`count` crops from an index of blocks (`pins._scan`), one per block and as equal in number as possible for every
    combination of dataset, geometry and level, and a summary. The choice depends on the blocks only, not on their order.
    `where` gives the region of a block from which crops may be taken, in place of the tissue set aside for validation. With
    `least`, crops are added until every dataset has that many in each octave of voxel size (`octave`), as far as its blocks
    allow: first from blocks not used yet, then further crops, up to `AGAIN` for each block."""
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
    def crop_of(name, path, offset, size, meta, turn=0) -> dict | None:
        g = geometries[meta["geometry"]]
        place = _crop(meta, where(meta), g, data.zoom, [int(name, 16), turn] if turn else int(name, 16))
        return place and {"path": path, "offset": offset, "bytes": size, "crop": list(g.crop), "origin": place[0],
                          "region": place[1], "meta": {k: v for k, v in meta.items() if k != "context"}}
    chosen = []
    queues = {k: iter(groups[k]) for k in sorted(groups)}
    while queues and len(chosen) < count:
        for k in list(queues):
            for block in queues[k]:
                if crop := crop_of(*block):
                    chosen.append(crop)
                    break
            else:
                del queues[k]
            if len(chosen) == count:
                break
    if least:
        cells, used = Counter((c["meta"]["dataset"], octave(c)) for c in chosen), {(c["path"], c["offset"]) for c in chosen}
        blocks = sorted((b for g in groups.values() for b in g), key=lambda b: b[:3])
        for turn in range(AGAIN):
            for b in blocks:
                if (turn or b[1:3] not in used) and (crop := crop_of(*b, turn)):
                    cell = b[4]["dataset"], octave(crop)
                    if cells[cell] < least:
                        cells[cell] += 1
                        chosen.append(crop)
    summary = {"set_aside": dict(aside), "crops": len(chosen), "of_blocks": sum(map(len, groups.values()))}
    for key in ("dataset", "geometry", "level"):
        n = Counter(str(c["meta"][key]) for c in chosen)
        summary[f"crops_by_{key}"] = dict(sorted(n.items()))
    if least:
        summary["crops_by_dataset_and_octave"] = {f"{d}|{n}": k for (d, n), k in sorted(cells.items())}
        summary["blocks_used"] = len({(c["path"], c["offset"]) for c in chosen})
    return chosen, summary
