"""Light-sheet slabs of DANDI:000108 as one volume: strips joined by their OME translations.

An acquisition images a slab as up to 13 overlapping strips, one asset each (`..._chunk-<n>_SPIM.ome.zarr`). A strip is
2,048 voxels wide at level 0 and 32 at level 6, so coarse views need the whole slab. `Slab` opens the strips and offers
the same interface as one store: `slab[path]` gives an array for each level of `slab.pyramid`, and reads go through the
strips' own stores, so that the cache and the mirror apply.

Neighboring strips lie 0.9 of their width apart. In 35 acquisitions this holds only if the translations are read as voxels
although the metadata says micrometers; they are corrected (`in_micrometers`), or left apart (`configs/faults.yaml`).

The overlap logic is a port of `StreamedSlab` in sensein/allineate, src/hwseg/data.py (Apache-2.0): strips that cover
more than half of an earlier one are dropped; the smooth difference of log intensity in an overlap is measured on the
coarsest level and removed from the second strip with a taper, so strip interiors keep their values; overlaps are
cross-faded in log intensity. Three things differ. The result is on the raw scale. Voxels without data (0) in one strip
do not enter the blend, where the original averages them in. And a strip that cannot be read leaves a gap instead of
making the slab unusable; `missing` counts them.
"""

from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from .dandi import Asset
from .ngff import IncompletePyramidError, Level, Pyramid

FEATHER_UM = 780.0  # width over which a strip fades in from its edge
TISSUE_LOG = np.log(51.0)  # voxels brighter than 50 counts enter the comparison of two strips
_STRIPS = ThreadPoolExecutor(max_workers=32, thread_name_prefix="strip")  # reads of the strips of one box
_CHUNK = re.compile(r"_chunk-[^_/]+")


@dataclass
class SlabAsset(Asset):
    strips: list[Asset] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)  # strips known to hold no data


def group_strips(assets: list[Asset], empty: list[Asset] | None = None, apart=()) -> list[Asset]:
    """One asset per acquisition: strips whose paths differ only in the chunk. Subject, session, sample, stain and run
    are all in the path. The slab's size is the sum over its strips. The strips of acquisitions named in `apart` stay assets of
    their own, because their order is not known."""
    groups: dict[str, list[Asset]] = {}
    for a in assets:
        groups.setdefault(_CHUNK.sub("", a.path), []).append(a)
    gone: dict[str, list[str]] = {}
    for a in empty or []:
        gone.setdefault(_CHUNK.sub("", a.path), []).append(a.path)
    out = []
    for path, strips in sorted(groups.items()):
        strips.sort(key=lambda a: a.path)
        if path in apart:
            out += strips
            continue
        ident = hashlib.sha1("\n".join(a.url for a in strips).encode()).hexdigest()
        out.append(SlabAsset(strips[0].dandiset, path, f"slab:{ident}", "zarr", ident, sum(a.size for a in strips),
                             strips, gone.get(path, [])))
    return out


def _gaussian(x: np.ndarray, sigmas) -> np.ndarray:
    """Gaussian filter with edge values repeated, cut at four standard deviations."""
    for ax, s in enumerate(sigmas):
        r = int(4 * s + 0.5)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        k /= k.sum()
        idx = np.clip(np.arange(-r, x.shape[ax] + r), 0, x.shape[ax] - 1)
        x = np.apply_along_axis(np.convolve, ax, np.take(x, idx, ax), k, "valid")
    return x


def _bilinear(d: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """d at every pair of the coordinates y and x, which lie inside it."""
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, d.shape[0] - 1), np.minimum(x0 + 1, d.shape[1] - 1)
    fy, fx = (y - y0)[:, None], (x - x0)[None]
    top = d[np.ix_(y0, x0)] * (1 - fx) + d[np.ix_(y0, x1)] * fx
    return top * (1 - fy) + (d[np.ix_(y1, x0)] * (1 - fx) + d[np.ix_(y1, x1)] * fx) * fy


class SlabArray:
    """One level of a slab, read with integers and slices along z, y and x."""

    def __init__(self, slab: Slab, level: int):
        self.slab, self.level = slab, level
        self.shape = slab.pyramid.levels[level].shape
        self.dtype = np.dtype(slab.pyramid.levels[level].dtype)

    def __getitem__(self, index) -> np.ndarray:
        index = index if isinstance(index, tuple) else (index,)
        index = (*index, *[slice(None)] * (3 - len(index)))
        box = [i.indices(n)[:2] if isinstance(i, slice) else (int(i), int(i) + 1) for i, n in zip(index, self.shape)]
        v = self.slab.read(self.level, [b[0] for b in box], [b[1] for b in box])
        return v[tuple(slice(None) if isinstance(i, slice) else 0 for i in index)]


def in_micrometers(pyramids: list[Pyramid]) -> bool:
    """False if the distance between neighboring strips fits their width only when the translations are taken as voxels."""
    first = pyramids[0].levels[0]
    voxel, width = first.voxel_um[1], pyramids[0].spatial_shape(0)[1]
    y = np.unique([p.levels[0].translation_um[1] for p in pyramids])
    steps = np.diff(y)
    steps = steps[steps > 0.1 * width * min(voxel, 1.0)]  # two rows of strips above each other share their y, nearly
    if not len(steps):
        return True
    step = float(np.median(steps)) / width  # in voxels, if these are voxels

    def fits(s: float) -> bool:
        return 0.5 < s < 1.05
    return fits(step / voxel) or not fits(step)


def _to_micrometers(pyramids: list[Pyramid]) -> list[Pyramid]:
    """The strips with their distances from the first corner multiplied by the voxel size. The center of the first voxel of a
    coarse level keeps its distance from that of level 0."""
    origin = np.min([p.levels[0].translation_um for p in pyramids], 0)
    out = []
    for p in pyramids:
        at = np.array(p.levels[0].translation_um)
        move = (at - origin) * (np.array(p.levels[0].voxel_um) - 1)
        out.append(replace(p, levels=[replace(lv, translation_um=tuple((np.array(lv.translation_um) + move).tolist()))
                                      for lv in p.levels]))
    return out


class Slab:
    """Strips as one volume. `strips` are (group, pyramid) pairs in the order of their paths."""

    def __init__(self, strips: list[tuple], url: str = "", missing: int = 0):
        if not strips:
            raise IncompletePyramidError(f"{url}: no strip can be read")
        # strips of another voxel size than most have wrong metadata, so their place is not known either
        sizes = [tuple(np.round(np.log2(p.levels[0].voxel_um), 2)) for _, p in strips]
        usual = max(sizes, key=sizes.count)
        missing += sum(s != usual for s in sizes)
        strips = [strip for strip, s in zip(strips, sizes) if s == usual]
        self.positions = "as stated"
        if not in_micrometers([p for _, p in strips]):
            self.positions = "voxels, corrected"
            strips = list(zip([g for g, _ in strips], _to_micrometers([p for _, p in strips])))
        n_levels = min(len(p.levels) for _, p in strips)
        top = n_levels - 1

        def span(p: Pyramid) -> tuple[float, float]:
            lv = p.levels[top]
            return lv.translation_um[1], lv.translation_um[1] + p.spatial_shape(top)[1] * lv.voxel_um[1]

        kept: list[tuple] = []
        for s in strips:
            a = span(s[1])
            spans = [span(k[1]) for k in kept]
            again = any(min(a[1], b[1]) - max(a[0], b[0]) > 0.5 * min(a[1] - a[0], b[1] - b[0]) for b in spans)
            if not again:
                kept.append(s)
        self.dropped = len(strips) - len(kept)
        self.missing = missing
        kept.sort(key=lambda s: span(s[1])[0])
        self.strips = kept
        self.offsets: list[np.ndarray] = []  # per level: the first voxel of each strip in the slab
        self.pyramid = Pyramid(url=url, axes=["z", "y", "x"], spatial=[0, 1, 2])
        for i in range(n_levels):
            first = kept[0][1].levels[i]
            voxel = np.array(first.voxel_um)
            if any(not np.allclose(p.levels[i].voxel_um, voxel, rtol=1e-3) for _, p in kept):
                raise IncompletePyramidError(f"{url}: strips differ in voxel size at level {i}")
            start = np.array([p.levels[i].translation_um for _, p in kept])
            size = np.array([p.spatial_shape(i) for _, p in kept])
            origin = start.min(0)
            self.offsets.append(np.round((start - origin) / voxel).astype(int))
            shape = (self.offsets[i] + size).max(0)
            chunks = [first.chunks[ax] if ax >= 0 else 1 for ax in kept[0][1].spatial]
            self.pyramid.levels.append(Level(i, str(i), tuple(int(n) for n in shape), tuple(chunks), first.dtype,
                                             first.voxel_um, tuple(float(v) for v in origin)))
        sizes = [float(np.prod(p.spatial_shape(top))) for _, p in strips]
        self.covered_share = min(1.0, self._covered(top) / sum(sizes))
        self.corrections: dict[int, dict] = {}
        for i in range(1, len(kept)):
            self._compare(i, top)

    def __getitem__(self, path: str) -> SlabArray:
        return SlabArray(self, int(path))

    def _covered(self, level: int) -> float:
        """Voxels in at least one strip, taking strips as boxes that overlap along y only with their neighbours."""
        off, total, end = self.offsets[level], 0.0, -np.inf
        for o, (_, p) in zip(off, self.strips):
            z, y, x = p.spatial_shape(level)
            total += z * x * max(0.0, o[1] + y - max(end, o[1]))
            end = max(end, o[1] + y)
        return total

    def _strip(self, i: int, level: int, lo, hi) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
        """Raw voxels of strip i inside a box of the slab, and that part of the box in the strip's own voxels."""
        group, pyr = self.strips[i]
        lv, off = pyr.levels[level], self.offsets[level][i]
        a = np.maximum(np.array(lo) - off, 0)
        b = np.minimum(np.array(hi) - off, pyr.spatial_shape(level))
        if (b <= a).any():
            return None, a, b
        index: list = [0] * len(lv.shape)
        for ax, s, e in zip(pyr.spatial, a, b):
            if ax >= 0:
                index[ax] = slice(int(s), int(e))
        return np.asarray(group[lv.path][tuple(index)]).reshape(b - a), a, b

    def _compare(self, i: int, level: int) -> None:
        """The smooth difference of log intensity, strip i minus strip i - 1, over their overlap at a coarse level."""
        off = self.offsets[level]
        size = [np.array(self.strips[k][1].spatial_shape(level)) for k in (i - 1, i)]
        lo, hi = np.maximum(off[i - 1], off[i]), np.minimum(off[i - 1] + size[0], off[i] + size[1])
        lo[1] = off[i][1]
        if hi[1] - lo[1] < 2 or hi[2] - lo[2] < 4 or hi[0] - lo[0] < 1:
            return
        mid = (lo[0] + hi[0]) // 2
        lo[0], hi[0] = max(lo[0], mid - 16), min(hi[0], mid + 17)
        a, b = (self._strip(k, level, lo, hi)[0] for k in (i - 1, i))
        if a is None or b is None or a.shape != b.shape:
            return
        a, b = np.log1p(a.astype(np.float32)), np.log1p(b.astype(np.float32))
        both = ((a > TISSUE_LOG) & (b > TISSUE_LOG)).astype(np.float64)
        sigmas = (max(1.0, (hi[1] - lo[1]) / 6), 12.0)
        num, den = _gaussian(((b - a) * both).sum(0), sigmas), _gaussian(both.sum(0), sigmas)
        d = np.where(den > 2.0, num / np.maximum(den, 1e-6), 0.0)
        self.corrections[i] = {"level": level, "y0": int(lo[1]), "x0": int(lo[2]), "d": d}

    def _correction(self, i: int, level: int, a, b) -> np.ndarray | float:
        """What to subtract from the log intensity of strip i: the difference at the start of the overlap, 0 at its end."""
        c = self.corrections.get(i)
        if c is None:
            return 0.0
        off, f = self.offsets[level][i], 2.0 ** (c["level"] - level)
        y = (np.arange(a[1], b[1]) + off[1] + 0.5) / f - c["y0"]
        x = (np.arange(a[2], b[2]) + off[2] + 0.5) / f - c["x0"]
        rows, cols = c["d"].shape
        inside = ((y >= 0) & (y < rows))[:, None] & ((x >= 0) & (x < cols))[None]
        if not inside.any():
            return 0.0
        t = np.clip(y / rows, 0, 1)
        d = _bilinear(c["d"], np.clip(y - 0.5, 0, rows - 1), np.clip(x - 0.5, 0, cols - 1))
        return (d * (1 - t * t * (3 - 2 * t))[:, None] * inside).astype(np.float32)[None]

    def read(self, level: int, lo, hi) -> np.ndarray:
        """Raw intensities of a box, (z, y, x). 0 where no strip has data."""
        shape = [int(h - o) for o, h in zip(lo, hi)]
        dtype = np.dtype(self.pyramid.levels[level].dtype)
        off = self.offsets[level]
        near = [i for i, (_, p) in enumerate(self.strips)
                if all(o < h and o + n > s for o, n, s, h in zip(off[i], p.spatial_shape(level), lo, hi))]
        if len(near) > 1:
            parts = list(_STRIPS.map(lambda i: self._strip(i, level, lo, hi), near))
        else:
            parts = [self._strip(i, level, lo, hi) for i in near]
        if len(near) == 1 and near[0] not in self.corrections:  # nothing to blend
            v, a, b = parts[0]
            out = np.zeros(shape, dtype)
            out[self._place(off[near[0]], a, b, lo)] = v
            return out
        total, weight = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        feather = max(2, round(FEATHER_UM / self.pyramid.levels[level].voxel_um[1]))
        for i, (v, a, b) in zip(near, parts):
            y, n = np.arange(a[1], b[1]), self.strips[i][1].spatial_shape(level)[1]
            t = np.clip(np.minimum(y + 1, n - y) / feather, 1e-3, 1.0)
            w = (t * t * (3 - 2 * t) + 1e-3).astype(np.float32)[None, :, None] * (v > 0)
            at = self._place(off[i], a, b, lo)
            total[at] += w * (np.log1p(v.astype(np.float32)) - self._correction(i, level, a, b))
            weight[at] += w
        out = np.expm1(np.divide(total, weight, out=np.zeros_like(total), where=weight > 0))
        if np.issubdtype(dtype, np.integer):  # a voxel with data stays above 0
            out = np.where(weight > 0, np.clip(np.rint(out), 1, np.iinfo(dtype).max), 0)
        return out.astype(dtype)

    @staticmethod
    def _place(off, a, b, lo) -> tuple:
        return tuple(slice(int(s + o - q), int(e + o - q)) for s, e, o, q in zip(a, b, off, lo))

    def grid(self, level: int, centre) -> tuple[int, int, int]:
        """A chunk boundary of the strip that holds the point, or is nearest to it."""
        off = self.offsets[level]
        middle = [o[1] + p.spatial_shape(level)[1] / 2 for o, (_, p) in zip(off, self.strips)]
        i = int(np.argmin([abs(m - centre[1]) for m in middle]))
        return tuple(int(v) for v in off[i])

    def seams(self, level: int, lo, hi) -> list[list[int]]:
        """Overlaps of two strips inside a box, as voxel ranges along y from the start of the box."""
        off, out = self.offsets[level], []
        for i in range(1, len(self.strips)):
            start, end = off[i][1], off[i - 1][1] + self.strips[i - 1][1].spatial_shape(level)[1]
            if end <= start:  # a gap
                start, end = end, start
            a, b = max(start - lo[1], 0), min(max(end, start + 1) - lo[1], hi[1] - lo[1])
            if a < b:
                out.append([int(a), int(b)])
        return out
