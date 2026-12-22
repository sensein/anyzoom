"""Tissue masks on a coarse pyramid level, used to place blocks before anything is read at full resolution.

The rule follows allineate's `hwseg.snapshot.tissue_masks` (Apache-2.0): log intensity, smoothed, above an Otsu
threshold over the voxels that hold data, then a morphological opening. Two things differ:

* Smoothing is normalised by the share of voxels with data, so the zero padding around a circular X-ray field of view
  does not enter the histogram. Against the two published sample masks of DANDI:001278 Hb2 that raises the Dice
  coefficient from 0.34 to 0.97 for the STN block overview and leaves 0.90 for the hemisphere overview.
* Otsu always splits, also when an image has no background. An X-ray or MRI volume whose histogram has no second class
  is taken as all tissue (local tomography inside the sample). A light-sheet strip whose two classes differ by less
  than a factor of two is taken as empty: strips always include camera background, so one class means no tissue.
* In light-sheet slabs, light scattered out of the tissue brightens a wide zone above and below it, ten times weaker than
  the tissue and ten times stronger than the background. One threshold puts this zone with the tissue. If the voxels above
  it fall into two clear classes again, the threshold between those is used.

Masks are stored under `<root>/masks/`, packed to one bit per voxel, and count toward the runs reserve.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

from ..sources.ngff import Pyramid

VERSION = 3  # part of the file name; raise it when the rule changes
TARGET_UM = 100.0
MAX_READ_VOXELS = 200_000_000
MAX_MASK_VOXELS = 25_000_000
# Otsu's separability (between-class over total variance) is 0.64 for one normal distribution.
MIN_SEPARABILITY = 0.70
MIN_CONTRAST = np.log(2.0)
MIN_HALO_SEPARABILITY, MIN_HALO_CONTRAST = 0.72, np.log(2.5)  # for a second threshold, in light-sheet only


def mask_level(pyr: Pyramid) -> int:
    """The level with voxels closest to 100 um among those small enough to read whole; -1 if there is none."""
    ok = [lv.index for lv in pyr.levels if np.prod([float(n) for n in pyr.spatial_shape(lv.index)]) <= MAX_READ_VOXELS]
    return min(ok, key=lambda i: abs(np.log(max(pyr.levels[i].voxel_um) / TARGET_UM))) if ok else -1


def _smooth(x: np.ndarray) -> np.ndarray:
    """Gaussian with a standard deviation of one voxel, reflecting at the edges."""
    k = np.exp(-0.5 * np.arange(-4, 5) ** 2.0).astype(np.float32)
    k /= k.sum()
    for ax in range(x.ndim):
        n = x.shape[ax]
        idx = np.pad(np.arange(n), 4, mode="symmetric")
        out = np.zeros_like(x)
        for j, w in enumerate(k):
            out += w * np.take(x, idx[j:j + n], axis=ax)
        x = out
    return x


def otsu(x: np.ndarray, bins: int = 256) -> tuple[float, float, float]:
    """Threshold, separability (0 to 1) and the difference of the two class means."""
    h, e = np.histogram(x, bins)
    c = (e[1:] + e[:-1]) / 2
    n, m = np.cumsum(h), np.cumsum(h * c)
    w, mu = n / n[-1], m[-1] / n[-1]
    between = (mu * w - m / n[-1]) ** 2 / np.maximum(w * (1 - w), 1e-12)
    i = int(between.argmax())
    var = float(((c - mu) ** 2 * h).sum() / n[-1])
    lo, hi = m[i] / max(n[i], 1), (m[-1] - m[i]) / max(n[-1] - n[i], 1)
    return float(c[i]), float(between[i] / max(var, 1e-12)), float(hi - lo)


def _with_neighbours(m: np.ndarray, combine) -> np.ndarray:
    """Combine each voxel with its six neighbours. Voxels outside the volume do not count, so a tissue face at the
    border of the volume is not eroded and a 2-D image survives."""
    out = m.copy()
    for ax in range(m.ndim):
        up = tuple(slice(1, None) if i == ax else slice(None) for i in range(m.ndim))
        down = tuple(slice(None, -1) if i == ax else slice(None) for i in range(m.ndim))
        combine(out[up], m[down], out=out[up])
        combine(out[down], m[up], out=out[down])
    return out


def opening(m: np.ndarray) -> np.ndarray:
    """Remove specks and bridges up to two voxels wide."""
    return _with_neighbours(_with_neighbours(m, np.logical_and), np.logical_or)


def tissue_mask(v: np.ndarray, modality: str) -> np.ndarray:
    """Tissue in a coarse raw-intensity volume (0 is no data)."""
    present = v > 0
    if present.sum() < 8:
        return np.zeros(v.shape, bool)
    x = np.log1p(np.where(present, v, 0).astype(np.float32))
    weight = _smooth(present.astype(np.float32))
    s = _smooth(x) / np.maximum(weight, 1e-6)
    t, separability, contrast = otsu(s[present])
    if modality == "lightsheet":
        if contrast < MIN_CONTRAST:
            return np.zeros(v.shape, bool)
        upper = s[present & (s > t)]
        if upper.size >= 8:
            t2, separability, contrast = otsu(upper)
            if separability >= MIN_HALO_SEPARABILITY and contrast >= MIN_HALO_CONTRAST:
                t = t2
    elif separability < MIN_SEPARABILITY:
        return present
    return opening(present & (s > t))


def _halve(v: np.ndarray) -> np.ndarray:
    """Mean over 2 x 2 x 2 voxels (an odd last plane is dropped)."""
    for ax in range(v.ndim):
        n = v.shape[ax] // 2
        if n:
            a = np.moveaxis(v, ax, 0)
            v = np.moveaxis((a[0:2 * n:2].astype(np.float32) + a[1:2 * n:2]) / 2, 0, ax)
    return v


def log_stats(x: np.ndarray) -> tuple[float, float] | None:
    """Median, and half the distance between the 16th and 84th percentile, of log1p intensity (one standard deviation
    for a normal distribution)."""
    if x.size < 8:
        return None
    lo, mid, hi = np.percentile(np.log1p(x[:: max(1, x.size // 1_000_000)].astype(np.float64)), [16, 50, 84])
    return float(mid), float(max((hi - lo) / 2, 1e-3))


@dataclass
class Mask:
    """Tissue, and voxels that hold data at all (0 is no data), packed to bits."""

    shape: tuple[int, int, int]
    bits: np.ndarray
    data_bits: np.ndarray
    fraction: float  # tissue over all voxels
    data_fraction: float  # voxels with data over all voxels
    stats: tuple[float, float] | None = None  # median and robust scale of log1p intensity in tissue

    @classmethod
    def pack(cls, tissue: np.ndarray, v: np.ndarray) -> Mask:
        data = v > 0
        return cls(tuple(tissue.shape), np.packbits(tissue), np.packbits(data), float(tissue.mean()),
                   float(data.mean()), log_stats(v[tissue]))

    def _unpack(self, bits: np.ndarray) -> np.ndarray:
        return np.unpackbits(bits, count=int(np.prod(self.shape))).reshape(self.shape).astype(bool)

    def array(self) -> np.ndarray:
        return self._unpack(self.bits)

    def data(self) -> np.ndarray:
        return self._unpack(self.data_bits)


def tissue_fraction(m: np.ndarray, origin, size, level_shape) -> float:
    """Share of a block's voxels that lie in the mask, from at most 64 positions per axis.

    Levels share a field of view, so positions map between levels by proportion.
    """
    at = []
    for o, n, full, k in zip(origin, size, level_shape, m.shape):
        x = np.arange(n) if n <= 64 else np.linspace(0, n - 1, 64)
        at.append(((o + x + 0.5) * k / full).astype(np.int64).clip(0, k - 1))
    return float(m[np.ix_(*at)].mean())


class MaskStore:
    """Masks by asset URL: memory, then `<root>/masks/`, then computed from the archive."""

    def __init__(self, root: str | os.PathLike | None, keep: int = 128):
        self.root = Path(root) if root is not None else None
        self.keep = keep
        self._mem: OrderedDict[str, Mask | None] = OrderedDict()
        self._mutex = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def _path(self, url: str) -> Path | None:
        return self.root / f"{hashlib.sha1(url.encode()).hexdigest()}-v{VERSION}.npz" if self.root else None

    def get(self, url: str, group: zarr.Group, pyr: Pyramid, modality: str, channel: int = 0) -> Mask | None:
        """The asset's mask, from one of its channels, or None if every level is too large to read whole."""
        url += f"#c{channel}" if channel else ""
        with self._mutex:
            if url in self._mem:
                self._mem.move_to_end(url)
                return self._mem[url]
            lock = self._locks.setdefault(url, threading.Lock())
        with lock:  # one thread computes, the others wait for it
            with self._mutex:
                if url in self._mem:
                    return self._mem[url]
            mask = self._load(url) or self._compute(url, group, pyr, modality, channel)
            with self._mutex:
                self._mem[url] = mask
                while len(self._mem) > self.keep:
                    self._mem.popitem(last=False)
                self._locks.pop(url, None)
        return mask

    def _load(self, url: str) -> Mask | None:
        path = self._path(url)
        if path is None or not path.is_file():
            return None
        try:
            with np.load(path) as d:
                return Mask(tuple(int(n) for n in d["shape"]), d["bits"], d["data_bits"], float(d["fraction"]),
                            float(d["data_fraction"]), tuple(float(x) for x in d["stats"]) if d["stats"].size else None)
        except (OSError, ValueError, KeyError):
            return None  # written by a job that was killed; compute it again

    def _compute(self, url: str, group: zarr.Group, pyr: Pyramid, modality: str, channel: int = 0) -> Mask | None:
        level = mask_level(pyr)
        if level < 0:
            return None
        lv = pyr.levels[level]
        index = tuple(slice(None) if i in pyr.spatial else channel if a in ("c", "channel") else 0
                      for i, a in enumerate(pyr.axes))
        v = np.asarray(group[lv.path][index]).reshape(pyr.spatial_shape(level))
        while v.size > MAX_MASK_VOXELS:
            v = _halve(v)
        mask = Mask.pack(tissue_mask(v, modality), v)
        path = self._path(url)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, shape=np.array(mask.shape), bits=mask.bits, data_bits=mask.data_bits,
                                fraction=mask.fraction, data_fraction=mask.data_fraction,
                                stats=np.array(mask.stats or ()))
            os.replace(tmp, path)
        return mask
