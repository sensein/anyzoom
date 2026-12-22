"""Two tissue classes from intensities that the reader took off the picture, with a slow drift of both followed locally."""

from __future__ import annotations

import numpy as np


def slow_mean(values: np.ndarray, where: np.ndarray, sigma_vox: float, default: float, floor: float = 0.01) -> np.ndarray:
    """Mean of `values` over `where` in a Gaussian neighbourhood, computed on a coarser grid; `default` where nothing is near."""
    from scipy.ndimage import gaussian_filter, zoom

    f = max(1, int(sigma_vox // 4))
    pad = [(0, -n % f) for n in values.shape]
    v, m = np.pad(values * where, pad).astype(np.float32), np.pad(where, pad).astype(np.float32)
    if f > 1:
        block = [x for n in v.shape for x in (n // f, f)]
        v, m = (a.reshape(block).mean((1, 3, 5)) for a in (v, m))
    w = gaussian_filter(m, sigma_vox / f)
    out = np.where(w > floor, gaussian_filter(v, sigma_vox / f) / np.maximum(w, 1e-6), default).astype(np.float32)
    if f > 1:
        out = zoom(out, f, order=1, mode="nearest", grid_mode=True)
    return out[tuple(slice(0, n) for n in values.shape)]


def two_classes(image: np.ndarray, tissue: np.ndarray, first: float, second: float, voxel_um: float, smooth_um: float,
                drift_um: float = 8000.0, split: float = 0.5, rounds: int = 3,
                min_voxels: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Labels 1 and 2 inside `tissue` for the classes with starting intensities `first` and `second`, and the position of each
    voxel between them (0 at the local first value, 1 at the local second)."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label

    lo, hi = sorted((first, second))
    g = gaussian_filter(np.clip(image, lo - 3 * (hi - lo), hi + 3 * (hi - lo)).astype(np.float32), smooth_um / voxel_um)
    inner = distance_transform_edt(tissue) > max(2.0, smooth_um / voxel_um)
    a, b = np.full(image.shape, first, np.float32), np.full(image.shape, second, np.float32)
    span = second - first
    for _ in range(rounds):
        t = (g - a) / (b - a)
        a = slow_mean(g, inner & (t < 0.4) & (t > -2), drift_um / voxel_um, first)
        b = slow_mean(g, inner & (t > 0.6) & (t < 3), drift_um / voxel_um, second)
        close = (b - a) * np.sign(span) < 0.4 * abs(span)
        a, b = np.where(close, first, a), np.where(close, second, b)
    t = (g - a) / (b - a)
    out = np.where(tissue, np.where(t > split, 2, 1), 0).astype(np.uint8)
    for k in (1, 2):  # an island smaller than any part of the structure takes the class around it
        parts, _ = label(out == k)
        size = np.bincount(parts.ravel())
        out[(parts > 0) & (size[parts] < min_voxels)] = 3 - k
    return out, t


def largest_parts(mask: np.ndarray, share: float = 0.02, min_voxels: int = 1000) -> np.ndarray:
    """Connected parts with at least `share` of the largest one's voxels."""
    from scipy.ndimage import label

    parts, n = label(mask)
    if not n:
        return mask
    size = np.bincount(parts.ravel())
    size[0] = 0
    return (size >= max(min_voxels, share * size.max()))[parts]


def gray_and_white(image: np.ndarray, tissue: np.ndarray, rim: np.ndarray, white: float, gray: float, voxel_um: float,
                   smooth_um: float, leave_out: np.ndarray | None = None, drift_um=(14000.0, 7000.0), rounds: int = 12,
                   split: float = 0.5, min_voxels: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """White matter (1) and cortex (2) under one smooth gain that both share, and the position of each voxel between them.

    Surface coils can dim the side of a brain so much that its cortex is no brighter than white matter in the middle. One
    threshold, or two values followed separately, then swap the classes. Here a single gain field multiplies both. It starts
    from `rim`, voxels that are cortex because of their place just below the surface, and is refined with every other voxel
    weighted by how clearly it belongs to a class. `leave_out` marks other gray matter, such as deep nuclei. The width of the
    field shrinks from the first to the second value of `drift_um`.
    """
    from scipy.ndimage import gaussian_filter, label

    low = 0.2 * min(white, gray)
    x = gaussian_filter(np.log(np.maximum(image, low)).astype(np.float32), smooth_um / voxel_um)
    use = tissue if leave_out is None else tissue & ~leave_out
    rim = rim & use
    c1, c2 = np.log(white), np.log(gray)
    gain = slow_mean(x - c2, rim, drift_um[0] / voxel_um, 0.0, floor=1e-5)
    for i in range(rounds):
        sigma = drift_um[0] * (drift_um[1] / drift_um[0]) ** (i / max(rounds - 1, 1)) / voxel_um
        t = (x - gain - c1) / (c2 - c1)
        p = np.where(rim, 1.0, 1 / (1 + np.exp(np.clip(-(t - 0.5) * 8, -30, 30)))).astype(np.float32)
        ok = use & (t > -0.6) & (t < 1.8) & (np.abs(p - 0.5) > 0.3)
        gain = slow_mean(x - (c1 + p * (c2 - c1)), ok | rim, sigma, 0.0, floor=1e-5)
        t = (x - gain - c1) / (c2 - c1)
        a, b = np.median(t[ok & (p < 0.5)]), np.median(t[ok & (p > 0.5)])  # the two values themselves, the same everywhere
        c1, c2 = c1 + a * (c2 - c1), c1 + b * (c2 - c1)
    t = (x - gain - c1) / (c2 - c1)
    out = np.where(use, np.where(t > split, 2, 1), 0).astype(np.uint8)
    out[rim] = 2
    for k in (1, 2):
        parts, _ = label(out == k)
        size = np.bincount(parts.ravel())
        out[(parts > 0) & (size[parts] < min_voxels)] = 3 - k
    return out, t
