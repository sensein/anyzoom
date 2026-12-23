"""Cells as blobs: a detector with sizes and a threshold that the reader takes from the picture."""

from __future__ import annotations

import numpy as np


def detect_blobs(image: np.ndarray, sigma_vox, k: float = 6.0, valid: np.ndarray | None = None,
                 local_vox: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Centres (n, 3) and strengths of bright blobs of about `sigma_vox` (standard deviation per axis, in voxels).

    The response is the Laplacian of a Gaussian, scaled per axis, over its robust noise in slabs along the first axis, so that
    a brighter or noisier depth does not set the threshold for the others. With `local_vox` the noise is also followed within the
    plane, as the spread in a Gaussian neighborhood of that size, so that a dim strip gets a threshold of its own.
    """
    from scipy.ndimage import gaussian_filter, maximum_filter

    v = np.log1p(np.maximum(image, 0).astype(np.float32))
    r = np.zeros_like(v)
    for ax, s in enumerate(sigma_vox):
        order = [0, 0, 0]
        order[ax] = 2
        if image.shape[ax] > 1:
            r -= s ** 2 * gaussian_filter(v, sigma_vox, order=order)
    out, step = np.zeros_like(r), max(8, int(4 * sigma_vox[0]))
    for z in range(0, r.shape[0], step):
        x = r[z:z + step]
        ref = x if valid is None else x[valid[z:z + step]]
        if ref.size:
            med = np.median(ref)
            out[z:z + step] = (x - med) / (1.4826 * np.median(np.abs(ref - med)) + 1e-9)
    if local_vox:
        w = np.ones_like(out) if valid is None else valid.astype(np.float32)
        near = [0.0, local_vox, local_vox]
        spread = gaussian_filter(np.minimum(np.abs(out), 3.0) * w, near) / np.maximum(gaussian_filter(w, near), 1e-3)
        ref = float(np.median(spread if valid is None else spread[valid]))
        out = out / np.clip(spread / ref, 0.25, 4.0)
    size = [2 * int(round(1.5 * s)) + 1 if n > 1 else 1 for s, n in zip(sigma_vox, image.shape)]
    peak = (out == maximum_filter(out, size=size)) & (out > k)
    if valid is not None:
        peak &= valid
    at = np.argwhere(peak)
    return at, out[tuple(at.T)]


def blob_masks(image: np.ndarray, centers: np.ndarray, sigma_vox, reach: float = 2.5, height: float = 0.5) -> np.ndarray:
    """Instance labels: voxels near a centre that are above a share `height` of its peak over the local background."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    v = gaussian_filter(image.astype(np.float32), [0.4 * s for s in sigma_vox])
    background = gaussian_filter(image.astype(np.float32), [4 * s for s in sigma_vox])
    out = np.zeros(image.shape, np.int32)
    if not len(centers):
        return out
    s = np.asarray(sigma_vox, float)
    grid = np.argwhere(v > background)
    d, i = cKDTree(centers / s).query(grid / s, distance_upper_bound=reach)
    near = np.isfinite(d)
    grid, i = grid[near], i[near]
    c = tuple(centers[i].T)
    keep = v[tuple(grid.T)] > background[c] + height * (v[c] - background[c])
    out[tuple(grid[keep].T)] = i[keep] + 1
    return out
