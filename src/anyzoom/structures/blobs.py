"""Cells as blobs: a detector with sizes and a threshold that the reader takes from the picture."""

from __future__ import annotations

import numpy as np


def detect_blobs(image: np.ndarray, sigma_vox, k: float = 6.0, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Centres (n, 3) and strengths of bright blobs of about `sigma_vox` (standard deviation per axis, in voxels).

    The response is the Laplacian of a Gaussian, scaled per axis, over its robust noise in slabs along the first axis, so that
    a brighter or noisier depth does not set the threshold for the others.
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
