"""How well an image, and a display setting, separate a structure from what surrounds it.

`auc` does not change under a monotone display curve, so it describes the image and its pyramid level. `display_separation`
describes the display: the difference of the mean gray shown, over its spread, with a floor for differences too small to see.
"""

from __future__ import annotations

import itertools

import numpy as np

from .view import Display

VISIBLE_GRAY = 0.05  # assumed: about 13 of 256 gray levels; differences well below this are not seen in a rendered view


def auc(inside: np.ndarray, outside: np.ndarray) -> float:
    """Probability that a random voxel inside is brighter than one outside (0.5 no separation, below 0.5 darker inside)."""
    a, b = np.asarray(inside, float).ravel(), np.asarray(outside, float).ravel()
    if not a.size or not b.size:
        return float("nan")
    x, inverse, n = np.unique(np.concatenate([a, b]), return_inverse=True, return_counts=True)
    rank = np.cumsum(n) - (n - 1) / 2
    return float((rank[inverse[:a.size]].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size))


def cnr(inside: np.ndarray, outside: np.ndarray) -> float:
    """Difference of the medians over the pooled robust spread, with the sign of the structure."""
    def spread(x):
        return 1.4826 * np.median(np.abs(x - np.median(x)))

    a, b = np.asarray(inside, float), np.asarray(outside, float)
    s = np.sqrt((spread(a) ** 2 + spread(b) ** 2) / 2)
    return float((np.median(a) - np.median(b)) / s) if s > 0 else float("nan")


def display_separation(inside: np.ndarray, outside: np.ndarray, display: Display) -> float:
    a, b = display(inside), display(outside)
    return float(abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + VISIBLE_GRAY ** 2))


def window_grid(sample: np.ndarray, log: bool = False, low=(0.5, 5, 20, 40), high=(70, 90, 99, 99.9),
                gamma=(0.5, 0.7, 1.0, 1.4, 2.0)) -> dict[tuple, Display]:
    """Displays with windows at percentiles of the tissue in view."""
    x = np.asarray(sample, np.float32)
    x = np.log1p(np.maximum(x, 0)) if log else x
    p = {q: float(np.percentile(x, q)) for q in {*low, *high}}
    return {(a, b, g): Display(p[a], p[b], g, log) for a, b, g in itertools.product(low, high, gamma)}


def choose_display(views: list[dict]) -> tuple[tuple, dict[tuple, float]]:
    """The setting with the best median separation over views, each with `inside`, `outside` and `tissue` samples."""
    scores: dict[tuple, list[float]] = {}
    for v in views:
        for key, d in window_grid(v["tissue"], v.get("log", False)).items():
            scores.setdefault(key, []).append(display_separation(v["inside"], v["outside"], d))
    table = {k: float(np.median(s)) for k, s in scores.items()}
    return max(table, key=table.get), table


def core_and_ring(mask: np.ndarray, spacing_um, erode_um: float, ring_um: float, tissue: np.ndarray, exclude=None):
    """The inside of a label away from its edge, and the tissue around it beyond the same distance.

    The edge itself is left out, because its place depends on whoever drew it.
    """
    from scipy.ndimage import distance_transform_edt as edt

    din, dout = edt(mask, spacing_um), edt(~mask, spacing_um)
    core = mask & (din > erode_um)
    if not core.any():
        core = mask & (din >= din.max() * 0.7)
    ring = ~mask & (dout > erode_um) & (dout <= erode_um + ring_um) & tissue
    return core, ring if exclude is None else ring & ~exclude
