"""From outlines on a few planes to a volume, and from there to the boundary that the image shows.

The reader draws a structure on some planes. `interpolate` joins the outlines by their signed distances. `fit_boundary` then
moves the surface, by a limited distance, to where the intensity changes from the structure's own values to those around it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _signed(mask: np.ndarray, spacing) -> np.ndarray:
    """Distance to the edge in units of `spacing`, positive inside."""
    from scipy.ndimage import distance_transform_edt as edt

    if not mask.any():
        return -edt(np.ones(mask.shape, bool), spacing) - max(mask.shape) * max(spacing)
    return np.where(mask, edt(mask, spacing) - 0.5 * min(spacing), -edt(~mask, spacing) + 0.5 * min(spacing))


def fill_polygon(points, shape: tuple[int, int]) -> np.ndarray:
    """Pixels whose centre lies inside a polygon of (row, column) points."""
    p = np.asarray(points, float)
    r, c = np.meshgrid(np.arange(shape[0]) + 0.0, np.arange(shape[1]) + 0.0, indexing="ij")
    inside = np.zeros(shape, bool)
    for (r0, c0), (r1, c1) in zip(p, np.roll(p, -1, 0)):
        crosses = (r0 > r) != (r1 > r)
        with np.errstate(divide="ignore", invalid="ignore"):
            inside ^= crosses & (c < (c1 - c0) * (r - r0) / (r1 - r0) + c0)
    return inside


def ellipse(center, radii, angle_deg: float = 0.0, n: int = 48) -> np.ndarray:
    """An ellipse as a polygon of (row, column) points; the first radius points along the rows at angle 0."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = np.deg2rad(angle_deg)
    r, c = radii[0] * np.cos(t), radii[1] * np.sin(t)
    return np.stack([center[0] + r * np.cos(a) - c * np.sin(a), center[1] + r * np.sin(a) + c * np.cos(a)], 1)


def interpolate(outlines: dict[int, list], shape: tuple[int, int, int], axis: int, spacing_um, cap_planes: float = 0.0):
    """Signed distance in um, positive inside, of a structure outlined on planes across `axis`.

    `outlines` maps a plane index to polygons of (row, column) points in voxels, in the order of the remaining axes. The
    structure ends `cap_planes` beyond the first and the last outlined plane.
    """
    rest = [a for a in range(3) if a != axis]
    plane_shape, plane_spacing = tuple(shape[a] for a in rest), [spacing_um[a] for a in rest]
    planes = {}
    for i, polygons in outlines.items():
        m = np.zeros(plane_shape, bool)
        for p in polygons:
            m |= fill_polygon(p, plane_shape)
        planes[int(i)] = _signed(m, plane_spacing)
    keys = sorted(planes)
    far = -float(max(n * s for n, s in zip(shape, spacing_um)))
    out = np.full((shape[axis], *plane_shape), far, np.float32)
    for x in range(shape[axis]):
        below, above = [k for k in keys if k <= x], [k for k in keys if k >= x]
        if below and above:
            a, b = below[-1], above[0]
            t = 0.0 if a == b else (x - a) / (b - a)
            out[x] = (1 - t) * planes[a] + t * planes[b]
        else:
            k = below[-1] if below else above[0]
            if abs(x - k) <= cap_planes:
                out[x] = planes[k] - abs(x - k) * spacing_um[axis]
    return np.moveaxis(out, 0, axis)


@dataclass
class Fit:
    mask: np.ndarray
    inside: float  # median intensity of the structure's core
    outside: float  # median intensity of the ring around it
    contrast_to_noise: float  # of the core against the ring, before the boundary moved
    moved_share: float  # voxels that changed, relative to the outlined volume


def fit_boundary(image: np.ndarray, distance_um: np.ndarray, spacing_um, reach_um: float, smooth_um: float = 0.0,
                 weight: float = 0.5, valid: np.ndarray | None = None, core_um: float | None = None) -> Fit:
    """Move the outline by at most `reach_um` to the midpoint between the intensities inside and around the structure.

    `weight` is the share of the intensity in the decision; the rest is the outline. A structure without a contrast to its
    surroundings keeps the outline, and its contrast-to-noise ratio says so.
    """
    from scipy.ndimage import binary_fill_holes, gaussian_filter, label

    valid = np.ones(image.shape, bool) if valid is None else valid
    v = image.astype(np.float32)
    g = gaussian_filter(v, [smooth_um / s for s in spacing_um]) if smooth_um else v
    core = (distance_um > (reach_um if core_um is None else core_um)) & valid
    if core.sum() < 20:
        core = (distance_um > np.percentile(distance_um[distance_um > 0], 60)) & valid
    ring = (distance_um < -reach_um) & (distance_um > -3 * reach_um) & valid
    a, b = float(np.median(g[core])), float(np.median(g[ring]))

    def spread(x):
        return 1.4826 * float(np.median(np.abs(x - np.median(x)))) + 1e-9

    noise = np.sqrt((spread(g[core]) ** 2 + spread(g[ring]) ** 2) / 2)
    side = 2 * (g - (a + b) / 2) / (a - b if a != b else 1e-9)  # 1 at the inside value, -1 at the outside value
    score = (1 - weight) * np.clip(distance_um / reach_um, -1, 1) + weight * np.clip(side, -1, 1)
    score = gaussian_filter(score.astype(np.float32), 0.6)
    before = (distance_um > 0) & valid
    m = ((score > 0) & (distance_um > -reach_um) | (distance_um > reach_um)) & valid
    lab, n = label(m)
    if n > 1:  # keep the parts that hold some of the core
        m = np.isin(lab, [k for k in np.unique(lab[core]) if k])
    m = binary_fill_holes(m) & valid
    return Fit(m, a, b, abs(a - b) / noise, float((m != before).sum() / max(before.sum(), 1)))
