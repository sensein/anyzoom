"""Crop and patch shapes for packed batches: which crop sizes a block can serve, and the patch that fits its voxel size.

All shapes are thin axis first.
"""

from __future__ import annotations

import math

import numpy as np

from ..config import GeometryConfig

# axis orders that put the thin axis first: xy (z normal), xz (y normal), yz (x normal)
ORIENTATIONS = {"z": (0, 1, 2), "y": (1, 0, 2), "x": (2, 0, 1)}
SIDES = (1, 2, 4, 8)  # voxels of a patch along one axis


def max_zoom(shape, crop) -> float:
    """The largest common magnification at which a crop still fits a block (both thin axis first)."""
    return min(n / c for n, c in zip(shape, crop) if c > 1)


def draw_region(shape, crop, zoom, rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """Origin and size of the source region for one crop. Shapes are thin axis first; `zoom` is (low, high).

    The region has at least as many voxels as the crop on every axis; a block too small for that is an error.
    """
    top = min(max_zoom(shape, crop), zoom[1])
    if top < zoom[0] or any(n < c for n, c in zip(shape, crop)):
        raise ValueError(f"block {tuple(shape)} is too small for crop {tuple(crop)} at magnification {zoom[0]}")
    f = math.exp(rng.uniform(math.log(zoom[0]), math.log(top)))
    region = [1 if c == 1 else min(max(round(c * f), c), n) for c, n in zip(crop, shape)]
    origin = [int(rng.integers(0, n - r + 1)) for n, r in zip(shape, region)]
    return origin, region


def patch_for(voxel_um, depth: int) -> list[int]:
    """The patch that is closest to isotropic in micrometres: 8 voxels on the axis with the smallest voxels, and 1, 2, 4
    or 8 on the others. A tie goes to the larger patch. A crop of `depth` voxels limits the first axis."""
    finest = min(voxel_um)
    out = []
    for v in voxel_um:
        off = [abs(math.log2(p * v / (SIDES[-1] * finest))) for p in SIDES]
        out.append(max(p for p, d in zip(SIDES, off) if d <= min(off) + 0.05))
    out[0] = max(p for p in SIDES if p <= out[0] and depth % p == 0)
    return out


def _sizes(low: int, high: int) -> list[int]:
    """8, 12, 16, 24, 32, ... between the limits, and the limits, as far as they are multiples of 8."""
    steps = {k * 2**i for i in range(3, 13) for k in (1, 3)} | {low, high}
    return sorted(n for n in steps if low <= n <= high and n % 8 == 0)


def crop_shapes(g: GeometryConfig, block, voxel_um, max_tokens: int) -> list[tuple[list[int], list[int]]]:
    """Every (crop, patch) that a block of this geometry can serve.

    Planes and slabs are square; slabs have a power of two as depth. A block that is smaller than the smallest crop serves
    that one, with padding.
    """
    low, high = g.low or g.crop, g.high or g.crop
    block = [max(n, m) for n, m in zip(block, low)]
    plane = min(block[1:])
    out = []
    for side in _sizes(max(low[1:]), min(high[1:])):
        if side > plane:
            break
        if not g.oriented:
            depths = [side]
        elif low[0] == high[0]:
            depths = [low[0]]
        else:
            depths = [2**i for i in range(12) if low[0] <= 2**i <= min(high[0], block[0])]
        for d in depths:
            if d > block[0]:
                continue
            patch = patch_for(voxel_um, d)
            if d * side * side // math.prod(patch) <= max_tokens:
                out.append(([d, side, side], patch))
    return out


def draw_shape(g: GeometryConfig, block, voxel_um, max_tokens: int, rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """One of the shapes: first a depth, then a size among those the token limit allows at that depth."""
    shapes = crop_shapes(g, block, voxel_um, max_tokens)
    if g.oriented:
        depths = sorted({c[0] for c, _ in shapes})
        d = depths[int(rng.integers(len(depths)))]
        shapes = [s for s in shapes if s[0][0] == d]
    return shapes[int(rng.integers(len(shapes)))]


def spread(weights, n: int) -> list[int]:
    """The geometry of each of n places in a batch, in the shares of the weights and evenly mixed, so that every part of a
    batch has about the same shares."""
    w = np.asarray(weights, float) / np.sum(weights)
    given = np.zeros(len(w))
    out = []
    for i in range(n):
        k = int(np.argmax(w * (i + 1) - given))
        given[k] += 1
        out.append(k)
    return out
