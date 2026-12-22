"""Read OME-NGFF multiscale metadata (0.4 in Zarr v2, 0.5 and 0.6 in Zarr v3) into per-level voxel sizes in um."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import zarr

from ..units import length_to_um


@dataclass
class Level:
    index: int
    path: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    voxel_um: tuple[float, float, float]  # z, y, x
    translation_um: tuple[float, float, float] = (0.0, 0.0, 0.0)  # centre of the first voxel


@dataclass
class Pyramid:
    url: str
    axes: list[str]
    spatial: list[int]  # indexes of z, y, x in the array axes
    levels: list[Level] = field(default_factory=list)

    def spatial_shape(self, level: int) -> tuple[int, int, int]:
        s = self.levels[level].shape
        return tuple(s[i] if i >= 0 else 1 for i in self.spatial)  # -1: the missing z of a 2-D image

    def finest_level_for(self, target_um: float) -> int:
        """The coarsest level whose largest voxel side is still at or below `target_um` (level 0 if none)."""
        best = 0
        for lv in self.levels:
            if max(lv.voxel_um) <= target_um * (1 + 1e-6):
                best = lv.index
        return best


class IncompletePyramidError(ValueError):
    """The metadata lists levels that the store does not hold, as after an interrupted upload, or no voxel size."""


def _transforms(ts: list | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    scale, trans = None, None
    for t in ts or []:
        kind = t.get("type")
        if kind == "sequence":
            s2, t2 = _transforms(t.get("transformations"))
            if s2 is not None:
                scale = s2 if scale is None else scale * s2
            if t2 is not None:
                trans = t2 if trans is None else trans + t2
        elif kind == "scale" and "scale" in t:
            s = np.asarray(t["scale"], dtype=float)
            scale = s if scale is None else scale * s
        elif kind == "translation" and "translation" in t:
            tr = np.asarray(t["translation"], dtype=float)
            trans = tr if trans is None else trans + tr
    return scale, trans


def _multiscales(attrs: dict) -> list:
    if "ome" in attrs and "multiscales" in attrs["ome"]:
        return attrs["ome"]["multiscales"]
    if "multiscales" in attrs:
        return attrs["multiscales"]
    raise KeyError("no OME-NGFF multiscales metadata")


def _centre_translations(pyr: Pyramid) -> None:
    """Give each level the position of its own first voxel centre when the store repeats level 0's.

    A level made by averaging f voxels has its first voxel centred (f - 1) / 2 voxels further in. Many stores, among
    them almost all of DANDI:000108, state the translation of level 0 (or none) for every level instead, which shifts
    coarse levels by up to half a coarse voxel against fine ones.
    """
    first = pyr.levels[0]
    if len(pyr.levels) < 2 or any(lv.translation_um != first.translation_um for lv in pyr.levels):
        return
    for lv in pyr.levels[1:]:
        lv.translation_um = tuple(t + (v - v0) / 2 if v > v0 else t
                                  for t, v, v0 in zip(first.translation_um, lv.voxel_um, first.voxel_um))


def read_pyramid(group: zarr.Group, url: str = "") -> Pyramid:
    ms = _multiscales(dict(group.attrs))[0]
    axes = ms.get("axes") or ms.get("coordinateSystems", [{}])[0].get("axes")
    if not axes:
        raise KeyError("multiscales has no axes")
    names = [a["name"] if isinstance(a, dict) else a for a in axes]
    units = [a.get("unit") if isinstance(a, dict) else None for a in axes]
    types = [a.get("type", "space" if a.get("name") in "zyx" else "") if isinstance(a, dict) else
             ("space" if a in "zyx" else "") for a in axes]
    spatial = [i for i, t in enumerate(types) if t == "space"]
    if len(spatial) == 2:  # a 2-D image: treat as one plane with unit z
        spatial = [-1] + spatial
    if len(spatial) != 3:
        raise ValueError(f"expected 2 or 3 spatial axes, got {names}")
    top_scale, top_trans = _transforms(ms.get("coordinateTransformations"))
    pyr = Pyramid(url=url, axes=names, spatial=spatial)
    for i, ds in enumerate(ms["datasets"]):
        try:
            arr = group[ds["path"]]
        except KeyError as exc:
            raise IncompletePyramidError(f"{url}: level {ds['path']} is listed but missing") from exc
        scale, trans = _transforms(ds.get("coordinateTransformations"))
        if scale is None and top_scale is None:
            raise IncompletePyramidError(f"{url}: level {ds['path']} states no voxel size")
        n = len(names)
        scale = np.ones(n) if scale is None else scale
        trans = np.zeros(n) if trans is None else trans
        if top_scale is not None:
            scale = scale * top_scale
            trans = trans * top_scale + (top_trans if top_trans is not None else 0)
        vox, tr = [], []
        for ax in spatial:
            if ax < 0:
                vox.append(1.0)
                tr.append(0.0)
                continue
            f = length_to_um(units[ax])
            vox.append(float(scale[ax]) * f)
            tr.append(float(trans[ax]) * f)
        chunks = getattr(arr, "chunks", None) or arr.metadata.chunk_grid.chunk_shape
        pyr.levels.append(Level(i, ds["path"], tuple(arr.shape), tuple(chunks), str(arr.dtype),
                                tuple(vox), tuple(tr)))
    _centre_translations(pyr)
    return pyr
