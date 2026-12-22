"""Open images that are not held out, and write label images that keep their provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

from ..cache.fetcher import Fetcher
from ..cache.zarrstore import CachedHTTPStore
from ..heldout import HeldOut
from ..sources.dandi import Asset, list_assets
from ..sources.ngff import Pyramid, read_pyramid
from ..sources.slab import Slab, group_strips


class HeldOutError(PermissionError):
    """The image is listed in configs/heldout.yaml and may not be opened."""


def allowed(asset: Asset) -> Asset:
    """The asset, if it is not held out. Strips of a slab are checked one by one."""
    heldout = HeldOut.load()
    for a in [asset, *getattr(asset, "strips", [])]:
        if entry := heldout.find(a.dandiset, a.path):
            raise HeldOutError(f"{a.name} is held out ({entry.id}: {entry.reason})")
    return asset


@dataclass
class Image:
    """A pyramid with reads in (z, y, x) voxels of a level."""

    asset: Asset
    group: object
    pyramid: Pyramid

    def voxel_um(self, level: int) -> tuple[float, float, float]:
        return self.pyramid.levels[level].voxel_um

    def shape(self, level: int) -> tuple[int, int, int]:
        return self.pyramid.spatial_shape(level)

    def read(self, level: int, lo=(0, 0, 0), hi=None) -> np.ndarray:
        hi = self.shape(level) if hi is None else hi
        lv = self.pyramid.levels[level]
        if isinstance(self.group, Slab):
            return self.group.read(level, lo, hi)
        index: list = [0] * len(lv.shape)
        for ax, a, b in zip(self.pyramid.spatial, lo, hi):
            if ax >= 0:
                index[ax] = slice(int(a), int(b))
        out = np.asarray(self.group[lv.path][tuple(index)])
        return out.reshape([int(b) - int(a) for a, b in zip(lo, hi)])


def open_image(dandiset: str, path: str, fetcher: Fetcher | None = None, assets: list[Asset] | None = None,
               stitch: bool = False) -> Image:
    """An OME-Zarr asset of a dandiset by its path. The held-out list is checked before anything is read."""
    probe = Asset(dandiset, path, "", "zarr", "", 0)
    allowed(probe)
    fetcher = fetcher or Fetcher("direct")
    assets = list_assets(dandiset) if assets is None else assets
    if stitch:
        found = [a for a in group_strips([a for a in assets if a.path.endswith("_SPIM.ome.zarr")]) if a.path == path]
    else:
        found = [a for a in assets if a.path == path]
    if not found:
        raise FileNotFoundError(f"dandi:{dandiset}/{path}")
    asset = allowed(found[0])

    def one(a: Asset):
        g = zarr.open_group(store=CachedHTTPStore(a.url, fetcher), mode="r")
        return g, read_pyramid(g, a.url)

    if stitch:
        slab = Slab([one(a) for a in asset.strips], asset.url)
        return Image(asset, slab, slab.pyramid)
    return Image(asset, *one(asset))


UNKNOWN = 0  # the label image's fill value: a voxel that nobody labeled, which is not the same as background


def write_labels(path: str | Path, labels: np.ndarray, voxel_um, origin_um, names: dict[int, str], provenance: dict,
                 levels: int = 1, chunks: int = 128) -> Path:
    """An OME-NGFF 0.5 label image (Zarr v3) in the world coordinates of its source.

    0 is unknown. A source that marks background gives it a value of its own in `names`. `provenance` must say what made the
    labels; it is stored in the group's attributes and beside it as JSON.
    """
    needed = {"source_image", "method", "tool", "tool_version", "license", "settings", "input_level", "training_use", "kind"}
    if missing := needed - set(provenance):
        raise ValueError(f"provenance lacks {sorted(missing)}")
    values = {int(v) for v in np.unique(labels)} - {UNKNOWN}
    if unnamed := values - set(names):
        raise ValueError(f"labels without a name: {sorted(unnamed)}")
    if UNKNOWN in names:
        raise ValueError("0 means unknown and cannot name a structure")
    path = Path(path)
    group = zarr.open_group(str(path), mode="w", zarr_format=3)
    datasets, v = [], labels.astype(np.uint8 if max(names, default=0) < 256 else np.uint16)
    voxel, origin = np.asarray(voxel_um, float), np.asarray(origin_um, float)
    for i in range(levels):
        a = group.create_array(str(i), shape=v.shape, chunks=tuple(min(chunks, n) for n in v.shape), dtype=v.dtype,
                               fill_value=UNKNOWN)
        a[:] = v
        datasets.append({"path": str(i), "coordinateTransformations": [
            {"type": "scale", "scale": voxel.tolist()}, {"type": "translation", "translation": origin.tolist()}]})
        if min(v.shape) < 4:
            break
        v, voxel, origin = v[::2, ::2, ::2], voxel * 2, origin
    axes = [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
    group.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [{"name": path.stem, "axes": axes, "datasets": datasets, "type": "nearest"}],
        "image-label": {"version": "0.5", "properties": [{"label-value": k, "name": n} for k, n in sorted(names.items())]}}
    record = {**provenance, "names": {str(k): n for k, n in names.items()}, "unknown_value": UNKNOWN,
              "voxels": {names[k]: int((labels == k).sum()) for k in sorted(values)}}
    group.attrs["anyzoom"] = record
    path.with_suffix(".json").write_text(json.dumps(record, indent=1))
    return path
