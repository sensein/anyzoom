"""NIfTI images as OME-Zarr, so that MRI and label maps are read like every other source (`anyzoom convert`).

An image is turned to the axes z, y, x that are closest to inferior-superior, posterior-anterior and left-right, without
resampling, and written as sharded Zarr v3 with OME-NGFF 0.5 metadata and a pyramid of means. Level 0 holds the values of the
file. The attribute `anyzoom` keeps the affine, because a scan can be rotated against its axes, and the name and SHA-256 of
the source.

Converted DANDI assets lie in `<root>/converted/<dandiset>/<blob id>.ome.zarr`. They count toward
`storage.runs_reserve_bytes`, with runs, logs and masks.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from pathlib import Path

import numpy as np
import zarr

from .sources.dandi import Asset

SUFFIXES = (".nii", ".nii.gz")
UNITS_UM = {"mm": 1000.0, "micron": 1.0, "meter": 1e6}
CHUNK, SHARD = 64, 256
COARSEST_UM = 1600.0
SMALLEST = 32  # voxels per axis of the coarsest level, at least
PIECE = 64 * 2**20  # bytes per request
THICK = 64  # planes that `halved` takes at once, an even number


def is_nifti(path: str) -> bool:
    return path.endswith(SUFFIXES)


def converted_path(root: Path, asset: Asset) -> Path:
    return root / asset.dandiset / f"{asset.object_id}.ome.zarr"


def read_nifti(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """A volume (z, y, x) in canonical orientation, its voxel size in um, the position of its first voxel in um (z, y, x),
    its affine (voxel x, y, z to mm right, anterior, superior) and the unit of the file.

    Integers without scaling keep their type; other values become float32.
    """
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("reading NIfTI needs nibabel: install the extra `nifti`") from exc
    image = nib.load(path)
    shape = image.shape
    if len(shape) > 3 and math.prod(shape[3:]) != 1:
        raise ValueError(f"{path}: {shape} holds several volumes, which are not supported yet (#29)")
    if len(shape) < 3:
        raise ValueError(f"{path}: {shape} is not a volume")
    unit = image.header.get_xyzt_units()[0]
    factor = UNITS_UM.get(unit, 1000.0)  # NIfTI files without a unit are in mm by convention
    raw = (image.dataobj.slope, image.dataobj.inter) == (1, 0) and np.issubdtype(image.get_data_dtype(), np.integer)
    data = np.asarray(image.dataobj.get_unscaled() if raw else image.dataobj).reshape(shape[:3])
    if not raw:
        data = data.astype(np.float32)
    turn = nib.io_orientation(image.affine)  # to right, anterior, superior, by swapping and flipping axes
    data = nib.apply_orientation(data, turn)
    affine = image.affine @ nib.orientations.inv_ornt_aff(turn, shape[:3])
    voxel = np.sqrt((affine[:3, :3] ** 2).sum(0)) * factor
    data = np.transpose(data, (2, 1, 0))
    return data.astype(data.dtype.newbyteorder("=")), voxel[::-1].copy(), affine[:3, 3][::-1] * factor, affine, unit


def halved(x: np.ndarray, steps, labels: bool = False) -> np.ndarray:
    """Means over 2 voxels along the axes where `steps` is 2; a last odd voxel stays alone. For label maps the first voxel of
    each block, because a mean of labels is none of them."""
    if labels:
        return x[tuple(slice(None, None, s) for s in steps)]
    if len(x) > THICK:  # in parts, because the steps below need two to three times the memory of their input
        out = np.empty([math.ceil(n / s) for n, s in zip(x.shape, steps)], x.dtype)
        for z in range(0, len(x), THICK):
            out[z // steps[0]:math.ceil(min(z + THICK, len(x)) / steps[0])] = halved(x[z:z + THICK], steps)
        return out
    whole = np.issubdtype(x.dtype, np.integer)
    y = x.astype(np.float64 if x.dtype.itemsize > 4 or (whole and x.dtype.itemsize == 4) else np.float32)
    for ax, s in enumerate(steps):
        if s == 2:
            n = y.shape[ax]
            y = np.moveaxis(y, ax, 0)
            odd = y[n - 1:] if n % 2 else y[:0]
            y = np.moveaxis(np.concatenate([(y[0:n - 1:2] + y[1:n:2]) / 2, odd]), 0, ax)
    return np.rint(y).astype(x.dtype) if whole else y.astype(x.dtype)


def pyramid_steps(shape, voxel_um) -> list[tuple[int, int, int]]:
    """Which axes each further level halves: those whose voxels are not much larger than the smallest, until voxels are
    1.6 mm or an axis would hold fewer than 32."""
    out, n, v = [], list(shape), [float(x) for x in voxel_um]
    while True:
        steps = tuple(2 if v[a] < 2 * min(v) * (1 - 1e-6) and v[a] * 2 <= COARSEST_UM * 1.01 and n[a] // 2 >= SMALLEST else 1
                      for a in range(3))
        if max(steps) == 1:
            return out
        out.append(steps)
        n = [math.ceil(k / s) for k, s in zip(n, steps)]
        v = [x * s for x, s in zip(v, steps)]


def write_ome_zarr(out: Path, data: np.ndarray, voxel_um, origin_um, attrs: dict | None = None, labels: bool = False) -> Path:
    """A pyramid as sharded Zarr v3 with OME-NGFF 0.5 metadata. Written next to `out` and renamed when complete."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f".{out.name}.{os.getpid()}")
    shutil.rmtree(part, ignore_errors=True)
    group = zarr.create_group(store=str(part), zarr_format=3)
    datasets, voxel, origin = [], np.asarray(voxel_um, float), np.asarray(origin_um, float)
    for i, steps in enumerate([(1, 1, 1), *pyramid_steps(data.shape, voxel_um)]):
        if i:
            data = halved(data, steps, labels)
            if not labels:  # the mean of two voxels lies between them
                origin = origin + (np.asarray(steps) - 1) * voxel / 2
            voxel = voxel * steps
        array = group.create_array(str(i), shape=data.shape, dtype=data.dtype, chunks=(CHUNK,) * 3, shards=(SHARD,) * 3)
        for z in range(0, data.shape[0], SHARD):  # whole shards
            array[z:z + SHARD] = data[z:z + SHARD]
        datasets.append({"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": voxel.tolist()},
                                                                        {"type": "translation", "translation": origin.tolist()}]})
    axes = [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]
    group.attrs["ome"] = {"version": "0.5", "multiscales": [{"name": out.name, "axes": axes, "datasets": datasets}]}
    group.attrs["anyzoom"] = attrs or {}
    shutil.rmtree(out, ignore_errors=True)
    part.rename(out)
    return out


def convert(source: Path, out: Path, name: str = "", labels: bool = False) -> Path:
    """One NIfTI file as OME-Zarr."""
    data, voxel, origin, affine, unit = read_nifti(source)
    digest = hashlib.sha256()
    with open(source, "rb") as f:
        while piece := f.read(PIECE):
            digest.update(piece)
    return write_ome_zarr(out, data, voxel, origin, {
        "source": name or source.name, "source_sha256": digest.hexdigest(), "affine_xyz_to_ras": affine.tolist(),
        "unit": unit, "labels": labels}, labels)


def fetch_blob(asset: Asset, fetcher, target: Path) -> Path:
    """The file of a DANDI asset, from the mirror when it has it, otherwise through the fetch cache."""
    from .sources.dandi import load_partitions, mirror_path
    local = mirror_path(asset, load_partitions())
    if local.is_file() and local.stat().st_size == asset.size:
        return local
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as f:
        for start in range(0, asset.size, PIECE):
            piece = fetcher.get(asset.url, ("range", start, min(start + PIECE, asset.size)))
            if not piece:
                raise FileNotFoundError(f"{asset.name}: no data at byte {start}")
            f.write(piece)
    return target


def convert_asset(asset: Asset, root: Path, fetcher, labels: bool = False) -> Path:
    """The converted copy of a NIfTI asset, made if it does not exist."""
    out = converted_path(root, asset)
    if (out / "zarr.json").exists():
        return out
    # nibabel goes by the suffix, and the mirror names files by id only
    link = out.parent / f".{asset.object_id}{'.nii.gz' if asset.path.endswith('.gz') else '.nii'}"
    try:
        file = fetch_blob(asset, fetcher, link)
        if file != link:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.unlink(missing_ok=True)
            link.symlink_to(file)
        return convert(link, out, asset.name, labels)
    finally:
        link.unlink(missing_ok=True)
