"""NIfTI to OME-Zarr (issue 13)."""

import json
import os

import numpy as np
import pytest
import zarr

nib = pytest.importorskip("nibabel")

from anyzoom import convert as C
from anyzoom.cli import main
from anyzoom.config import load_config
from anyzoom.pool import fill
from anyzoom.sources.dandi import Asset
from anyzoom.sources.ngff import read_pyramid
from anyzoom.storage import usage


def _rotation(degrees, axis):
    a = np.deg2rad(degrees)
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i] = r[j, j] = np.cos(a)
    r[i, j], r[j, i] = -np.sin(a), np.sin(a)
    return r


def _scan(tmp_path, dtype=np.int16, name="scan.nii.gz", unit="mm"):
    """Values that grow to the right, forward and up, stored with permuted and flipped axes and a tilt of 20 degrees."""
    n = {"R": 70, "A": 50, "S": 40}  # voxels along right, anterior, superior
    voxel = {"R": 0.12, "A": 0.2, "S": 0.5}
    r, a, s = np.meshgrid(*[np.arange(n[k]) for k in "RAS"], indexing="ij")
    values = (1 + r + 100 * a + 5000 // 40 * s).astype(dtype)
    data = np.transpose(values, (2, 0, 1))[::-1]  # stored as S (from the top down), R, A
    columns = np.zeros((3, 3))
    columns[2, 0], columns[0, 1], columns[1, 2] = -voxel["S"], voxel["R"], voxel["A"]
    affine = np.eye(4)
    affine[:3, :3] = _rotation(20, 0) @ columns
    affine[:3, 3] = [-4, -5, 9]
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units(unit)
    nib.save(image, tmp_path / name)
    return tmp_path / name, values, affine


def test_round_trip_of_a_rotated_anisotropic_scan(tmp_path):
    path, values, affine = _scan(tmp_path)
    out = C.convert(path, tmp_path / "scan.ome.zarr")
    g = zarr.open_group(out, mode="r")
    pyr = read_pyramid(g)
    assert np.array_equal(g["0"][:], np.transpose(values, (2, 1, 0))) and g["0"].dtype == np.int16
    assert np.allclose(pyr.levels[0].voxel_um, [500, 200, 120])
    assert g["0"].shards == (256, 256, 256) and g["0"].metadata.zarr_format == 3
    kept = np.array(g.attrs["anyzoom"]["affine_xyz_to_ras"])
    corner = kept @ [0, 0, 0, 1]  # the first voxel is the lowest one of the source, stored last
    assert np.allclose(corner, affine @ [39, 0, 0, 1]) and np.allclose(pyr.levels[0].translation_um, corner[2::-1] * 1000)
    assert np.linalg.det(kept[:3, :3]) > 0


def test_pyramid_reaches_equal_voxels_and_keeps_positions():
    assert C.pyramid_steps((40, 500, 700), (500, 200, 120)) == [(1, 2, 2)] * 3  # to 500, 1600, 960 um
    steps = C.pyramid_steps((800, 800, 800), (100, 100, 100))
    assert steps == [(2, 2, 2)] * 4  # to 1.6 mm
    assert C.pyramid_steps((100, 100, 100), (100, 100, 100)) == [(2, 2, 2)]  # 50 voxels are left, half of them are too few


def test_levels_share_their_positions(tmp_path):
    z, y, x = np.meshgrid(*[np.arange(n) for n in (64, 129, 200)], indexing="ij")
    voxel, origin = np.array([20.0, 10, 5]), np.array([7.0, -3, 100])
    data = (1000 + z * 20 + y * 10 + x * 5).astype(np.float32)
    g = zarr.open_group(C.write_ome_zarr(tmp_path / "a.ome.zarr", data, voxel, origin), mode="r")
    pyr = read_pyramid(g)
    assert len(pyr.levels) > 2
    for i, lv in enumerate(pyr.levels):
        at = np.array([3, 2, 5])
        um = np.array(lv.translation_um) + at * lv.voxel_um - origin
        assert g[str(i)][tuple(at)] == pytest.approx(1000 + um.sum(), abs=0.01)


def test_means_and_labels():
    x = np.arange(10, dtype=np.uint8).reshape(1, 2, 5)
    assert C.halved(x, (1, 1, 2)).tolist() == [[[0, 2, 4], [6, 8, 9]]]
    assert C.halved(x, (1, 2, 1), labels=True).tolist() == [[[0, 1, 2, 3, 4]]]
    big = np.full((2, 2, 2), 65535, np.uint16)
    assert C.halved(big, (2, 2, 2)).item() == 65535


def test_scaled_values_and_units(tmp_path):
    data = np.arange(27, dtype=np.int16).reshape(3, 3, 3)
    image = nib.Nifti1Image(data, np.diag([-20.0, 20, 30, 1]))
    image.header.set_xyzt_units("micron")
    image.header.set_slope_inter(0.5, 1)
    nib.save(image, tmp_path / "a.nii")
    x, voxel, *_ = C.read_nifti(tmp_path / "a.nii")
    assert x.dtype == np.float32 and x[0, 0, 0] == pytest.approx(0.5 * data[2, 0, 0] + 1) and np.allclose(voxel, [30, 20, 20])


def test_several_volumes_are_refused(tmp_path):
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4, 3), np.int16), np.eye(4)), tmp_path / "a.nii")
    with pytest.raises(ValueError, match="several volumes"):
        C.convert(tmp_path / "a.nii", tmp_path / "a.ome.zarr")
    with pytest.raises(SystemExit):
        main(["convert", "--file", str(tmp_path / "a.nii")])


def test_assets_are_converted_listed_and_counted(tmp_path, monkeypatch, capsys):
    """Held-out assets are never converted; converted ones become sources; others are reported by type."""
    path, values, _ = _scan(tmp_path)
    size = path.stat().st_size
    assets = [Asset("001278", f"sourcedata/raw/sub-{s}/anat/sub-{s}_T2starw.nii.gz", f"https://x/{s}", "blob", f"ab{s}", size)
              for s in ("Ha1", "Zz9")] + [Asset("001278", "a/readme.json", "https://x/r", "blob", "cd", 10)]
    from anyzoom.sources import dandi
    for module in (dandi, fill):
        monkeypatch.setattr(module, "list_assets", lambda *a: assets)
        monkeypatch.setattr(module, "dandiset_license", lambda *a: ["spdx:CC-BY-4.0"])
    monkeypatch.setenv("ANYZOOM_ROOT", str(tmp_path / "root"))
    seen = []

    class Fake:
        def get(self, url, span):
            seen.append(url)
            return path.read_bytes()[span[1]:span[2]]

        def close(self):
            pass

    monkeypatch.setattr("anyzoom.fetchd.make_fetcher", lambda cfg: Fake())
    over = ['sources.datasets=[{name: mri, dandiset: "001278", include: ["*"], modality: mri}]']
    (tmp_path / "c.yaml").write_text("storage: {max_bytes: 10GB, cache_bytes: 2GB, pool_bytes: 2GB, runs_reserve_bytes: 1GB, "
                                     "pack_bytes: 8MiB}\n")
    cfg = load_config(str(tmp_path / "c.yaml"), over)
    with pytest.raises(ValueError, match="no assets that can be read"):
        fill.resolve_sources(cfg, log=lambda _: None)
    assert main(["convert", "-c", str(tmp_path / "c.yaml"), *over]) == 0
    assert set(seen) == {"https://x/Zz9"} and "held out" in capsys.readouterr().out
    lines = []
    source = fill.resolve_sources(cfg, log=lines.append)[0].assets
    assert [a.name for a in source] == ["dandi:001278/" + assets[1].path] and any(".json" in line for line in lines)
    group, pyr = fill.Sampler(cfg, fill.resolve_sources(cfg, log=lambda _: None), Fake(), tmp_path / "masks").pyramid(source[0])
    assert group["0"].shape == values.shape[::-1]
    u = usage(cfg)
    assert u["runs_logs"]["converted_bytes"] > 0 and u["runs_logs"]["bytes"] >= u["runs_logs"]["converted_bytes"]
    assert json.loads(json.dumps(u))


@pytest.mark.skipif(not os.environ.get("ANYZOOM_NETWORK_TESTS"), reason="set ANYZOOM_NETWORK_TESTS=1 to read DANDI")
def test_real_file(tmp_path, monkeypatch):
    """The 250 um T2-weighted template of DANDI:001372."""
    from anyzoom.cache import http
    from anyzoom.sources.dandi import list_assets
    monkeypatch.setenv("ANYZOOM_ROOT", str(tmp_path))
    path = "derivatives/template/anat/template_res-250um_desc-MSME_T2w.nii.gz"
    over = [f'sources.datasets=[{{name: macaque, dandiset: "001372", include: ["{path}"], modality: mri}}]',
            "storage.max_bytes=4GB", "storage.cache_bytes=1GB", "storage.pool_bytes=1GB", "storage.runs_reserve_bytes=1GB",
            "storage.pack_bytes=64MiB"]
    assert main(["convert", "-c", "configs/pilot.yaml", *over]) == 0
    asset = next(a for a in list_assets("001372") if a.path == path)
    (tmp_path / "source.nii.gz").write_bytes(http.fetch(asset.url))
    image = nib.load(tmp_path / "source.nii.gz")
    g = zarr.open_group(C.converted_path(tmp_path / "converted", asset), mode="r")
    level = read_pyramid(g).levels[0]
    assert np.allclose(level.voxel_um, 250, atol=0.1)
    values = np.asarray(image.dataobj)
    if values.ndim > 3:
        values = values[..., 0]
    assert sorted(g["0"].shape) == sorted(values.shape)
    to_voxel = np.linalg.inv(image.affine)
    kept = np.array(g.attrs["anyzoom"]["affine_xyz_to_ras"])
    for z, y, x in np.random.default_rng(0).integers(0, g["0"].shape, (200, 3)):  # the same value at the same place in mm
        i, j, k = np.rint((to_voxel @ kept @ [x, y, z, 1])[:3]).astype(int)
        assert g["0"][z, y, x] == pytest.approx(values[i, j, k])


@pytest.mark.parametrize("steps", [(2, 2, 2), (1, 2, 2), (2, 1, 1)])
def test_a_large_volume_is_halved_in_parts(steps, monkeypatch):
    from anyzoom import convert
    x = np.random.default_rng(0).integers(0, 1000, (37, 10, 9), dtype=np.uint16)
    whole = convert.halved(x, steps)
    monkeypatch.setattr(convert, "THICK", 8)
    assert np.array_equal(convert.halved(x, steps), whole)
