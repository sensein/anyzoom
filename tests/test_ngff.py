import numpy as np
import zarr

from anyzoom.sources.dandi import Asset, mirror_path, select
from anyzoom.sources.ngff import read_pyramid


def _pyramid(fmt: int, unit: str):
    store = zarr.storage.MemoryStore()
    g = zarr.open_group(store=store, mode="w", zarr_format=fmt)
    axes = [{"name": n, "type": "space", "unit": unit} for n in "zyx"]
    datasets = []
    for i in range(3):
        g.create_array(str(i), shape=(8 >> i, 16 >> i, 16 >> i), chunks=(4, 4, 4), dtype="uint16")
        datasets.append({"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": [2.0 * 2**i] * 3}]})
    ms = [{"version": "0.4", "axes": axes, "datasets": datasets}]
    if fmt == 3:
        g.attrs["ome"] = {"version": "0.5", "multiscales": ms}
    else:
        g.attrs["multiscales"] = ms
    return g


def test_read_pyramid_v2_um_and_v3_mm():
    p = read_pyramid(_pyramid(2, "micrometer"))
    assert [lv.voxel_um[0] for lv in p.levels] == [2.0, 4.0, 8.0]
    q = read_pyramid(_pyramid(3, "millimeter"))
    assert np.isclose(q.levels[0].voxel_um[0], 2000.0)
    assert p.finest_level_for(5.0) == 1 and p.finest_level_for(1.0) == 0


def _with_translations(translations):
    g = _pyramid(2, "micrometer")
    ms = g.attrs["multiscales"]
    for ds, t in zip(ms[0]["datasets"], translations):
        ds["coordinateTransformations"].append({"type": "translation", "translation": t})
    g.attrs["multiscales"] = ms
    return read_pyramid(g)


def test_level_translations():
    """A physical point has the same coordinate at every level, whether or not the store states that correctly."""
    want = [(100.0, 0.0, 7.0), (101.0, 1.0, 8.0), (103.0, 3.0, 10.0)]  # t0 + (f - 1) / 2 * 2 um
    assert [lv.translation_um for lv in _with_translations([[100.0, 0.0, 7.0]] * 3).levels] == want
    assert [lv.translation_um for lv in _with_translations([list(t) for t in want]).levels] == want
    none = read_pyramid(_pyramid(2, "micrometer"))
    assert [lv.translation_um[0] for lv in none.levels] == [0.0, 1.0, 3.0]


def test_incomplete_pyramid_is_an_error():
    import pytest

    from anyzoom.sources.ngff import IncompletePyramidError

    g = _pyramid(2, "micrometer")
    del g["2"]  # listed in the metadata, not in the store
    with pytest.raises(IncompletePyramidError, match="level 2"):
        read_pyramid(g)


def test_select_and_mirror_path():
    a = [Asset("000108", "sub-A/x_SPIM.ome.zarr", "u/", "zarr", "bf47be1a-4fed-4105-bcb4-c52534a45b82", 1),
         Asset("000108", "sub-SChmi53/y_SPIM.ome.zarr", "v/", "zarr", "0000", 1)]
    assert [x.path for x in select(a, ["*_SPIM.ome.zarr"], ["sub-SChmi53/*"])] == ["sub-A/x_SPIM.ome.zarr"]
    assert str(mirror_path(a[0])) == "/orcd/data/dandi/002/s3dandiarchive/zarr/bf47be1a-4fed-4105-bcb4-c52534a45b82"
    blob = Asset("000243", "sub-S01/anat/x.nii.gz", "w", "blob", "b04c765b-f437-4ee1-8614-3b3b304993cc", 1)
    assert str(mirror_path(blob)).endswith("/002/s3dandiarchive/blobs/b04/c76/b04c765b-f437-4ee1-8614-3b3b304993cc")


def test_license_rule():
    import pytest

    from anyzoom.pool.fill import LicenseError, check_license

    allowed = ["spdx:CC-BY-4.0", "spdx:CC0-1.0"]
    assert check_license("a", ["spdx:CC-BY-4.0"], allowed) == "spdx:CC-BY-4.0"
    for bad in (["spdx:CC-BY-NC-4.0"], ["spdx:CC-BY-4.0", "spdx:CC-BY-NC-SA-4.0"], []):
        with pytest.raises(LicenseError):
            check_license("b", bad, allowed)
