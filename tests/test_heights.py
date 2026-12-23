"""Voxel heights from a table in place of those that the files state."""

import numpy as np
import pytest

from anyzoom.pool.pins import file_sha256
from anyzoom.sources import heights
from anyzoom.sources.heights import Heights

ASSET = "dandi:000108/{}/ses-{}h10m00s00/micr/{}_ses-{}h10m00s00_sample-5_stain-{}_run-1_SPIM.ome.zarr"


def _meta(y, level=0, subject="sub-MITU01", day="20211203", stain="NN", time="h10m00s00"):
    f = 2**level
    return {"asset": ASSET.format(subject, day, subject, day, stain).replace("h10m00s00", time),
            "dataset": "dandi-000108", "level": level,
            "voxel_um": [2.285 * f, y * f, 2.285 * f], "origin_um": [10.0, 1000.0, 20.0],
            "context": {"voxel_um": [9.0, 4 * y * f, 9.0], "origin_um": [1.0, 500.0, 1.0]}}


@pytest.mark.parametrize("stain, day, stated, want", [
    ("NN", "20211203", 3.231, 3.456), ("LEC", "20220105", 3.625, 3.456), ("YO", "20211203", 3.456, 3.231),
    ("YO", "20211203", 3.231, 3.231), ("NN", "20210615", 3.625, 3.625), ("npy", "20210615", 3.625, 3.625)])
def test_the_table_of_the_repository(stain, day, stated, want):
    h = Heights("measured")
    for level in (0, 3):
        meta = _meta(stated, level, day=day, stain=stain)
        got = h.apply(meta)
        assert got["voxel_um"] == pytest.approx([meta["voxel_um"][0] * want / stated, want * 2**level, meta["voxel_um"][2]])
        assert np.prod(got["voxel_um"]) / np.prod(meta["voxel_um"]) == pytest.approx((want / stated) ** 2)  # volume of a voxel
        assert got["voxel_um"][1] / got["voxel_um"][0] == pytest.approx(stated / 2.285)  # the relation of the file stays
        # the place in voxels stays the same, and so does that of the context
        assert np.divide(got["origin_um"], got["voxel_um"]) == pytest.approx(np.divide(meta["origin_um"], meta["voxel_um"]))
        assert got["context"]["origin_um"][1] / got["origin_um"][1] == pytest.approx(0.5)
        assert ("voxel_um_stated" in got) == (stated != want)
        assert got.get("voxel_um_stated", meta["voxel_um"]) == meta["voxel_um"]
        assert h.apply(got) is got  # not twice


@pytest.mark.parametrize("meta", [
    _meta(3.231, subject="sub-MITU01h3"), _meta(3.3), _meta(3.231, stain="SST"),
    _meta(3.456, stain="NPY"), {**_meta(3.231), "asset": "x"},
    {**_meta(3.231), "asset": "dandi:000243/sub-S01/anat/a.ome.zarr"}])
def test_what_the_table_does_not_name_stays(meta):
    h = Heights("measured")
    assert h.apply(meta) is meta and h.factor(meta) is None


def test_inferred_heights_are_counted_apart():
    h = Heights("measured")
    metas = [_meta(3.625, stain="LEC"), _meta(3.625), h.apply(_meta(3.625, stain="LEC"))]
    assert h.record(metas)["blocks"] == {"dandi-000108": {"times 0.953, inferred": 2, "times 0.953": 1}}


@pytest.mark.parametrize("stain, stated, time, want, how", [
    ("NN", 3.231, "h10m00s00", 3.456, "times 1.070, inferred"), ("LEC", 3.456, "h10m00s00", 3.456, "as stated, inferred"),
    ("YO", 3.456, "h21m05s48", 3.231, "times 0.935, inferred"), ("YO", 3.456, "h18m42s25", 3.456, "as stated, inferred"),
    ("SST", 3.456, "h10m00s00", 3.456, "as stated, assumed"), ("IBA1", 3.231, "h10m00s00", 3.456, "times 1.070, assumed")])
def test_heights_of_the_specimen_without_photos(stain, stated, time, want, how):
    meta = _meta(stated, subject="sub-MITU01h3", day="20211209", stain=stain, time=time)
    assert Heights("measured").apply(meta) is meta
    h = Heights("measured+inferred")
    assert h.apply(meta)["voxel_um"][:2] == pytest.approx([2.285 * want / stated, want])
    assert h.record([meta, _meta(3.231)])["blocks"]["dandi-000108"] == {how: 1, "times 1.070": 1}
    assert heights.sha256("measured") == file_sha256(heights.tables("measured")[0]) != heights.sha256("measured+inferred")


def test_another_table_and_the_record(tmp_path):
    (tmp_path / "t.tsv").write_text("# note\ndandiset\tsubject\tfirst_day\tlast_day\tstains\tstated_um\tuse_um\n"
                                    "000108\tsub-MITU01\t0\t99999999\tNN\t3.231\t3.5\n")
    h = Heights(str(tmp_path / "t.tsv"))
    metas = [_meta(3.231), h.apply(_meta(3.231)), _meta(3.456)]
    assert metas[1]["voxel_um"][1] == pytest.approx(3.5)
    r = h.record(metas)
    assert r["blocks"] == {"dandi-000108": {"times 1.083": 2, "not in the table": 1}} and len(r["tables"]["t.tsv"]) == 64
    (tmp_path / "bad.tsv").write_text("dandiset\tsubject\tfirst_day\tlast_day\tstains\tstated_um\tuse_um\n1\ta\t0\t1\t*\t3\t30\n")
    with pytest.raises(ValueError, match="impossible height"):
        Heights(str(tmp_path / "bad.tsv"))


def test_the_loader_gives_the_measured_size_to_the_model():
    pytest.importorskip("torch")
    from anyzoom.config import DataConfig, GeometryConfig
    from anyzoom.data.dataset import _Crops
    g = GeometryConfig("slab", 1.0, [4, 16, 16], [4, 8, 8])
    meta = {**_meta(3.231), "geometry": "slab", "thin_axis": "y", "modality": "lightsheet", "license": "x"}
    del meta["context"]
    block = np.random.default_rng(0).integers(1, 999, (32, 16, 32), dtype=np.uint16)
    got = {}
    for name in ("", "measured"):
        c = _Crops(DataConfig(geometries=[g], voxel_heights=name), ["lightsheet"], 0, ["x"], None)
        assert c.usable(block.shape, meta)
        got[name] = c.sample(block, meta, g, np.random.default_rng(1))
    a, b = got[""], got["measured"]
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and a[5] == b[5]  # same voxels, display and block number
    assert b[2] / a[2] == pytest.approx([3.456 / 3.231, 3.456 / 3.231, 1])  # y, z, x: the size that the model gets
