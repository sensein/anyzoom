import json
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("scipy")
pytest.importorskip("PIL")

from anyzoom.heldout import HeldOut
from anyzoom.ontology import Ontology
from anyzoom.structures import blobs, classes, io, measure, outline, view

ROOT = Path(__file__).parents[1]
rng = np.random.default_rng(0)


def test_held_out_images_are_refused_before_any_read():
    for dandiset, path in (
        ("000108", "sub-SChmi53/ses-1/micr/sub-SChmi53_ses-1_sample-1_stain-YO_run-1_chunk-1_SPIM.ome.zarr"),
        ("000108", "sub-MITU01/ses-1/micr/sub-MITU01_ses-1_sample-156_stain-YO_run-1_SPIM.ome.zarr"),
        ("001278", "sourcedata/raw/sub-Hb1/micr/sub-Hb1_sample-leftHemi_acq-overview_XPCT.ome.zarr"),
    ):
        assert HeldOut.load().find(dandiset, path)
        with pytest.raises(io.HeldOutError):
            io.open_image(dandiset, path, assets=[])  # no listing and no fetcher: refused on the path alone


def test_a_held_out_strip_blocks_its_slab():
    from anyzoom.sources.dandi import Asset
    from anyzoom.sources.slab import SlabAsset

    ok = "sub-MITU01/ses-1/micr/sub-MITU01_ses-1_sample-127_stain-YO_run-1_chunk-1_SPIM.ome.zarr"
    bad = Asset("000108", ok.replace("127", "155"), "", "zarr", "", 0)
    slab = SlabAsset("000108", ok, "", "zarr", "", 0, [Asset("000108", ok, "", "zarr", "", 0), bad], [])
    with pytest.raises(io.HeldOutError):
        io.allowed(slab)


def test_labels_keep_position_provenance_and_unknown(tmp_path):
    import zarr

    lab = np.zeros((8, 16, 16), np.int32)
    lab[2:6, 4:9, 4:9] = 3
    prov = dict(source_image="dandi:x/y", method="m", tool="t", tool_version="1", license="CC0", settings={}, input_level=2,
                training_use="no", kind="model visual reading")
    p = io.write_labels(tmp_path / "a.ome.zarr", lab, (200, 100, 100), (50, 25, 25), {3: "red_nucleus"}, prov, levels=2)
    g = zarr.open_group(str(p), mode="r")
    assert (g["0"][:] == lab).all() and g["1"].shape == (4, 8, 8)
    from anyzoom.sources.ngff import read_pyramid
    pyr = read_pyramid(g)
    assert pyr.levels[0].voxel_um == (200, 100, 100) and pyr.levels[0].translation_um == (50, 25, 25)
    assert json.loads((tmp_path / "a.ome.json").read_text())["voxels"] == {"red_nucleus": 100}
    assert g.attrs["anyzoom"]["unknown_value"] == 0
    with pytest.raises(ValueError, match="without a name"):
        io.write_labels(tmp_path / "b.ome.zarr", lab, (1, 1, 1), (0, 0, 0), {1: "x"}, prov)
    with pytest.raises(ValueError, match="lacks"):
        io.write_labels(tmp_path / "c.ome.zarr", lab, (1, 1, 1), (0, 0, 0), {3: "x"}, {})


def test_outline_between_planes_and_fit_to_the_edge():
    shape, sp = (40, 60, 60), (100.0, 100.0, 100.0)
    zz, yy, xx = np.ogrid[:40, :60, :60]
    truth = ((zz - 20) / 14.0) ** 2 + ((yy - 30) / 14.0) ** 2 + ((xx - 28) / 14.0) ** 2 < 1
    img = np.where(truth, 60.0, 100.0) + rng.normal(0, 8, shape)
    planes = {z: [outline.ellipse((30.0, 28.0), (r - 2, r - 2))]  # drawn two voxels too small
              for z in (8, 14, 20, 26, 32) for r in [14 * np.sqrt(max(1 - ((z - 20) / 14) ** 2, 0))]}
    d = outline.interpolate(planes, shape, 0, sp, cap_planes=1)
    f = outline.fit_boundary(img, d, sp, reach_um=400, smooth_um=100, weight=0.7)

    def dice(a):
        return 2 * (a & truth).sum() / (a.sum() + truth.sum())

    assert dice(d > 0) < 0.85 < 0.93 < dice(f.mask)
    assert f.inside < f.outside and f.contrast_to_noise > 3
    flat = outline.fit_boundary(rng.normal(100, 8, shape), d, sp, reach_um=400, smooth_um=100, weight=0.3)
    assert flat.contrast_to_noise < 1  # no contrast is reported as such


def test_polygon_and_outline_axes():
    m = outline.fill_polygon([(2, 3), (2, 8), (6, 8), (6, 3)], (10, 12))
    assert m[4, 5] and not m[8, 5] and not m[4, 10] and m.sum() == pytest.approx(20, abs=6)
    d = outline.interpolate({5: [[(2, 3), (2, 8), (6, 8), (6, 3)]]}, (10, 12, 11), 2, (1, 1, 1))
    assert (d[:, :, 5] > 0).sum() == m.sum() and not (d[:, :, 4] > 0).any()


def test_two_classes_follow_a_drift_that_one_threshold_cannot():
    zz, yy, xx = np.indices((40, 80, 80))
    white = (yy // 20 + xx // 20) % 2 == 0
    drift = 1 + 0.9 * xx / 80
    img = np.where(white, 100.0, 70.0) * drift + rng.normal(0, 2, white.shape)
    tissue = np.ones_like(white)
    q, _ = classes.two_classes(img, tissue, 105, 74, 250, 250, drift_um=5000, rounds=6)
    good = ((q == 1) == white).mean()
    best_threshold = max(((img > t) == white).mean() for t in range(70, 180, 5))
    assert good > 0.93 > best_threshold


def test_gray_at_the_dim_side_is_not_white_matter():
    """A gain that dims one side until its gray matter is as dark as white matter elsewhere, as in the whole ex vivo brain."""
    from scipy.ndimage import distance_transform_edt

    zz, yy, xx = np.indices((40, 90, 90))
    r = np.hypot(yy - 45, xx - 45)
    tissue = r < 42
    gyri = (r > 20) & (np.sin(np.arctan2(yy - 45, xx - 45) * 12) > 0.3)
    depth = distance_transform_edt(tissue)
    cortex = tissue & ((depth < 5) | (gyri & (r > 26)))
    gain = 0.45 + 0.55 * xx / 90
    img = np.where(cortex, 31.0, 18.0) * gain * tissue + rng.normal(0, 0.8, tissue.shape)
    rim = tissue & (depth > 1) & (depth < 4)
    q, _ = classes.gray_and_white(img, tissue, rim, 18, 31, 500, 250, drift_um=(12000, 7000))
    side = tissue & (xx < 30)
    dim_gray, bright_white = np.median(img[side & cortex]), np.median(img[tissue & ~cortex & (xx > 55)])
    assert dim_gray < 1.25 * bright_white  # one threshold cannot separate them
    assert ((q == 2) == cortex)[tissue].mean() > 0.95 and ((q == 2) == cortex)[side].mean() > 0.93
    best = max((((img > t) == cortex)[tissue]).mean() for t in np.arange(8, 30, 0.5))
    assert best < 0.92


def test_measures():
    a, b = rng.normal(1, 1, 4000), rng.normal(0, 1, 4000)
    assert measure.auc(a, b) == pytest.approx(0.76, abs=0.02) and measure.auc(b, a) == pytest.approx(0.24, abs=0.02)
    assert measure.auc(np.exp(a), np.exp(b)) == pytest.approx(measure.auc(a, b))  # a display curve cannot change it
    assert measure.cnr(a, b) == pytest.approx(1, abs=0.1)
    tissue = np.r_[a * 10 + 1000, b * 10 + 1000, rng.uniform(0, 3000, 300)]
    v = dict(inside=a * 10 + 1000, outside=b * 10 + 1000, tissue=tissue)
    key, table = measure.choose_display([v])
    wide = measure.display_separation(v["inside"], v["outside"], view.Display(0, 3000))
    assert table[key] > 0.8 > 0.4 > wide  # the same data, washed out by a wide window


def test_blobs_find_cells_and_not_a_smooth_ramp():
    img = np.fromfunction(lambda z, y, x: 200 + x, (24, 80, 80)) + rng.normal(0, 3, (24, 80, 80))
    at = np.array([(12, y, x) for y in range(10, 75, 15) for x in range(10, 75, 15)])
    zz, yy, xx = np.indices(img.shape)
    for z, y, x in at:
        img += 150 * np.exp(-((zz - z) ** 2 / 8 + (yy - y) ** 2 / 8 + (xx - x) ** 2 / 8))
    c, _ = blobs.detect_blobs(img, (2, 2, 2), 8)
    d = np.linalg.norm(c[:, None] - at[None], axis=-1)
    assert len(c) == len(at) and (d.min(1) < 2).all()
    m = blobs.blob_masks(img, c, (2, 2, 2))
    assert len(np.unique(m)) == len(at) + 1


def test_view_states_its_setting_and_keeps_physical_shape():
    d = view.Display(10, 20, 0.5)
    assert d(np.array([5.0, 10, 12.5, 20, 30])) == pytest.approx([0, 0, 0.5, 1, 1])
    assert "10 to 20" in d.text() and "0.5" in d.text()
    im = view.panel(rng.random((50, 100)), (200.0, 100.0), view.Display(0, 1), "t", ticks=False, height=100)
    assert im.width == 100  # 50 x 200 um by 100 x 100 um is square
    assert view.scale_bar(10_000) == 2000


def test_visibility_table():
    table = yaml.safe_load((ROOT / "configs" / "structure_visibility.yaml").read_text())
    names, heldout = set(Ontology.load().names), HeldOut.load()
    for s in table["samples"].values():
        if "dandiset" in s:
            assert heldout.find(s["dandiset"], s["path"]) is None
    for r in table["entries"]:
        s = table["structures"][r["structure"]]
        assert ":" in s["term"]
        assert not s.get("in_ontology") or r["structure"] in names
        assert r["sample"] in table["samples"]
        assert r["evidence"] in ("visual", "visual+measured", "measured")
        assert 0 <= r["confidence"] <= 1
        lo, hi = r["voxel_um"]
        assert 0 < lo <= hi
        assert r["verdict"] in ("usable", "with limits", "unchecked", "not usable")
        assert r["verdict"] not in ("usable", "with limits") or r.get("human_truth") or r["structure"] == "white_matter"
        assert r.get("why")
