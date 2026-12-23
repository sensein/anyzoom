import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("PIL")

from anyzoom.label import annotator, place, run, tools
from anyzoom.label.tools import Crop

rng = np.random.default_rng(0)


def cells_image(shape, n, diameter, lo=100, hi=900):
    v = np.zeros(shape, np.float32)
    at = np.array([rng.uniform(4, s - 4, n) for s in shape]).T
    z, y, x = np.indices(shape)
    for c in at:
        v += np.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * (diameter / 2.35) ** 2))
    return lo + (hi - lo) * np.minimum(v, 1) + rng.normal(0, 8, shape)


def test_every_card_says_where_the_tool_fails_and_how_it_was_measured():
    assert {"cells", "vessels", "layers", "gray_white_grain", "gray_white_gain", "strips", "regions", "shapes"} <= set(
        tools.TOOLS
    )
    for name, (card, fn) in tools.TOOLS.items():
        assert card.name == name and callable(fn)
        assert card.works and card.fails and card.measured and card.license and card.structures


def test_cards_keep_a_tool_away_from_images_it_was_not_made_for():
    fine = Crop(np.zeros((4, 8, 8)), (2.6, 3.6, 2.6), "lightsheet", "YO")
    assert "cells" in {c.name for c in tools.fitting(fine)}
    assert "vessels" not in {c.name for c in tools.fitting(fine)}  # not a vessel stain
    coarse = Crop(np.zeros((4, 8, 8)), (82.0, 116.0, 82.0), "lightsheet", "YO")
    assert not {"cells", "gray_white_grain"} & {c.name for c in tools.fitting(coarse)}
    with pytest.raises(ValueError, match="draw it"):
        run.by_itself(coarse, "layer_4")


def test_cells_are_found_and_counted():
    v = cells_image((20, 60, 60), 25, 4.0)
    r = tools.cells(Crop(v, (2.5, 2.5, 2.5), "lightsheet", "YO"), diameter_um=10.0, k=6.0)
    assert r.instances and 20 <= r.provenance["count"] <= 27 and r.labels.max() == r.provenance["count"]


def test_grain_tells_cortex_from_white_matter_of_the_same_brightness():
    v = np.full((3, 120, 160), 500.0) + rng.normal(0, 3, (3, 120, 160))
    v[:, :, 80:] += rng.normal(0, 60, (3, 120, 80))
    v[:, :20] = 5
    r = tools.gray_white_grain(Crop(v, (40.0, 40.0, 40.0), "lightsheet", "YO"), over_um=120)
    inside = r.labels[1, 30:]
    assert (inside[:, 90:] == 2).mean() > 0.95 and (inside[:, :70] == 1).mean() > 0.95 and (r.labels[1, :15] == 3).all()


def test_layers_follow_the_depth_between_two_borders_up_to_the_rim_of_the_crop():
    y = np.arange(50)[None, :, None] * np.ones((1, 1, 40))
    r = tools.layers(
        Crop(np.ones((1, 50, 40)), (20.0, 20.0, 20.0), "lightsheet", "NN"),
        y < 5,
        y >= 45,
        (y >= 5) & (y < 45),
        [0.25, 0.75],
        ["a", "b", "c"],
    )
    for name, rows in (("a", 10), ("b", 20), ("c", 10)):
        k = next(i for i, n in r.names.items() if n == name)
        assert (np.abs((r.labels[0] == k).sum(0) - rows) <= 1).all()  # the same at the sides as in the middle


def test_vessels_need_length_and_specks_are_left_out():
    v = np.full((24, 60, 60), 200.0) + rng.normal(0, 4, (24, 60, 60))
    v[11:13, 30:32, 5:55] = 1500
    v[5:7, 10:12, 10:12] = 1500
    r = tools.vessels(Crop(v, (5.0, 5.0, 5.0), "lightsheet", "LEC"), min_length_um=80)
    assert (r.labels[11:13, 30:32, 10:50] > 0).mean() > 0.9 and not r.labels[5:7, 10:12, 10:12].any()


def test_drawn_shapes_become_labels_on_their_planes():
    c = Crop(np.zeros((5, 40, 40)), (50.0, 10.0, 10.0), "lightsheet")
    r = tools.shapes(
        c, [("square", 2, [(100, 100), (100, 300), (300, 300), (300, 100)], None), ("line", 2, [(50, 0), (50, 400)], 28.0)]
    )
    assert r.labels[2].any() and not r.labels[[0, 1, 3, 4]].any()
    assert (r.labels[2] == 1).sum() == 400 and (r.labels[2] == 2).sum() == 2 * 40
    assert "AI agent" in r.provenance["method"]


@pytest.fixture
def places(tmp_path):
    nibabel = pytest.importorskip("nibabel")
    v = np.zeros((20, 20, 20), np.int16)
    v[:, :10], v[:, 10:15], v[:, 15:] = 41, 53, 2035
    v[0, 0, 0] = 2033  # a stray piece of the temporal pole
    v[10:12, 10:12, 10:12] = 2033
    nibabel.save(nibabel.Nifti1Image(v, np.eye(4)), tmp_path / "r.nii.gz")
    stain = {
        "scanner_um_from_file_um": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        "error_in_plane_mm": 0.8,
        "strips": ["a", "b"],
    }
    moved = {
        **stain,
        "strip_matrices": [[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], [[1, 0, 0, 5000], [0, 1, 0, 0], [0, 0, 1, 0]]],
    }
    table = {"held_out": ["155"], "slabs": {"7": {"stains": {"YO": stain, "NN": moved}}, "155": {"stains": {"YO": stain}}}}
    (tmp_path / "s.json").write_text(json.dumps(table))
    return place.Places(tmp_path / "s.json", tmp_path / "r.nii.gz")


def test_expected_regions_come_with_share_and_distance(places):
    e = {q.name: q for q in places.expected("7", "YO", (4000, 11000, 4000), (6000, 13000, 6000))}
    assert e["hippocampus"].share == 1 and e["hippocampus"].expect == "yes"
    assert e["cerebral white matter"].share == 0 and 1 <= e["cerebral white matter"].distance_mm <= 2.5
    assert e["insula cortex"].expect == "maybe"
    assert places.error_mm("7", "YO") == 0.8
    assert places.at(np.array([[0.0, 0, 0], [50, 0, 0]])) == ["cerebral cortex", "outside"]  # the stray piece lost its name


def test_held_out_slabs_have_no_place(places):
    with pytest.raises(PermissionError):
        places.expected("155", "YO", (0, 0, 0), (1, 1, 1))


def test_a_strip_with_a_matrix_of_its_own_uses_it(places):
    assert places.matrix("7", "NN", "a")[0, 3] == 0 and places.matrix("7", "NN", "b")[0, 3] == 5


def test_the_report_names_facts_and_no_structure_as_present(tmp_path, places):
    v = cells_image((12, 50, 50), 12, 4.0)
    c = Crop(
        v,
        (2.5, 2.5, 2.5),
        "lightsheet",
        "YO",
        "dandi:000108/sub-MITU01/x_sample-7_stain-YO_run-1_SPIM.ome.zarr",
        0,
        (4000, 11000, 4000),
        "7",
    )
    r = run.run(c, tmp_path / "out", ["nucleus_soma", "layer_4"], places)
    assert r["labels"]["nucleus_soma"]["made"] and not r["labels"]["layer_4"]["made"]
    assert r["place"]["regions"][0]["name"] == "hippocampus" and r["by_size"]["nucleus_soma"]["visible_as"] == "density"
    assert (tmp_path / "out" / "picture.png").exists() and json.loads((tmp_path / "out" / "report.json").read_text())["tools"][
        "cells"
    ]["fails"]
    assert json.loads((tmp_path / "out" / "nucleus_soma.ome.json").read_text())["training_use"].startswith("no")


def test_a_held_out_source_is_refused_before_any_read():
    with pytest.raises(PermissionError):
        run.read_crop(
            "001278:sourcedata/raw/sub-Hb1/micr/sub-Hb1_sample-leftHemi_acq-overview_XPCT.ome.zarr",
            4,
            (0, 0, 0, 1, 1, 1),
            assets=[],
        )


def test_places_in_the_image_and_on_the_screen_are_inverse():
    a = annotator.Annotator("http://nowhere/")
    a.voxel = np.array([2.5, 3.6, 2.5])
    m = np.array([[0.0, 0.0], [0.0, 5.0], [4.0, 0.0]])  # z, y, x for a step right and a step down
    a._panel = lambda: {"m": m, "at": np.array([10.0, 200.0, 300.0]), "middle": np.array([640.0, 400.0])}
    p = np.array([[720.0, 750.0], [800.0, 900.0]])
    assert np.allclose(a.to_image(a.to_screen(p)), p)
    assert np.allclose(a.to_screen([[200 * 3.6, 300 * 2.5]]), [[640, 400]])
    assert np.allclose(a.to_screen([[205 * 3.6, 300 * 2.5]]), [[640, 401]])
