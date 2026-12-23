import json
import os
import urllib.parse

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("PIL")

from anyzoom.label import annotator, place, review_set, run, tools
from anyzoom.label.tools import Crop
from anyzoom.sources.dandi import Asset
from anyzoom.structures.outline import fill_polygon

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
    r = tools.gray_white_grain(Crop(v, (40.0, 40.0, 40.0), "lightsheet", "YO", empty=5.0), over_um=120)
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


def test_a_hollow_vessel_comes_out_whole_and_a_thin_one_is_not_wide():
    v = np.full((30, 80, 80), 200.0) + rng.normal(0, 4, (30, 80, 80))
    y, x = np.indices((80, 80))
    r = np.hypot(y - 30, x - 30)
    v[:, (r > 9) & (r < 12)] = 1500  # a wall of 120 um across, seen from its end, around a dark inside
    v[14:16, 70:72, 5:75] = 1500  # 10 um
    got = tools.vessels(Crop(v, (5.0, 5.0, 5.0), "lightsheet", "LEC"), min_length_um=80)
    assert got.names[2] == "wide_vessel" and (got.labels[15][r < 11] == 2).mean() > 0.95
    assert (got.labels[14:16, 70:72, 10:70] == 1).mean() > 0.9
    walls = tools.vessels(Crop(v, (5.0, 5.0, 5.0), "lightsheet", "LEC"), min_length_um=80, wide_um=0)
    assert not walls.labels[15][r < 6].any()


def test_rows_with_few_bright_cells_are_named_without_a_reason_for_it():
    v = cells_image((8, 200, 120), 500, 4.0)
    dim = v.copy()
    dim[:, 100:150] = 160 + 0.2 * (v[:, 100:150] - 100)
    few = v.copy()  # white matter in NeuN: as bright as the cortex on the whole, and without cells
    few[:, 100:150] = np.median(v[:, :100]) + rng.normal(0, 8, (8, 50, 120))
    for w in (dim, few):
        c = Crop(w, (2.5, 2.5, 2.5), "lightsheet", "NN")
        ((a, b),) = tools.dim_rows(c)
        assert abs(a - 100) < 15 and abs(b - 150) < 15
        (note,) = tools.cells(c, diameter_um=10.0).notes
        assert "either a dim strip or tissue with few cells" in note and "missed" not in note
    assert tools.dim_rows(Crop(v, (2.5, 2.5, 2.5), "lightsheet", "NN")) == []


def test_a_local_threshold_finds_cells_beside_a_noisy_part():
    v = cells_image((12, 120, 120), 60, 4.0)
    v[:, :, 60:] += rng.normal(0, 150, (12, 120, 60))
    c = Crop(v, (2.5, 2.5, 2.5), "lightsheet", "YO")
    all_, own = (tools.cells(c, diameter_um=10.0, k=6.0, local_um=q).labels for q in (0.0, 40.0))
    false = [len(np.unique(q[:, :, 65:])) for q in (all_, own)]
    assert false[1] < false[0]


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


def crop_at(lo_um, size_um, stain="YO", subject="MITU01", sample="7", strips=None, voxel=250.0):
    shape = tuple(max(1, round(q / voxel)) for q in size_um)
    if strips is None:
        strips = [tools.Strip("a", (0, shape[1]), tuple(map(float, lo_um)), (voxel,) * 3)]
    source = f"dandi:000108/sub-{subject}/x_sample-{sample}_stain-{stain}_run-1_SPIM.ome.zarr"
    return Crop(np.ones(shape), (voxel,) * 3, "lightsheet", stain, source, 5, tuple(lo_um), sample, subject, tuple(strips))


def test_expected_regions_come_with_share_and_distance(places):
    e = {q.name: q for q in places.expected(crop_at((4000, 11000, 4000), (2000, 2000, 2000)))}
    assert e["hippocampus"].share == 1
    assert e["cerebral white matter"].share == 0 and 1 <= e["cerebral white matter"].distance_mm <= 2.5
    assert e["insula cortex"].expect == "maybe"
    assert places.at(np.array([[0.0, 0, 0], [50, 0, 0]])) == ["cerebral cortex", "outside"]  # the stray piece lost its name


def test_a_region_is_sure_only_if_the_error_of_the_slab_cannot_move_the_crop_out_of_it(places):
    near = crop_at((4000, 8800, 4000), (200, 200, 200), voxel=50.0)  # all white matter, 1 mm from the hippocampus
    deep = crop_at((9000, 3900, 9000), (200, 200, 200), voxel=50.0)
    white = {q.name: q for q in places.expected(near)}["cerebral white matter"]
    assert white.share == 1 and white.depth_mm < 2 and white.expect == "maybe"
    assert places.expected(deep)[0].expect == "yes"
    places.table["slabs"]["7"]["stains"]["YO"]["error_in_plane_mm"] = 4.0
    assert places.expected(deep)[0].expect == "maybe"


def test_held_out_slabs_have_no_place(places):
    with pytest.raises(PermissionError):
        places.expected(crop_at((0, 0, 0), (500, 500, 500), sample="155"))


def test_the_other_hemisphere_has_no_place(places):
    other = crop_at((4000, 11000, 4000), (2000, 2000, 2000), subject="MITU01h3")
    with pytest.raises(ValueError, match="MITU01h3"):
        places.expected(other)
    with pytest.raises(ValueError, match="MITU01h3"):
        run.by_itself(other, "regions", places)
    assert "place" not in run.describe(other, places)


def test_every_row_of_a_crop_goes_through_the_strip_that_covers_it(places):
    v, at = (250.0,) * 3, (4000.0, 11000.0, 4000.0)
    strips = [tools.Strip("a", (0, 5), at, v), tools.Strip("b", (4, 8), at, v)]  # b is moved by 5 mm along R
    c = crop_at(at, (2000, 2000, 2000), "NN", strips=strips)
    r = places.scanner_mm(c, np.array([[0, 0, 0], [0, 7, 0]]))[:, 0]
    assert r[1] - r[0] == pytest.approx(5)
    only_b = crop_at(at, (2000, 2000, 2000), "NN", strips=[tools.Strip("b", (0, 8), at, v)])
    assert places.scanner_mm(only_b, np.zeros((1, 3)))[0, 0] == pytest.approx(4.125 + 5)


@pytest.mark.parametrize("stain", ["YO", "NN"])  # one matrix for the slab, and one for each strip
def test_a_strip_that_the_table_leaves_out_has_no_place(places, stain):
    at = (4000.0, 11000.0, 4000.0)
    for strips in ([], [tools.Strip("z", (0, 8), at, (250.0,) * 3)]):
        c = crop_at(at, (2000, 2000, 2000), stain, strips=strips)
        with pytest.raises(ValueError, match="strip"):
            places.expected(c)
        with pytest.raises(ValueError, match="strip"):
            tools.regions(c, places)
        assert run.describe(c, places)["place"]["regions"] == []


def test_strips_keep_the_positions_that_their_files_state():
    zarr = pytest.importorskip("zarr")
    from anyzoom.sources.ngff import read_pyramid
    from anyzoom.sources.slab import Slab

    def strip(i, y, z):
        g = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w")
        g.create_array("0", shape=(4, 20, 8), chunks=(4, 20, 8), dtype="uint16")[:] = 7
        axes = [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
        move = [{"type": "scale", "scale": [2.0, 2.0, 2.0]}, {"type": "translation", "translation": [z, y, 0.0]}]
        g.attrs["ome"] = {
            "version": "0.5",
            "multiscales": [{"axes": axes, "datasets": [{"path": "0", "coordinateTransformations": move}]}],
        }
        url = f"https://x/zarr/{str(i) * 8}-0000-4000-8000-{str(i) * 12}/"
        return g, read_pyramid(g, url)

    class Im:
        group = Slab([strip(1, 0.0, 5000.0), strip(2, 36.0, 5000.0)])

    a, b = run.strips_of(Im, 0, (1, 10, 0), (3, 30, 8))
    assert a.id.startswith("1111") and a.rows == (-10, 10) and a.origin_um == (5002.0, 20.0, 0.0)
    assert b.id.startswith("2222") and b.rows == (8, 28) and b.origin_um == (5002.0, 20.0, 0.0)
    assert [s.id[0] for s in run.strips_of(Im, 0, (0, 0, 0), (1, 5, 8))] == ["1"]


def test_the_report_names_facts_and_no_structure_as_present(tmp_path, places):
    c = crop_at((4000, 11000, 4000), (1, 1, 1))
    c.image, c.voxel_um, c.level = cells_image((12, 50, 50), 12, 4.0), (2.5, 2.5, 2.5), 0
    r = run.run(c, tmp_path / "out", ["nucleus_soma", "layer_4"], places)
    assert r["labels"]["nucleus_soma"]["made"] and not r["labels"]["layer_4"]["made"]
    assert r["place"]["regions"][0]["name"] == "hippocampus" and r["by_size"]["nucleus_soma"]["visible_as"] == "density"
    assert (tmp_path / "out" / "picture.png").exists()
    assert json.loads((tmp_path / "out" / "report.json").read_text())["tools"]["cells"]["fails"]
    assert json.loads((tmp_path / "out" / "nucleus_soma.ome.json").read_text())["training_use"].startswith("no")


def test_a_held_out_source_is_refused_before_any_read():
    path = "sourcedata/raw/sub-Hb1/micr/sub-Hb1_sample-leftHemi_acq-overview_XPCT.ome.zarr"
    with pytest.raises(PermissionError):
        run.read_crop(f"001278:{path}", 4, (0, 0, 0, 1, 1, 1), assets=[])


@pytest.mark.parametrize(
    "source",
    ["./000108:P", "000108/:P", " 000108:P", "108:P", "000108:./P", "000108:x/../P", "000108://P", "000108:P/", "000108:P?", "P"],
)
def test_another_way_to_write_an_address_does_not_get_past_the_list(source):
    path = "sub-SChmi53/ses-1/micr/sub-SChmi53_ses-1_sample-1_stain-YO_run-1_SPIM.ome.zarr"
    with pytest.raises(ValueError, match="six digits"):
        run.read_crop(source.replace("P", path), 4, (0, 0, 0, 1, 1, 1), assets=[])


def test_the_kind_of_image_is_not_guessed():
    kinds = {"a_SPIM.ome.zarr": "lightsheet", "a_XPCT.ome.zarr": "xray", "a_T2w.ome.zarr": "mri", "a_flip-2_VFA.ome.zarr": "mri"}
    assert {k: run.modality_of(k) for k in kinds} == kinds
    assert {run.modality_of(f"sub-1/micr/a_{k}.ome.zarr") for k in ("OCT", "BF", "PSOCT", "DF")} == {"unknown"}
    assert tools.fitting(Crop(np.ones((3, 9, 9)), (20.0, 20.0, 20.0), "unknown")) == []


def grain(shape, noise, level=500.0):
    return np.full(shape, level) + rng.normal(0, 1, shape) * noise


def sheet_crop(v, empty=10.0):
    return Crop(v, (40.0, 40.0, 40.0), "lightsheet", "YO", empty=empty)


def test_cortex_and_white_matter_do_not_swap_in_a_crop_without_empty_space():
    v = np.concatenate([grain((3, 120, 80), 12, 400.0), grain((3, 120, 80), 45, 900.0)], 2)  # white matter darker and smooth
    right = np.r_[np.ones(80), np.full(80, 2)]
    r = tools.gray_white_grain(sheet_crop(v), over_um=120)
    assert (r.labels[1] == right)[:, np.r_[:70, 90:160]].mean() > 0.95
    with pytest.raises(ValueError, match="empty space"):
        tools.gray_white_grain(sheet_crop(v, None))


def test_the_brightness_of_empty_space_comes_from_the_whole_slab():
    class Im:
        pyramid = type("P", (), {"levels": [0, 1, 2]})

        def read(self, level):
            assert level == 2
            v = np.full((4, 50, 50), 700.0)
            v[:, :10], v[:, 10:20] = 0, 9  # no data, and empty space
            return v

    assert run.empty_value(Im()) == 9


def test_cortex_does_not_run_by_itself(tmp_path):
    c = sheet_crop(grain((3, 60, 60), 60))
    r = run.run(c, tmp_path, ["cortex", "white_matter", "tissue"])
    assert not r["labels"]["cortex"]["made"] and not r["labels"]["white_matter"]["made"]
    assert "gray_white_grain" in r["labels"]["cortex"]["why"]
    assert "by itself" in tools.TOOLS["gray_white_grain"][0].fails


def test_warnings_of_a_tool_are_in_the_report(tmp_path):
    run.run(sheet_crop(grain((3, 60, 60), 20)), tmp_path, ["tissue"])
    assert json.loads((tmp_path / "report.json").read_text())["labels"]["tissue"]["notes"] == [
        "no background found: all of the crop is called tissue"
    ]


def test_grain_refuses_what_looks_like_one_tissue():
    one = sheet_crop(grain((3, 120, 160), 60))
    with pytest.raises(ValueError, match="cortex only or white matter only"):
        tools.gray_white_grain(one)
    assert (tools.gray_white_grain(one, split=-99.0).labels == 2).mean() > 0.99  # the reader decides


@pytest.mark.parametrize("step", [1.5, 3.0])
def test_a_darker_part_of_the_tissue_is_not_background(step):
    v = grain((3, 120, 160), 20, 600.0)
    v[:, :, :80] /= step
    assert tools.tissue_mask(sheet_crop(v)).all()
    v[:, :, :40] = 8
    m = tools.tissue_mask(sheet_crop(v))
    assert not m[:, :, :35].any() and m[:, :, 45:].all()


def test_an_empty_crop_is_said_to_be_empty(tmp_path):
    empty = sheet_crop(np.zeros((3, 40, 40), np.uint16))
    assert not tools.tissue_mask(empty).any()
    with pytest.raises(ValueError, match="empty"):
        run.run(empty, tmp_path, ["tissue"])


def test_a_shape_on_the_first_plane_does_not_move_down():
    c = Crop(np.zeros((5, 40, 40)), (50.0, 10.0, 10.0), "lightsheet")
    square = [(100, 100), (100, 300), (300, 300), (300, 100)]
    on = [z for z in range(5) if tools.shapes(c, [("a", 0, square, None)], planes=3).labels[z].any()]
    assert on == [0, 1]
    assert [z for z in range(5) if tools.shapes(c, [("a", 4, square, None)], planes=3).labels[z].any()] == [3, 4]


def test_masks_of_cellpose_say_what_they_were_trained_on():
    c = Crop(np.ones((2, 9, 9)), (2.6, 3.6, 2.6), "lightsheet", "NN")
    m = np.zeros((2, 9, 9), int)
    m[0, 1:3, 1:3], m[1, 5:7, 5:7] = 4, 9
    r = tools.cellpose_sam(c, m)
    assert r.provenance["count"] == 2 and "NON-COMMERCIAL" in r.provenance["training_data"]


class Page:
    """Stands for a browser: it notes what was asked of it."""

    def __init__(self):
        self.asked = []

    def goto(self, url):
        self.asked.append(url)
        raise InterruptedError  # far enough: the page would load now


SITE = "https://site.example/allineate/"
OPEN, HELD = "1" * 8 + "-1111-4111-8111-" + "1" * 12, "2" * 8 + "-2222-4222-8222-" + "2" * 12


@pytest.fixture
def browser():
    a = annotator.Annotator(SITE)
    a.page = Page()
    a._assets = lambda: {OPEN: {"sub": "MITU01", "sample": "105"}, HELD: {"sub": "SChmi53", "sample": "4"}}
    return a


def link_to(sub="MITU01", sample="105", source=None, **more):
    source = source or f"precomputed://{SITE}virtual/{'a' * 32}/slab/{OPEN}"
    layers = [{"type": "image", "source": source}, {"type": "annotation", "source": {"url": "local://annotations"}}]
    view = {"v": 1, "ui": {"sub": sub, "sample": sample, "stain": "YO", **more}, "ng": {"layers": layers}}
    return SITE + "index.html#s=" + urllib.parse.quote(json.dumps(view))


@pytest.mark.parametrize("sub, sample", [("MITU01", "156"), ("MITU01", "155"), ("MITU01", "157"), ("SChmi53", "4")])
def test_held_out_tissue_does_not_load_in_the_annotator(browser, sub, sample):
    for how in ({"sample": sample, "stain": "YO", "sub": sub}, {"link": link_to(sub, sample)}):
        with pytest.raises(PermissionError):
            browser.open(**how)
    assert browser.page.asked == []


def test_a_link_of_the_site_loads(browser):
    for how in (
        {"link": link_to()},
        {"link": link_to().replace("index.html", "?app=workbench")},
        {"sample": "105", "stain": "YO"},
    ):
        with pytest.raises(InterruptedError):
            browser.open(**how)
    assert len(browser.page.asked) == 3


GOOD = link_to()
BAD_LINKS = {
    "elsewhere": "https://elsewhere.example/",
    "beside": "https://site.example/other/#" + GOOD.split("#")[1],
    "longer name": GOOD.replace("site.example", "site.example.evil.example", 1),
    "not encrypted": GOOD.replace("https", "http", 1),
    "file": "file:///etc/hosts",
    "names in the address": f"{SITE}?sub=MITU01&sample=105&stain=YO",
    "sample twice": f"{SITE}?sample=156&sample=105",
    "sample in both parts": f"{SITE}?sample=156#sample=105",
    "sample beside a view": GOOD.replace("index.html", "?sample=156"),
    "app twice": GOOD.replace("index.html", "?app=workbench&app=explore"),
    "two views, held-out first": link_to("SChmi53", "4") + "&" + GOOD.split("#")[1],
    "two views, held-out last": GOOD + "&" + link_to("SChmi53", "4").split("#")[1],
    "a key beside the view": GOOD + "&id=" + HELD,
    "an id": f"{SITE}#id={OPEN}",
    "another dandiset": f"{SITE}?data=000026",
    "an image of another dandiset": link_to(image={"dandiset": "000026"}),
    "held-out strip": link_to(source=f"precomputed://{SITE}virtual/slab/{HELD}"),
    "held-out strip, dashes hidden": GOOD.replace(OPEN, HELD.replace("-", "%5Cu002d")),
    "held-out strip, encoded twice": GOOD.replace(OPEN, HELD.replace("-", "%252d")),
    "held-out strip after an open one": link_to(source=f"precomputed://{SITE}virtual/slab/{OPEN}+{HELD}"),
    "held-out strip in capitals": link_to(source=f"precomputed://{SITE}virtual/slab/{HELD.upper()}".replace("2", "A")),
    "held-out strip of the archive": link_to(source=f"zarr://https://dandiarchive.s3.amazonaws.com/zarr/{HELD}/"),
    "held-out strip among the choices": link_to(strip=HELD),
    "a strip that is not listed": link_to(source=f"precomputed://{SITE}virtual/slab/" + OPEN.replace("1", "3")),
    "a computed layer": link_to(source=f"precomputed://{SITE}virtual/seg/abc"),
    "a source elsewhere": link_to(source="zarr://https://elsewhere.example/a.zarr"),
    "a key twice": SITE
    + "#s="
    + urllib.parse.quote('{"v":1,"ui":{"sub":"SChmi53","sub":"MITU01","sample":"105","stain":"YO"},"ng":{"layers":[]}}'),
    "no slab named": SITE + "#s=" + urllib.parse.quote('{"v":1,"ui":{},"ng":{"layers":[]}}'),
    "a plus": GOOD.replace("%20", "+"),
}


@pytest.mark.parametrize("why", BAD_LINKS)
def test_every_other_link_is_refused_before_the_page_loads(browser, why):
    assert BAD_LINKS[why] != GOOD
    with pytest.raises((ValueError, PermissionError)):
        browser.open(link=BAD_LINKS[why])
    assert browser.page.asked == []


def test_chromium_keeps_its_sandbox():
    assert "--no-sandbox" not in annotator.FLAGS


def test_a_drawn_structure_gets_its_own_class_or_unknown():
    a, sent = annotator.Annotator(SITE), {}
    a._set = lambda k, v: sent.__setitem__(k, v)
    a._trace = lambda code, arg=None: sent.__setitem__("label", arg) if arg else {"text": sent["label"]["text"]}
    for name, term, task, cls in (
        ("cerebral cortex", "UBERON:0000956", "regions", 5),
        ("white matter", "UBERON:0002316", "regions", 6),
        ("layer I", "UBERON:0005390", "layers", 7),
        ("hippocampus fimbria", "UBERON:0002310", "regions", 254),
        ("strip edge", None, "regions", 254),
    ):
        a.label(name, term)
        assert (sent["#trace-task"], sent["#trace-cls"], sent["label"]["class"]) == (task, cls, cls)
    with pytest.raises(ValueError, match="without a fill"):
        a.draw([(0, 0), (1, 0), (1, 1)], fill=True)
    with pytest.raises(ValueError, match="together"):
        a.label("x", cls=5)
    with pytest.raises(ValueError, match="say what it is"):
        annotator.Annotator(SITE).draw([(0, 0), (1, 0), (1, 1)])


@pytest.mark.skipif("ALLINEATE_SITE" not in os.environ, reason="needs an assembled site of allineate and a Chromium")
def test_live_window_after_a_shape_and_the_class_in_the_export(tmp_path):
    """ALLINEATE_SITE: the assembled site. CHROMIUM: the browser, if playwright does not have its own."""
    with annotator.Annotator(os.environ["ALLINEATE_SITE"], os.environ.get("CHROMIUM")) as a:
        a.open("105", "YO")
        a.open(link=a.page.evaluate("() => window.__shell.shareUrl()"))  # a link as the site copies it
        a.go(2830, 14600, 81400, 12)
        square = [(13600, 80400), (13600, 82400), (15600, 82400), (15600, 80400)]
        a.label("hippocampus fimbria", "UBERON:0002310")
        first = a.draw(square)
        a.window(200, 4000)
        dark = np.frombuffer(a.look(), np.uint8).size
        a.window(20, 600)
        assert np.frombuffer(a.look(), np.uint8).size != dark
        assert np.allclose(a.vertices(first), square, atol=25)
        a.label("cerebral cortex", "UBERON:0000956")
        for k in range(4):  # each shape makes the page lay itself out again
            moved = [(p[0] + 500 * k, p[1] + 500) for p in square]
            assert np.allclose(a.vertices(a.draw(moved)), moved, atol=25)
        a.window(100, 3000)
        a.look(tmp_path / "x.png")
        e = a.export(tmp_path / "x.json")
        assert {q["label"]["text"]: q["label"]["class"] for q in e["annotations"]} == {
            "hippocampus fimbria": 254,
            "cerebral cortex": 5,
        }
        assert a.problems == []


def test_places_in_the_image_and_on_the_screen_are_inverse():
    a = annotator.Annotator("http://nowhere/")
    a.voxel = np.array([2.5, 3.6, 2.5])
    m = np.array([[0.0, 0.0], [0.0, 5.0], [4.0, 0.0]])  # z, y, x for a step right and a step down
    a._panel = lambda: {"m": m, "at": np.array([10.0, 200.0, 300.0]), "middle": np.array([640.0, 400.0])}
    p = np.array([[720.0, 750.0], [800.0, 900.0]])
    assert np.allclose(a.to_image(a.to_screen(p)), p)
    assert np.allclose(a.to_screen([[200 * 3.6, 300 * 2.5]]), [[640, 400]])
    assert np.allclose(a.to_screen([[205 * 3.6, 300 * 2.5]]), [[640, 401]])


def test_outlines_of_a_mask_give_the_mask_back_with_its_holes():
    m = np.zeros((40, 50), bool)
    m[5:30, 5:40], m[12:20, 12:20], m[15:17, 15:17], m[30:34, 40:44] = (
        True,
        False,
        True,
        True,
    )  # a hole, an island, a corner that touches
    rings = review_set.rings_of(m, (2.0, 3.0), (100.0, 200.0), tolerance=0, least=1)
    back = np.zeros(m.shape, bool)
    for r in rings:
        back ^= fill_polygon((np.array(r) - (100, 200)) / (2, 3) - 0.5, m.shape)
    assert (back == m).all()
    assert min(p[0] for r in rings for p in r) == 100 + 5 * 2 and max(p[1] for r in rings for p in r) == 200 + 44 * 3
    y, x = np.indices((200, 200))
    disk = np.hypot(y - 100, x - 100) < 80
    (ring,) = review_set.rings_of(disk, (1.0, 1.0), tolerance=0.6)
    assert len(ring) < 80 and (fill_polygon(np.array(ring) - 0.5, disk.shape) == disk).mean() > 0.99


def slab_asset(id, sample="105", stain="YO", subject="MITU01"):
    n = f"sub-{subject}_ses-20211109h17m54s46_sample-{sample}_stain-{stain}_run-1_chunk-1_SPIM.ome.zarr"
    return Asset("000108", f"sub-{subject}/ses-20211109h17m54s46/micr/{n}", f"https://x/zarr/{id}/", "zarr", id, 0)


ID = {k: f"{k * 8}-{k * 4}-4{k * 3}-8{k * 3}-{k * 12}" for k in "123456789"}
HIP = "sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-leftHemi_acq-overview_XPCT.ome.zarr"
ASSETS = [
    slab_asset(ID["1"]),
    slab_asset(ID["2"], stain="NN"),
    slab_asset(ID["3"], sample="156"),
    slab_asset(ID["4"], subject="SChmi53"),
    slab_asset(ID["5"], sample="106"),
    Asset("001278", HIP, "", "zarr", ID["6"], 0),
    Asset("001278", HIP.replace("Hb2", "Hb1"), "", "zarr", ID["7"], 0),
]
SLAB = ("MITU01", "20211109h17m54s46", "105")


@pytest.fixture
def pilot():
    makers = {"m1": {"kind": "software", "name": "program"}}
    r = review_set.ReviewSet("x", "Pilot", "names not reviewed", "2026-12-23T00:00:00Z", assets=ASSETS, makers=makers)
    r.slab("a", "Slab 105", *SLAB, {"YO": [ID["1"]], "NN": [ID["2"]]}, (2.5, 3.6, 2.5))
    r.place("4", "a", 2834.7, (1000, 7000), (300, 500), stain="YO", windows={"YO": (10, 900)}, look_at="Two stains.")
    return r


def version(**k):
    mask = np.zeros((6, 8), bool)
    mask[2:4, 3:7] = True
    ring = review_set.rings_of(mask, (10.0, 20.0), (1000.0, 7000.0), tolerance=0)
    return {"made": "2026-12-23T00:00:00Z", "made_with": "hand", "shapes": [review_set.shape(2834.7, ring, (2800, 2900))], **k}


FIMBRIA = review_set.label_of("hippocampus fimbria", "UBERON:0002310", "2026-11-13")


def test_a_review_set_is_written_with_the_exact_places_and_outlines(tmp_path, pilot):
    notes = {"confidence": 0.61, "evidence": "smooth sheet", "doubts": "torn surface", "other_names": ["alveus"]}
    pilot.structure("4-1", "4", FIMBRIA, "m1", "drawn", [version(), version()], "#ff0000", **notes)
    text = pilot.write(tmp_path / "set.json").read_text()
    d = json.loads(text)
    assert d["schema"] == "allineate.review-set" and d["schema_version"] == "1.0.0" and "assets" not in d
    assert d["places"] == [
        {
            "id": "4",
            "title": "Place 4",
            "image": "a",
            "axis": "z",
            "position": 2834.7,
            "center": [1000.0, 7000.0],
            "field": [300.0, 500.0],
            "stain": "YO",
            "windows": {"YO": [10.0, 900.0]},
            "look_at": "Two stains.",
        }
    ]
    a = d["images"]["a"]
    assert (a["subject"], a["session"], a["sample"]) == SLAB and a["voxel"] == [2.5, 3.6, 2.5] and a["unit"] == "um"
    (s,) = d["structures"]
    assert [v["version"] for v in s["versions"]] == [1, 2] and s["label"]["iri"].endswith("UBERON_0002310")
    (o,) = s["versions"][1]["shapes"]
    assert (o["axis"], o["position"], o["shown"], o["closed"]) == ("z", 2834.7, [2800.0, 2900.0], True)
    (ring,) = o["rings"]
    assert {tuple(p) for p in ring} >= {(1020.0, 7060.0), (1020.0, 7140.0), (1040.0, 7060.0), (1040.0, 7140.0)}
    assert min(ring) == [1020.0, 7060.0] and max(ring) == [1040.0, 7140.0]
    assert d.pop("hidden") == {"4-1": notes}
    for secret in ("0.61", "smooth sheet", "torn surface", "alveus", "confidence", "evidence", "doubts"):
        assert secret not in json.dumps(d)


@pytest.mark.parametrize(
    "stains, error",
    [
        ({"YO": [ID["3"]]}, PermissionError),  # slab 156
        ({"YO": [ID["4"]]}, PermissionError),  # another donor, held out
        ({"YO": [ID["1"]], "NN": [ID["2"], ID["3"]]}, PermissionError),
        ({"YO": [ID["5"]]}, ValueError),  # slab 106 under the name of 105
        ({"NN": [ID["1"]]}, ValueError),  # YO under the name of NN
        ({"YO": [ID["9"]]}, ValueError),  # not listed
        ({"YO": []}, ValueError),
        ({}, ValueError),
    ],
)
def test_a_slab_of_a_review_set_goes_by_what_its_ids_stand_for(pilot, stains, error):
    with pytest.raises(error):
        pilot.slab("b", "Slab 105", *SLAB, stains, (2.5, 3.6, 2.5))
    assert list(pilot.images) == ["a"]


@pytest.mark.parametrize(
    "source, id, error",
    [
        ("001278:" + HIP.replace("Hb2", "Hb1"), ID["7"], PermissionError),
        ("001278:" + HIP, ID["7"], PermissionError),  # an open path with a held-out id
        ("./001278:" + HIP.replace("Hb2", "Hb1"), ID["7"], ValueError),
        ("DANDI:001278:" + HIP, ID["6"], ValueError),
        ("001278:./" + HIP, ID["6"], ValueError),
        ("001278:" + HIP.replace("overview", "zoom1"), ID["6"], ValueError),
        ("001278:" + HIP, ID["9"], ValueError),
    ],
)
def test_a_volume_of_a_review_set_needs_a_plain_address_and_its_own_id(pilot, source, id, error):
    pilot.volume("ok", "Block", "001278:" + HIP, ID["6"], (8, 8, 8))
    with pytest.raises(error):
        pilot.volume("b", "Block", source, id, (8, 8, 8))
    assert list(pilot.images) == ["a", "ok"]


RING = [[[0, 0], [0, 9], [9, 9]]]
WRONG = {
    "no place": {"place": "9"},
    "no maker": {"maker": "m2"},
    "no version": {"versions": []},
    "no outline": {"versions": [version(shapes=[])]},
    "confidence in a version": {"versions": [version(confidence=0.6)]},
    "a number of its own": {"versions": [version(version=3)]},
    "a note in an outline": {"versions": [version(shapes=[{**review_set.shape(2834.7, RING), "note": "torn"}])]},
    "another axis": {"versions": [version(shapes=[review_set.shape(2834.7, RING, axis="y")])]},
    "no ring": {"versions": [version(shapes=[review_set.shape(2834.7, [])])]},
    "a ring of two points": {"versions": [version(shapes=[review_set.shape(2834.7, [[[0, 0], [0, 9]]])])]},
    "shown beside itself": {"versions": [version(shapes=[review_set.shape(2834.7, RING, (2840, 2900))])]},
    "not shown at the place": {"versions": [version(shapes=[review_set.shape(2700.0, RING, (2650, 2750))])]},
}


@pytest.mark.parametrize("why", WRONG)
def test_a_review_set_refuses_what_the_page_could_not_show_or_should_not(pilot, why):
    good = {
        "id": "4-1",
        "place": "4",
        "label": FIMBRIA,
        "maker": "m1",
        "origin": "drawn",
        "versions": [version()],
        "color": "#ff0000",
    }
    with pytest.raises(ValueError):
        pilot.structure(**{**good, **WRONG[why]})
    assert pilot.structures == [] and pilot.hidden == {}
    pilot.structure(**good)
    with pytest.raises(ValueError, match="already"):
        pilot.structure(**good)


def test_a_place_needs_an_image_and_a_stain_that_are_there(pilot):
    for wrong in ({"image": "b"}, {"axis": "t"}, {"stain": "LEC"}, {"id": "4"}):
        with pytest.raises(ValueError):
            pilot.place(**{"id": "5", "image": "a", "position": 1.0, "center": (1, 2), "field": (3, 4), **wrong})
    assert len(pilot.places) == 1


def test_no_part_of_a_mask_is_left_out_unless_it_is_asked_for():
    m = np.zeros((12, 12), bool)
    m[2, 2], m[5, 5:7], m[8:11, 8:11] = True, True, True
    assert len(review_set.rings_of(m, (1, 1))) == 3
    assert len(review_set.rings_of(m, (1, 1), least=3)) == 1
