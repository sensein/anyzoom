"""The fixed validation crops: which tissue is set aside, the choice when a list is written, and the scores during a run."""

import json

import numpy as np
import pytest

from anyzoom import cli, validation
from anyzoom.config import DataConfig, GeometryConfig, load_config
from anyzoom.heldout import HeldOut
from anyzoom.pool import pins
from anyzoom.pool.pins import check_pool, read_index, write_pin
from anyzoom.pool.shards import ShardWriter, block_codec, encode_block, list_shards
from anyzoom.validation import region_of, set_aside

SLAB = "dandi:000108/sub-{0}/ses-x/micr/sub-{0}_ses-x_sample-{1}_stain-NN_run-1_SPIM.ome.zarr"
MRI = "dandi:000243/sub-S01/anat/sub-S01_T2w.ome.zarr"
GEOMS = [GeometryConfig("plane", 0.4, [1, 16, 16], [1, 8, 8]), GeometryConfig("slab", 0.6, [4, 16, 16], [4, 8, 8])]
QUIET = {"log": lambda *a, **k: None}


def _meta(asset, voxel=1.0, origin=(0, 0, 0), shape=(16, 32, 32), **kw):
    return {"asset": asset, "voxel_um": [voxel] * 3, "origin_um": [o * 1000 for o in origin], "shape": list(shape), **kw}


def test_slabs_are_set_aside_whole_and_with_all_stains():
    for donor, slab in (("MITU01", "20"), ("MITU01", "150"), ("MITU01h3", "16"), ("mEhm", "112O6R3"),
                        ("U01hm15x", "mEhm11206x15R3")):
        assert set_aside(_meta(SLAB.format(donor, slab))), slab
        assert set_aside(_meta(SLAB.format(donor, slab).replace("stain-NN", "stain-YO"), voxel=300.0))
    for donor, slab in (("MITU01", "2"), ("MITU01", "120"), ("MITU01", "16"), ("MITU01h3", "20"), ("mEhm", "112O6R2")):
        assert not set_aside(_meta(SLAB.format(donor, slab))), slab
    assert not set_aside(_meta("dandi:000108/x")) and not set_aside({"asset": "a"}) and len(validation.sha256()) == 64


def test_no_validation_tissue_is_held_out():
    """Entries of the two lists do not overlap: a slab in both would never be scored."""
    held = HeldOut.load()
    for r in validation.regions():
        name = r.patterns[0].replace("*", "sub-x/", 1) if r.patterns[0].startswith("*") else r.patterns[0]
        assert held.find(r.dandiset, name.replace("*", "x")) is None, r.id


def test_one_end_of_the_scan_is_set_aside_at_fine_levels():
    fine = {"voxel": 50.0, "shape": (160, 160, 160)}  # 8 mm
    assert set_aside(_meta(MRI, origin=(0, 0, 60), **fine)) and not set_aside(_meta(MRI, origin=(0, 0, 40), **fine))
    assert set_aside(_meta(MRI, origin=(0, 0, 45), **fine))  # 3 of 8 mm reach into the box
    assert not set_aside(_meta(MRI, origin=(0, 0, 42.5), **fine))  # half a millimetre
    assert not set_aside(_meta(MRI, origin=(0, 0, 60), voxel=200.0))  # coarse levels are trained on
    r = region_of(_meta(MRI, voxel=50.0))
    assert r.share(_meta(MRI, origin=(0, 0, 45), **fine), (0, 0, 100), (16, 60, 60)) == pytest.approx(1.0, abs=0.01)


def _pool(root, n=60, wide=False):
    """Blocks of two slabs of tissue, one of them for validation, and of the scan, half of it for validation."""
    codec, rng = block_codec("zstd", 1), np.random.default_rng(0)
    w = ShardWriter(root / "pool" / "w00", max_bytes=10**9, shard_bytes=60_000, codec=codec)
    for i in range(n):
        x = rng.integers(1, 4000, (16, 32, 32), dtype=np.uint16)
        asset = (SLAB.format("MITU01", "20"), SLAB.format("MITU01", "21"), MRI)[i % 3]
        meta = _meta(asset, voxel=50.0, origin=(0, 0, 49.7 if i % 2 else 10), geometry=("plane", "slab")[i // 3 % 2],
                     thin_axis="zyx"[i // 3 % 3],
                     dataset="mri" if i % 3 == 2 else "ls", modality="mri" if i % 3 == 2 else "lightsheet", level=i // 6 % 2,
                     part=i, key=[0, 0, 0, i], origin_vox=[0, 0, 0], license="spdx:CC-BY-4.0",
                     tissue_fraction=0.9 if i % 10 else 0.2)
        if asset == MRI:
            x = np.swapaxes(x, 0, "zyx".index(meta["thin_axis"])) if meta["thin_axis"] != "z" else x
        else:
            meta["thin_axis"] = "z"
        w.add_read([(*encode_block(x, codec), {**meta, "shape": list(x.shape)})], None)
    w.close()
    return root / "pool"


def test_a_list_names_crops_that_no_run_trains_on(tmp_path):
    pool = _pool(tmp_path)
    data = DataConfig(geometries=GEOMS)
    pin = write_pin(pool, "a", data=data, crops=12, check=True, workers=1, **QUIET)
    listed = json.loads(pin.read_text())
    crops, summary = listed["validation"], listed["validation_summary"]
    assert len(crops) == summary["crops"] == 12 and summary["crops_by_dataset"].keys() == {"ls", "mri"}
    assert max(summary["crops_by_level"].values()) - min(summary["crops_by_level"].values()) <= 4
    assert len({(c["path"], c["offset"]) for c in crops}) == 12 and all(c["meta"]["tissue_fraction"] > 0.5 for c in crops)
    for c in crops:
        order = {"z": (0, 1, 2), "y": (1, 0, 2), "x": (2, 0, 1)}[c["meta"]["thin_axis"]]
        shape = [c["meta"]["shape"][i] for i in order]
        assert all(a >= 0 and a + r <= n and r >= k for a, r, n, k in zip(c["origin"], c["region"], shape, c["crop"]))
        assert set_aside(c["meta"])
        if c["meta"]["dataset"] == "mri":
            x = order.index(2)
            low = c["meta"]["origin_um"][2] / 1000 + (c["origin"][x] - 0.5) * 0.05
            assert low + 0.1 * c["region"][x] * 0.05 >= 50 - 1e-6  # at least 90 % beyond 50 mm

    pytest.importorskip("torch")
    from anyzoom.data.dataset import PinnedBatches
    data.shard_list = str(pin)
    ds = PinnedBatches(pool, data, ["unknown", "mri", "lightsheet"], 8, 4, allowed_licenses=["spdx:CC-BY-4.0"])
    used = {(p.split("pool/")[1], o) for v in ds.index.values() for p, o, *_ in v}
    assert used and not used & {(c["path"], c["offset"]) for c in crops}
    assert not any(set_aside(m) for v in ds.index.values() for *_, m in v)
    everything = sum(len(v) for v in read_index(pool, pin, lambda *a: True).values())
    assert everything == len(used) + sum(summary["set_aside"].values())

    # the same blocks in another order give the same crops, and the check without a list agrees
    again = write_pin(pool, "b", data=data, crops=12, **QUIET)
    assert json.loads(again.read_text())["validation"] == crops
    assert check_pool(pool, workers=1, data=data, crops=12, **QUIET)["validation"] == summary
    assert len(list_shards(pool)) > 2


def test_blocks_of_expanded_tissue_get_their_size_from_the_list(tmp_path):
    pool, some = _pool(tmp_path), "dandi:000108/sub-MITU01/*sample-21_*"
    plain = write_pin(pool, "a", data=DataConfig(geometries=GEOMS), crops=12, **QUIET)
    wide = write_pin(pool, "b", data=DataConfig(geometries=GEOMS), crops=12,
                     tissue_scale={some: [2, 2.5, 4], "dandi:000108/*": [1] * 3}, **QUIET)
    listed = json.loads(wide.read_text())
    assert listed["rescaled"][some] == 20 and listed["tissue_scale"][some] == [2.0, 2.5, 4.0]
    seen = []

    def usable(shape, meta):
        seen.append(meta)  # as the source states it, because regions are set apart by these positions
        return True
    a, b = ({(p, o): m for v in read_index(pool, pin, usable).values() for p, o, _, m in v} for pin in (plain, wide))
    assert a.keys() == b.keys() and not any("tissue_scale" in m for m in seen)
    for k, m in b.items():
        f = [2.0, 2.5, 4.0] if "sample-21_" in m["asset"] else [1.0] * 3
        assert m["voxel_um"] == [v / s for v, s in zip(a[k]["voxel_um"], f)] and m.get("tissue_scale", [1.0] * 3) == f
        assert m["origin_um"] == [v / s for v, s in zip(a[k]["origin_um"], f)]
    deep = pins.rescaled({"asset": "x", "voxel_um": [4.0] * 3, "tissue_scale": [2.0] * 3,
                          "context": {"voxel_um": [16.0] * 3, "origin_um": [8.0] * 3, "level": 2}}, {"x": [2.0] * 3})
    assert deep["tissue_scale"] == [4.0] * 3 and deep["context"] == {"voxel_um": [8.0] * 3, "origin_um": [4.0] * 3, "level": 2}
    with pytest.raises(ValueError, match="no block matches"):
        write_pin(pool, "c", tissue_scale={"nothing": [2, 2, 2]}, **QUIET)
    assert cli._scale("a=b/*=2") == ("a=b/*", [2.0] * 3) and cli._scale("p=1,2,3")[1] == [1.0, 2.0, 3.0]


def test_assets_can_be_left_out_of_one_list(tmp_path):
    pool = _pool(tmp_path)
    pin = write_pin(pool, "a", data=DataConfig(geometries=GEOMS), crops=12, exclude=["dandi:000108/sub-MITU01/*sample-21_*", MRI],
                    check=True, workers=1, **QUIET)
    listed = json.loads(pin.read_text())
    assert listed["excluded"] == {"dandi:000108/sub-MITU01/*sample-21_*": 20, MRI: 20}
    left = {m["asset"] for v in read_index(pool, pin, lambda *a: True).values() for *_, m in v}
    assert left == {SLAB.format("MITU01", "20")} == {c["meta"]["asset"] for c in listed["validation"]}
    with pytest.raises(ValueError, match="no block matches"):
        write_pin(pool, "b", exclude=["sub-MITU01*"], **QUIET)


CONFIG = """
storage: {{root: {root}, max_bytes: 2GB, cache_bytes: 200MB, pool_bytes: 1GB, runs_reserve_bytes: 500MB, pack_bytes: 8MiB}}
data:
  geometries:
    - {{name: plane, weight: 0.4, crop: [1, 16, 16], patch: [1, 8, 8]}}
    - {{name: slab, weight: 0.6, crop: [4, 16, 16], patch: [4, 8, 8]}}
  crops_per_block: 3
  shard_list: {root}/pool/pins/a.json
model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}}
train: {{samples: 64, global_batch: 8, num_workers: 0, log_every: 4, warmup_samples: 8, amp: none, val_every: 24, lr: 0.01}}
run: {{root: {root}/runs, name: t}}
"""


def _rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_a_run_scores_the_crops_and_logs_the_loss_of_each_dataset(tmp_path):
    pytest.importorskip("torch")
    from anyzoom.train import loop
    pool = _pool(tmp_path)
    write_pin(pool, "a", data=DataConfig(geometries=GEOMS), crops=12, **QUIET)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    assert loop.main(str(tmp_path / "c.yaml"), []) == 0
    rd = loop.run_dir(load_config(str(tmp_path / "c.yaml")))
    val, log = _rows(rd / "validation.jsonl"), _rows(rd / "metrics.jsonl")
    assert [v["samples"] for v in val] == [0, 24, 48, 64] and all(v["crops"] == 12 for v in val)
    assert val[-1]["loss"]["0.75"] < val[0]["loss"]["0.75"]
    assert val[0]["loss_by_dataset"].keys() == {"ls", "mri"} and val[0]["loss_by_level"].keys() == {"0", "1"}
    assert val[0]["loss_by_geometry"].keys() == {"plane", "slab"}
    assert sum(val[0]["crops_by_dataset_and_octave"].values()) == sum(val[0]["crops_by_dataset_and_level"].values()) == 12
    assert val[0]["loss_by_dataset_and_octave"].keys() == val[0]["crops_by_dataset_and_octave"].keys()
    for row in log:
        assert sum(n for _, n in row["loss_by_dataset"].values()) == sum(n for _, n in row["loss_by_level"].values()) == 32
        assert row["loss_by_geometry"].keys() <= {"plane", "slab"}
    record, data = (json.loads((rd / n).read_text()) for n in ("run.json", "data.json"))
    assert "," in record["cpu"]
    assert record["validation_sha256"] == validation.sha256() and record["data"].keys() == data.keys() == {"ls", "mri"}
    for name, d in data.items():  # what the weights were trained on
        assert d["licenses"] == ["spdx:CC-BY-4.0"] and d["blocks"] == sum(d["assets"].values()) > 0
        assert record["data"][name] == {**d, "assets": len(d["assets"])} and d["specimens"]

    # scoring does not change the training
    over = ["train.val_every=0", f"run.root={tmp_path}/other"]
    assert loop.main(str(tmp_path / "c.yaml"), over) == 0
    other = loop.run_dir(load_config(str(tmp_path / "c.yaml"), over))
    assert [r["loss"] for r in _rows(other / "metrics.jsonl")] == [r["loss"] for r in log]
    assert not (other / "validation.jsonl").exists()


@pytest.mark.parametrize("over", [["data.batching=packed", "model.patch_embed=shared"],
                                  ["model.name=resenc_l", "model.channels=[8,16]", "model.blocks=[1,1]"],
                                  ["distill.patch=1", "distill.pooled=1", "distill.prototypes=16", "distill.hidden=16",
                                   "distill.bottleneck=8"],
                                  ["data.normalization=acquisition", "model.mask_ratio=0.5"]])
def test_every_kind_of_run_can_be_scored(tmp_path, over):
    torch = pytest.importorskip("torch")
    from anyzoom.model.build import build_model
    from anyzoom.train.loop import inputs
    from anyzoom.train.validate import FixedCrops
    pool = _pool(tmp_path)
    crops = json.loads(write_pin(pool, "a", data=DataConfig(geometries=GEOMS), crops=12, **QUIET).read_text())["validation"]
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    cfg = load_config(str(tmp_path / "c.yaml"), over)
    torch.manual_seed(0)
    model = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill)

    def score(rank=0, world=1):
        f = FixedCrops(pool, crops, cfg.data, cfg.model.modalities, [], ["spdx:CC-BY-4.0"], None, rank, world)
        return f, f.score(model, lambda b: inputs(b, "cpu"), lambda: torch.autocast("cpu", enabled=False))
    f, a = score()
    assert model.training and len(f.crops) == 12 and a["crops"] == 12
    state = torch.get_rng_state()
    assert {k: v for k, v in score()[1].items() if k != "seconds"} == {k: v for k, v in a.items() if k != "seconds"}
    assert torch.equal(state, torch.get_rng_state())
    # two processes score half of the batches each
    parts = [score(r, 2)[0].batches for r in range(2)]
    assert sorted(j for p in parts for j, _ in p) == [j for j, _ in f.batches] and all(parts)
    g = f.batches[0][1].get("groups", [f.batches[0][1]])[0]
    x = inputs(g, "cpu")[0]["image"]
    assert 0 <= x.min() and x.max() <= 1 and x.std() > 0.05
    assert not FixedCrops(pool, crops, cfg.data, cfg.model.modalities, [], ["spdx:CC0-1.0"]).crops


@pytest.mark.parametrize("over", [[], ["train.ckpt_format=sharded", "model.name=resenc_l", "model.channels=[8,16]",
                                       "model.blocks=[1,1]"]])
def test_a_report_holds_figures_and_no_paths(tmp_path, over, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from anyzoom.cli import main
    from anyzoom.train import loop
    monkeypatch.setenv("ANYZOOM_ROOT", str(tmp_path))
    write_pin(_pool(tmp_path), "a", data=DataConfig(geometries=GEOMS), crops=12, **QUIET)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    assert loop.main(str(tmp_path / "c.yaml"), over) == 0
    rd = loop.run_dir(load_config(str(tmp_path / "c.yaml"), over))
    assert main(["report", str(rd), "--out", str(tmp_path / "docs")]) == 0
    files = {p.name: p for p in (tmp_path / "docs").iterdir()}
    assert files.keys() == {"config.yaml", "run.json", "metrics.jsonl", "validation.jsonl", "MODEL_CARD.md", "loss.png",
                            "reconstruction.png"}
    for name, p in files.items():
        if not name.endswith(".png"):
            assert str(tmp_path) not in p.read_text() and "/root" not in p.read_text(), name
    kept = json.loads(files["run.json"].read_text())
    assert "host" not in kept and "pool" not in kept and kept["config_hash"]
    load_config(str(files["config.yaml"]))  # can be used again


def test_filled_in_patches_are_put_back_in_place():
    torch = pytest.importorskip("torch")
    from anyzoom.model.masked import filled_in, targets, unpatchify
    from anyzoom.model.vit import patchify
    x = torch.rand(2, 1, 4, 16, 24)
    raw, grid = patchify(x, [2, 8, 8])
    assert torch.equal(unpatchify(raw, grid, [2, 8, 8]), x)
    hidden = torch.rand(raw.shape[:2]) < 0.5
    out = filled_in(targets(raw, True), raw, hidden, grid, [2, 8, 8], True)
    assert torch.allclose(out["filled"], x, atol=1e-4) and out["visible"].isnan().float().mean() == hidden.float().mean()


def test_a_scale_bar_has_the_length_it_names():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from anyzoom.train.report import draw_scale_bar

    fig, ax = plt.subplots()
    ax.imshow(np.zeros((100, 200)))
    draw_scale_bar(ax, (100, 200), 5.0)  # 1 mm wide: a bar of 200 um is 40 pixels
    line, label = ax.lines[0].get_xdata(), ax.texts[0].get_text()
    plt.close(fig)
    assert label == "200 \u00b5m" and line[1] - line[0] == 40


SPEC = {"base": "a", "crops": {"validation": 6, "heldout": 4, "least": 3}, "exclude": {"dandi:000108/*sample-3_*": "why"},
        "regions": [{"id": "s{n}", "role": "heldout", "n": [20, 20], "dandiset": "000108", "patterns": ["*_sample-{n}_*"]},
                    {"id": "gap", "role": "gap", "dandiset": "000108", "patterns": ["*_sample-21_*"]},
                    {"id": "scan", "dandiset": "000243", "patterns": ["sub-S01/*"], "box_mm": {"x": [50, 100]}, "blank": True,
                     "gap_mm": 0.2, "gap_voxels": 3}]}


def test_a_box_is_blanked_with_its_gap_in_blocks_and_contexts():
    rules = validation.Rules.of([SPEC["regions"][2]])
    x = np.ones((16, 32, 32), np.uint16)
    fine = _meta(MRI, voxel=50.0, origin=(0, 0, 49.025))  # voxel j ends at 49.05 + 0.05 j mm; the gap begins at 49.8
    out = rules.blank(x, fine)
    assert (out[..., :16] == 1).all() and (out[..., 16:] == 0).all() and x.all() and rules.kept(fine) == 0.5
    coarse = _meta(MRI, voxel=200.0, origin=(0, 0, 47.1))  # three voxels are more than 0.2 mm: from 49.4 mm on
    assert rules.region_of(coarse).blanked(coarse) == (2, 12, 32) and not rules.set_aside(coarse)
    assert all(rules.set_aside(_meta(MRI, voxel=50.0, origin=(0, 0, x))) for x in (49.7, 60))
    away = _meta(MRI, voxel=50.0, origin=(0, 0, 10))
    assert rules.blank(x, away) is x and rules.kept(away) == 1 and rules.blank(np.ones((2, *x.shape)), fine)[1, 0, 0, -1] == 0
    low = validation.Region("r", "000243", ("*",), {"z": [0, 30]}, blank=True, gap_mm=5)
    assert low.blanked(_meta(MRI, voxel=1000.0, origin=(30.5, 0, 0))) == (0, 0, 5)
    with pytest.raises(ValueError, match="role"):
        validation.Rules.of([{**SPEC["regions"][2], "role": "test"}])


def test_a_derived_list_has_its_own_regions_and_the_old_one_stays_the_same(tmp_path):
    pytest.importorskip("torch")
    from anyzoom.data.dataset import PinnedBatches
    pool, data = _pool(tmp_path, n=120), DataConfig(geometries=GEOMS)
    old = write_pin(pool, "a", data=data, crops=12, **QUIET)
    with pytest.raises(ValueError, match="no block matches"):
        pins.derive_pin(pool, "b", SPEC, data, **QUIET)
    # the blocks of the scan begin at 10 and 49.7 mm and are 1.6 mm wide, or 0.8 mm where x is the thin axis
    spec = {**SPEC, "exclude": {}, "regions": [*SPEC["regions"][:2], {**SPEC["regions"][2], "box_mm": {"x": [50.5, 100]}}]}
    new = pins.derive_pin(pool, "b", spec, data, **QUIET)
    listed = json.loads(new.read_text())
    kept, everything = pins._blocks(pool, new), lambda *_: True
    assert new.with_suffix(".index.gz").is_file() and kept == pins._scan(pool, new)
    assert read_index(pool, new, everything) == read_index(pool, old, everything)
    assert listed["left_out"] == {} and listed["base"]["sha256"] == pins.file_sha256(old)
    assert [r["id"] for r in listed["regions"]] == ["s20", "gap", "scan"]
    assert {c["meta"]["asset"] for c in listed["heldout_region"]} == {SLAB.format("MITU01", "20")}
    assert {c["meta"]["asset"] for c in listed["validation"]} == {MRI}
    assert min(listed["validation_summary"]["crops_by_dataset_and_octave"].values()) >= 3

    def loader(pin):
        return PinnedBatches(pool, DataConfig(geometries=GEOMS, shard_list=str(pin)), ["unknown", "mri", "lightsheet"], 8, 12,
                             allowed_licenses=["spdx:CC-BY-4.0"])
    a, b = loader(old), loader(new)
    assert {m["asset"] for v in a.index.values() for *_, m in v} == {MRI, SLAB.format("MITU01", "21")}
    assert all(not set_aside(m) for v in a.index.values() for *_, m in v)
    assert {m["asset"] for v in b.index.values() for *_, m in v} == {MRI}
    touched = 0
    for name, blocks in b.index.items():
        for i, (*_, m) in enumerate(blocks):
            x, _ = b._read(name, i)
            axis, first, last = b.rules.region_of(m).blanked(m)
            assert (np.moveaxis(x, axis, 0)[first:last] == 0).all()
            touched += last > first
    assert 0 < touched < sum(b.blocks().values())
    for batch in b:  # what is blanked counts as no data
        assert batch["image"].isfinite().all()


@pytest.mark.parametrize("compiled", [True, False])
def test_even_light_comes_before_the_blanking_of_block_and_context(tmp_path, monkeypatch, compiled):
    pytest.importorskip("torch")
    if compiled:
        pytest.importorskip("numba")
    from anyzoom.data import fast
    from anyzoom.data.dataset import PinnedBatches, crop_block
    if not compiled:
        monkeypatch.setattr(fast, "numba", None)
    codec, rng = block_codec("zstd", 1), np.random.default_rng(0)
    w = ShardWriter(tmp_path / "pool" / "w00", max_bytes=10**9, shard_bytes=10**6, codec=codec)
    x, around = (rng.integers(1, 4000, (16, 32, 32), dtype=np.uint16) for _ in range(2))
    for i in range(12):  # x from 49.02 to 50.62 mm in a block, and from 46.62 to 53.02 mm around it
        meta = _meta(MRI, 50.0, (0, 0, 49.025), geometry="slab", thin_axis="z", dataset="mri", modality="mri", level=0, part=i,
                     key=[0, 0, 0, i], origin_vox=[0, 0, 0], license="spdx:CC-BY-4.0", tissue_fraction=0.9)
        data, how = encode_block(around, codec)
        context = {**how, "level": 2, "voxel_um": [200.0] * 3, "origin_um": [0, 0, 46620.0], "origin_vox": [0, 0, 0],
                   "shape": [16, 32, 32]}
        w.add_read([(*encode_block(x, codec), {**meta, "shape": [16, 32, 32]})], (data, context))
    w.close()
    old = write_pin(tmp_path / "pool", "a", crops=0, **QUIET)
    new = tmp_path / "pool" / "pins" / "b.json"
    new.write_text(json.dumps({**json.loads(old.read_text()), "regions": [SPEC["regions"][2]]}))
    data = DataConfig(geometries=GEOMS[1:], shard_list=str(new), context_prob=1.0)
    ds = PinnedBatches(tmp_path / "pool", data, ["unknown", "mri"], 4, 2, allowed_licenses=["spdx:CC-BY-4.0"])

    class Light:  # adds one count everywhere, so blanked places would not be 0 if it came last
        def apply(self, block, meta, part=None):
            return block + np.uint16(1)
    ds.light = Light()
    block, meta = ds._read("slab", 0)
    context = meta["context"]["voxels"]
    assert (block[..., :16] == x[..., :16] + 1).all() and (block[..., 16:] == 0).all()  # from 49.8 mm on
    assert (context[..., :13] == around[..., :13] + 1).all() and (context[..., 14:] == 0).all()  # 3 coarse voxels before 50 mm
    for v, first in ((block, 16), (context, 14)):  # the crop keeps blanked voxels as no data
        t = crop_block(v, np.ones(3), [16, 32, 32], "z", None, place=([0, 0, 0], [16, 32, 32]))[0]
        assert (t[..., first:] == 0).all() and (t[..., :13] > 0).all()
    assert fast.available(block.dtype) == compiled
    for batch in ds:
        for g in batch["groups"]:
            assert (g["image"] == 0).any() and (g["context"]["image"] == 0).any() and g["context"]["image"].isfinite().all()


def test_pilot_v2_as_written():
    from pathlib import Path

    import yaml
    root = Path(validation.__file__).parents[2] / "configs"
    spec = yaml.safe_load((root / "pins" / "pilot-v2.yaml").read_text())
    held = HeldOut.load()
    seen = {}
    for r in spec["regions"]:
        for n in range(r["n"][0], r["n"][1] + 1) if "n" in r else [None]:
            name = r["patterns"][0].format(n=n).replace("*", "sub-x/", 1).replace("*", "x")
            assert held.find(r["dandiset"], name) is None
            if n:
                seen[n] = r["role"]
    assert [n for n, role in seen.items() if role == "heldout"] == list(range(90, 108))
    assert sorted(n for n, role in seen.items() if role == "gap") == [*range(85, 90), *range(108, 113)]
    assert len(spec["exclude"]) == 15 and all(spec["exclude"].values())
    rules = validation.Rules.of([r for r in spec["regions"] if "n" not in r], spec["shared"])
    assert rules.region_of(_meta(SLAB.format("MITU01", "97").replace("ses-x", "ses-20210926h21m32s13"))).role == "gap"

    # HiP-CT: the axes have the names of the file. A scan of the hemisphere is stored as x, y, z, one of the STN block as z, y, x
    hipct = "dandi:001278/sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-leftHemi{}_XPCT.ome.zarr"

    def block(name, origin, voxel=100.0, shape=(16, 16, 16)):
        return _meta(hipct.format(name), voxel, origin, shape)
    end = block("_acq-zoom2", (0.05, 8, 8))
    other = block("_acq-zoom2", (8, 8, 0.05))
    assert rules.region_of(end).box_mm == {"x": [0, 4]} and rules.region_of(end).share(end) == 1 and rules.set_aside(end)
    assert rules.region_of(end).share(other) == 0 and rules.kept(other) == 1
    # the middle of a box, taken to the overview and to the other scans by hand: p = M q + offset, in voxels of 15.732 um
    shared, scans = spec["shared"][0], {s["id"]: s for s in spec["shared"][0]["scans"]}

    def to_overview(scan, mm):  # mm in stored order
        m = np.array(scans[scan]["matrix"])
        return m[:, :3] @ np.array(mm) + m[:, 3] * shared["unit_um"] / 1000
    for scan, name, middle in (("zoom2", "_acq-zoom2", (2, 9.6, 12.6)), ("STN-zoom3", "+STNblock_acq-zoom3", (1, 1.75, 1.75))):
        at = to_overview(scan, middle)
        assert rules.set_aside(block("_acq-overview", at - 0.75)) and rules.kept(block("_acq-overview", at + 40)) == 1
        m = np.array(scans["STN-overview"]["matrix"])
        there = np.linalg.solve(m[:, :3], at - m[:, 3] * shared["unit_um"] / 1000)
        assert rules.set_aside(block("+STNblock_acq-overview", there - 0.75))
        assert rules.kept(block("+STNblock_acq-overview", there[::-1] - 0.75)) == 1  # the names of the axes exchanged
        assert rules.region_of(block(name, middle)).role == "validation"
    assert to_overview("zoom2", (2, 9.6, 12.6)).round(1).tolist() == [55.6, 45.1, 79.9]


def test_shared_tissue_is_blanked_in_the_other_scans_also_inside_a_block():
    angle = np.deg2rad(30)
    turn = [[1, 0, 0, 0], [0, np.cos(angle), -np.sin(angle), 100], [0, np.sin(angle), np.cos(angle), 0]]
    spec = {"unit_um": 10.0, "error_mm": 0.001, "gap_mm": 0.002, "gap_voxels": 1, "tissue": [
        {"id": "t", "scan": "small", "box_mm": {"x": [0.010, 0.020], "y": [0.022, 0.032], "z": [0.005, 0.011]}}],
        "scans": [{"id": "large", "axes": "zyx", "pattern": "1/large*", "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]},
                  {"id": "small", "axes": "zyx", "pattern": "1/small*", "matrix": turn}]}
    rules = validation.Rules.of([], [spec])
    meta = {"asset": "dandi:1/large", "voxel_um": [1.0] * 3, "origin_um": [0, 1000, 0], "shape": [32, 48, 48]}
    x = np.ones((32, 48, 48), np.uint16)
    out = rules.blank(x, meta)
    # by hand, voxel by voxel: back to the axes of the small scan, with a gap of 3 um
    z, y, w = np.meshgrid(*(np.arange(n) for n in x.shape), indexing="ij")
    b, c = np.cos(angle) * y + np.sin(angle) * w, -np.sin(angle) * y + np.cos(angle) * w
    hit = (z >= 2) & (z <= 14) & (b >= 19) & (b <= 35) & (c >= 7) & (c <= 23)
    assert ((out == 0) == hit).all() and 0 < hit.mean() < 0.2 and x.all() and out.dtype == x.dtype
    assert not hit[0].any() and not hit[-1].any() and not hit[:, 0].any() and not hit[:, :, 0].any()  # inside the block
    assert rules.kept(meta) == pytest.approx(1 - hit.mean(), abs=0.02) and not rules.set_aside(meta)
    assert rules.blanked_at(meta, 16).mean() == pytest.approx(hit.mean(), abs=0.02)
    coarse = {**meta, "voxel_um": [8.0] * 3, "origin_um": [0, 960, 0], "shape": [16, 16, 16]}  # one voxel is more than 2 um
    assert (rules.blank(x[:16, :16, :16], coarse) == 0).mean() > 0
    own, far = {**meta, "asset": "dandi:1/small", "origin_um": [0, 0, 0]}, {**meta, "origin_um": [100, 1000, 0]}
    assert all(rules.blank(x, m) is x and rules.kept(m) == 1 for m in (own, far))
    tiny = {**meta, "origin_um": [14.0, 1000, 0], "shape": [512, 48, 48]}  # one plane of 512: fewer than the places can show
    assert 0.99 < rules.kept(tiny) < 1
    end = {"id": "r", "dandiset": "1", "patterns": ["large*"], "box_mm": {"x": [0.040, 1]}, "blank": True}
    both = validation.Rules.of([end], [spec])
    two = both.blank(x, meta)
    assert (two[..., 40:] == 0).all() and ((two[..., :40] == 0) == hit[..., :40]).all()
    assert both.kept(meta) == pytest.approx((two > 0).mean(), abs=0.03)
