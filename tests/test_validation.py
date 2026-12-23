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
    for row in log:
        assert sum(n for _, n in row["loss_by_dataset"].values()) == sum(n for _, n in row["loss_by_level"].values()) == 32
        assert row["loss_by_geometry"].keys() <= {"plane", "slab"}
    record, data = (json.loads((rd / n).read_text()) for n in ("run.json", "data.json"))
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
