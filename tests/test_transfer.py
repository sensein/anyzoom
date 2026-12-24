"""Reconstruction loss on held-out tissue: what is drawn, that it stays out of training, and what is compared."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")

from test_validation import CONFIG, GEOMS, MRI, QUIET, SLAB, _pool

from anyzoom import cli, transfer
from anyzoom.config import DataConfig, load_config
from anyzoom.data.dataset import PoolBatches
from anyzoom.pool import fill
from anyzoom.pool.pins import write_pin
from anyzoom.pool.shards import ShardWriter, block_codec, encode_block
from anyzoom.sources.dandi import Asset

HELD = SLAB.format("SChmi53", "3")
SOURCES = """
sources:
  datasets: [{name: ls, dandiset: "000108", modality: lightsheet}]
"""


class FakeFiller:
    """Writes blocks of a held-out slab at two levels, and of other tissue that must not be scored."""

    def __init__(self, cfg, fetcher, root, heldout=None):
        assert [e.id for e in heldout.entries] == list(transfer.ENTRIES)
        self.root = root

    def run(self, max_blocks, log):
        codec, rng = block_codec("zstd", 1), np.random.default_rng(1)
        w = ShardWriter(self.root / "w00", max_bytes=10**9, shard_bytes=60_000, codec=codec)
        for i in range(max_blocks):
            x = rng.integers(1, 4000, (16, 32, 32), dtype=np.uint16)
            voxel = 50.0 if i % 4 else 400.0  # one in four has no counterpart in the training donors
            meta = {"asset": SLAB.format("MITU01", "20") if i == 5 else HELD, "voxel_um": [voxel] * 3, "origin_um": [0.0] * 3,
                    "geometry": ("plane", "slab")[i // 4 % 2], "thin_axis": "z", "dataset": "ls", "modality": "lightsheet",
                    "level": 0 if i % 4 else 3, "part": i, "key": [0, 0, 0, i], "origin_vox": [0, 0, 0],
                    "license": "spdx:CC-BY-4.0", "tissue_fraction": 0.9, "shape": list(x.shape)}
            w.add_read([(*encode_block(x, codec), meta)], None)
        w.close()

    def close(self):
        pass


def test_a_finished_run_is_scored_on_tissue_it_never_saw(tmp_path, monkeypatch, capsys):
    from anyzoom.train import loop
    monkeypatch.setattr(fill, "Filler", FakeFiller)
    write_pin(_pool(tmp_path, n=120), "a", data=DataConfig(geometries=GEOMS), crops=60, **QUIET)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path) + SOURCES)
    cfg = load_config(str(tmp_path / "c.yaml"))
    path = transfer.draw(cfg, None, blocks=40, crops=36, workers=1, log=lambda *a: None)
    crops = json.loads(path.read_text())["validation"]
    assert len(crops) == 36 and {c["meta"]["asset"] for c in crops} == {HELD}
    with pytest.raises(FileExistsError, match="same crops"):
        transfer.draw(cfg, None, blocks=40)
    # the blocks lie outside the pool, and a loader pointed at them by mistake uses none
    blocks = path.parents[1]
    assert tmp_path / "pool" not in blocks.parents
    loader = PoolBatches(blocks, cfg.data, cfg.model.modalities, 4)
    assert not any(loader.usable(c["meta"]["shape"], c["meta"]) for c in crops)

    assert loop.main(str(tmp_path / "c.yaml"), []) == 0
    rd = loop.run_dir(cfg)
    assert cli.main(["transfer", str(rd), "--device", "cpu"]) == 0
    assert "| lightsheet |" in capsys.readouterr().out
    got = json.loads((rd / "transfer.json").read_text())
    assert got["entries"] == {"000108-SChmi53": 36} and got["step"] == 8 and got["ratios"].keys() == {"0.5", "0.75"}
    r = got["ratios"]["0.75"]["lightsheet"]
    assert r["difference"] == pytest.approx(r["heldout"] - r["validation"]) and 0.2 < r["heldout"] < 3
    assert {c["voxel_um"] for c in r["cells"]} == {64.0} and r["crops_without_counterpart"] >= 5  # 50 um, to a factor of two
    assert r["crops_heldout"] + r["crops_without_counterpart"] == 36
    assert transfer.score(rd)["ratios"] == got["ratios"]


def test_only_cells_with_crops_of_both_are_compared():
    a, b, c = ("ls", "slab", 1), ("ls", "cube", 1), ("mri", "slab", 9)
    held = [(a, 1.0)] * 5 + [(b, 3.0)] * 10 + [(c, 9.0)] * 4 + [(("ls", "slab", 7), 50.0)] * 6
    known = [(a, 0.5)] * 90 + [(b, 2.0)] * 5 + [(c, 1.0)] * 9
    got = transfer.compare(held, known)
    assert got["ls"]["heldout"] == 2.0 and got["ls"]["validation"] == 1.25 and got["ls"]["difference"] == 0.75
    assert got["ls"]["crops_without_counterpart"] == 6 and [x["crops"] for x in got["ls"]["cells"]] == [[10, 5], [5, 90]]
    assert got["mri"]["difference"] is None and got["mri"]["crops_without_counterpart"] == 4
    row = transfer.table([{"run": "r", "ratios": {"0.75": got}}]).splitlines()
    assert row[2] == "| r | ls | 2.0000 | 1.2500 | 0.7500 | 15 and 95 |" and row[3].startswith("| r | mri |  |  |  |")
    assert transfer.cell({"modality": "x", "geometry": "g", "voxel_um": [7.2, 1.8, 1.8]}) == ("x", "g", 2)


def test_only_the_named_entries_are_selected():
    only = transfer.OnlyHeldOut(["000108-SChmi53"])
    names = [HELD, SLAB.format("MITU01", "156"), SLAB.format("MITU01", "20"), MRI]
    keep, _ = only.split([Asset(n[6:12], n[13:], "", "zarr", "", 1) for n in names])
    assert [a.name for a in keep] == [HELD]
    assert [only.region_of({"asset": n}) is not None for n in names] == [True, False, False, False]
    with pytest.raises(ValueError, match="nothing"):
        transfer.OnlyHeldOut(["nothing"])
    cfg = load_config(["configs/pilot.yaml", "configs/transfer.yaml"])
    assert [d.name for d in cfg.sources.datasets] == ["dandi-000108", "linc-001278-hipct"]
    assert all(d.modality in cfg.model.modalities for d in cfg.sources.datasets)
    assert (fill.dataset_probs([fill.SourceSet(d.name, d.modality, 1.0, [Asset("", str(n), "", "zarr", "", n)], "", d)
                                for d, n in zip(cfg.sources.datasets, (100, 1))], cfg.pool.dataset_power, 0.1) == 0.5).all()


def test_training_blocks_are_scored_against_the_validation(tmp_path, capsys):
    from anyzoom.train import loop
    from anyzoom.validation import set_aside
    write_pin(_pool(tmp_path, n=240), "a", data=DataConfig(geometries=GEOMS), crops=60, **QUIET)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    assert loop.main(str(tmp_path / "c.yaml"), []) == 0
    rd = loop.run_dir(load_config(str(tmp_path / "c.yaml")))
    seen, losses = [], transfer._losses

    def noted(cfg, model, device, root, crops, *a, **k):
        seen.append(crops)
        return losses(cfg, model, device, root, crops, *a, **k)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(transfer, "_losses", noted)
        for _ in range(2):
            assert cli.main(["overfit", str(rd), "--crops", "50", "--device", "cpu"]) == 0
    assert "| Training |" in capsys.readouterr().out
    training, known, again, _ = seen
    assert len(training) == 50 and not any(set_aside(c["meta"]) for c in training) and all(set_aside(c["meta"]) for c in known)
    assert training == again
    a, b = (json.loads(x) for x in (rd / "overfit.jsonl").read_text().splitlines())
    assert a == b and a["samples"] == 64
    r = a["ratios"]["0.75"]["lightsheet"]
    assert r["difference"] == pytest.approx(r["training"] - r["validation"]) and r["crops_training"] > 0
