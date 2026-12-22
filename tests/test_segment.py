"""Labels of a whole volume from overlapping crops (issue 33)."""

import json
import os
from dataclasses import asdict

import numpy as np
import pytest
import zarr

torch = pytest.importorskip("torch")

from anyzoom import finetune as ft
from anyzoom import segment as sg
from anyzoom.config import load_config
from anyzoom.convert import write_ome_zarr
from anyzoom.evalsets import load_sets
from anyzoom.model import build_encoder
from anyzoom.ontology import Class, Ontology
from anyzoom.sources.ngff import read_pyramid

ONT = Ontology([Class("cortex", "UBERON:1", "cortex", (100, 1000), "t"),
                Class("layer", "UBERON:2", "a layer", (60, 300), "t", "cortex"),
                Class("cell", "CL:1", "a cell", (8, 12), "t", countable=True)])


class Bright(torch.nn.Module):
    """Cortex where the image is brighter than 0.3, the layer where it is brighter than 0.505, and a density that states the
    mean of each patch."""

    def __init__(self):
        super().__init__()
        self.crops = 0

    def forward(self, g):
        x = g["image"][:, 0]
        self.crops += len(x)
        p = g["patch"]
        lit = torch.where(x > 0.3, 6.0, -6.0)
        m = x.unfold(1, p[0], p[0]).unfold(2, p[1], p[1]).unfold(3, p[2], p[2]).mean((-1, -2, -3))
        return {"mask": torch.stack([lit, torch.where(x > 0.505, 6.0, -6.0), lit], 1),
                "density": torch.log1p(m)[:, None].repeat(1, 3, 1, 1, 1)}


@pytest.fixture
def plain(monkeypatch):
    """The image as it is, because the display stretches each crop by itself."""
    def show(crops, voxel_um, patch, *_, **__):
        return {"image": torch.from_numpy(np.stack(crops).astype(np.float32))[:, None] / 1000, "patch": list(patch)}
    monkeypatch.setattr(ft, "plain_input", show)


@pytest.fixture
def source(tmp_path):
    rng = np.random.default_rng(0)
    v = rng.integers(90, 110, (40, 300, 90)).astype(np.uint16)
    v[8:24, 40:280, 10:60] += 400
    v[:, :, 80:] = 0  # no data
    write_ome_zarr(tmp_path / "image", v, [10.0, 20.0, 20.0], [5.0, 7.0, 9.0])
    return v, sg.open_source(str(tmp_path / "image"), None)


def _job(source, thin="z", crop=(16, 32, 32), patch=(4, 8, 8), **kw):
    cfg = load_config()
    return sg.Labeler(Bright(), cfg, ft.Plan(crop=crop, patch=patch), ONT, "lightsheet", source, 0, "cpu", thin, **kw)


@pytest.mark.parametrize("thin", ["z", "x"])
def test_a_volume_is_labeled_in_place(source, plain, tmp_path, thin):
    v, src = source
    job = _job(src, thin)
    assert job.shown == {"cortex": "outline", "layer": "outline", "cell": "density"} and len(job.blocks()) == 2
    out = tmp_path / "labels"
    assert sg.segment(job, out, {"source": "s"}, log=lambda *_: None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["image", "labels"]
    g = zarr.open_group(str(out), mode="r")
    y = g["0"][:]
    assert y.shape == v.shape and set(np.unique(y)) <= {0, 1, 2} and (y[v == 0] == 0).all()
    crossing = [256 - 8, 256 + 8]  # around the border of two blocks
    assert ((y > 0) == (v > 300)).all() and (y == 2)[v > 508].mean() > 0.9 and (y[:, slice(*crossing)] > 0).any()
    a, b = read_pyramid(g, "l"), src.pyramid
    assert np.allclose(a.levels[0].translation_um, b.levels[0].translation_um) and a.levels[0].voxel_um == b.levels[0].voxel_um
    label = g.attrs["ome"]["image-label"]["properties"][1]
    assert (label["label-value"], label["class"], label["ontology"], label["parent"]) == (2, "layer", "UBERON:2", "cortex")
    for i in range(1, len(a.levels)):  # coarser levels hold labels of the finer one, at the same corner
        steps = [round(p / q) for p, q in zip(a.levels[i].voxel_um, a.levels[i - 1].voxel_um)]
        assert np.array_equal(g[str(i)][:], g[str(i - 1)][:][tuple(slice(None, None, s) for s in steps)])
    d = g["density/cell/0"][:]
    native = (4, 8, 8) if thin == "z" else (8, 8, 4)
    assert d.shape == tuple(-(-n // p) for n, p in zip(v.shape, native)) and d.max() <= 1
    want = np.pad(v, [(0, -n % p) for n, p in zip(v.shape, native)]) / 1000
    want = want.reshape(d.shape[0], native[0], d.shape[1], native[1], d.shape[2], native[2]).mean((1, 3, 5))
    assert np.allclose(d, want, atol=1e-5)
    assert g.attrs["anyzoom"]["shown"] == job.shown and g.attrs["anyzoom"]["source"] == "s"


def test_tasks_share_a_volume_and_a_stopped_job_goes_on(source, tmp_path):
    v, src = source
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    assert sg.segment(_job(src), whole, {}, log=lambda *_: None)
    assert not sg.segment(_job(src), parts, {}, 1, 2, log=lambda *_: None) and not parts.exists()
    again = _job(src)
    assert not sg.segment(again, parts, {}, 1, 2, log=lambda *_: None) and again.model.crops == 0  # nothing left to do
    with pytest.raises(ValueError, match="another job"):
        sg.segment(_job(src), parts, {"source": "other"}, log=lambda *_: None)
    stopped = tmp_path / ".parts.done" / "finishing"
    stopped.mkdir()
    assert not sg.segment(_job(src), parts, {}, 0, 2, log=lambda *_: None)
    os.utime(stopped, (0, 0))
    assert sg.segment(_job(src), parts, {}, 0, 2, log=lambda *_: None)
    a, b = (zarr.open_group(str(p), mode="r") for p in (whole, parts))
    assert np.array_equal(a["0"][:], b["0"][:]) and np.array_equal(a["density/cell/0"][:], b["density/cell/0"][:])


def test_a_box_of_a_level(source, tmp_path):
    _, src = source
    job = _job(src, box=([4, 36, 0], [30, 100, 70]))
    assert job.shape == [26, 64, 70] and job.origin.tolist() == [45.0, 727.0, 9.0]
    assert sg.segment(job, tmp_path / "part", {}, log=lambda *_: None)
    assert zarr.open_group(str(tmp_path / "part"), mode="r")["0"].shape == (26, 64, 70)
    with pytest.raises(ValueError, match="has the shape"):
        _job(src, box=([0, 0, 0], [41, 10, 10]))


def test_crops_cover_every_voxel():
    for n in (5, 16, 17, 40, 300, 301):
        for crop, stride, patch in ((16, 12, 4), (32, 24, 8), (8, 8, 8)):
            s = sg.starts(n, crop, stride, patch)
            assert s[0] == 0 and s[-1] + crop >= n and all(a % patch == 0 for a in s) and max(np.diff(s), default=0) <= stride
    w = sg.window((1, 8, 16))
    assert w.shape == (1, 8, 16) and w.max() <= 1 and w.min() > 0 and w[0, 4, 8] > 0.9


def test_a_trained_decoder_is_restored_and_used(tmp_path, source):
    """From the files of `anyzoom finetune --keep-weights` to a label image."""
    _, src = source
    cfg = load_config(overrides=["model.dim=48", "model.depth=2", "model.heads=2"])
    encoder = build_encoder(cfg.model, [g.patch for g in cfg.data.geometries])
    s = load_sets()["subcortical_nuclei"]
    plan = ft.Plan(crop=(16, 16, 16), patch=(8, 8, 8))
    torch.save({"encoder": encoder.state_dict(), "config": asdict(cfg)}, tmp_path / "encoder.pt")
    g = ft.plain_input([np.ones(plan.crop, np.float32)], [50.0] * 3, plan.patch, cfg.model.modalities.index(s.modality), "cpu")
    model = ft.build(encoder, cfg, plan, len(s.ontology), True, 3, g)
    run = {"set": s.id, "plan": asdict(plan), "voxel_um": [50.0] * 3, "train_donors": ["a"], "test_donor": "b",
           "test": {"mean_dice": 0.5, "acquisitions": [{"classes": {n: {"dice": None if i else 0.5} for i, n in
                                                                    enumerate(s.names[1:])}}]}}
    ft.write_run(tmp_path, "run", run, [], model)
    back, cfg2, plan2, ontology, r = ft.restore(tmp_path / "run.pt", tmp_path / "encoder.pt", "cpu")
    assert plan2 == plan and ontology.names == s.names[1:] and r["modality"] == s.modality
    assert torch.equal(back(g)["mask"], model.eval()(g)["mask"])
    record = sg.record_of(tmp_path / "run.pt", tmp_path / "encoder.pt", r, "image", {"commit": "c"})
    assert len(record["encoder_sha256"]) == 64 and json.dumps(record)
    assert sg.scored(r, [20.0] * 3) == [] and sg.scored(r, [40.0, 60.0, 50.0]) == ontology.names[:1]
    box = ([0, 0, 0], [16, 32, 32])
    with pytest.raises(ValueError, match="none of the classes"):
        sg.segment(sg.Labeler(back, cfg2, plan2, ontology, r["modality"], src, 0, "cpu", box=box), tmp_path / "l", record)
    job = sg.Labeler(back, cfg2, plan2, ontology, r["modality"], src, 0, "cpu", box=box, labeled=ontology.names[:1])
    assert sg.segment(job, tmp_path / "l", record, log=lambda *_: None)
    assert set(np.unique(zarr.open_group(str(tmp_path / "l"), mode="r")["0"][:])) <= {0, 1}
