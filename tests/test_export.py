"""ONNX export of the encoders and parity with PyTorch (issue 20)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
for name in ("onnx", "onnxscript", "onnxruntime"):
    pytest.importorskip(name)

from test_context import _pool

from anyzoom.cli import main
from anyzoom.config import load_config
from anyzoom.export import check, export, pool_crops, run_graph
from anyzoom.model import build_encoder, load_encoder

BASE = ["configs/pilot.yaml", "configs/smoke_model.yaml"]
STABLE = ["model.cond_norm=true", "model.mod_limit=3", "model.qk_norm=true"]
MODELS = {"vit": ["model.dim=48", "model.depth=2", "model.heads=1"],
          "vit with the options for stable training": ["model.dim=48", "model.depth=2", "model.heads=1", *STABLE],
          "hier": ["model.name=hier", "model.channels=[16,32]", "model.blocks=[1,1]", "model.rank_input=true"],
          "resenc_l": ["model.name=resenc_l", "model.channels=[4,8]", "model.blocks=[1,1]"]}


def _encoder(cfg):
    torch.manual_seed(0)
    e = build_encoder(cfg.model, [g.patch for g in cfg.data.geometries])
    for p in e.parameters():  # no weight is left at zero, so that every table matters
        if not p.any():
            torch.nn.init.normal_(p, std=0.05)
    return e


@pytest.mark.parametrize("model", list(MODELS))
def test_graphs_agree_with_pytorch(model, tmp_path, monkeypatch):
    _pool(tmp_path)
    monkeypatch.setenv("ANYZOOM_ROOT", str(tmp_path))
    cfg = load_config(BASE, MODELS[model] + ["data.geometries=[{name: plane, weight: 1, crop: [1, 32, 32], patch: [1, 8, 8]}, "
                                             "{name: slab, weight: 1, crop: [8, 32, 32], patch: [4, 8, 8]}]"])
    enc = _encoder(cfg)
    m = export(enc, cfg, tmp_path / "out", tokens=64, log=lambda _: None)  # raises when a graph in fp32 is off by 1e-3
    stable = "stable" in model
    assert (m["cond_norm"], m["mod_limit"], m["qk_norm"]) == ((True, 3, True) if stable else (False, 0, False))
    assert m == json.loads((tmp_path / "out" / "manifest.json").read_text())
    nets = [g for g in m["graphs"] if g["kind"] == "network"]
    assert len(nets) == 4 and all(g["difference"] < (1e-3 if g["precision"] == "fp32" else 0.05) for g in nets)
    assert all(("Tanh" in g["operators"]) == stable for g in nets)
    assert not {"Einsum", "ScatterND", "Loop", "If"} & {op for g in nets for op in g["operators"]}
    crops = pool_crops(cfg, 2)
    assert len(crops) == 4
    rows = check(enc, m, tmp_path / "out", crops)  # other voxel sizes, intensities and token counts than in the test case
    assert len(rows) == 8 and all(r["difference"] < 1e-3 for r in rows if "fp32" in r["file"])


def test_token_count_is_free(tmp_path):
    cfg = load_config(BASE, MODELS["vit"])
    enc = _encoder(cfg)
    m = export(enc, cfg, tmp_path, ["fp32"], tokens=64, log=lambda _: None)
    net = next(g for g in m["graphs"] if g["case"] == "4x8x8")
    for n in (7, 300):
        cos, sin = enc.rope.angles(torch.rand(1, n, 3) * 1000)
        feeds = {"patches": np.random.rand(1, n, 256).astype(np.float32), "cos": cos.numpy(), "sin": sin.numpy(),
                 "modulation": np.zeros((1, 1, 6 * 48), np.float32)}
        assert run_graph(tmp_path / net["file"], feeds)[0].shape == (1, n, 48)


def test_command_with_a_saved_encoder(tmp_path):
    cfg = load_config(BASE, MODELS["hier"])
    enc = _encoder(cfg)
    torch.save({"encoder": enc.state_dict(), "config": cfg.to_dict(), "step": 1}, tmp_path / "encoder.pt")
    again, saved = load_encoder(tmp_path / "encoder.pt")
    assert saved.model == cfg.model and not again.training and not any(p.requires_grad for p in again.parameters())
    assert all(torch.equal(a, b) for a, b in zip(enc.state_dict().values(), again.state_dict().values()))
    args = ["export", "-c", "configs/pilot.yaml", "--encoder", str(tmp_path / "encoder.pt"), "--out", str(tmp_path / "out")]
    assert main([*args, "--precision", "fp16"]) == 0
    files = {p.name for p in (tmp_path / "out").glob("*.onnx")}
    assert files == {f"hier-{g}-{k}.onnx" for g in ("plane", "slab", "cube") for k in ("tables", "fp16")}
