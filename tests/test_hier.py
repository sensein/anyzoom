"""The small hierarchical transformer (issue 18)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_packing import CONFIG
from test_resenc import CROPS, _group, _visible
from test_train import SMOKE, _pool

from anyzoom.config import load_config
from anyzoom.model import build_encoder, build_model
from anyzoom.model.hier import HierDecoder, HierEncoder, pooled, rank
from anyzoom.train import loop

SMALL = ([8, 16, 24], [1, 1, 1])


def _params(m):
    return sum(p.numel() for p in m.parameters())


def test_size_and_input_range():
    cfg = load_config("configs/pilot.yaml", overrides=["model.name=hier"])
    enc = build_encoder(cfg.model, []).eval()
    assert _params(enc) + _params(HierDecoder()) < 10e6 and len(enc.stages) == 5
    for g in cfg.data.geometries:
        for voxel in (0.34, 1600.0):
            x = {**_group(g.crop, g.patch, b=1), "spacing_um": torch.full((1, 3), voxel)}
            with torch.no_grad():
                out = enc.features(x)
            for m, spacing in out:
                assert torch.isfinite(m).all()
                assert torch.allclose(spacing * torch.tensor(m.shape[2:]), voxel * torch.tensor(g.crop, dtype=torch.float32))


@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("crop,patch", CROPS)
def test_hidden_voxels_have_no_influence(crop, patch, ranked):
    torch.manual_seed(0)
    enc = HierEncoder(*SMALL, rank_input=ranked).eval()
    g = _group(crop, patch)
    v = _visible(g)
    other = {**g, "image": torch.where(v > 0, g["image"], torch.rand_like(g["image"]) * 100 - 50)}
    a, b = enc(g, v), enc(other, v)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.allclose(a[-1], enc({**g, "image": 1 - g["image"]}, v)[-1], atol=1e-4)
    assert HierDecoder(SMALL[0], 8)(a, g, v).shape == g["image"].shape


def test_voxel_size_and_position_matter():
    torch.manual_seed(0)
    enc = HierEncoder(*SMALL, conditioning=False).eval()
    g = _group(*CROPS[1])
    a = enc(g)[-1]
    assert not torch.allclose(a, enc({**g, "spacing_um": g["spacing_um"] * 3})[-1], atol=1e-4)  # through the positions
    enc = HierEncoder(*SMALL).eval()
    assert not torch.allclose(enc(g)[-1], enc({**g, "level": g["level"] + 3})[-1], atol=1e-5)  # through the global token


def test_means_over_blocks():
    x = torch.rand(2, 3, 4, 8, 8)
    assert torch.allclose(pooled(x, (2, 4, 1)), torch.nn.functional.avg_pool3d(x, (2, 4, 1)))


def test_rank_ignores_increasing_maps_and_hidden_voxels():
    x = torch.randint(0, 2000, (2, 1, 8, 24, 24)).float()
    u = rank(x)
    assert torch.equal(u, rank(torch.log1p(x) * 9 - 4)) and 0 <= u.min() < 0.01 and 0.99 < u.max() <= 1
    flat = x.flatten(1)
    greater = torch.heaviside(flat[:, :, None] - flat[:, None, ::2], torch.tensor(0.5))
    assert torch.allclose(u.flatten(1), greater.mean(2), atol=1e-6)  # by its definition
    v = (torch.rand_like(x) > 0.5).float()
    half = rank(x, v)
    assert torch.equal(half * v, rank(torch.where(v > 0, x, x + 9), v) * v)
    assert torch.equal(rank(torch.full((1, 1, 2, 4, 4), 3.0)), torch.full((1, 1, 2, 4, 4), 0.5))


def test_every_parameter_is_trained():
    torch.manual_seed(0)
    cfg = load_config(overrides=["model.name=hier", "model.channels=[8,16,24]", "model.blocks=[1,1,1]"]).model
    model = build_model(cfg, [])
    loss, info = model([_group(c, p, seed=i) for i, (c, p) in enumerate(CROPS)])
    loss.backward()
    assert torch.isfinite(loss) and 0.2 * info["tokens"] < info["visible"] < 0.3 * info["tokens"]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_train_stop_resume_done(tmp_path):
    _pool(tmp_path)
    text = SMOKE.replace("model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}}",
                         "model: {{name: hier, channels: [8, 16], blocks: [1, 1]}}")
    assert "hier" in text
    cfg = tmp_path / "c.yaml"
    cfg.write_text(text.format(root=tmp_path, samples=24))
    rd = loop.run_dir(loop.load_config(str(cfg)))
    rd.mkdir(parents=True)
    (rd / "STOP").touch()
    assert loop.main(str(cfg), []) == loop.EXIT_REQUEUE
    assert loop.main(str(cfg), []) == 0
    assert [json.loads(x)["resumed_step"] for x in (rd / "starts.jsonl").read_text().splitlines()] == [0, 1]


def test_packed_batches_train(tmp_path):
    from test_context import _pool as mixed_pool
    mixed_pool(tmp_path)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    over = ["model.name=hier", "model.channels=[8,16,24]", "model.blocks=[1,1,1]", "model.rank_input=true"]
    assert loop.main(str(tmp_path / "c.yaml"), over) == 0
    log = (loop.run_dir(loop.load_config(str(tmp_path / "c.yaml"), over)) / "metrics.jsonl").read_text().splitlines()
    assert all(np.isfinite(json.loads(r)["loss"]) for r in log)
