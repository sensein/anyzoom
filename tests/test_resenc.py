"""The residual encoder U-Net as the control for the ViT (issue 17)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_packing import CONFIG
from test_train import SMOKE, _pool

from anyzoom.config import load_config
from anyzoom.model import build_encoder, build_model
from anyzoom.model.masked import make_mask, to_voxels
from anyzoom.model.resenc import MaskedNorm, ResDecoder, ResEncoder, stage_strides
from anyzoom.train import loop

SMALL = "model: {{name: resenc_l, channels: [4, 8, 12], blocks: [1, 2, 1]}}"
CROPS = [([1, 32, 32], [1, 8, 8]), ([16, 32, 32], [4, 8, 8]), ([24, 24, 24], [8, 8, 8]), ([8, 48, 48], [2, 8, 8])]


def _group(crop, patch, b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"image": torch.rand(b, 1, *crop, generator=g), "spacing_um": 1 + 50 * torch.rand(b, 3, generator=g),
            "level": torch.arange(b).float(), "modality": torch.arange(b), "patch": patch}


def _visible(g, seed=0):
    torch.manual_seed(seed)
    grid = [n // p for n, p in zip(g["image"].shape[2:], g["patch"])]
    keep = make_mask(len(g["level"]), grid, 0.75, "cpu")
    return to_voxels(torch.zeros(len(keep), int(np.prod(grid))).scatter_(1, keep, 1.0), grid, g["patch"])


def test_published_configuration():
    encoder, decoder = ResEncoder(conditioning=False), ResDecoder()
    n = sum(p.numel() for m in (encoder, decoder) for p in m.parameters()) - sum(p.numel() for p in decoder.fill)
    assert n == pytest.approx(102.35e6, rel=1e-3)
    assert encoder.channels == (32, 64, 128, 256, 320, 320) and [len(s) for s in encoder.stages] == [1, 3, 4, 6, 6, 6]
    assert stage_strides([128] * 3, [8, 8, 8], 6) == [(1, 1, 1)] + [(2, 2, 2)] * 5


def test_an_axis_is_pooled_when_its_voxels_are_not_the_largest():
    assert stage_strides([1, 256, 256], [1, 8, 8], 6) == [(1, 1, 1)] + [(1, 2, 2)] * 5
    assert stage_strides([16, 128, 128], [4, 8, 8], 6) == [(1, 1, 1), (1, 2, 2), (2, 2, 2), (2, 2, 2), (1, 2, 2), (1, 2, 2)]
    assert stage_strides([80] * 3, [8] * 3, 6)[-1] == (1, 1, 1)  # five voxels are left


@pytest.mark.parametrize("crop,patch", CROPS)
def test_hidden_voxels_have_no_influence(crop, patch):
    torch.manual_seed(0)
    enc = ResEncoder([4, 8, 12], [1, 2, 1]).eval()
    for m in enc.film:
        torch.nn.init.normal_(m.weight, std=0.1)
    g = _group(crop, patch)
    v = _visible(g)
    other = {**g, "image": torch.where(v > 0, g["image"], torch.rand_like(g["image"]) * 100)}
    a, b = enc(g, v), enc(other, v)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[-1], enc({**g, "image": g["image"] * (1 - v) + (1 - g["image"]) * v}, v)[-1])
    out = ResDecoder([4, 8, 12])(a, g, v)
    assert out.shape == g["image"].shape and torch.isfinite(out).all()


def test_masked_normalization_uses_visible_voxels():
    n = MaskedNorm(3)
    x, mask = torch.randn(2, 3, 4, 6, 6) * 5 + 2, (torch.rand(2, 1, 4, 6, 6) > 0.6).float()
    y = n(x, mask)
    for i in range(2):
        seen = y[i][:, mask[i, 0] > 0]
        assert torch.allclose(seen.mean(1), torch.zeros(3), atol=1e-5) and torch.allclose(seen.var(1, unbiased=False),
                                                                                         torch.ones(3), atol=1e-3)
    assert (y * (1 - mask) == 0).all()
    assert torch.allclose(n(x, torch.ones(2, 1, 4, 6, 6)), n(x), atol=1e-5)


def test_conditioning_starts_as_the_identity():
    torch.manual_seed(0)
    plain = ResEncoder([4, 8], [1, 1], conditioning=False)
    enc = ResEncoder([4, 8], [1, 1]).eval()
    enc.load_state_dict(plain.state_dict(), strict=False)
    g = _group(*CROPS[1])
    assert all(torch.equal(a, b) for a, b in zip(plain(g), enc(g)))
    torch.nn.init.normal_(enc.film[1].weight)
    assert not torch.allclose(enc(g)[1], enc({**g, "spacing_um": g["spacing_um"] * 4})[1], atol=1e-4)


@pytest.mark.parametrize("model,maps", [("model.size=vit_t", 1), ("model.name=resenc_l", 6)])
def test_every_encoder_returns_maps_with_their_voxel_size(model, maps):
    cfg = load_config(overrides=[model]).model
    g = _group(*CROPS[1])
    with torch.no_grad():
        out = build_encoder(cfg, [CROPS[1][1]]).eval().features(g)
    assert len(out) == maps
    for x, spacing in out:  # each map covers the crop
        assert torch.allclose(spacing * torch.tensor(x.shape[2:]), g["spacing_um"] * torch.tensor(CROPS[1][0]))


def test_loss_covers_hidden_patches_with_data():
    torch.manual_seed(0)
    cfg = load_config(overrides=["model.name=resenc_l", "model.channels=[4,8]", "model.blocks=[1,1]"]).model
    model = build_model(cfg, [])
    groups = [{**_group(c, p, seed=i), "has_data": torch.ones(2, int(np.prod([n // k for n, k in zip(c, p)])), dtype=bool)}
              for i, (c, p) in enumerate(CROPS)]
    loss, info = model(groups)
    loss.backward()
    assert torch.isfinite(loss) and 0.2 * info["tokens"] < info["visible"] < 0.3 * info["tokens"]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    groups[0]["has_data"][:] = False  # nothing to predict there
    assert torch.isfinite(model(groups)[0])


def test_context_crop_is_refused():
    with pytest.raises(ValueError, match="context_prob"):
        load_config(overrides=["model.name=resenc_l", "data.context_prob=0.5"])
    with pytest.raises(ValueError, match="model.name"):
        load_config(overrides=["model.name=unet"])


def test_train_stop_resume_done(tmp_path):
    _pool(tmp_path)
    text = SMOKE.replace("model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}}", SMALL)
    assert "resenc_l" in text
    cfg = tmp_path / "c.yaml"
    cfg.write_text(text.format(root=tmp_path, samples=24))
    rd = loop.run_dir(loop.load_config(str(cfg)))
    rd.mkdir(parents=True)
    (rd / "STOP").touch()
    assert loop.main(str(cfg), []) == loop.EXIT_REQUEUE
    assert loop.main(str(cfg), []) == 0
    assert [json.loads(x)["resumed_step"] for x in (rd / "starts.jsonl").read_text().splitlines()] == [0, 1]
    saved = torch.load(rd / "encoder.pt", weights_only=True)
    build_encoder(loop.load_config(str(cfg)).model, []).load_state_dict(saved["encoder"])


def test_packed_batches_train(tmp_path):
    from test_context import _pool as mixed_pool
    mixed_pool(tmp_path)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    over = ["model.name=resenc_l", "model.channels=[4,8,12]", "model.blocks=[1,1,1]"]
    assert loop.main(str(tmp_path / "c.yaml"), over) == 0
    log = (loop.run_dir(loop.load_config(str(tmp_path / "c.yaml"), over)) / "metrics.jsonl").read_text().splitlines()
    assert all(np.isfinite(json.loads(r)["loss"]) for r in log)
