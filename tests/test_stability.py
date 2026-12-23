"""Options against a modulation that grows without bound: normalized conditioning, limited modulation, normalized queries and
keys, and what a run logs about them (issue 26)."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_packing import _groups
from test_train import SMOKE, _pool

from anyzoom.config import ModelConfig, load_config
from anyzoom.model.build import build_encoder
from anyzoom.model.mae import MAE
from anyzoom.model.vit import COND_RMS, Block, PhysicalRoPE, compile_blocks, recompute_blocks
from anyzoom.train import checkpoint, loop
from anyzoom.train.card import model_card

ON = {"cond_norm": True, "mod_limit": 3.0, "qk_norm": True}
FLAGS = [f"model.{k}={str(v).lower()}" for k, v in ON.items()]
PILOT = ["configs/pilot.yaml", "configs/pilot1_vits_mae.yaml"]


def _encoder(size=0.1, name="vit", **kw):
    """`size`: standard deviation of the weights that start at zero."""
    torch.manual_seed(0)
    enc = build_encoder(ModelConfig(name=name, dim=48, depth=3, heads=2, patch_embed="shared", pack_tokens=64, **kw), [])
    for p in (enc.ada.weight, enc.embed.size, *(b.ada_bias for b in enc.blocks)):
        p.data += size * torch.randn_like(p)
    return enc


def _loss(enc):
    torch.manual_seed(1)
    model = MAE(enc, [], 32, 1)
    torch.manual_seed(2)
    loss, _ = model(_groups(np.random.default_rng(0)))
    loss.backward()
    return loss, torch.cat([p.grad.flatten() for p in enc.parameters() if p.grad is not None])


# ----- nothing changes with all options off

def test_the_identity_of_the_pilot_run_is_unchanged():
    assert load_config(PILOT).hash() == "c3c72a03d1332dbd276a22d9341dba57fd0b4e1ef2580dc1b04c8bb9ec80d966"
    assert load_config(PILOT, ["train.keep_every=1000000"]).hash() == load_config(PILOT).hash()
    hashes = {load_config(PILOT, [f]).hash() for f in (*FLAGS, "train.clip_grad=0.5", "train.seed=0")}
    assert len(hashes) == 5


def test_weights_and_outputs_are_those_from_before_the_options():
    """Numbers of commit e0802d7."""
    enc = _encoder()
    loss, grad = _loss(enc)
    assert not [n for n in enc.state_dict() if "q_norm" in n or "k_norm" in n]
    assert len(enc.state_dict()) == 43
    assert sum(float(p.detach().double().abs().sum()) for p in enc.parameters()) == pytest.approx(10490.684468, rel=1e-6)
    assert float(loss.detach()) == pytest.approx(1.16813719, rel=1e-5)
    assert float(grad.norm()) == pytest.approx(0.0406981, rel=1e-4)


def test_the_test_config_differs_from_the_pilot_in_the_options_only():
    a, b = load_config(PILOT).to_dict(), load_config([PILOT[0], "configs/pilot1_vits_mae_stable.yaml"]).to_dict()
    assert {k: b["model"].pop(k) for k in ON} == ON and b["run"].pop("name") != a["run"].pop("name")
    for k in ON:
        del a["model"][k]
    assert a == b


# ----- the limit

def test_the_limit_is_never_passed_and_keeps_gradients_finite():
    blk = Block(8, 2, PhysicalRoPE(4, 1.0, 10.0), True, mod_limit=3.0)
    x = torch.tensor([0.0, 0.1, 0.5, 1.5, 2.6, 30.0, 100.0, 1e6]).repeat(6)[None].requires_grad_()
    y = torch.cat(blk.modulation(x), -1)
    y.sum().backward()
    assert y.abs().max() <= 3 and torch.isfinite(x.grad).all() and (x.grad >= 0).all()
    assert torch.allclose(x.grad[0, :5], 1 - torch.tanh(x[0, :5] / 3) ** 2)
    off = (y - x)[0].abs()
    # below 0.5 almost the value itself; 1.5 becomes 1.386, 7.6 % less; 2.6 becomes 2.10
    assert off[:3].max() < 0.005 and float(off[3]) == pytest.approx(0.1137, abs=1e-4)
    assert float(y[0, 4]) == pytest.approx(2.10, abs=0.01)
    with torch.no_grad():
        blk.ada_bias.fill_(50.0)  # the offset of the block is inside the limit
    assert max(float(m.abs().max()) for m in blk.modulation(torch.zeros(1, 48))) <= 3


def _seen(enc, monkeypatch):
    """Every shift, scale and gate that a block uses from now on."""
    seen, real = [], Block.modulation
    monkeypatch.setattr(Block, "modulation", lambda self, mod: seen.append(real(self, mod)) or seen[-1])
    return seen


@pytest.mark.parametrize("name", ["vit", "primus_m"])
@pytest.mark.parametrize("way", ["groups", "mask", "alone", "recompute"])
def test_every_way_through_the_blocks_uses_the_limit(way, name, monkeypatch):
    enc = _encoder(size=20.0, name=name, attention="mask" if way == "mask" else "groups", **ON)
    seen = _seen(enc, monkeypatch)
    if way == "recompute":
        recompute_blocks(enc)
    if way == "alone":
        g = _groups(np.random.default_rng(0))[1]
        enc(g["image"], g["spacing_um"], g["level"], g["modality"], g["patch"])[0].sum().backward()
        grad = torch.cat([p.grad.flatten() for p in enc.parameters() if p.grad is not None])
    else:
        _, grad = _loss(enc)
    assert len(seen) == 3 * (2 if way == "recompute" else 1) and torch.isfinite(grad).all()
    largest = max(float(m.detach().abs().max()) for ms in seen for m in ms)
    assert 2.99 < largest <= 3


def test_all_ways_agree_with_the_options():
    """The two ways to pack a batch, and the compiled blocks, whose two halves use the modulation on their own."""
    results = [_loss(_encoder(size=2.0, **ON)), _loss(_encoder(size=2.0, attention="mask", **ON)),
               _loss(compile_blocks(_encoder(size=2.0, **ON)))]
    for loss, grad in results[1:]:
        assert torch.allclose(loss, results[0][0], atol=1e-5) and torch.allclose(grad, results[0][1], atol=1e-4, rtol=1e-3)
    assert not torch.allclose(results[0][0], _loss(_encoder(size=2.0))[0], atol=1e-3)


# ----- normalized conditioning, queries and keys

def test_the_norm_keeps_the_usual_size_of_the_conditioning_vector():
    """A larger input would make the modulation layer learn faster, the opposite of what the option is for."""
    for size in ("vit_s", "vit_b"):
        torch.manual_seed(0)
        enc = build_encoder(ModelConfig(size=size, depth=1, patch_embed="shared"), []).eval()
        c = enc.shared_modulation(_groups(np.random.default_rng(0)))[0]
        assert float(c.detach().pow(2).mean().sqrt()) == pytest.approx(COND_RMS, rel=0.15)


def test_the_modulation_does_not_grow_with_the_conditioning_vector():
    groups = _groups(np.random.default_rng(0))[:1]
    for on in (False, True):
        enc = _encoder(cond_norm=on).eval()
        before = enc.conditions(groups)[0]
        c = enc.shared_modulation(groups)[0]
        with torch.no_grad():  # the last layer of the conditioning is linear, and SiLU of a large value is that value or 0
            enc.cond.out[1].weight *= 1000
            enc.cond.out[1].bias *= 1000
        grown = enc.shared_modulation(groups)[0].norm() / c.norm()
        assert grown > 500 and (enc.conditions(groups)[0].norm() / before.norm() < 2) == on


def test_attention_logits_do_not_depend_on_the_length_of_queries_and_keys(monkeypatch):
    import torch.nn.functional as F
    seen, real = [], F.scaled_dot_product_attention
    monkeypatch.setattr(F, "scaled_dot_product_attention", lambda q, k, v, **kw: seen.append((q, k)) or real(q, k, v, **kw))
    enc = _encoder(size=0.0, qk_norm=True).eval()
    x, pos = torch.randn(2, 9, 48), torch.rand(2, 9, 3) * 1000
    mod = [torch.zeros(2, 6 * 48)]
    enc.forward_tokens([x], [pos], mod)
    with torch.no_grad():
        enc.blocks[0].attn.qkv.weight[: 2 * 48] *= 1000  # queries and keys
    enc.forward_tokens([x], [pos], mod)
    (q, k), (q2, k2) = seen[0], seen[3]
    assert q.shape == (2, 2, 9, 24)  # per head
    assert torch.allclose(q.norm(dim=-1), torch.tensor(24**0.5), rtol=1e-3)  # also after the rotation
    assert torch.allclose(q, q2, atol=1e-2) and torch.allclose(k, k2, atol=1e-2)


def test_options_are_refused_where_they_have_no_meaning():
    for wrong, match in ((["model.name=hier", "model.mod_limit=3"], "vit and primus_m"),
                         (["model.name=resenc_l", "model.cond_norm=true"], "vit and primus_m"),
                         (["model.name=primus_m", "model.init=x", "model.init_file=y", "model.mod_limit=3"], "published network"),
                         (["model.mod_limit=-1"], "negative"), (["train.clip_grad=0"], "clip_grad")):
        with pytest.raises(ValueError, match=match):
            load_config(overrides=wrong)


# ----- the log of a run

def test_sizes_are_those_of_the_blocks(monkeypatch):
    enc = _encoder(mod_limit=0.0).eval()  # no instrument is hidden
    model = MAE(enc, [], 32, 1)
    groups, seen = _groups(np.random.default_rng(0)), _seen(enc, monkeypatch)
    model(groups)[0].backward()
    found = loop.sizes(model, groups)
    for i, k in enumerate(("mod_shift", "mod_scale", "mod_gate")):
        assert found[k] == pytest.approx(max(float(m[j].abs().max()) for m in seen for j in (i, i + 3)), rel=1e-5)
    for k, part in (("ada", enc.ada), ("cond", enc.cond), ("embed", enc.embed), ("block0", enc.blocks[0])):
        want = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in part.parameters() if p.grad is not None))
        assert found[f"grad_norm_{k}"] == pytest.approx(want, rel=1e-5) and want > 0
    assert found["cond_length"] > 0


def test_alarm_after_three_high_rows_until_it_is_over(tmp_path):
    a = loop.GradAlarm()
    usual = [0.06, 0.05, 0.07] * 5
    assert not any(a(g) for g in [*usual, 5.0, 5.0, 0.06, 5.0, 5.0])  # two in a row are not enough
    assert [a(g) for g in (5.0, float("nan"), 40.0, 0.06, 0.06)] == [True, True, True, False, False]
    rows = [{"step": i, "samples": 10 * i, "grad_norm": g} for i, g in enumerate([*usual, 5.0, 5.0, 5.0, 0.06])]
    (tmp_path / "m").write_text("\n".join(map(json.dumps, rows)) + '\n{"step": 19, "sam')  # killed while it wrote
    b = loop.GradAlarm()
    b.replay(tmp_path / "m", step=16, after=0)
    assert len(b.usual) == 14 and b.high == 2 and b(5.0)


@pytest.mark.parametrize("compiled", ["false", "true"])
def test_a_run_with_the_options(tmp_path, monkeypatch, capsys, compiled):
    _pool(tmp_path)
    (tmp_path / "c.yaml").write_text(SMOKE.format(root=tmp_path, samples=96))
    flags = [*FLAGS, "train.clip_grad=0.25", "train.keep_every=32", f"train.compile={compiled}"]
    clipped, real = [], torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, m: clipped.append(m) or real(p, m))
    monkeypatch.setattr(loop.GradAlarm, "TIMES", 1e-6)  # every value counts as high once there is a median
    monkeypatch.setattr(loop.GradAlarm, "LEAST", 1)
    cfg = load_config(tmp_path / "c.yaml", flags)
    assert loop.main(str(tmp_path / "c.yaml"), flags) == 0 and set(clipped) == {0.25}
    rd = loop.run_dir(cfg)
    rows = [json.loads(x) for x in (rd / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    assert all(np.isfinite(r[k]) for r in rows for k in ("mod_shift", "mod_scale", "mod_gate", "cond_length", "grad_norm_ada",
                                                         "grad_norm_cond", "grad_norm_embed", "grad_norm_block0"))
    assert [r["grad_alarm"] for r in rows] == [False] * 3 + [True] * 9 and capsys.readouterr().out.count("ALARM") == 1
    assert [p.stem for p in checkpoint.checkpoints(rd)] == ["ckpt-00000008", "ckpt-00000016", "ckpt-00000023", "ckpt-00000024"]
    record = json.loads((rd / "run.json").read_text())
    assert record["stability"] == {**ON, "clip_grad": 0.25}
    card = (rd / "MODEL_CARD.md").read_text()
    for line in ("vector normalized: yes", "gate: 3.0", "keys normalized: yes", "clipped at: 0.25"):
        assert line in card
    off = model_card(load_config(tmp_path / "c.yaml"), record, 1)
    assert "vector normalized: no" in off and "gate: none" in off


def test_compiled_code_is_right_with_the_instructions_of_other_processors():
    """With AVX2 and new memory filled with a pattern, vectorized code of PyTorch 2.16 read outside its arrays (#112)."""
    code = """
import torch
from anyzoom.model import vit
torch.manual_seed(0)
rope = vit.PhysicalRoPE(24, 1.0, 1000.0)
blk = vit.Block(48, 2, rope, True)
mod, ang = torch.randn(37, 288) / 10, rope.angles(torch.rand(37, 3) * 100)
x = torch.randn(37, 48)
results = []
for f in (vit._before, vit.compiled(vit._before)):
    y = x.clone().requires_grad_()
    out = torch.cat([v.flatten() for v in f(blk, y, *ang, mod)])
    out.sum().backward()
    results.append(torch.cat([out.detach(), y.grad.flatten()]))
assert torch.allclose(*results, atol=1e-4), (results[0] - results[1]).abs().max()
"""
    import os
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "ATEN_CPU_CAPABILITY": "avx2", "MALLOC_PERTURB_": "85"})
    assert done.returncode == 0, done.stderr[-2000:]
