"""The published models that serve as references (issue 25), with small random weights in place of the published files."""

import importlib.util
import json
import re

import pytest
import yaml

torch = pytest.importorskip("torch")

from test_finetune import PLAN, volumes  # noqa: F401

from anyzoom import finetune as ft
from anyzoom import init
from anyzoom.cli import main
from anyzoom.config import load_config
from anyzoom.model.build import build_model
from anyzoom.model.reference import PlaneEncoder, SwinUNETR
from anyzoom.pool.pins import file_sha256


def group(crop=(4, 32, 48), patch=(4, 8, 8), b=2):
    return {"image": torch.rand(b, 1, *crop), "spacing_um": torch.tensor([[40.0, 10.0, 10.0]] * b),
            "level": torch.zeros(b, dtype=torch.long), "modality": torch.zeros(b, dtype=torch.long), "patch": list(patch)}


def needs_monai():
    if importlib.util.find_spec("monai") is None:  # its import fails with torch 2.16 before `SwinUNETR` has prepared it
        pytest.skip("needs monai")


def small_dino():
    pytest.importorskip("transformers")
    torch.manual_seed(0)
    return PlaneEncoder(48, 4, 2, planes_at_once=3).eval()


@torch.no_grad()
def test_planes_are_read_one_by_one():
    enc, g = small_dino(), group()
    maps = enc.features(g)
    assert [tuple(m.shape) for m, _ in maps] == [(2, 48, 4, 4, 6)] * 4
    assert maps[0][1].tolist() == [[40.0, 80.0, 80.0]] * 2
    changed = {**g, "image": g["image"].clone()}
    changed["image"][1, 0, 2] = 0
    other = enc.features(changed)[-1][0]
    same = (other - maps[-1][0]).abs().amax((1, 3, 4)) < 1e-5
    assert same.tolist() == [[True] * 4, [True, True, False, True]]
    assert torch.allclose(enc.features(g, [4])[0][0], maps[-1][0])
    with pytest.raises(ValueError, match="whole patches"):
        enc.features(group((4, 30, 48)))


@torch.no_grad()
def test_dinov2_as_published():
    """The last map is what the model of `transformers` returns for the plane as a color image with its normalization."""
    enc, g = small_dino(), group((1, 56, 56), (1, 14, 14), 1)
    rgb = (g["image"][:, 0].expand(1, 3, 56, 56) - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) \
        / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    want = enc.net(rgb).last_hidden_state[:, 1:]
    got = enc.features(g)[-1][0].flatten(2).transpose(1, 2)
    assert torch.allclose(got, want, atol=1e-5)


@torch.no_grad()
def test_swin_unetr_maps():
    needs_monai()
    torch.manual_seed(0)
    enc, g = SwinUNETR(12).eval(), group((32, 32, 64), (8, 8, 8), 1)
    maps = enc.features(g)
    assert [m.shape[2] for m, _ in maps] == [32, 16, 8, 4, 2, 1] and maps[0][0].shape[3:] == (32, 64)
    assert [s[0, 1].item() / 10 for _, s in maps] == [1, 2, 4, 8, 16, 32]
    assert torch.equal(maps[0][0], enc.net(g["image"] - 0.5))  # the steps of MONAI's own forward
    with pytest.raises(ValueError, match="multiples of 32"):
        enc.features(group((16, 32, 32)))


def config(tmp_path, **model):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"model": model, "storage": {"root": str(tmp_path)}}))
    return load_config(tmp_path / "c.yaml")


@pytest.fixture
def dino_file(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    enc = small_dino()
    file = tmp_path / "model.safetensors"
    save_file({k: v.contiguous() for k, v in enc.net.state_dict().items()}, file)
    listed = tmp_path / "weights.yaml"
    listed.write_text(json.dumps({"dinov2-large": {**init.entry("dinov2-large"), "sha256": file_sha256(file)}}))
    monkeypatch.setattr(init, "_REPO", listed)
    return enc, file


def test_weights_of_a_file(tmp_path, dino_file):
    enc, file = dino_file
    cfg = config(tmp_path, name="dinov2_l", dim=48, depth=4, heads=2, init="dinov2-large", init_file=str(file))
    loaded = ft.fresh(cfg, seed=5).eval()
    g = group()
    with torch.no_grad():
        assert all(torch.equal(a, b) for (a, _), (b, _) in zip(loaded.features(g), enc.features(g)))
    assert loaded.started_from["license"] == "Apache-2.0" and loaded.started_from["sha256"] == file_sha256(file)
    state = enc.net.state_dict()
    # the published file has the names of transformers 4
    old = {re.sub(r"attention\.([qkv])_proj", lambda m: "attention.attention." + {"q": "query", "k": "key", "v": "value"}[m[1]],
                  k).replace("attention.o_proj", "attention.output.dense"): v for k, v in state.items()}
    assert "encoder.layer.0.attention.attention.query.weight" in old
    renamed = small_dino()
    torch.nn.init.zeros_(renamed.net.layernorm.weight)
    renamed.load(old)
    with torch.no_grad():
        assert torch.equal(renamed.features(g)[-1][0], enc.features(g)[-1][0])
    with pytest.raises(ValueError, match="does not fit"):
        small_dino().load({k: v for k, v in state.items() if "layer.1.norm1" not in k})
    with pytest.raises(ValueError, match="does not fit"):
        small_dino().load({**state, "encoder.extra.weight": torch.zeros(1)})


def test_through_the_harness(tmp_path, dino_file, volumes):  # noqa: F811
    needs_monai()
    from dataclasses import replace
    plan = replace(PLAN, crop=(32, 32, 64), steps=2, check_every=1, batch=1, validation_views=1, test_views=1)
    split = ft.donor_splits([v.case.specimen for v in volumes])[0]
    results = []
    for mode, model in (("frozen", dict(name="dinov2_l", dim=48, depth=4, heads=2, init="dinov2-large",
                                        init_file=str(dino_file[1]))),
                        ("full", dict(name="swin_unetr", dim=12)), ("full", dict(name="vit", dim=48, depth=1, heads=2))):
        (arm, make), = ft.arms_of(config(tmp_path, **model)).items()
        r, _, m = ft.run_one(volumes, arm, make, split, 1.0, 0, mode, plan, "cpu", log=lambda *a: None)
        assert any(p.requires_grad for p in m.encoder.parameters()) == (mode == "full")
        results.append(json.loads(json.dumps(r)))
    text = ft.report(results)
    for row in ("| dinov2_l (reference) | frozen |", "| swin_unetr (reference) | full |", "| scratch | full |"):
        assert row in text
    assert re.search(r"References, not candidates: `dinov2_l`: .*plane by plane along the first axis.*; `swin_unetr`", text)
    assert results[0]["init"]["repository"] == "facebook/dinov2-large" and results[1]["init"] is None


def test_what_is_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="published weights only"):
        config(tmp_path, name="dinov2_l")
    cfg = config(tmp_path, name="swin_unetr")
    with pytest.raises(ValueError, match="no pretraining"):
        build_model(cfg.model, [[8, 8, 8]])
    run = ["finetune", "-c", str(tmp_path / "c.yaml"), "--set", "subcortical_nuclei", "--out", str(tmp_path), "--fractions", "1",
           "--seeds", "0", "--list"]
    assert main(run) == 0
    names = capsys.readouterr().out.split()
    assert names and all("-swin_unetr-full-" in n for n in names)
    with pytest.raises(SystemExit, match="only"):
        main([*run, "--modes", "frozen"])
    init_only = config(tmp_path, name="primus_m", init="openmind-primus-m-mae", init_file="x")
    arms = ft.arms_of(init_only)
    assert list(arms) == ["openmind-primus-m-mae", "openmind-primus-m-mae-scratch"]
