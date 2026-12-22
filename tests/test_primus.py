import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_train import SMOKE, _pool

from anyzoom import init
from anyzoom.config import config_from_dict
from anyzoom.model.primus import PrimusEncoder, offset
from anyzoom.model.vit import patchify
from anyzoom.pool.pins import file_sha256
from anyzoom.train import loop

PATCHES = [[8, 8, 8], [4, 8, 8], [1, 8, 8]]
# A small Primus (width 48, two blocks, crop of 16 voxels) of dynamic_network_architectures 0.4.4 with random weights, a random
# image, and the features that its encoder returned.
REFERENCE = Path(__file__).parent / "data" / "primus_reference.npz"


@pytest.fixture(scope="module")
def reference():
    f = np.load(REFERENCE)
    return ({k[2:]: torch.from_numpy(f[k]).float() for k in f.files if k.startswith("w/")},
            torch.from_numpy(f["image"]), torch.from_numpy(f["features"]))


def small(**kw):
    torch.manual_seed(0)
    return PrimusEncoder(48, 2, 2, PATCHES, grid=2, n_modalities=3, **kw).eval()


def run(encoder, x, patch=(8, 8, 8), um=1000.0):
    n = len(x)
    with torch.no_grad():
        return encoder(x, torch.full((n, 3), um), torch.zeros(n), torch.zeros(n, dtype=torch.long), patch)[0]


@pytest.mark.parametrize("um", [1000.0, 2.5])
def test_features_of_the_published_code(reference, um):
    weights, image, features = reference
    enc = small()
    summary = init.load_primus(enc, weights)
    assert (run(enc, image, um=um) - features).abs().max() < 1e-4  # differs by 0.01 or more before loading
    assert summary["left_out"] and all(init.UNUSED.match(k) for k in summary["left_out"])
    assert all(init.OWN.match(k) for k in summary["new"])


def test_names_of_a_wrapped_model(reference):
    weights, image, features = reference
    enc = small()
    init.load_primus(enc, {"module._orig_mod." + k: v for k, v in weights.items()})
    assert (run(enc, image) - features).abs().max() < 1e-4


def test_intensities_are_mapped(reference):
    """An image in [0, 1] with the given mean and deviation gives what its z-scored version gave the checkpoint."""
    weights, image, features = reference
    enc = small()
    init.load_primus(enc, weights, mean=0.44, std=0.26)
    assert (run(enc, image * 0.26 + 0.44) - features).abs().max() < 1e-3


@pytest.mark.parametrize("patch", PATCHES)
@pytest.mark.parametrize("embed", ["per_shape", "shared"])
def test_other_patch_shapes_read_repeated_voxels(reference, patch, embed):
    enc = small(patch_embed=embed)
    init.load_primus(enc, reference[0], mean=0.44, std=0.26)
    x = torch.rand(2, 1, patch[0], 16, 16)
    full = x.repeat_interleave(8 // patch[0], 2)
    with torch.no_grad():
        few, many = (enc.embed(patchify(v, p)[0], tuple(p)) for v, p in ((x, patch), (full, [8, 8, 8])))
    if embed == "shared":  # a shared kernel adds an embedding of the patch size, which starts at zero or is new
        few, many = few - few.mean(1, keepdim=True), many - many.mean(1, keepdim=True)
    assert torch.allclose(few, many, atol=1e-4)


def test_unknown_and_missing_parts_are_refused(reference):
    weights = reference[0]
    with pytest.raises(ValueError, match="does not know"):
        init.load_primus(small(), {**weights, "eva.blocks.0.extra": torch.zeros(1)})
    with pytest.raises(ValueError, match="does not know"):
        init.load_primus(PrimusEncoder(48, 1, 2, PATCHES, grid=2), weights)
    with pytest.raises(ValueError, match="has no eva.blocks.1.norm1.bias"):
        init.load_primus(small(), {k: v for k, v in weights.items() if k != "eva.blocks.1.norm1.bias"})
    with pytest.raises(ValueError, match="meets one of"):
        init.load_primus(PrimusEncoder(96, 2, 2, PATCHES, grid=2), weights)


def test_licenses(tmp_path):
    e = init.entry("openmind-primus-m-mae")
    assert e["license"] == "CC-BY-4.0" and len(e["sha256"]) == 64 and "OpenMind" in e["attribution"]
    with pytest.raises(ValueError, match="is not one of"):
        init.entry("other")
    listed = tmp_path / "w.yaml"
    for lic in ("CC-BY-NC-4.0", "CC-BY-SA-4.0", "CC-BY-NC-ND-4.0", None):
        listed.write_text(json.dumps({"x": {"license": lic}}))
        with pytest.raises(ValueError, match="license"):
            init.entry("x", listed)


@pytest.fixture
def published(tmp_path, monkeypatch, reference):
    """The small reference as a downloaded checkpoint, listed like the real one."""
    file = tmp_path / "checkpoint.pth"
    torch.save({"network_weights": reference[0]}, file)
    known = {"small": {**init.entry("openmind-primus-m-mae"), "sha256": file_sha256(file)}}
    listed = tmp_path / "weights.yaml"
    listed.write_text(json.dumps(known))
    monkeypatch.setattr(init, "_REPO", listed)
    return file


def test_another_file_is_refused(published):
    with pytest.raises(FileNotFoundError, match="first download"):
        init.initialize(small(), "small", published.with_name("none.pth"))
    published.write_bytes(published.read_bytes() + b"0")
    with pytest.raises(ValueError, match="SHA-256"):
        init.initialize(small(), "small", published)


def test_options():
    base = {"model": {"name": "primus_m"}}
    config_from_dict(base).model.validate()
    for wrong, match in (({"init": "x"}, "init_file"), ({"conditioning": False}, "conditioning"),
                         ({"name": "vit", "init": "x", "init_file": "y"}, "primus_m")):
        with pytest.raises(ValueError, match=match):
            config_from_dict({"model": {**base["model"], **wrong}}).model.validate()


def _config(tmp_path, model):
    cfg = tmp_path / "c.yaml"
    old = "model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}}"
    assert old in SMOKE
    cfg.write_text(SMOKE.replace(old, f"model: {{{{name: primus_m, dim: 48, depth: 2, heads: 2, decoder_dim: 32, "
                                      f"decoder_depth: 1{model}}}}}").format(root=tmp_path, samples=16))
    return str(cfg)


def test_training_from_random_weights(tmp_path):
    _pool(tmp_path)
    cfg = _config(tmp_path, "")
    assert loop.main(cfg, []) == 0
    rd = loop.run_dir(loop.load_config(cfg))
    assert json.loads((rd / "run.json").read_text())["init"] is None
    assert "No published weights" in (rd / "MODEL_CARD.md").read_text()


def test_packed_training_with_context(tmp_path):
    from test_context import CONFIG
    from test_context import _pool as mixed_pool
    mixed_pool(tmp_path)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    over = ["model.name=primus_m", "model.dim=48", "model.depth=1", "model.heads=2"]
    assert loop.main(str(tmp_path / "c.yaml"), over) == 0


def test_training_starts_from_the_file(tmp_path, published, reference):
    _pool(tmp_path)
    cfg = _config(tmp_path, f", init: small, init_file: {published}")
    with pytest.raises(ValueError, match="meets one of"):  # the small checkpoint has 2 x 2 x 2 positions, not 20 x 20 x 20
        loop.main(cfg, [])
    stretched = dict(reference[0])
    stretched["eva.pos_embed"] = torch.zeros(1, 20**3, 48)
    torch.save({"network_weights": stretched}, published)
    listed = init._REPO
    listed.write_text(json.dumps({"small": {**json.loads(listed.read_text())["small"], "sha256": file_sha256(published)}}))
    assert loop.main(cfg, ["train.lr=0"]) == 0
    rd = loop.run_dir(loop.load_config(cfg, ["train.lr=0"]))
    started = json.loads((rd / "run.json").read_text())["init"]
    assert started["sha256"] == file_sha256(published) and len(started["commit"]) == 40
    saved = torch.load(rd / "encoder.pt", weights_only=True)
    assert saved["card"] == (rd / "MODEL_CARD.md").read_text()
    for part in ("OpenMind", "CC-BY-4.0", started["sha256"], started["commit"], "arXiv 2412.17041"):
        assert part in saved["card"]
    enc = PrimusEncoder(48, 2, 2, PATCHES[1:])
    init.load_primus(enc, stretched, 0.44, 0.26)
    assert torch.equal(offset(enc.blocks[0])[2], saved["encoder"]["blocks.0.ada_bias"].chunk(6)[2])
