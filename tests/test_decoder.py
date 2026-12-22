"""Ontology, decoder and loss (issue 21)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from test_resenc import CROPS, _group

from anyzoom.config import load_config
from anyzoom.model import build_encoder
from anyzoom.model.decoder import LinearProbe, QueryDecoder, answer, label_loss, log_probabilities
from anyzoom.ontology import BACKGROUND, UNKNOWN, Class, Ontology, density

ONT = Ontology.load()
LAYERS = [f"layer_{i}" for i in range(1, 7)]


def test_every_class_has_an_identifier_and_a_sourced_size():
    assert {"tissue", "cortex", "white_matter", "nucleus_soma", "vessel_segment", *LAYERS} == set(ONT.names)
    for c in ONT.classes:
        assert c.iri.startswith(("http://purl.obolibrary.org/obo/UBERON_", "http://purl.obolibrary.org/obo/CL_"))
        assert c.source.startswith(("https://", "docs/")) and (c.source.startswith("https://") or c.derived)
    assert ONT.ancestors("layer_4") == ["cortex", "tissue"]


@pytest.mark.parametrize("name,shown", [  # cubes of 128 voxels of 1, 4, 25, 150 and 800 um
    ("nucleus_soma", ["outline", "density", "density", "density", "density"]),
    ("vessel_segment", ["outline", "outline", "outline", "density", "density"]),
    ("layer_3", ["none", "outline", "outline", "outline", "none"]),
    ("cortex", ["none", "none", "outline", "outline", "outline"]),
    ("tissue", ["outline"] * 5), ("white_matter", ["outline"] * 5)])
def test_what_a_view_shows(name, shown):
    assert [ONT.shown([v] * 3, [128] * 3)[ONT.index[name]] for v in (1, 4, 25, 150, 800)] == shown
    for other in LAYERS:
        assert ONT.shown([25] * 3, [128] * 3)[ONT.index[other]] == "outline"


def test_the_rule_agrees_with_what_was_seen():
    """configs/structure_visibility.yaml names for each sample the largest voxel at which a structure was seen, and the next one
    at which it was lost."""
    table = yaml.safe_load((Path(__file__).parents[1] / "configs" / "structure_visibility.yaml").read_text())
    checked = 0
    for e in table["entries"]:
        modality = table["samples"][e["sample"]]["modality"]
        name = "layer_4" if e["structure"] == "mid_cortical_band" and modality == "lightsheet" else e["structure"]
        if name in ONT.index and name != "nucleus_soma":  # cells are given as a density at the voxels that were looked at
            limit = ONT.classes[ONT.index[name]].outlined_to_um(modality)
            assert e["voxel_um"][1] <= limit < (e["lost_um"] or np.inf), (name, e["sample"])
            checked += 1
    assert checked >= 14


def test_a_reading_for_the_instrument_replaces_the_rule_for_the_size():
    def at(voxel, modality=""):
        return dict(zip(ONT.names, ONT.shown([voxel] * 3, [128] * 3, modality)))
    assert at(120)["layer_2"] == at(120, "lightsheet")["layer_2"] == "outline" and at(120, "mri")["layer_2"] == "none"
    assert [at(20, m)["vessel_segment"] for m in ("lightsheet", "xray", "mri")] == ["density", "outline", "outline"]
    with pytest.raises(ValueError, match="shape"):
        Ontology([Class("a", "X:1", "a", (1, 2), "s", shape="cube")])


def test_thick_sections_do_not_hide_what_is_visible_in_plane():
    i = ONT.index["nucleus_soma"]
    assert ONT.shown([20, 1, 1], [1, 256, 256])[i] == ONT.shown([20, 1, 1], [16, 128, 128])[i] == "outline"
    assert ONT.shown([2, 8, 8], [16, 128, 128])[i] == "density"


def test_a_label_speaks_for_its_ancestors_and_for_annotated_classes_only():
    def said(label, annotated):
        row = ONT.targets(annotated)[ONT.index.get(label, BACKGROUND if label == "background" else UNKNOWN)]
        return {n: int(v) for n, v in zip(ONT.names, row) if v >= 0}

    assert said("cortex", ["cortex", "white_matter"]) == {"tissue": 1, "cortex": 1, "white_matter": 0}
    layer = said("layer_2", [*LAYERS, "white_matter"])
    assert layer["layer_2"] == layer["cortex"] == layer["tissue"] == 1 and layer["layer_3"] == layer["white_matter"] == 0
    assert said("white_matter", ["cortex", "white_matter"]) == {"tissue": 1, "white_matter": 1, "cortex": 0,
                                                                **dict.fromkeys(LAYERS, 0)}
    assert said("background", ["nucleus_soma"]) == {"nucleus_soma": 0}  # nothing about the tissue around the cells
    assert set(said("background", ["tissue"]).values()) == {0} and len(said("background", ["tissue"])) == len(ONT)
    assert said("unlabeled", ["tissue", "cortex"]) == {}


def test_probabilities_follow_the_hierarchy():
    p = log_probabilities(torch.randn(2, len(ONT), 2, 4, 4) * 3, ONT).exp()
    for c in ONT.classes:
        if c.parent:
            assert (p[:, ONT.index[c.name]] <= p[:, ONT.index[c.parent]] + 1e-6).all()


def test_a_coarse_label_does_not_count_against_finer_classes():
    logits = torch.zeros(1, len(ONT), 1, 4, 4, requires_grad=True)
    labels = torch.full((1, 1, 4, 4), ONT.index["cortex"])
    label_loss({"mask": logits}, labels, [["cortex", "white_matter"]], ONT)[0].backward()
    g = logits.grad.abs().sum((0, 2, 3, 4))
    assert g[ONT.index["cortex"]] > 0 and all(g[ONT.index[n]] == 0 for n in [*LAYERS, "nucleus_soma", "vessel_segment"])


def test_unlabeled_voxels_and_hidden_classes_do_not_count():
    logits = torch.randn(1, len(ONT), 1, 4, 4)
    labels = torch.full((1, 1, 4, 4), UNKNOWN)
    assert label_loss({"mask": logits}, labels, [["cortex"]], ONT)[0] == 0
    labels[0, 0, 0] = ONT.index["cortex"]
    a = label_loss({"mask": logits}, labels, [["cortex"]], ONT)[0]
    logits[:, :, :, 1:] += 5
    assert label_loss({"mask": logits}, labels, [["cortex"]], ONT)[0] == a > 0
    assert label_loss({"mask": logits}, labels, [["cortex"]], ONT, shown=[["none"] * len(ONT)])[0] == 0


def test_density_counts_objects():
    centers = np.array([[0.0, 1, 1], [3, 7, 7], [5, 9, 1], [99, 0, 0]])
    d = density(centers, [8, 16, 16], [4, 8, 8], [10.0, 5, 5])
    volume = 0.04 * 0.04 * 0.04
    assert d.shape == (2, 2, 2) and d[0, 0, 0] == pytest.approx(2 / volume) and d[1, 1, 0] == pytest.approx(1 / volume)
    assert density(centers[:2] * [0, 1, 1], [1, 16, 16], [1, 8, 8], [50.0, 5, 5])[0, 0, 0] == pytest.approx(2 / 0.04**2)
    target = torch.full((1, len(ONT), 2, 2, 2), float("nan"))
    target[0, ONT.index["nucleus_soma"]] = torch.from_numpy(d)
    out = {"mask": torch.zeros(1, len(ONT), 8, 16, 16), "density": torch.log1p(target.nan_to_num())}
    labels = torch.full((1, 8, 16, 16), UNKNOWN)
    assert label_loss(out, labels, [[]], ONT, density=target)[1]["density"] == 0
    out["density"] = out["density"] + 1
    assert label_loss(out, labels, [[]], ONT, density=target)[1]["density"] == pytest.approx(1)


@pytest.mark.parametrize("over", [[], ["model.name=hier", "model.channels=[16,32]", "model.blocks=[1,1]"],
                                  ["model.name=resenc_l", "model.channels=[8,16]", "model.blocks=[1,1]"]])
def test_decoder_and_probe_work_with_every_encoder(over):
    cfg = load_config(overrides=over + ["model.dim=48", "model.depth=3", "model.heads=1"]).model
    for crop, patch in CROPS[:3]:
        g = _group(crop, patch)
        maps = build_encoder(cfg, [patch]).features(g, [1, 2] if over else [1, 3])
        assert len(maps) == 2
        channels = [x.shape[1] for x, _ in maps]
        out = QueryDecoder(channels, len(ONT), dim=48, heads=2, layers=1, voxel_dim=16)(g, maps)
        assert out["mask"].shape == (2, len(ONT), *crop)
        assert out["density"].shape[:2] == (2, len(ONT)) and (out["density"] >= 0).all()
        assert LinearProbe(channels, len(ONT))(g, maps)["mask"].shape == (2, len(ONT), *crop)
        for row in answer(out, g, ONT):
            assert set(row) == set(ONT.names) and row["tissue"]["shown"] in ("outline", "none")


def test_taps_are_the_blocks_asked_for():
    enc = build_encoder(load_config(overrides=["model.dim=48", "model.depth=3", "model.heads=1"]).model, [[4, 8, 8]]).eval()
    g = _group([8, 16, 16], [4, 8, 8])
    last, taps = enc.features(g)[0][0], enc.features(g, [1, 3])
    assert torch.equal(taps[1][0], last) and not torch.equal(taps[0][0], last)


def _scene(rng):
    """Three layers of different brightness with bright balls, and the two label maps: layers, and balls."""
    shape = (8, 48, 48)
    z, y, x = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    depth = y + 4 * np.sin(x / 9 + rng.uniform(0, 6)) + rng.uniform(-3, 3)
    layer = np.digitize(depth, [8, 20, 32])  # 0 outside
    image = np.array([0.05, 0.3, 0.5, 0.7])[layer]
    balls = np.zeros(shape, bool)
    for _ in range(6):
        c = rng.uniform([2, 5, 5], [6, 43, 43])
        balls |= (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 < 4.5**2
    image = np.where(balls, 0.95, image) + rng.normal(0, 0.02, shape)
    names = np.array([BACKGROUND, *(ONT.index[f"layer_{i}"] for i in (1, 2, 3))])
    return image.astype(np.float32), names[layer], np.where(balls, ONT.index["nucleus_soma"], BACKGROUND)


def test_learns_balls_and_layers_from_partial_labels():
    """Each image has the labels of one source only: its layers, or its balls."""
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    enc = build_encoder(load_config(overrides=["model.dim=48", "model.depth=2", "model.heads=1"]).model, [[4, 8, 8]])
    dec = QueryDecoder([48], len(ONT), dim=48, heads=2, layers=1, voxel_dim=16)
    params = [*enc.parameters(), *dec.parameters()]
    opt = torch.optim.AdamW(params, lr=3e-3)
    source = [["layer_1", "layer_2", "layer_3"], ["nucleus_soma"]]

    def batch(n):
        scenes = [_scene(rng) for _ in range(n)]
        return {"image": torch.from_numpy(np.stack([s[0] for s in scenes]))[:, None], "spacing_um": torch.full((n, 3), 2.0),
                "level": torch.zeros(n), "modality": torch.zeros(n, dtype=torch.long), "patch": [4, 8, 8]}, scenes

    steps = 400
    for step in range(steps):
        for p in opt.param_groups:
            p["lr"] = 3e-3 * min(1, (step + 1) / 20, 2 * (steps - step) / steps)
        g, scenes = batch(2)
        labels = torch.from_numpy(np.stack([scenes[0][1], scenes[1][2]]))
        loss, _ = label_loss(dec(g, enc.features(g)), labels, source, ONT)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    enc.eval()
    with torch.no_grad():
        g, scenes = batch(6)
        p = log_probabilities(dec(g, enc.features(g))["mask"], ONT).exp() > 0.5
    for name in ("layer_1", "layer_2", "layer_3", "nucleus_soma"):
        i = ONT.index[name]
        truth = torch.from_numpy(np.stack([s[2 if name == "nucleus_soma" else 1] for s in scenes])) == i
        dice = 2 * (p[:, i] & truth).sum() / (p[:, i].sum() + truth.sum())
        assert dice > 0.95, f"{name}: {dice:.3f}"
