"""The comparison of three inputs on made-up tokens."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anyzoom import three_inputs as ti  # noqa: E402
from anyzoom.metrics import confusion, scores  # noqa: E402

CLASSES = ["a", "b", "c"]


def test_scores_from_tokens_are_those_of_the_voxels():
    rng = np.random.default_rng(0)
    labels = torch.from_numpy(rng.integers(1, 4, (16, 16, 16)))
    known = torch.from_numpy(rng.random((16, 16, 16)) < 0.7)
    counts = ti.token_counts(labels, known, 8, 3)
    prob = torch.softmax(torch.from_numpy(rng.normal(size=(8, 3))).float(), 1)
    got = ti.evaluate(prob, counts, CLASSES)
    pred = prob.argmax(1).reshape(2, 2, 2).numpy() + 1
    pred = pred.repeat(8, 0).repeat(8, 1).repeat(8, 2)
    direct = scores(confusion(pred, labels.numpy(), known.numpy(), 3), None, CLASSES)
    assert got["mean_dice"] == pytest.approx(direct["mean_dice"])
    assert got["balanced_accuracy"] == pytest.approx(direct["balanced_accuracy"])


def donor(seed):
    """Tokens whose first feature says the class in the trained input, and nothing in the others."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, 300)
    counts = torch.from_numpy(np.eye(3)[y] * 512).float()
    noise = torch.from_numpy(rng.normal(size=(300, ti.DEPTHS, 16))).float()
    said = noise.clone()
    said[:, :, :3] += 6 * torch.from_numpy(np.eye(3)[y]).float()[:, None]
    flat = torch.from_numpy(rng.normal(size=(300, 10))).float()
    return {"patch": flat, "trained": said, "random-0": noise}, counts


def test_the_two_stages_find_the_input_that_holds_the_classes():
    data = {d: donor(i) for i, d in enumerate(["p", "q", "r", "s", "t"])}
    inputs = ti.Inputs(data, torch.device("cpu"), 0)
    dev = ["p", "q", "r", "s"]
    rows = ti.development(inputs, dev, CLASSES)
    best = {r["input"]: r["test"]["mean_dice"] for r in rows if r["donor"] == "p"}
    assert best["trained"] > 0.95 and best["patch"] < 0.5 and best["random-0"] < 0.5
    settings = ti.choose(inputs, dev, CLASSES)
    held = ti.final(inputs, settings, dev, ["t"], CLASSES)
    assert {r["input"] for r in held} == {"patch", "trained", "random-0", "majority"}
    assert "random, 1 seeds" in ti.table(held, CLASSES)


def test_components_and_baseline_shapes():
    x = torch.rand(16, 16, 16)
    assert ti.baseline_features(x, 8, ti.WINDOWS).shape == (8, 10 * len(ti.WINDOWS))
    a, b = ti.prepare(torch.rand(50, 10), [torch.rand(7, 10)], True, 4)
    assert a.shape == (50, 4) and b.shape == (7, 4)


def test_held_out_donors_are_refused_for_development(tmp_path):
    with pytest.raises(SystemExit, match="held out"):
        ti.main(["dev", "--encoder", "x", "--set", "cortical_layers", "--dev", "I38", "--out", str(tmp_path)])
