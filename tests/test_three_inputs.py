"""The comparison of three inputs on made-up tokens."""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anyzoom import three_inputs as ti  # noqa: E402
from anyzoom.evalsets import load_sets  # noqa: E402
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
    return {"patch": flat, "crop": flat, "trained": said, "random-0": noise}, counts


def test_both_tables_find_the_input_that_holds_the_classes():
    data = {d: donor(i) for i, d in enumerate(["p", "q", "r", "s"])}
    inputs = ti.Inputs(data, torch.device("cpu"), 0)
    dev = ["p", "q", "r", "s"]
    rows = ti.development(inputs, dev, CLASSES)
    best = {r["input"]: r["test"]["mean_dice"] for r in rows if r["donor"] == "p"}
    assert best["trained"] > 0.95 and best["patch"] < 0.5 and best["random-0"] < 0.5
    settings = ti.choose(inputs, dev, CLASSES)
    early = ti.early_check(inputs, settings, dev, CLASSES)
    assert {r["input"] for r in early} == {"patch", "crop", "trained", "random-0", "majority", "ceiling"}
    text = ti.report(rows, early, CLASSES)
    assert "random, 1 seeds" in text and "prevalence of the class" in text and "Trained minus random" in text
    assert text.count("Early check on development donors, not a validation.") == 2
    assert "| ceiling |" in text
    found = ti.verdict(rows)
    assert found["trained against brightness"]["better"] and found["trained against random"]["better"]
    top = next(r for r in rows if r["input"] == "ceiling")
    assert top["test"]["mean_dice"] == 1.0


def rows_of(trained, brightness, random):
    """Rows with these mean Dice, one value per donor."""
    out = []
    for d, values in enumerate(zip(trained, brightness, random)):
        for name, v in zip(("trained", "crop", "random-0"), values):
            out.append({"donor": str(d), "input": name, "test": {"mean_dice": v}})
    return out


def test_the_verdict_needs_three_donors_and_a_positive_mean():
    def better(trained):
        return ti.verdict(rows_of(trained, [0.5] * 4, [0.5] * 4))["trained against brightness"]["better"]

    assert better([0.6, 0.6, 0.6, 0.4])
    assert not better([0.6, 0.6, 0.4, 0.4])  # two donors only
    assert not better([0.51, 0.51, 0.51, 0.1])  # three donors, but the mean difference is below zero
    assert not better([0.5] * 4)


def test_components_and_baseline_shapes():
    x = torch.rand(16, 16, 16)
    assert ti.baseline_features(x, 8, ti.WINDOWS).shape == (8, 10 * len(ti.WINDOWS))
    a, b = ti.prepare(torch.rand(50, 10), [torch.rand(7, 10)], True, 4)
    assert a.shape == (50, 4) and b.shape == (7, 4)


def test_only_development_paths_may_be_opened(tmp_path):
    sets = load_sets()
    ti.development_paths(sets["development_layers"], ["I55", "I63", "I64", "EXC022"])
    good = sets["development_layers"].cases[0]
    closed = next(c for c in sets["cortical_layers"].cases if c.specimen == "I38")
    for case in (closed, replace(good, labels=closed.labels)):  # the path strings only, no file is opened
        wrong = replace(sets["development_layers"], cases=(replace(case, specimen="I55"),))
        with pytest.raises(PermissionError, match="not a development donor"):
            ti.development_paths(wrong, ["I55"])
    with pytest.raises(PermissionError, match="not a development donor"):
        ti.main(["--encoder", "x", "--set", "cortical_layers", "--donors", "I38", "--out", str(tmp_path)])
