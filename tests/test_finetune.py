"""Label efficiency: donor splits, nested label budgets, equal arms and the report (issue 24)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
import zarr

torch = pytest.importorskip("torch")

from anyzoom import finetune as ft
from anyzoom.config import load_config
from anyzoom.convert import write_ome_zarr
from anyzoom.evalsets import Case, Volume, load_sets
from anyzoom.metrics import average_precision, components, confusion, f1, histograms, interval, match_instances, scores, sign_flip
from anyzoom.sources.ngff import read_pyramid

SMALL = {"model": {"size": "vit_s", "dim": 48, "depth": 2, "heads": 2},
         "data": {"geometries": [{"name": "cube", "weight": 1.0, "crop": [16, 16, 16], "patch": [8, 8, 8]}]}}
PLAN = ft.Plan(section_um=80, crop=(16, 16, 16), steps=60, check_every=20, batch=2, learning_rates=(1e-3,), validation_views=2)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    p = tmp_path_factory.mktemp("cfg") / "c.yaml"
    p.write_text(yaml.safe_dump(SMALL))
    return load_config(p)


@pytest.fixture(scope="module")
def volumes(tmp_path_factory):
    """Three donors: a bright and a dark box in noise, at different places."""
    root = tmp_path_factory.mktemp("donors")
    spec = replace(load_sets()["subcortical_nuclei"], id="synthetic",
                   classes={1: "cortex", 2: "white_matter"}, terms={}, sizes={})
    out = []
    for d in range(3):
        rng = np.random.default_rng(d)
        image, labels = rng.normal(1000, 60, (32, 48, 32)), np.zeros((32, 48, 32), np.uint8)
        for k, shift in ((1, 700), (2, -700)):
            o = [int(rng.integers(0, 22)), 6 + 20 * (k - 1) + int(rng.integers(0, 8)), int(rng.integers(0, 22))]
            box = tuple(slice(a, a + 8) for a in o)
            image[box] += shift
            labels[box] = k
        image = image.clip(1).astype(np.uint16)

        def store(name, x, kind, d=d):
            write_ome_zarr(root / f"{name}{d}", x, [10.0] * 3, [5.0] * 3, labels=kind)
            g = zarr.open_group(str(root / f"{name}{d}"), mode="r")
            return g, read_pyramid(g)
        case = Case(f"donor{d}", f"image{d}", f"labels{d}")
        out.append(Volume(spec, case, store("i", image, False), store("l", labels, True)).cached([0]))
    return out


def test_no_donor_is_in_two_parts(volumes):
    units, counts = ft.units_of(volumes, PLAN)
    assert {u.donor for u in units} == {"donor0", "donor1", "donor2"} and (counts.sum(0) == 3 * 8**3).all()
    tested = []
    for split in ft.donor_splits([u.donor for u in units]):
        for fraction in ft.FRACTIONS:
            train, held, test, true = ft.assign(units, counts, split, fraction, seed=0)
            parts = [{units[i].donor for i in p} for p in (train, held, test)]
            assert all(parts) and not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
            assert true == len(train) / sum(u.donor in split[1] for u in units)
        tested.append(split[0])
    assert sorted(tested) == ["donor0", "donor1", "donor2"]
    with pytest.raises(ValueError, match="two donors"):
        ft.donor_splits(["a", "a"])


def test_two_donors_validate_on_sections_that_are_not_trained_on(volumes):
    units, counts = ft.units_of(volumes[:2], PLAN)
    split = ft.donor_splits(["donor0", "donor1"])[0]
    draws = [ft.assign(units, counts, split, f, seed=1) for f in ft.FRACTIONS]
    for (a, held, _, _), (b, held_b, _, _) in zip(draws, draws[1:]):
        assert set(a) <= set(b) and held == held_b and not set(b) & set(held)  # larger draws contain smaller ones
    whole = replace(PLAN, unit="acquisition")
    with pytest.raises(ValueError, match="sections"):
        ft.assign(*ft.units_of(volumes[:2], whole), split, 1.0, 0)


def test_rare_classes_are_drawn_first():
    counts = np.array([[100, 0], [100, 0], [100, 0], [100, 0], [0, 5]])
    assert all(4 in ft.drawing_order(counts, seed)[:2] for seed in range(10))
    assert sorted(ft.drawing_order(np.zeros((3, 2), int), 0)) == [0, 1, 2]


def test_equal_weights_give_a_difference_of_zero_and_the_report_says_what_it_rests_on(volumes, cfg, tmp_path):
    results = []
    for split in ft.donor_splits([v.case.specimen for v in volumes]):
        for arm in ("a", "a-scratch"):
            if arm != "a" and len(results) > 1:  # once is enough to see that the second run repeats the first
                results.append({**results[-1], "arm": arm})
                continue
            r, kept, _ = ft.run_one(volumes, arm, ft.encoder_from(None, cfg), split, 1.0, 0, "full", PLAN, "cpu",
                                    log=lambda m: None)
            ft.write_run(tmp_path, f"{arm}-{split[0]}", r, kept)
            results.append(json.loads((tmp_path / f"{arm}-{split[0]}.json").read_text()))
    assert results[0]["test"] == results[1]["test"] and results[0]["chosen"] == results[1]["chosen"]
    assert np.mean([r["test"]["mean_dice"] for r in results]) > 0.6  # the boxes are easy to find
    text = ft.report(results)
    assert "| a | full | 100.0% | 0.000 (0.000 to 0.000) | none | +0.000, +0.000, +0.000 | 3 |" in text
    for words in ("the donor", "Test donors: 3", "test acquisitions: 3", "**accuracy**", "human"):
        assert words in text, words


def test_the_sign_flip_test():
    assert sign_flip([1, 1, 1, 1]) is None and sign_flip([0.0] * 6) == 1
    assert sign_flip([1.0] * 12) == pytest.approx(2 / 2**12) and sign_flip([1.0] * 5 + [None]) == pytest.approx(2 / 2**5)
    assert sign_flip([1.0] * 30) < 1e-3 and 0.3 < sign_flip([1, -1.2, 0.9, -0.5, 1.1, -0.2]) <= 1
    rng = np.random.default_rng(0)
    assert np.mean([sign_flip(rng.normal(0, 1, 12).tolist()) <= 0.05 for _ in range(400)]) < 0.08


def test_a_frozen_encoder_keeps_its_weights(volumes, cfg):
    encoder = ft.fresh(cfg, 0)
    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    plan = replace(PLAN, steps=3, check_every=3, head="linear")
    split = ft.donor_splits([v.case.specimen for v in volumes])[0]
    r, _, model = ft.run_one(volumes, "x", lambda seed: (encoder, cfg), split, 0.05, 0, "frozen", plan, "cpu", log=lambda m: None)
    assert all(torch.equal(before[k], v) for k, v in model.encoder.state_dict().items())
    assert r["train_units"] == 1 and r["true_fraction"] > 0.05


def test_labels_outside_the_chosen_sections_are_unknown(volumes, cfg):
    units, _ = ft.units_of(volumes, PLAN)
    views = ft.Views(volumes, units, PLAN, cfg)
    u = units[1]
    start = [0, max(u.lo - 4, 0), 0]
    _, labels, _, _ = views.batch([(u.volume, start, 0)], [u], [0], ft.PLAIN, torch.device("cpu"))
    known = (labels[0] != ft.UNKNOWN).any(0).any(-1).numpy()
    assert (known == [u.lo <= start[1] + i < u.hi for i in range(16)]).all()


def test_plan_fields_from_the_command_line():
    p = ft.plan_from(["steps=5", "crop=[1, 64, 64]", "learning_rates=[1e-3]", "unit=acquisition"])
    assert (p.steps, p.crop, p.learning_rates, p.unit) == (5, (1, 64, 64), (1e-3,), "acquisition")
    for wrong in ("step=5", "unit=crop", "head=mlp"):
        with pytest.raises(ValueError):
            ft.plan_from([wrong])


def test_scores():
    true = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    pred = np.array([0, 1, 0, 1, 1, 2, 0, 2])
    s = scores(confusion(pred, true, np.ones(8, bool), 3), None, ["a", "b", "c"])
    assert s["classes"]["a"]["dice"] == pytest.approx(0.8) and s["classes"]["b"]["iou"] == pytest.approx(2 / 3)
    assert s["classes"]["c"]["dice"] is None and s["balanced_accuracy"] == pytest.approx((2 / 3 + 1 + 2 / 3) / 3)
    y, p = np.eye(3)[true], np.eye(3)[pred]
    y, p = y - y.mean(0), p - p.mean(0)
    assert s["mcc"] == pytest.approx((y * p).sum() / np.sqrt((y**2).sum() * (p**2).sum()))
    prob, positive = np.array([0.9, 0.8, 0.7, 0.1]), np.array([True, False, True, False])
    h = histograms(prob.reshape(1, 1, 1, 4), positive.reshape(1, 1, 1, 4), np.ones((1, 1, 4), bool))
    assert average_precision(*h[0]) == pytest.approx((1 + 2 / 3) / 2)


def test_objects_and_intervals():
    m = np.zeros((4, 8, 8), bool)
    m[0, 0, :3] = m[1, 0, 2] = m[1, 1, 2:5] = m[3, 6, 6] = True
    c = components(m)
    assert c.max() == 2 and (c[0, 0, :3] == c[1, 1, 4]).all() and ((c > 0) == m).all()
    true = c.copy()
    pred = np.where(c == 2, 7, 0)
    pred[0, 0, 0] = 3
    assert match_instances(pred, true) == (1, 2, 2) and f1(1, 2, 2) == 0.5
    assert interval([0.5, 0.7])["low"] is None and interval([None, None])["mean"] is None
    i = interval([0.1, 0.5, 0.9])
    assert i["low"] == pytest.approx(0.1, abs=0.2) and i["high"] == pytest.approx(0.9, abs=0.2) and i["units"] == 3


def test_views_and_their_labels_are_distorted_alike(volumes, cfg):
    distorted = yaml.safe_load((Path(__file__).parents[1] / "configs" / "distort.yaml").read_text())["data"]["distort"]
    distorted = {**distorted, "rotate_prob": 1.0, "crack_prob": 1.0, "joint_prob": 0.0, "opening_prob": 0.0}
    units, _ = ft.units_of(volumes, PLAN)
    views = ft.Views(volumes, units, PLAN, cfg)
    rng = np.random.default_rng(0)
    places = [views.random(list(range(len(units))), rng) for _ in range(24)]
    device, inside, outside, gaps = torch.device("cpu"), [], [], 0
    g, labels, _, cut = views.batch(places, None, list(range(24)), ft.PLAIN, device, distorted)
    same = views.batch(places, None, list(range(24)), ft.PLAIN, device, distorted)
    assert torch.equal(g["image"], same[0]["image"]) and torch.equal(labels, same[1])
    for w, y in zip(cut, labels.numpy()):
        assert w.image.shape == w.labels.shape == PLAN.crop
        there = w.known & (w.image > 0)
        gaps += (w.image == 0).any()
        assert not w.known[w.image == 0].any() and (y[~w.known] == ft.UNKNOWN).all()
        inside += w.image[there & (w.labels == 1)].tolist()
        outside += w.image[there & (w.labels == 0)].tolist()
    assert gaps > 2 and np.mean(inside) > 1500 and abs(np.mean(outside) - 1000) < 60  # the bright box is still what is labeled
    plan = ft.plan_from(["distort=" + str(Path(__file__).parents[1] / "configs" / "distort.yaml")])
    assert plan.distort["stretch"] == distorted["stretch"] and ft.Plan().distort == {}
