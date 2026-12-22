"""Labels from a few example views with frozen features (issue 64)."""

import json
from dataclasses import replace

import numpy as np
import pytest
import zarr

torch = pytest.importorskip("torch")

from anyzoom import finetune as ft
from anyzoom import incontext as ic
from anyzoom.cli import main
from anyzoom.config import load_config
from anyzoom.convert import write_ome_zarr
from anyzoom.evalsets import Case, Volume, load_sets
from anyzoom.ontology import BACKGROUND, UNKNOWN, Class, Ontology
from anyzoom.sources.ngff import read_pyramid

# The display stretches each crop by itself, so every crop holds a part of a region. Regions begin and end with tokens.
PLAN = ft.Plan(section_um=80, crop=(16, 48, 64), patch=(4, 4, 4), validation_views=2, batch=2)


class HandMade(torch.nn.Module):
    """Features by hand: the mean and the roughness of each token."""

    def features(self, g, taps=None):
        x = g["image"]
        p = tuple(g["patch"])
        m = torch.nn.functional.avg_pool3d(x, p)
        s = (torch.nn.functional.avg_pool3d(x * x, p) - m * m).clamp_min(0).sqrt()
        return [(torch.cat([m - 0.5, 4 * (s - 0.1), torch.full_like(m, 0.05)], 1), g["spacing_um"])]


def _make(seed=0):
    cfg = load_config()
    cfg.model.name = "hier"  # an encoder without blocks
    return HandMade(), cfg


@pytest.fixture(scope="module")
def volumes(tmp_path_factory):
    """Three acquisitions with a smooth bright and a rough region in a dark, smooth background; 5 % of the voxels unknown."""
    root = tmp_path_factory.mktemp("sets")
    spec = replace(load_sets()["subcortical_nuclei"], id="synthetic", classes={1: "cortex", 2: "white_matter"}, terms={},
                   sizes={}, ignore=(9,))
    out = []
    for d in range(3):
        rng = np.random.default_rng(d)
        image, labels = rng.normal(400, 10, (32, 96, 64)), np.zeros((32, 96, 64), np.uint8)
        a = 8 * (d + 1)
        image[8:24, a:a + 32, 16:48], labels[8:24, a:a + 32, 16:48] = rng.normal(1400, 10, (16, 32, 32)), 1
        image[8:24, a + 32:a + 64, 16:48], labels[8:24, a + 32:a + 64, 16:48] = rng.normal(900, 350, (16, 32, 32)), 2
        labels[rng.random(labels.shape) < 0.05] = 9

        def store(name, x, kind, d=d):
            write_ome_zarr(root / f"{name}{d}", x, [10.0] * 3, [5.0] * 3, labels=kind)
            g = zarr.open_group(str(root / f"{name}{d}"), mode="r")
            return g, read_pyramid(g)
        out.append(Volume(spec, Case(f"donor{d}", f"image{d}", f"labels{d}"),
                          store("i", image.clip(1).astype(np.uint16), False), store("l", labels, True)))
    return out


def test_tokens_take_the_class_of_most_labeled_voxels():
    y = torch.full((1, 4, 4, 8), UNKNOWN)
    y[0, :, :, :4] = 1
    y[0, 0, 0, :4] = 0
    y[0, 0, 0, 4] = BACKGROUND
    assert ic.token_classes(y, (1, 1, 2), 2).tolist() == [[2, 0]]
    assert ic.token_classes(torch.full_like(y, UNKNOWN), (1, 1, 2), 2).tolist() == [[-1, -1]]


def test_examples_are_equal_in_number_and_spread_over_views():
    a, b = torch.tensor([0] * 300 + [1] * 200 + [-1] * 9), torch.tensor([0] * 100 + [2] * 90)
    got = ic.choose([a, b], 3, 80, seed=0)
    assert [len(v) for v, _ in got] == [80, 80, 80, 0]
    assert [(v == 0).sum().item() for v, _ in got] == [40, 80, 0, 0]  # a class that a view does not show comes from the other
    assert all((x[t[v == i]] == k).all() for k, (v, t) in enumerate(got) for i, x in enumerate((a, b)))
    few = ic.choose([torch.tensor([0] * 500 + [1] * 3)], 1, 2048, seed=0)
    assert [len(v) for v, _ in few] == [ic.FLOOR, 3]


def test_scores_as_the_output_of_a_decoder():
    ont = Ontology([Class("cortex", "A:1", "c", (1, 9), "t"), Class("layer", "A:2", "l", (1, 9), "t", "cortex"),
                    Class("vessel", "A:3", "v", (1, 9), "t")])
    s = torch.tensor([[0.1, 0.5, 0.9, 0.2], [0.1, 0.9, 0.5, 0.2], [0.9, 0.5, 0.6, 0.2], [0.1, 0.5, 0.4, 0.8]])
    prob = ft.log_probabilities(ic.as_logits(s[:, :, None, None, None], ont, 0.05), ont).exp()
    assert [ft.predicted_labels(x.numpy(), ont).item() for x in prob] == [2, 1, 0, 3]
    e = [torch.tensor([[1.0, 0], [0, 1.0]]), torch.tensor([[-1.0, 0]]), torch.zeros(0, 2)]
    got = ic.compare(torch.tensor([[2.0, 0]]), e, 0.01)
    assert torch.allclose(got, torch.tensor([[1.0, -1.0, -1.0]]), atol=1e-4)


def test_two_textures_are_found_from_hand_made_features(volumes, tmp_path, capsys):
    units, _ = ft.units_of(volumes, PLAN)
    scope, parts = ic.splits(volumes, units)
    assert scope == "across-donors" and len(parts) == 3
    settings, tried = ic.tune(volumes, {"a": _make}, PLAN, "cpu", 2, log=lambda *_: None)
    assert len(tried) == 18 and settings.temperature in ic.OPTIONS["temperature"]
    rows = [ic.run_one(volumes, arm, _make, p, scope, n, 0, PLAN, settings, "cpu", shift) for p in parts
            for arm, n, shift in (("a", 4, 0), ("a-scratch", 4, 0), ("a", 4, 1))]
    same = [r["test"]["mean_dice"] for r in rows if not r["shift"]]
    assert min(same) > 0.9, same
    for r, p in zip(rows[::3], parts):  # no acquisition is on both sides
        assert not {units[i].volume for i in p["examples"]} & {units[i].volume for i in p["test"]}
        assert len(set(r["examples_per_class"])) <= 2
    text = ic.report(rows)
    for words in ("different donors", "| a | +0.000 (+0.000 to +0.000) |", "| a | +1 |", "do not enter gate A", "| cortex |"):
        assert words in text, words
    for i, r in enumerate(rows):
        (tmp_path / f"{i}.json").write_text(json.dumps(r))
    (tmp_path / "settings.json").write_text("{}")
    assert main(["incontext-report", str(tmp_path)]) == 0 and "## Mean Dice" in capsys.readouterr().out


def test_one_donor_is_split_by_acquisition(volumes):
    one = [replace(v, case=replace(v.case, specimen="d")) for v in volumes]
    units, _ = ft.units_of(one, PLAN)
    scope, parts = ic.splits(one, units)
    assert scope == "within-specimen" and [p["name"] for p in parts] == ["image0", "image1", "image2"]
    for p in parts:
        assert not {units[i].volume for i in p["test"]} & {units[i].volume for i in p["examples"] + p["validation"]}
    with pytest.raises(ValueError, match="one acquisition only"):
        ic.splits(one[:1], ft.units_of(one[:1], PLAN)[0])


def test_another_program_takes_part_through_files(volumes, tmp_path):
    cfg = _make()[1]
    assert ic.export(volumes, PLAN, tmp_path, (1, 2), 1, cfg) == 6
    files = sorted(tmp_path.glob("*.npz"))
    for f in files[:-1]:
        d = np.load(f)
        assert d["examples"].shape[1:] == d["target"].shape[1:] == PLAN.crop and d["labels"].min() == -1
        assert json.loads(str(d["cell"]))["views"] == len(d["examples"]) and d["names"].tolist() == ["cortex", "white_matter"]
        x = d["target"].astype(float)
        np.save(f.with_name(f.stem + ".labels.npy"), np.where(x > 1300, 1, np.where(x > 600, 2, 0)))
    rows = ic.score_files(volumes, tmp_path, "threshold", cfg)
    assert len(rows) == 5 and all(0.5 < r["test"]["mean_dice"] < 1 and r["arm"] == "threshold" for r in rows)
    assert "| threshold |" in ic.report(rows)
    np.save(files[0].with_name(files[0].stem + ".labels.npy"), np.full(np.load(files[0])["target"].shape, 7))
    with pytest.raises(ValueError, match="expected labels 0 to 2"):
        ic.score_files(volumes, tmp_path, "threshold", cfg)
