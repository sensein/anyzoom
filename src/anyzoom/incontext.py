"""Labels from a few example views, without training (`anyzoom incontext`, issue 64): how well do the features of a frozen encoder
carry labels from labeled views to a view of another acquisition?

Every token of an example view gets the class that covers most of its labeled voxels, background included, and tokens without a
labeled voxel are left out. A token of the target view is compared with the example tokens of each class: the score of a class is
the mean of the cosines, weighted by their softmax at a temperature, so the most similar examples count. All classes have the same
number of examples, spread evenly over the views. The scores are enlarged to the voxels, and each voxel gets the class with the
highest one.

Splits, views, scores and intervals are those of `anyzoom finetune`. Sets with labels of one donor are split by acquisition and
reported as within-specimen. Another program, such as Segmento, takes part through files: `export` writes the example and target
views, `score_files` reads its answers.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import finetune as ft
from .evalsets import Volume
from .metrics import interval
from .ontology import BACKGROUND, Ontology

FLOOR = 64  # examples per class where a class has fewer: other classes then have this many, and this one all that it has
VIEWS = (1, 2, 4, 8)
OPTIONS = {"depth": (0.5, 0.75, 1.0), "temperature": (0.03, 0.07, 0.2), "examples": (256, 2048)}


@dataclass(frozen=True)
class Settings:
    """The same for all encoders, chosen on the validation units."""

    depth: float = 1.0  # of the features, as a share of the blocks or stages of the encoder
    temperature: float = 0.07
    examples: int = 2048  # per class, at most


def token_classes(labels: torch.Tensor, grid, classes: int) -> torch.Tensor:
    """The class of each token (b, n), 0 for background and k + 1 for class k, that covers most of its labeled voxels; -1 where
    none is labeled. `labels` (b, D, H, W) holds class indices, BACKGROUND and UNKNOWN."""
    b, size = len(labels), [n // g for n, g in zip(labels.shape[1:], grid)]
    x = labels.reshape(b, grid[0], size[0], grid[1], size[1], grid[2], size[2]).permute(0, 1, 3, 5, 2, 4, 6)
    x = x.flatten(4).flatten(1, 3)
    counts = torch.stack([(x == k).sum(-1) for k in (BACKGROUND, *range(classes))], -1)
    return torch.where(counts.sum(-1) > 0, counts.argmax(-1), -1)


def choose(classes: list[torch.Tensor], n_classes: int, limit: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """For background and each class the examples (view, token): equally many, spread evenly over the views that show it."""
    rng = np.random.default_rng(seed)
    counts = [sum(int((c == k).sum()) for c in classes) for k in range(n_classes + 1)]
    n = min(limit, max(FLOOR, min((c for c in counts if c), default=0)))
    out = []
    for k in range(n_classes + 1):
        at = [np.flatnonzero((c == k).cpu().numpy()) for c in classes]
        at = [rng.permutation(a) for a in at]
        rank = np.concatenate([np.arange(len(a)) for a in at])  # the first of every view, then the second, and so on
        view, token = np.repeat(np.arange(len(at)), [len(a) for a in at]), np.concatenate(at)
        first = np.argsort(rank, kind="stable")[:n]
        out.append((torch.from_numpy(view[first]), torch.from_numpy(token[first])))
    return out


def compare(target: torch.Tensor, examples: list[torch.Tensor], temperature: float) -> torch.Tensor:
    """Scores (n, classes) of target tokens (n, dim) for sets of example tokens; -1, the lowest cosine, for an empty set."""
    t = F.normalize(target.float(), dim=-1)
    out = []
    for e in examples:
        if not len(e):
            out.append(t.new_full((len(t),), -1.0))
            continue
        s = t @ F.normalize(e.float(), dim=-1).T
        out.append((s * F.softmax(s / temperature, -1)).sum(-1))
    return torch.stack(out, -1)


def as_logits(scores: torch.Tensor, ontology: Ontology, temperature: float) -> torch.Tensor:
    """Scores (b, 1 + classes, ...), background first, as the output of a decoder: the logit of a class given its parent. It is
    above 0 where the class, or one inside it, has a higher score than everything else that its parent can hold."""
    inside = ontology.paths()  # row: a class; column: itself and its ancestors
    out = []
    for k in range(len(ontology)):
        parent = ontology.classes[k].parent
        mine = inside[:, k]
        room = inside[:, ontology.index[parent]] if parent else np.ones(len(ontology), bool)
        rest = [i + 1 for i in np.flatnonzero(room & ~mine)] + ([] if parent else [0])
        best = scores[:, [i + 1 for i in np.flatnonzero(mine)]].amax(1)
        other = scores[:, rest].amax(1) if rest else torch.full_like(best, -1.0)
        out.append((best - other) / temperature)
    return torch.stack(out, 1)


class Readout(nn.Module):
    """A segmenter made of a frozen encoder and example views; it has no weights of its own."""

    def __init__(self, encoder: nn.Module, ontology: Ontology, settings: Settings, vit: bool):
        super().__init__()
        self.encoder, self.ontology, self.settings = encoder.eval().requires_grad_(False), ontology, settings
        total = len(encoder.blocks) if vit else None
        self.tap = [max(1, round(total * settings.depth))] if vit else None
        self.examples: list[torch.Tensor] = []

    def tokens(self, g: dict) -> tuple[torch.Tensor, tuple[int, ...]]:
        maps = self.encoder.features(g, self.tap)
        x = maps[0 if self.tap else min(len(maps) - 1, round((len(maps) - 1) * self.settings.depth))][0]
        return x.flatten(2).transpose(1, 2).float(), tuple(x.shape[2:])

    @torch.inference_mode()
    def learn(self, groups: list[tuple[dict, torch.Tensor]], seed: int = 0) -> Readout:
        """Take the examples from views, each a group of one sample with its labels."""
        found, classes = [], []
        for g, labels in groups:
            x, grid = self.tokens(g)
            found.append(x[0])
            classes.append(token_classes(labels, grid, len(self.ontology))[0])
        self.examples = [torch.stack([found[v][t] for v, t in zip(view.tolist(), token.tolist())]) if len(view) else
                         found[0][:0] for view, token in choose(classes, len(self.ontology), self.settings.examples, seed)]
        return self

    @torch.inference_mode()
    def forward(self, g: dict) -> dict[str, torch.Tensor]:
        x, grid = self.tokens(g)
        s = compare(x.flatten(0, 1), self.examples, self.settings.temperature)
        s = s.reshape(len(x), *grid, -1).permute(0, 4, 1, 2, 3)
        s = F.interpolate(s, tuple(g["image"].shape[2:]), mode="trilinear", align_corners=False)
        return {"mask": as_logits(s, self.ontology, self.settings.temperature)}


# ----- splits and views


def splits(volumes: list[Volume], units: list[ft.Unit]) -> tuple[str, list[dict]]:
    """`across-donors` or `within-specimen`, and for each split its name and the units for examples, validation and tests. No
    acquisition is in two parts, except that validation and examples share acquisitions where there is only one for both."""
    donors = sorted({u.donor for u in units})
    out = []
    if len(donors) > 1:
        for test, train, val in ft.donor_splits(donors):
            held = [i for i, u in enumerate(units) if u.donor == val] if val else []
            pool = [i for i, u in enumerate(units) if u.donor in train]
            if not held:
                held, pool = pool[::5], [i for i in pool if i not in pool[::5]]
            out.append({"name": test, "examples": pool, "validation": held,
                        "test": [i for i, u in enumerate(units) if u.donor == test]})
        return "across-donors", out
    each = sorted({u.volume for u in units})
    if len(each) < 2:
        raise ValueError(f"{volumes[0].set.id} has labels in one acquisition only, so examples and targets would share it")
    for v in each:
        pool = [i for i, u in enumerate(units) if u.volume != v]
        held = pool[::5] if len(pool) > 1 else pool
        out.append({"name": volumes[v].case.image, "examples": [i for i in pool if i not in held] or pool, "validation": held,
                    "test": [i for i, u in enumerate(units) if u.volume == v]})
    return "within-specimen", out


def draw(views: ft.Views, chosen: list[int], n: int, seed: int) -> list[tuple[int, list[int], int]]:
    """Places of n example views. The first views of a larger draw are those of a smaller one."""
    rng = np.random.default_rng(ft._seed("examples", seed))
    out = []
    for _ in range(n):
        v, start, _ = views.random(chosen, rng)
        out.append((v, start, 0))  # the thin axis is z, as in the views that are scored
    return out


def _moved(places: list, frm: ft.Views, to: ft.Views) -> list:
    """The same places at another level of the same volumes: crops with the same center."""
    out = []
    for v, start, thin in places:
        a, b = (volume.pyramid.levels[p.plan.level] for volume, p in ((frm.volumes[v], frm), (to.volumes[v], to)))
        half = [c / 2 for c in frm.plan.crop]
        center = [t + (o + h - 0.5) * u for t, o, h, u in zip(a.translation_um, start, half, a.voxel_um)]
        out.append((v, [round((c - t) / u - h + 0.5) for c, t, u, h in zip(center, b.translation_um, b.voxel_um, half)], thin))
    return out


def _groups(views: ft.Views, places: list, units: list[int], device) -> list[tuple[dict, torch.Tensor]]:
    only = [views.units[i] for i in units]
    return [views.batch([p], only, [0], ft.PLAIN, device)[:2] for p in places]


def tune(volumes: list[Volume], arms: dict[str, Callable], plan: ft.Plan, device, n: int = 4,
         log=print) -> tuple[Settings, list[dict]]:
    """The settings with the best mean Dice on the validation units, over all encoders and splits, with n example views."""
    units, _ = ft.units_of(volumes, plan)
    _, parts = splits(volumes, units)
    rows = [Settings(d, t, e) for d in OPTIONS["depth"] for t in OPTIONS["temperature"] for e in OPTIONS["examples"]]
    total = np.zeros((len(rows), 0))
    for arm, make in arms.items():
        encoder, cfg = make(0)
        views = ft.Views(volumes, units, plan, cfg)
        for part in parts:
            groups = _groups(views, draw(views, part["examples"], n, 0), part["examples"], device)
            held = views.tiles(part["validation"], plan.validation_views)
            only = [views.units[i] for i in part["validation"]]
            dice = []
            for s in rows:
                r = Readout(encoder.to(device), views.ontology, s, _is_vit(cfg)).learn(groups)
                dice.append(ft.score(r, views, held, only, torch.device(device), plan.batch)[0]["mean_dice"])
            total = np.concatenate([total, np.array(dice)[:, None]], 1)
        log(f"{arm}: best on validation {total[:, -len(parts):].mean(1).max():.3f}")
    mean = total.mean(1)
    return rows[int(mean.argmax())], [{**asdict(s), "dice": float(m)} for s, m in zip(rows, mean)]


def _is_vit(cfg) -> bool:
    return cfg.model.name in ("vit", "primus_m")


def run_one(volumes: list[Volume], arm: str, make: Callable, part: dict, scope: str, n: int, seed: int, plan: ft.Plan,
            settings: Settings, device, shift: int = 0) -> dict:
    """One cell: n example views of draw `seed`, from the level of the targets plus `shift`."""
    units, _ = ft.units_of(volumes, plan)
    encoder, cfg = make(seed)
    views = ft.Views(volumes, units, plan, cfg)
    places = draw(views, part["examples"], n, seed)
    shared = {views.units[i].volume for i in part["test"]} & {v for v, _, _ in places}
    if shared:
        raise AssertionError(f"example and target views share the acquisitions {sorted(shared)}")
    source = views
    if shift:
        source = ft.Views(volumes, [], replace(plan, level=plan.level + shift), cfg)
        groups = [source.batch([p], None, [0], ft.PLAIN, device)[:2] for p in _moved(places, views, source)]
    else:
        groups = _groups(views, places, part["examples"], device)
    r = Readout(encoder.to(device), views.ontology, settings, _is_vit(cfg)).learn(groups, seed)
    result, _ = ft.score(r, views, views.tiles(part["test"], plan.test_views), None, torch.device(device), plan.batch)
    s = volumes[0].set
    return {"set": s.id, "arm": arm, "scope": scope, "test_part": part["name"], "views": n, "draw": seed, "shift": shift,
            "settings": asdict(settings), "report_as": s.report_as, "provenance": s.provenance, "plan": asdict(plan),
            "encoder_sha256": getattr(encoder, "file_sha256", ""), "examples_per_class": [len(e) for e in r.examples],
            "voxel_um": list(volumes[0].pyramid.levels[plan.level].voxel_um), "test": result}


# ----- other programs, through files


def export(volumes: list[Volume], plan: ft.Plan, out: Path, counts=VIEWS, draws: int = 3, cfg=None) -> int:
    """Write every cell as `<cell>.npz` for a program that labels one view from others: `examples` (n, D, H, W) and `target`
    (m, D, H, W) raw intensities, `labels` (n, D, H, W) with 0 for background, k for the k-th class and -1 for not known,
    `voxel_um`, and `names`. The answer is `<cell>.labels.npy` (m, D, H, W), in the same numbers."""
    units, _ = ft.units_of(volumes, plan)
    scope, parts = splits(volumes, units)
    views = ft.Views(volumes, units, plan, cfg)
    out.mkdir(parents=True, exist_ok=True)
    cells = 0
    for i, part in enumerate(parts):
        targets = views.tiles(part["test"], plan.test_views)
        target = np.stack([views.cut(*p)[0].image for p in targets])
        for n in counts:
            for seed in range(draws):
                only = [views.units[j] for j in part["examples"]]
                cut = [views.cut(*p, [u for u in only if u.volume == p[0]]) for p in draw(views, part["examples"], n, seed)]
                np.savez_compressed(out / f"{volumes[0].set.id}-{i}-n{n}-d{seed}.npz", target=target,
                                    examples=np.stack([w.image for w, _ in cut]),
                                    labels=np.stack([np.where(known, w.labels, -1) for w, known in cut]).astype(np.int16),
                                    voxel_um=np.array(volumes[0].pyramid.levels[plan.level].voxel_um), names=views.ontology.names,
                                    cell=json.dumps({"part": i, "views": n, "draw": seed, "scope": scope, "plan": asdict(plan)}))
                cells += 1
    return cells


class _Answers(nn.Module):
    """Labels of another program in place of a model. They are given in the order of the views."""

    def __init__(self, labels: np.ndarray, ontology: Ontology):
        super().__init__()
        self.labels, self.paths, self.at = labels, ontology.paths(), 0

    def forward(self, g: dict) -> dict[str, torch.Tensor]:
        n = len(g["image"])
        y = self.labels[self.at:self.at + n]
        self.at += n
        on = np.concatenate([np.zeros((1, len(self.paths)), bool), self.paths])[y]  # a class and those around it
        return {"mask": torch.from_numpy(np.where(on, 20.0, -20.0)).permute(0, 4, 1, 2, 3).float()}


def score_files(volumes: list[Volume], folder: Path, arm: str, cfg) -> list[dict]:
    """The results of another program on the cells of `export`, in the form of `run_one`."""
    out = []
    for f in sorted(folder.glob("*.npz")):
        answer = f.with_name(f.stem + ".labels.npy")
        if not answer.exists():
            continue
        cell = json.loads(str(np.load(f)["cell"]))
        plan = ft.Plan(**{k: tuple(v) if isinstance(v, list) else v for k, v in cell["plan"].items()})
        units, _ = ft.units_of(volumes, plan)
        scope, parts = splits(volumes, units)
        part, views = parts[cell["part"]], ft.Views(volumes, units, plan, cfg)
        places, y = views.tiles(part["test"], plan.test_views), np.load(answer)
        if y.shape != (len(places), *plan.crop) or y.min() < 0 or y.max() > len(views.ontology):
            raise ValueError(f"{answer}: expected labels 0 to {len(views.ontology)} of the shape {(len(places), *plan.crop)}")
        result, _ = ft.score(_Answers(y, views.ontology), views, places, None, torch.device("cpu"), plan.batch)
        s = volumes[0].set
        out.append({"set": s.id, "arm": arm, "scope": scope, "test_part": part["name"], "views": cell["views"],
                    "draw": cell["draw"], "shift": 0, "settings": None, "report_as": s.report_as, "provenance": s.provenance,
                    "plan": cell["plan"], "voxel_um": list(volumes[0].pyramid.levels[plan.level].voxel_um), "test": result})
    return out


# ----- report


def report(results: list[dict]) -> str:
    """Markdown: mean Dice by the number of example views, the difference from random weights, the classes, and the effect of
    examples from a neighboring level."""
    if not results:
        return "No results.\n"
    r0, lines = results[0], []
    parts, arms = sorted({r["test_part"] for r in results}), sorted({r["arm"] for r in results})
    counts = sorted({r["views"] for r in results})
    unit = "donor" if r0["scope"] == "across-donors" else "acquisition"

    def mean(rows: list[dict], value) -> dict:
        """Over the test parts, after averaging over the draws, which are not independent samples of brains."""
        each = []
        for p in parts:
            x = [v for r in rows if r["test_part"] == p and (v := value(r)) is not None]
            each.append(float(np.mean(x)) if x else None)
        return interval(each)

    def text(i: dict, sign: str = "") -> str:
        if i["mean"] is None:
            return "none"
        return f"{i['mean']:{sign}.3f}" + (f" ({i['low']:{sign}.3f} to {i['high']:{sign}.3f})" if i["low"] is not None else "")

    def pick(arm: str, n: int, shift: int = 0) -> list[dict]:
        return [r for r in results if (r["arm"], r["views"], r["shift"]) == (arm, n, shift)]

    def dice(r: dict) -> float | None:
        return r["test"]["mean_dice"]

    def pairs(a: list[dict], b: list[dict]) -> list[dict]:
        other = {(r["test_part"], r["draw"]): dice(r) for r in b}
        return [{**r, "gap": dice(r) - o} for r in a if (o := other.get((r["test_part"], r["draw"]))) is not None and
                dice(r) is not None]

    head = "| Encoder | " + " | ".join(f"{n} view{'s' * (n > 1)}" for n in counts) + " |"
    rule = "| --- |" + " --- |" * len(counts)
    lines += [f"# {r0['set']}: labels from a few example views", "",
              "Secondary results; they do not enter gate A. " +
              ("Examples and targets are from different donors." if unit == "donor" else
               "**Within-specimen**: examples and targets are from different acquisitions of the same donor.") +
              f" Scores are {r0['report_as']} with labels of the kind: {r0['provenance']}. Intervals: 95 %, bootstrap over the "
              f"{unit}s, after averaging over the draws of examples; none with fewer than three. Test {unit}s: {len(parts)}.", "",
              "## Mean Dice", "", head, rule]
    lines += [f"| {a} | " + " | ".join(text(mean(pick(a, n), dice)) for n in counts) + " |" for a in arms]
    trained = [a for a in arms if a + "-scratch" in arms]
    if trained:
        lines += ["", "## Pretrained minus random weights, same examples", "", head, rule]
        lines += [f"| {a} | " + " | ".join(text(mean(pairs(pick(a, n), pick(a + '-scratch', n)), lambda r: r["gap"]), "+")
                                           for n in counts) + " |" for a in trained]
    most = counts[-1]
    lines += ["", f"## Classes, {most} views", "", "| Class | " + " | ".join(arms) + " |", "| --- |" + " --- |" * len(arms)]
    for name in r0["test"]["acquisitions"][0]["classes"]:
        def of(r: dict, name: str = name) -> float | None:
            x = [v for a in r["test"]["acquisitions"] if (v := a["classes"][name]["dice"]) is not None]
            return float(np.mean(x)) if x else None
        lines.append(f"| {name} | " + " | ".join(text(mean(pick(a, most), of)) for a in arms) + " |")
    shifts = sorted({r["shift"] for r in results} - {0})
    if shifts:
        lines += ["", "## Examples from a neighboring level minus examples from the level of the target", "",
                  "| Encoder | Level of the examples | " + " | ".join(f"{n} view{'s' * (n > 1)}" for n in counts) + " |",
                  "| --- | --- |" + " --- |" * len(counts)]
        lines += [f"| {a} | {s:+d} | " + " | ".join(text(mean(pairs(pick(a, n, s), pick(a, n)), lambda r: r["gap"]), "+")
                                                     for n in counts) + " |" for a in arms for s in shifts if pick(a, most, s)]
    return "\n".join(lines) + "\n"
