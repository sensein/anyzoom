"""Three inputs to the same linear head on the same labels: brightness and contrast without a model, frozen random weights,
frozen trained weights (issue 26; section 6 of the plan of 23 December 2026).

Same places for all: neighboring crops over the labels, one display (the one scores use), one token grid, one prediction per
token, spread over its voxels. 384 numbers per token for every input. The head is one linear layer; its weight decay, and for
the networks the depth of the features, are chosen from a grid: 24 settings for a network (4 depths, 6 decays), 6 for
brightness and contrast.

Only development donors are read: every path is checked with `HeldOut.for_development` before it is opened. Two tables. The
main one decides: two donors in the head, one that chooses the settings and one that is scored. The early check, settings tuned
on the same donors, decides nothing: each donor left out once, the other three in the head, with the settings that are best on
average over these same donors, so it leans to the good side. The verdict (`verdict`) is read from the main table only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import finetune as ft
from .config import load_config
from .evalsets import Volume, load_sets
from .fetchd import make_fetcher
from .heldout import HeldOut
from .metrics import BINS, scores
from .storage import Layout

DECAYS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
DEPTHS = 4  # taps of the networks
DIM = 384
SEEDS = (0, 1, 2)  # weights of the random networks
MAX_ITER = 300  # steps of the head
WINDOWS = (1, 2, 4, 8, 0)  # side of the window around a token, in tokens; 0: the whole crop
PERCENTILES = (10, 25, 50, 75, 90)


def window_stats(x: torch.Tensor, patch: int, side: int) -> torch.Tensor:
    """Mean, spread, mean absolute step along each axis and percentiles of the voxels in a window of `side` tokens around each
    token of a cube `x`: (tokens, 10). A window is moved inward at the border; large ones are read at every `side`-th voxel."""
    n = x.shape[0] // patch
    size = x.shape[0] if side == 0 else min(side * patch, x.shape[0])
    at = [min(max(i * patch + patch // 2 - size // 2, 0), x.shape[0] - size) for i in range(n)]
    step = max(size // patch, 1)
    steps = [torch.diff(x, dim=a, append=x.narrow(a, x.shape[a] - 1, 1)).abs() for a in range(3)]
    stack = torch.stack([x, *steps])
    blocks = torch.stack([stack[:, z:z + size:step, y:y + size:step, w:w + size:step] for z in at for y in at for w in at])
    flat = blocks.flatten(2)  # (tokens, 4, voxels)
    q = torch.quantile(flat[:, 0].float(), torch.tensor(PERCENTILES, device=x.device) / 100, dim=1).T
    return torch.cat([flat[:, 0].mean(1, keepdim=True), flat[:, 0].std(1, keepdim=True), flat[:, 1:].mean(2), q], 1)


def baseline_features(image: torch.Tensor, patch: int, windows) -> torch.Tensor:
    """Features of a cube without a model, (tokens, 10 * windows)."""
    return torch.cat([window_stats(image, patch, w) for w in windows], 1)


def token_counts(labels: torch.Tensor, known: torch.Tensor, patch: int, classes: int) -> torch.Tensor:
    """Known voxels of each class in each token of a cube of labels (1 .. classes): (tokens, classes)."""
    one = F.one_hot(torch.where(known, labels.long(), 0), classes + 1)[..., 1:].permute(3, 0, 1, 2).float()
    return (F.avg_pool3d(one[None], patch)[0] * patch**3).round().flatten(1).T


@torch.no_grad()
def extract(volume: Volume, plan: ft.Plan, cfg, encoders: dict, device,
            distorted: dict | None = None) -> tuple[dict, torch.Tensor]:
    """For one donor the features of every input at the tokens that hold a labeled voxel, and their class counts.

    `encoders` maps a name to an encoder. Networks give (tokens, depths, DIM), the baselines (tokens, numbers).
    With `distorted` (`data.distort`) every view is distorted, by its place alone, and its labels with it."""
    units, _ = ft.units_of([volume], plan)
    views = ft.Views([volume], units, plan, cfg)
    places = views.tiles(list(range(len(units))))
    got: dict[str, list] = {n: [] for n in ("patch", "crop", *encoders)}
    counts = []
    classes, p = len(views.ontology), plan.patch[0]
    for place in places:
        seed = ft._seed("distorted", *place) if distorted else 0
        g, _, _, (w,) = views.batch([place], None, [seed], ft.PLAIN, device, distorted)
        image = g["image"][0, 0]
        c = token_counts(torch.from_numpy(w.labels.copy()).to(device), torch.from_numpy(w.known.copy()).to(device), p, classes)
        keep = c.sum(1) > 0
        if not keep.any():
            continue
        counts.append(c[keep].cpu())
        got["patch"].append(baseline_features(image, p, WINDOWS[:1])[keep].cpu())
        got["crop"].append(baseline_features(image, p, WINDOWS)[keep].cpu())
        for name, encoder in encoders.items():
            n = len(encoder.blocks)
            taps = [round(n * i / DEPTHS) for i in range(1, DEPTHS + 1)]
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                maps = encoder.features(g, taps)
            got[name].append(torch.stack([m[0].float().flatten(1).T[keep] for m, _ in maps], 1).cpu())
    return {n: torch.cat(v) for n, v in got.items()}, torch.cat(counts)


def prepare(train: torch.Tensor, others: list[torch.Tensor], lift: bool, components: int) -> list[torch.Tensor]:
    """Scale by the training donors; bring the baseline to DIM numbers with a fixed random layer and a GELU; with `components`,
    keep that many principal components of the training donors."""
    mean, spread = train.mean(0), train.std(0).clamp_min(1e-6)
    out = [(x - mean) / spread for x in (train, *others)]
    if lift:
        w = torch.randn(train.shape[1], DIM, generator=torch.Generator().manual_seed(0)).to(train) / train.shape[1] ** 0.5
        out = [F.gelu(x @ w) for x in out]
    if components:
        mean = out[0].mean(0)
        v = torch.linalg.svd(out[0] - mean, full_matrices=False)[2][:components].T
        out = [(x - mean) @ v for x in out]
    mean, spread = out[0].mean(0), out[0].std(0).clamp_min(1e-6)
    return [(x - mean) / spread for x in out]


def head(x: torch.Tensor, counts: torch.Tensor, decay: float):
    """One linear layer fitted to the class shares of the tokens, each token weighted by its labeled voxels (convex)."""
    target = counts / counts.sum()
    w = torch.zeros(x.shape[1], counts.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(counts.shape[1], device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=MAX_ITER, line_search_fn="strong_wolfe", tolerance_grad=1e-7)

    def closure():
        opt.zero_grad()
        loss = -(target * F.log_softmax(x @ w + b, 1)).sum() + decay * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    state = opt.state[w]  # L-BFGS keeps its counts with the first parameter
    converged = state["n_iter"] < MAX_ITER and state["func_evals"] < opt.param_groups[0]["max_eval"]
    return lambda y: F.softmax(y @ w.detach() + b.detach(), 1), bool(converged)


def evaluate(prob: torch.Tensor, counts: torch.Tensor, names: list[str]) -> dict:
    """Voxel scores from one prediction per token and the labeled voxels of each class in each token."""
    p, c = prob.cpu().numpy(), counts.cpu().numpy().astype(np.int64)
    k = c.shape[1]
    cm = np.zeros((k + 1, k + 1), np.int64)
    for j in range(k):
        cm[1:, j + 1] = c[p.argmax(1) == j].sum(0)
    total = c.sum(1)
    hist = np.zeros((k, 2, BINS), np.int64)
    for i in range(k):
        b = np.clip((p[:, i] * BINS).astype(np.int64), 0, BINS - 1)
        hist[i, 1] = np.bincount(b, c[:, i], BINS)
        hist[i, 0] = np.bincount(b, total - c[:, i], BINS)
    return scores(cm, hist, names)


def ceiling(counts: torch.Tensor, names: list[str]) -> dict:
    """One label per token, taken from the truth (its most frequent class): what one prediction per token can reach. It gets
    the most voxels right; a few other choices could give a slightly higher Dice."""
    return evaluate(counts / counts.sum(1, keepdim=True), counts, names)


def majority(train_counts: torch.Tensor, counts: torch.Tensor, names: list[str]) -> dict:
    """The floor: every voxel is the most frequent class of the training donors."""
    prior = train_counts.sum(0) / train_counts.sum()
    return evaluate(prior.expand(len(counts), -1), counts, names)


class Inputs:
    """The inputs to compare: name -> (the features to use, whether to lift, the depths that may be chosen)."""

    def __init__(self, data: dict, device, components: int):
        self.data, self.device, self.components = data, device, components
        self.names = [n for n in next(iter(data.values()))[0]]

    def depths(self, name: str) -> list:
        return [None] if name in ("patch", "crop") else list(range(DEPTHS))

    def run(self, name: str, depth, decay: float, train: list[str], test: str, classes: list[str]) -> dict:
        def x(d):
            f = self.data[d][0][name]
            return (f if depth is None else f[:, depth]).to(self.device)

        counts = torch.cat([self.data[d][1] for d in train]).to(self.device)
        a, b = prepare(torch.cat([x(d) for d in train]), [x(test)], depth is None, self.components)
        predict, converged = head(a, counts, decay)
        return {**evaluate(predict(b), self.data[test][1], classes), "converged": converged}

    def settings(self) -> list[tuple]:
        return [(n, d, w) for n in self.names for d in self.depths(n) for w in DECAYS]


def choose(inputs: Inputs, donors: list[str], classes: list[str]) -> dict:
    """For each input the depth and weight decay with the best mean Dice over the donors, each left out in turn."""
    out = {}
    for name in inputs.names:
        best = None
        for depth in inputs.depths(name):
            for decay in DECAYS:
                d = np.mean([inputs.run(name, depth, decay, [o for o in donors if o != t], t, classes)["mean_dice"]
                             for t in donors])
                if best is None or d > best[0]:
                    best = d, depth, decay
        out[name] = {"depth": best[1], "decay": best[2], "selection_dice": float(best[0])}
        print(name, out[name], flush=True)
    return out


def development(inputs: Inputs, donors: list[str], classes: list[str]) -> list[dict]:
    """Each development donor scored once, with depth and weight decay chosen on another and the head from the rest."""
    rows = []
    for test, train, val in ft.donor_splits(donors):
        for name in inputs.names:
            found = [(inputs.run(name, d, w, train, val, classes)["mean_dice"], d, w)
                     for d in inputs.depths(name) for w in DECAYS]
            _, depth, decay = max(found, key=lambda t: t[0])
            rows.append({"donor": test, "input": name, "depth": depth, "decay": decay,
                         "test": inputs.run(name, depth, decay, train, test, classes)})
        rows += floors(inputs, train, test, classes)
    return rows


def floors(inputs: Inputs, train: list[str], test: str, classes: list[str]) -> list[dict]:
    counts = torch.cat([inputs.data[d][1] for d in train])
    return [{"donor": test, "input": "majority", "test": majority(counts, inputs.data[test][1], classes)},
            {"donor": test, "input": "ceiling", "test": ceiling(inputs.data[test][1], classes)}]


def early_check(inputs: Inputs, settings: dict, donors: list[str], classes: list[str]) -> list[dict]:
    """Each donor left out once, the head from all others, with the settings that `choose` took from these same donors."""
    rows = []
    for test in donors:
        train = [d for d in donors if d != test]
        for name in inputs.names:
            s = settings[name]
            rows.append({"donor": test, "input": name, "depth": s["depth"], "decay": s["decay"],
                         "test": inputs.run(name, s["depth"], s["decay"], train, test, classes)})
        rows += floors(inputs, train, test, classes)
    return rows


def per_donor(rows: list[dict]) -> dict[str, dict[str, float]]:
    """donor -> mean Dice over the classes of `trained`, `brightness` (contrast over the whole crop) and `random` (the mean over
    the seeds)."""
    out = {}
    for d in dict.fromkeys(r["donor"] for r in rows):
        mine = {r["input"]: r["test"]["mean_dice"] for r in rows if r["donor"] == d}
        out[d] = {"trained": mine["trained"], "brightness": mine["crop"],
                  "random": float(np.mean([v for n, v in mine.items() if n.startswith("random")]))}
    return out


def verdict(rows: list[dict]) -> dict:
    """The rule of docs/pilot-analysis.md (23 December 2026): A is better than B if the mean Dice over the classes, without
    background, is higher in at least 3 of 4 donors and the mean of the differences of the donors is above zero."""
    scores_of = per_donor(rows)
    need = math.ceil(0.75 * len(scores_of))
    out = {}
    for other in ("brightness", "random"):
        diff = [v["trained"] - v[other] for v in scores_of.values()]
        higher = sum(x > 0 for x in diff)
        out[f"trained against {other}"] = {"higher": higher, "donors": len(diff), "needed": need, "mean_difference":
                                           float(np.mean(diff)), "better": bool(higher >= need and np.mean(diff) > 0)}
    return out


def differences(rows: list[dict]) -> str:
    """Markdown: per donor the differences of the mean Dice."""
    lines = ["| Donor | Random minus brightness | Trained minus random | Trained minus brightness |", "| --- | --- | --- | --- |"]
    for d, v in per_donor(rows).items():
        lines.append(f"| {d} | {v['random'] - v['brightness']:+.3f} | {v['trained'] - v['random']:+.3f} | "
                     f"{v['trained'] - v['brightness']:+.3f} |")
    return "\n".join(lines) + "\n"


def words(found: dict) -> str:
    whom = {"trained against brightness": "brightness and contrast over the whole crop",
            "trained against random": "random weights"}
    return "".join(f"- Trained features are {'' if v['better'] else 'NOT '}better than {whom[k]}: higher in {v['higher']} of "
                   f"{v['donors']} donors (needed: {v['needed']}), mean difference {v['mean_difference']:+.3f} Dice.\n"
                   for k, v in found.items())


def table(rows: list[dict], classes: list[str]) -> str:
    """Markdown: per donor and input the Dice of each class, its mean, balanced accuracy and PR-AUC; prevalence per donor;
    the random networks also as mean and range over their seeds."""
    def f(x):
        return "none" if x is None else f"{x:.3f}"

    columns = 6 + 2 * len(classes)
    lines = ["| Donor | Input | " + " | ".join(f"Dice {c}" for c in classes) + " | Mean Dice | Balanced acc. | MCC | "
             + " | ".join(f"PR-AUC {c}" for c in classes) + " | Depth, decay | Head |", "|" + " --- |" * (columns + 1)]
    for d in dict.fromkeys(r["donor"] for r in rows):
        mine = {r["input"]: r["test"] for r in rows if r["donor"] == d}
        for r in (r for r in rows if r["donor"] == d):
            name, t = r["input"], r["test"]
            setting, state = "", ""
            if "decay" in r:
                depth = "" if r["depth"] is None else f"{r['depth'] + 1}, "
                setting = f"{depth}{r['decay']:g}" + (" (end of grid)" if r["decay"] in (DECAYS[0], DECAYS[-1]) else "")
                state = "converged" if t["converged"] else f"NOT converged in {MAX_ITER} steps"
            lines.append(f"| {d} | {name} | " + " | ".join(f(t["classes"][c]["dice"]) for c in classes)
                         + f" | {f(t['mean_dice'])} | {f(t['balanced_accuracy'])} | {f(t['mcc'])} | "
                         + " | ".join(f(t["classes"][c]["pr_auc"]) for c in classes) + f" | {setting} | {state} |")
        random = [t["mean_dice"] for n, t in mine.items() if n.startswith("random")]
        share = ", ".join(f"{c} {f(mine['majority']['classes'][c]['prevalence'])}" for c in classes)
        of_random = (f"random, {len(random)} seeds: mean Dice {f(float(np.mean(random)))} "
                     f"(range {f(min(random))} to {f(max(random))}); ") if random else ""
        lines.append(f"| {d} | {of_random}prevalence: {share} |" + " |" * columns)
    return "\n".join(lines) + "\n\n" + spread(rows, classes)


def spread(rows: list[dict], classes: list[str]) -> str:
    """Markdown: per input the mean over the donors and their smallest and largest value, per class and for the mean Dice, with
    the prevalence of each class. The random networks are first averaged over their seeds in each donor."""
    def over(x):
        x = [v for v in x if v is not None]
        return f"{np.mean(x):.3f} ({min(x):.3f} to {max(x):.3f})" if x else "none"

    def pick(t, what, c):
        return t[what] if c is None else t["classes"][c][what]

    of: dict[str, dict[str, list]] = {}
    for r in rows:
        name = "random" if r["input"].startswith("random") else r["input"]
        of.setdefault(name, {}).setdefault(r["donor"], []).append(r["test"])
    lines = ["Over donors: mean (smallest to largest).", "",
             "| Input | " + " | ".join(f"Dice {c}" for c in classes) + " | Mean Dice | Balanced acc. | MCC | "
             + " | ".join(f"PR-AUC {c}" for c in classes) + " |", "|" + " --- |" * (4 + 2 * len(classes))]
    for name, donors in of.items():
        cells = []
        overall = [("mean_dice", None), ("balanced_accuracy", None), ("mcc", None)]
        for what, c in [("dice", c) for c in classes] + overall + [("pr_auc", c) for c in classes]:
            values = []
            for tests in donors.values():
                x = [v for t in tests if (v := pick(t, what, c)) is not None]
                values.append(float(np.mean(x)) if x else None)
            cells.append(over(values))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    share = [over([t["test"]["classes"][c]["prevalence"] for t in rows if t["input"] == "majority"]) for c in classes]
    lines += ["| prevalence of the class | " + " | ".join(share) + " |" + " |" * (3 + len(classes))]
    return "\n".join(lines) + "\n"


def report(strict: list[dict], early: list[dict], classes: list[str], components: int = 0) -> str:
    head_line = "**Early check on development donors, not a validation.**\n\n"
    out = f"{head_line}## Main table: settings chosen on another donor, two donors in the head\n\n"
    out += ("The repeat on principal components decides nothing.\n" if components else words(verdict(strict)))
    out += "\n" + differences(strict) + "\n" + table(strict, classes)
    out += f"\n{head_line}## Early check, settings tuned on the same donors (decides nothing)\n\n"
    out += differences(early) + "\n" + table(early, classes)
    out += "\nNetworks choose among 24 settings (4 depths, 6 weight decays), brightness and contrast among 6. "
    return out + "`ceiling` is one label per token taken from the truth; `majority` is the most frequent training class.\n"


def development_paths(which, donors: list[str]) -> None:
    """PermissionError unless every file that would be opened for these donors belongs to a development donor, by its path."""
    cases = {c.specimen: c for c in which.cases}
    if unknown := sorted(set(donors) - set(cases)):
        raise SystemExit(f"{which.id} has no case of {unknown}")
    heldout = HeldOut.load()
    for donor in donors:
        c = cases[donor]
        for path in (c.image, c.labels, c.mask):
            if path:
                heldout.for_development(which.source["dandiset"], path)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encoder", required=True, help="encoder.pt of the trained run")
    p.add_argument("--set", required=True, dest="dev_set", help="evaluation set of the development donors")
    p.add_argument("--donors", nargs="+", required=True)
    p.add_argument("--components", type=int, default=0, help="64: the repeat on principal components")
    p.add_argument("--distort", default="", help="configs/distort.yaml: the same test on distorted views")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--config", default="configs/pilot.yaml", help="for the fetch cache and the converted files")
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    tag = (f"-pc{a.components}" if a.components else "") + ("-distorted" if a.distort else "")
    distorted = yaml.safe_load(Path(a.distort).read_text())["data"]["distort"] if a.distort else None
    development_paths(load_sets()[a.dev_set], a.donors)  # before anything is opened

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, cfg = ft.encoder_from(a.encoder, None)(0)
    plan = ft.Plan(unit="acquisition")
    scratch = ft.scratch_of(a.encoder)
    encoders = {f"random-{s}": scratch(s)[0].to(device).eval() for s in SEEDS}
    encoders["trained"] = ft.encoder_from(a.encoder, None)(0)[0].to(device).eval()

    here = load_config([a.config])
    fetcher = make_fetcher(here, mode="direct")
    sets, data, classes = load_sets(), {}, None
    try:
        for donor in a.donors:
            volume = sets[a.dev_set].open(donor, fetcher, Layout.from_config(here).converted, training=True)
            margin = max(plan.crop) * max(volume.pyramid.levels[plan.level].voxel_um)
            data[donor] = extract(volume.cached([plan.level], margin), plan, cfg, encoders, device, distorted)
            classes = classes or [c.name for c in volume.set.ontology.classes]
            print(donor, len(data[donor][1]), "labeled tokens", flush=True)
    finally:
        fetcher.close()

    inputs = Inputs(data, device, a.components)
    settings = choose(inputs, a.donors, classes)
    early, strict = early_check(inputs, settings, a.donors, classes), development(inputs, a.donors, classes)
    (a.out / f"three-inputs{tag}.json").write_text(json.dumps(
        {"encoder": a.encoder, "plan": {"crop": plan.crop, "patch": plan.patch}, "donors": a.donors, "distort": distorted or {},
         "settings": settings,
         "verdict": None if a.components else verdict(strict), "early_check": early, "strict": strict}, indent=1))
    text = report(strict, early, classes, a.components)
    (a.out / f"three-inputs{tag}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
