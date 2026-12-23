"""What `docs/runs/<run>/` holds of a run: its records without paths and names of machines, a figure of the losses, and
reconstructions of validation crops from the newest checkpoint."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..config import config_from_dict, resolve_path
from ..model.build import build_model
from ..storage import Layout
from ..structures.view import length_label, scale_bar
from . import checkpoint
from .loop import inputs
from .validate import RATIOS, FixedCrops

INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
HUES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # names, in this order
BLUES = ["#84b9f3", "#0e3d7e"]  # levels, from fine to coarse
PRIVATE = ("host", "pool", "slurm_job")


def without_paths(value, root: Path):
    """Records with absolute paths shortened: relative to the anyzoom root, or the last part of any other path."""
    if isinstance(value, dict):
        return {k: without_paths(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [without_paths(v, root) for v in value]
    if isinstance(value, str) and value.startswith(("/", "~")):
        p = Path(value).expanduser()
        return ("${ANYZOOM_ROOT}/" + p.relative_to(root).as_posix()).removesuffix("/.") if p.is_relative_to(root) else p.name
    return value


def _rows(path: Path) -> list[dict]:
    """The rows of a log. After a restart, rows of steps that were repeated replace the earlier ones."""
    rows = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        r = json.loads(line)
        rows = {s: x for s, x in rows.items() if s < r["step"]} if r["step"] in rows else rows
        rows[r["step"]] = r
    return list(rows.values())


def _plain(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=SOFT, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def loss_figure(train: list[dict], val: list[dict], out: Path, ratio: float = 0.75) -> None:
    """The loss for each dataset, geometry and level: thin lines for the training crops, lines with points for validation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, key in zip(axes, ("dataset", "geometry", "level")):
        field = f"loss_by_{key}"
        names = sorted({n for r in [*train, *val] for n in r.get(field, {})}, key=int if key == "level" else str)
        if key == "level":
            shade = LinearSegmentedColormap.from_list("blues", BLUES)
            color = {n: shade(i / max(len(names) - 1, 1)) for i, n in enumerate(names)}
        else:
            color = dict(zip(names, HUES))
        for n in names[: None if key == "level" else len(HUES)]:
            t = [(r["samples"], *r[field][n]) for r in train if n in r.get(field, {})]
            if t:
                x, y, w = np.array(t, float).T
                parts = np.array_split(np.arange(len(x)), min(100, len(x)))  # weighted means of up to 100 parts of the run
                ax.plot([x[p].mean() / 1e6 for p in parts], [np.average(y[p], weights=w[p]) for p in parts], color=color[n],
                        lw=1, alpha=0.55)
            v = [(r["samples"] / 1e6, r[field][n][str(ratio)]) for r in val if n in r.get(field, {})]
            ax.plot(*(np.array(v).T if v else ([], [])), color=color[n], lw=2, marker="o", ms=4, label=n)
        ax.set_title(f"By {key}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Samples (millions)", fontsize=9, color=SOFT)
        ax.locator_params(axis="x", nbins=6)
        _plain(ax)
        if names:
            ax.legend(fontsize=8, frameon=False, labelcolor=INK, ncols=2 if key == "level" else 1)
    axes[0].set_ylabel("Reconstruction loss", fontsize=9, color=SOFT)
    fig.suptitle(f"Lines with points: validation crops at mask ratio {ratio}. Thin lines: training crops.", fontsize=9,
                 color=SOFT)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


@torch.no_grad()
def reconstructions(model, crops: FixedCrops, ratio: float) -> list[dict]:
    """For each crop, the middle plane as numbers in [0, 1]: `crop`, `visible` (hidden patches not a number) and `filled`; and
    `um`, the width of one of its pixels in micrometres."""
    core = getattr(model.eval(), "mae", model)
    out: list = [None] * len(crops.crops)
    core.keep_images = True
    for j, batch in crops.batches:
        torch.manual_seed(j)
        groups = inputs(batch, "cpu")
        _, info = core(groups, mask_ratio=ratio)
        for g, x, images in zip(batch.get("groups", [batch]), groups, info["images"]):
            planes = {"crop": x["image"], **images}
            for k, i in enumerate(g["block"].tolist()):
                out[i] = {n: v[k, 0, v.shape[2] // 2].float().clamp(0, 1).numpy() for n, v in planes.items()}
                out[i]["um"] = float(x["spacing_um"][k][-1])
    core.keep_images = False
    return out


def draw_scale_bar(ax, shape: tuple[int, int], um: float, size: float = 7) -> None:
    """A scale bar with its length, at the lower right of an image of `shape` (rows, columns) whose pixels are `um` wide."""
    from matplotlib.patheffects import withStroke

    rows, cols = shape
    length = scale_bar(cols * um)
    w, x, y = length / um, cols * 0.95, rows * 0.93
    outline = [withStroke(linewidth=3, foreground="black")]
    ax.plot([x - w, x], [y, y], color="white", linewidth=2, solid_capstyle="butt", path_effects=outline)
    label = length_label(length).replace("um", "\u00b5m")
    ax.text(x - w / 2, y - rows * 0.025, label, color="white", fontsize=size, ha="center", va="bottom", path_effects=outline)


def reconstruction_figure(shown: list[tuple[dict, dict]], out: Path, per_row: int, ratio: float, step: int) -> None:
    """`shown` holds (crop of the list, planes) with `per_row` crops for each dataset and geometry in a row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = defaultdict(list)
    for c, planes in shown:
        rows[c["meta"]["dataset"], c["meta"]["geometry"]].append((c["meta"], planes))
    grey = matplotlib.colormaps["gray"].with_extremes(bad="#b6d5f8")
    fig, axes = plt.subplots(len(rows), 3 * per_row, figsize=(1.75 * 3 * per_row, 1.95 * len(rows) + 0.6), squeeze=False,
                             layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for line, ((dataset, geometry), items) in zip(axes, sorted(rows.items())):
        for k, (meta, planes) in enumerate(items):
            kinds = ("crop", ""), ("visible", "shown to the model"), ("filled", "filled in")
            for ax, (name, title) in zip(line[3 * k:], kinds):
                ax.imshow(planes[name], cmap=grey, vmin=0, vmax=1, interpolation="nearest")
                draw_scale_bar(ax, planes[name].shape, planes["um"], size=5)
                ax.set_title(title or f"level {meta['level']}, {max(meta['voxel_um']):.3g} µm", fontsize=7,
                             color=SOFT)
        line[0].text(-0.06, 0.5, f"{dataset}\n{geometry}", transform=line[0].transAxes, fontsize=8, color=INK, rotation=90,
                     ha="right", va="center")
    fig.suptitle(f"Middle plane of validation crops after {step:,} steps, {ratio:.0%} of the patches hidden.\n"
                 "Each filled-in patch has the true mean and contrast.", fontsize=8, color=SOFT)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def report(rd: Path, out: Path, ratio: float = 0.75, examples: int = 2) -> dict:
    cfg = config_from_dict(json.loads((rd / "config.yaml").read_text()))
    root = resolve_path(cfg.storage.root)
    out.mkdir(parents=True, exist_ok=True)
    record = json.loads((rd / "run.json").read_text())
    clean = without_paths({k: v for k, v in record.items() if k not in PRIVATE}, root)
    (out / "run.json").write_text(json.dumps(clean, indent=1) + "\n")
    (out / "config.yaml").write_text(json.dumps(without_paths(cfg.to_dict(), root), indent=1) + "\n")
    train, val = _rows(rd / "metrics.jsonl"), _rows(rd / "validation.jsonl")
    for name, rows in (("metrics.jsonl", train), ("validation.jsonl", val)):
        if rows:
            (out / name).write_text("".join(json.dumps(without_paths(r, root)) + "\n" for r in rows))
    if (rd / "MODEL_CARD.md").exists():
        shutil.copyfile(rd / "MODEL_CARD.md", out / "MODEL_CARD.md")
    if train:
        nearest = min(RATIOS, key=lambda r: abs(r - ratio))
        loss_figure(train, val, out / "loss.png", nearest)
    listed = json.loads(resolve_path(cfg.data.shard_list).read_text()).get("validation", []) if cfg.data.shard_list else []
    chosen, count = [], defaultdict(int)
    for c in listed:
        key = c["meta"]["dataset"], c["meta"]["geometry"]
        if count[key] < examples:
            count[key] += 1
            chosen.append(c)
    saved = checkpoint.checkpoints(rd)
    if chosen and saved and not cfg.student.teacher:  # a student fills in no patches
        model = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill)
        step = checkpoint.load_model(saved[-1], model)
        crops = FixedCrops(Layout.from_config(cfg).pool, chosen, cfg.data, cfg.model.modalities, cfg.model.markers,
                           cfg.sources.allowed_licenses)
        if crops.crops:
            planes = reconstructions(model, crops, ratio)
            reconstruction_figure(list(zip(crops.crops, planes)), out / "reconstruction.png", examples, ratio, step)
    return {"written": sorted(p.name for p in out.iterdir()), "samples": train[-1]["samples"] if train else 0,
            "last_validation": val[-1]["loss"] if val else None}
