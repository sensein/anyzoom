"""Pictures of the distortions of configs/distort.yaml: training crops as stored and with each kind.

    python distort_sheet.py kinds|coarse PIN.json OUT.png [key=value ...]       (from the repository root)

`kinds`: three crops at each of four voxel sizes. `coarse`: four crops of 30 to 300 um, with bends of strength 1, 2 and 4, a
squeeze with the true and with a wrong voxel size, and tears.

Only blocks that a run on the list may train on are shown. Yellow lines: a grid drawn on the tissue before it was distorted."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from anyzoom.config import load_config
from anyzoom.data import distort
from anyzoom.data.augment import draw, raw, render
from anyzoom.data.dataset import PinnedBatches, crop_block
from anyzoom.data.shapes import ORIENTATIONS
from anyzoom.storage import Layout
from anyzoom.train.validate import PLAIN

KINDS = {"turn and mirror": ["rotate", "mirror"], "stretch and shear": ["stretch", "shear", "depth_shear"], "bend": ["bend"],
         "strip joint": ["joint"], "tears that close": ["opening"], "crack, piece moved": ["crack"], "torn edge": ["tear"],
         "as drawn in training": None}
COARSE = {"bend, strength 1": ["bend"], "bend, strength 2": ["bend"], "bend, strength 4": ["bend"],
          "squeeze, true size given": ["squeeze"], "squeeze, wrong size given": ["wrong_size"], "tears inside": ["opening"],
          "tears, one from an edge": ["opening", "tear"]}
SIZES = ((2, 5), (12, 30), (40, 100), (110, 400))  # voxel size of the block in um


def main(mode: str, pin: str, out: str, *more: str) -> None:
    fig, _ = sheet(mode, pin, more)
    fig.savefig(Path(out), dpi=130, bbox_inches="tight")


def bar(ax, um: float, shape, room: float = 0.35) -> None:
    """A scale bar with its length on a dark box. `um`: the size of a voxel along x."""
    most = um * shape[1] * room
    length = 10 ** np.floor(np.log10(most))
    length *= max(k for k in (1, 2, 5) if k * length <= most)
    x, y = 0.03 * shape[1], shape[0]
    ax.add_patch(plt.Rectangle((0, 0.84 * y), length / um + 2 * x, 0.16 * y, color="black", lw=0))
    ax.plot([x, x + length / um], [0.965 * y] * 2, color="white", lw=2, solid_capstyle="butt")
    ax.text(x, 0.94 * y, f"{length / 1000:g} mm" if length >= 1000 else f"{length:g} µm", color="white", fontsize=7)
    ax.set_xlim(-0.5, shape[1] - 0.5)
    ax.set_ylim(shape[0] - 0.5, -0.5)


def sheet(mode: str, pin: str, more, extra: int = 0):
    """The figure, and its axes; `extra` rows stay empty."""
    kinds, sizes, number = (KINDS, SIZES, 3) if mode == "kinds" else (COARSE, ((30, 300),), 4)
    cfg = load_config(["configs/pilot.yaml", "configs/pilot1_vits_mae_stable.yaml", "configs/distort.yaml"],
                      [f"data.shard_list={pin}", *more])
    ds = PinnedBatches(Layout.from_config(cfg).pool, cfg.data, cfg.model.modalities, 256, 100,
                       allowed_licenses=cfg.sources.allowed_licenses)
    rng, d = np.random.default_rng(4), cfg.data.distort
    blocks, rows = ds.index["plane"], []
    order = rng.permutation(len(blocks))
    for lo, hi in sizes:
        taken: list[str] = []
        for b in order:
            m = blocks[b][3]
            of = m["dataset"]
            most = (of == "dandi-000108" or lo > 100) + (mode != "kinds")
            if len(taken) == number or not lo <= max(m["voxel_um"]) <= hi or taken.count(of) > most:
                continue
            block, m = ds._read("plane", int(b))
            v = np.transpose(block, ORIENTATIONS[m["thin_axis"]])
            v = v[len(v) // 2]
            w = np.log1p(v[100:400, 100:400].astype(float))
            smooth, down = (np.corrcoef(a[:, 1:].ravel(), a[:, :-1].ravel())[0, 1] for a in (w, w.T))
            if (w > 0).mean() < 0.9 or w.std() < 0.1 or any(m["asset"] == n["asset"] for _, n in rows):
                continue
            if of == "dandi-000108" and (not 0.2 < w.std() < 0.7 or not 0.6 < smooth < 0.985 or abs(smooth - down) > 0.1
                                         or abs(w.mean(0).std() / w.mean(1).std() - 1) > 0.5):  # only stripes or noise
                continue
            taken.append(of)
            rows.append((block, ds.measured(m)))
        if len(taken) < number:
            print(f"only {len(taken)} blocks for {lo} to {hi} um")
    fig, axes = plt.subplots(len(rows) + extra, len(kinds) + 1, figsize=(2.1 * (len(kinds) + 1), 2.32 * (len(rows) + extra)))
    names = ["as stored", *kinds]
    for i, (block, m) in enumerate(rows):
        axis, crop = ORIENTATIONS[m["thin_axis"]], [1, 256, 256]
        shape = [block.shape[a] for a in axis]
        vox, place = np.array([m["voxel_um"][a] for a in axis]), ([shape[0] // 2, 110, 110], [1, 292, 292])
        for j, name in enumerate(names):
            bend = on = None
            if j:
                on = kinds[name]
                c = d if on is None else {k: (float(k[:-5] in on) if k.endswith("_prob") else v) for k, v in d.items()}
                if "strength" in name:
                    c["bend_strength"] = float(name.split()[-1])
                for seed in range(200):  # a joint has to lie in the inner part of the crop
                    bend = distort.draw(c, shape, vox, crop, 292 / 256, (np.array(place[0]) + np.array(place[1]) / 2) * vox,
                                        m["modality"], axis, np.random.default_rng([i, 0 if "strength" in name else j, seed]))
                    if bend is None or name != "strip joint" and on != ["opening"]:
                        break
                    if bend.edge and abs(bend.edge.at) < 0.3 * bend.spacing[1] * 256:
                        break
                    if bend.openings and bend.openings[0].half > bend.spacing.max() and all(
                            np.abs(o.centre[1:]).max() < 0.3 * bend.spacing[1:].min() * 256 for o in bend.openings):
                        break
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if not i:
                ax.set_title(name, fontsize=8)
            if j and on and bend is None:
                ax.text(0.5, 0.5, "light sheet only" if name == "strip joint" else "too fine or coarse", ha="center", fontsize=7)
                continue
            t, size, _, base = crop_block(block, np.array(m["voxel_um"]), crop, m["thin_axis"], None, place=place, bend=bend,
                                          offset=True)
            p = draw(t, m["modality"], {**PLAIN, "seam_prob": 1e-9, "seam_step": 0.5}, np.random.default_rng([i, j]), base=base,
                     seam=bend.seam() if bend else None)
            p = torch.from_numpy(p)[None]
            ax.imshow(render(raw(t[None], p), p)[0, 0].numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                      aspect=size[1] / size[2])
            if bend and on and {"stretch", "bend", "squeeze", "wrong_size", "opening"} & set(on):
                q = np.stack(np.meshgrid([0], np.arange(0, 256, 4), np.arange(0, 256, 4), indexing="ij"), -1)
                a, b, *numbers = bend.branches(bend.points(q))
                wa, wb = bend.shares(*numbers)
                at = np.where((wa + wb > 0)[..., None], bend.voxels(np.where(wb[..., None] > wa[..., None], b, a)), np.nan)[0]
                for c in (1, 2):
                    ax.contour(q[0, :, 0, 1], q[0, 0, :, 2], at[..., c], levels=np.arange(0, 512, 64), colors="yellow",
                               linewidths=0.4)
            bar(ax, size[2], t.shape[1:])
            label = f"{size[1]:.3g} x {size[2]:.3g} µm"
            if name == "strip joint":
                label += f", {np.linalg.norm(bend.shift):.0f} µm"
            elif name.startswith("crack"):
                label += f", gap {bend.width:.0f} µm"
            elif bend and bend.openings:
                label += ", " + ", ".join(f"{o.length / 1000:.1f} x {2 * o.half / 1000:.1f} mm" for o in bend.openings)
            elif name.startswith("squeeze"):
                true = bend.local()[0].mean(0)
                label += f" (true {true[1]:.3g} x {true[2]:.3g}, stored {vox[1] * 292 / 256:.3g} x {vox[2] * 292 / 256:.3g})"
            ax.set_xlabel(label, fontsize=6 if len(label) < 50 else 4.6, labelpad=2)
        what = {"lightsheet": "Light sheet", "xray": "HiP-CT", "mri": "MRI"}.get(m["modality"], m["modality"])
        axes[i, 0].set_ylabel(f"{what}, level {m['level']}", fontsize=7)
        print(i, m["asset"], m["level"], m["voxel_um"])
    fig.tight_layout(pad=0.4, h_pad=1.2)
    return fig, axes


if __name__ == "__main__":
    main(*sys.argv[1:])
