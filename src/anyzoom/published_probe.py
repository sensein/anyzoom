"""The test with three inputs for published weights, taken as they are, beside a trained encoder (`anyzoom.three_inputs`).

    python -m anyzoom.published_probe --published configs/pilot2c_openmind.yaml --encoder vit_s=RUN/encoder.pt \
        --set development_layers --donors I55 I63 I64 EXC022 --out DIR

Inputs: brightness of the patch, brightness and contrast of the crop, the published architecture from random weights (3 seeds),
the published weights in four ways, and each `--encoder`. Labeled tokens, settings, head and tables are those of
`anyzoom.three_inputs`. The published weights get:

    published        the view as every other input gets it (the input that decides)
    published-z      the same 80 voxels, z-scored by the mean and spread of the voxels above 0 of the whole volume
    published-z160   z-scored, in a crop of 160 voxels (the size they were trained on) around the same tokens
    published-z1mm   the volume averaged to voxels of about 1 mm and z-scored, 160 voxels around the view; the features are
                     read at the centers of the same tokens

Features and the scores of each input are kept in `--out`, and a second start reads them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import finetune as ft
from . import three_inputs as ti
from .config import load_config
from .evalsets import _read, load_sets
from .fetchd import make_fetcher
from .init import entry
from .storage import Layout

WIDE = 160  # voxels: the crop the published weights were trained on


def block_mean(x: torch.Tensor, f: int) -> torch.Tensor:
    """Means of blocks of f x f x f voxels; a rest that does not fill a block is left out."""
    return F.avg_pool3d(x[None, None], f)[0, 0]


def window(x: torch.Tensor, start, size: int) -> torch.Tensor:
    """A cube of `size` voxels of `x` from `start`, 0 outside."""
    out = x.new_zeros((size,) * 3)
    lo = [min(max(s, 0), n) for s, n in zip(start, x.shape)]
    hi = [max(min(s + size, n), a) for s, n, a in zip(start, x.shape, lo)]
    out[tuple(slice(a - s, b - s) for a, b, s in zip(lo, hi, start))] = x[tuple(slice(a, b) for a, b in zip(lo, hi))]
    return out


def token_places(origin, factor: int, start, tokens: int, patch: int) -> torch.Tensor:
    """Where the centers of the tokens of a view lie in a crop of `WIDE` voxels that are `factor` times as large, as the
    coordinates of `grid_sample` (align_corners=False). `origin`: first voxel of the view; `start`: first voxel of the crop."""
    axes = [2 * ((o + i * patch + patch / 2) / factor - s) / WIDE - 1
            for o, s in zip(origin, start) for i in [torch.arange(tokens, dtype=torch.float32)]]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([x, y, z], -1)


def maps_of(encoder, image: torch.Tensor, spacing, g: dict, device) -> torch.Tensor:
    """(depths, dim, gz, gy, gx) of one cube, at the depths of `three_inputs.extract`."""
    n = len(encoder.blocks)
    taps = [round(n * i / ti.DEPTHS) for i in range(1, ti.DEPTHS + 1)]
    h = {**g, "image": image[None, None], "spacing_um": torch.tensor([list(spacing)], dtype=torch.float32, device=device)}
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        out = encoder.features(h, taps)
    return torch.stack([m[0].float() for m, _ in out])


def tokens(maps: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    return maps.flatten(2).permute(2, 0, 1)[keep].cpu()


@torch.no_grad()
def extract(volume, whole: torch.Tensor, corner, plan, cfg, encoders: dict, published, mean: float, std: float,
            device) -> tuple[dict, torch.Tensor]:
    """As `three_inputs.extract`, on the same views and tokens, with the published weights also on their own input.
    `whole`: the image of the whole volume and `corner` the position of its first voxel in um; `volume`: the part around the
    labels, from which the views are cut."""
    units, _ = ft.units_of([volume], plan)
    views = ft.Views([volume], units, plan, cfg)
    places = views.tiles(list(range(len(units))))
    some = whole[::4, ::4, ::4]
    mu, sd = float(some[some > 0].mean()), float(some[some > 0].std())
    voxel = volume.pyramid.levels[plan.level].voxel_um
    factor = max(1, round(1000 / float(np.mean(voxel))))
    small = block_mean(whole, factor)
    mu1, sd1 = float(small[small > 0].mean()), float(small[small > 0].std())
    def scaled(x, m, s):  # the encoder reads (image - mean) / std, so this gives it the z-score
        return (x - m) / s * std + mean

    got: dict[str, list] = {}
    counts, p, classes = [], plan.patch[0], len(views.ontology)
    for place in places:
        g, _, _, (w,) = views.batch([place], None, [0], ft.PLAIN, device)
        image = g["image"][0, 0]
        c = ti.token_counts(torch.from_numpy(w.labels.copy()).to(device), torch.from_numpy(w.known.copy()).to(device), p, classes)
        keep = c.sum(1) > 0
        if not keep.any():
            continue
        counts.append(c[keep].cpu())
        got.setdefault("patch", []).append(ti.baseline_features(image, p, ti.WINDOWS[:1])[keep].cpu())
        got.setdefault("crop", []).append(ti.baseline_features(image, p, ti.WINDOWS)[keep].cpu())
        for name, encoder in encoders.items():
            got.setdefault(name, []).append(tokens(maps_of(encoder, image, w.voxel_um, g, device), keep))

        origin = [round(float((o - t) / v)) for o, t, v in zip(w.origin_um, corner, voxel)]
        near = window(whole, origin, plan.crop[0])
        if not np.array_equal(near.numpy(), np.where(w.image == 0, near.numpy(), w.image)):  # outside the kept part a view is 0
            raise ValueError(f"{volume.case.specimen}: the whole volume and the view at {origin} do not agree")
        got.setdefault("published-z", []).append(tokens(maps_of(published, scaled(near.to(device), mu, sd), w.voxel_um, g,
                                                                device), keep))
        margin, n = (WIDE - plan.crop[0]) // 2, plan.crop[0] // p
        wide = window(whole, [o - margin for o in origin], WIDE).to(device)
        m = maps_of(published, scaled(wide, mu, sd), w.voxel_um, g, device)
        a = margin // p
        got.setdefault("published-z160", []).append(tokens(m[:, :, a:a + n, a:a + n, a:a + n], keep))
        start = [round((o + plan.crop[0] / 2) / factor - WIDE / 2) for o in origin]
        coarse = window(small, start, WIDE).to(device)
        m = maps_of(published, scaled(coarse, mu1, sd1), [v * factor for v in w.voxel_um], g, device)
        at = token_places(origin, factor, start, n, p).to(device)
        m = F.grid_sample(m, at[None].expand(len(m), -1, -1, -1, -1), align_corners=False, padding_mode="border")
        got.setdefault("published-z1mm", []).append(tokens(m, keep))
    return {k: torch.cat(v) for k, v in got.items()}, torch.cat(counts)


def score(data: dict, name: str, donors: list[str], classes: list[str], device) -> dict:
    """Settings, both tables, and floor and ceiling for one input."""
    inputs = ti.Inputs(data, device, 0)
    inputs.names = [name]
    settings = ti.choose(inputs, donors, classes)
    return {"settings": settings[name], "strict": ti.development(inputs, donors, classes),
            "early": ti.early_check(inputs, settings, donors, classes)}


def compare(rows: list[dict], a: str, b: str) -> dict:
    """Mean Dice of input `a` minus input `b` in each donor; `random` is the mean of its seeds."""
    def of(donor, name):
        x = [r["test"]["mean_dice"] for r in rows if r["donor"] == donor and
             (r["input"] == name or (name == "random" and r["input"].startswith("random")))]
        return float(np.mean(x))
    diff = {d: of(d, a) - of(d, b) for d in dict.fromkeys(r["donor"] for r in rows)}
    return {"a": a, "b": b, "by_donor": diff, "mean": float(np.mean(list(diff.values()))),
            "higher": sum(v > 0 for v in diff.values())}


def merged(found: dict, table: str) -> list[dict]:
    """The rows of all inputs, with floor and ceiling once, in the order of the donors."""
    rows, seen = [], set()
    for r in (r for f in found.values() for r in f[table]):
        if (r["donor"], r["input"]) not in seen:
            seen.add((r["donor"], r["input"]))
            rows.append(r)
    return rows


def report(found: dict, classes: list[str], encoders: list[str]) -> str:
    strict = merged(found, "strict")
    names = [n for n in found if n.startswith("published")]
    pairs = [(n, e) for n in names for e in encoders] + [(n, "random") for n in names] + [(n, "crop") for n in names]
    pairs += [(e, "random") for e in encoders]
    donors = list(dict.fromkeys(r["donor"] for r in strict))
    out = "**Early check on development donors, not a validation.**\n\n## Differences of mean Dice\n\n"
    out += "| First | Second | " + " | ".join(donors) + " | Mean | Higher in |\n|" + " --- |" * (len(donors) + 4) + "\n"
    for a, b in pairs:
        c = compare(strict, a, b)
        out += (f"| {a} | {b} | " + " | ".join(f"{c['by_donor'][d]:+.3f}" for d in donors)
                + f" | {c['mean']:+.3f} | {c['higher']} of {len(donors)} |\n")
    out += "\n## Main table: settings chosen on another donor, two donors in the head\n\n" + ti.table(strict, classes)
    out += "\n## Early check, settings tuned on the same donors (decides nothing)\n\n"
    return out + ti.table(merged(found, "early"), classes)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--published", required=True, help="config with model.init, on top of --config")
    p.add_argument("--encoder", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--set", required=True, dest="dev_set")
    p.add_argument("--donors", nargs="+", required=True)
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    which = load_sets()[a.dev_set]
    ti.development_paths(which, a.donors)  # before anything is opened
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config([a.config, a.published], ["model.name=primus_m"])
    if any(not (a.out / f"features-{d}.pt").exists() for d in a.donors):
        e = entry(cfg.model.init)
        published = ft.encoder_from(None, cfg)(0)[0].to(device).eval()
        scratch = ft.random_weights(cfg)
        encoders = {f"random-{s}": scratch(s)[0].to(device).eval() for s in ti.SEEDS}
        encoders["published"] = published
        for item in a.encoder:
            name, _, path = item.partition("=")
            encoders[name] = ft.encoder_from(path, None)(0)[0].to(device).eval()
        here = load_config([a.config])
        fetcher = make_fetcher(here, mode="direct")
        try:
            for donor in a.donors:
                out = a.out / f"features-{donor}.pt"
                if out.exists():
                    continue
                volume = which.open(donor, fetcher, Layout.from_config(here).converted, training=True)
                plan = ft.Plan(unit="acquisition")
                group, pyr = volume.image
                whole = torch.from_numpy(np.ascontiguousarray(
                    _read(group, pyr, plan.level, [0, 0, 0], pyr.spatial_shape(plan.level)), dtype=np.float32))
                margin = max(plan.crop) * max(pyr.levels[plan.level].voxel_um)
                features, counts = extract(volume.cached([plan.level], margin), whole,
                                           pyr.levels[plan.level].translation_um, plan, cfg, encoders, published,
                                           e["mean"], e["std"], device)
                classes = [c.name for c in volume.set.ontology.classes]
                torch.save({"features": features, "counts": counts, "classes": classes}, out)
                print(donor, len(counts), "labeled tokens", flush=True)
                del whole
        finally:
            fetcher.close()
    kept = {d: torch.load(a.out / f"features-{d}.pt", weights_only=True) for d in a.donors}
    data = {d: (k["features"], k["counts"]) for d, k in kept.items()}
    classes = kept[a.donors[0]]["classes"]
    found = {}
    for name in data[a.donors[0]][0]:
        path = a.out / f"scores-{name}.json"
        if not path.exists():
            path.write_text(json.dumps(score(data, name, a.donors, classes, device)))
            print("scored", name, flush=True)
        found[name] = json.loads(path.read_text())
    text = report(found, classes, [e.partition("=")[0] for e in a.encoder])
    (a.out / "published.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
