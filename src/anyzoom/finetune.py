"""Label efficiency: a pretrained encoder against the same architecture from random weights (`anyzoom finetune`, issue 24).

One run trains a decoder, and in mode `full` also the encoder, on part of the labels of some donors and scores it on another
donor. Everything but the encoder's weights is the same for both arms: the labeled units, the crops of every step, the first
weights of the decoder, the learning rates that are tried, and the views that are scored. Two encoders with equal weights
therefore give equal results, and differences are taken pair by pair (same seed, split, fraction and mode).

* Split: by donor. With three donors or more each is the test donor once; with two each is tested by a model of the other.
* Label budget: whole acquisitions, or `section`: slices of equal thickness across an acquisition, as an annotator would label
  them. A fraction is drawn from the training donors, nested (5 % contains the 1 %), and classes that are rare in the units
  drawn so far come first. It is at least one unit; the true fraction is reported.
* Validation: another training donor, or a fifth of the sections if there is only one. It chooses the learning rate and the
  step. The test donor is read once, at the end.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from .config import Config, expand_env
from .data import distort
from .data.augment import draw, render
from .data.dataset import ORIENTATIONS
from .evalsets import View, Volume
from .init import initialize
from .metrics import components, confusion, f1, histograms, interval, match_instances, scores, sign_flip
from .model import build_encoder, load_encoder
from .model.decoder import LinearProbe, QueryDecoder, label_loss, log_probabilities
from .model.reference import describe
from .ontology import BACKGROUND, UNKNOWN, Ontology, density
from .pool.fill import orient_shape
from .pool.pins import file_sha256

FRACTIONS = (0.01, 0.05, 0.1, 0.25, 1.0)
LEARNING_RATES = (1e-3, 3e-4, 1e-4)
# The display of images that are scored: a fixed window, no noise.
PLAIN = {"noise_prob": 0, "bias_prob": 0, "seam_prob": 0, "log_prob": 0, "window_lo": [0.5, 0.5], "window_hi": [99.5, 99.5],
         "gamma": [1, 1], "quantize8_prob": 0, "missing_prob": 0, "invert_modalities": []}
# Decoders are trained with the display of pretraining, except that dark stays dark: which structures are darker than others is
# the same in all images of a set, and a decoder may use it.
KEEP = {"invert_modalities": [], "missing_prob": 0}


@dataclass(frozen=True)
class Unit:
    """What is labeled as a whole: an acquisition, or the voxels from `lo` to `hi` along `axis` of level `level`."""

    donor: str
    volume: int
    axis: int = -1
    lo: int = 0
    hi: int = 0


@dataclass(frozen=True)
class Plan:
    """The setting of a comparison; the same for all arms."""

    unit: str = "section"
    section_um: float = 1600.0
    axis: int = 1  # across which sections are cut: 0 z, 1 y (coronal), 2 x
    level: int = 0
    crop: tuple[int, int, int] = (80, 80, 80)  # thin axis first
    patch: tuple[int, int, int] = (8, 8, 8)
    head: str = "query"  # or linear
    steps: int = 1000
    batch: int = 4
    check_every: int = 100
    learning_rates: tuple[float, ...] = LEARNING_RATES
    weight_decay: float = 0.05
    validation_views: int = 16
    test_views: int = 0  # 0: all that hold labels
    seed_of_views: int = 0
    # `data.distort` for the views that are trained on, the same for all arms: image and labels get the same distortion. Given as
    # a file, such as configs/distort.yaml, on the command line. Empty: none. No mirroring if a class has a side.
    distort: dict = field(default_factory=dict)


# ----- donors, units and draws


def donor_splits(donors: list[str]) -> list[tuple[str, list[str], str]]:
    """(test donor, training donors, validation donor). The validation donor is empty with fewer than three donors."""
    donors = sorted(set(donors))
    if len(donors) < 2:
        raise ValueError(f"a comparison needs labels from at least two donors, not {donors}: one to adapt on and one to test")
    out = []
    for i, test in enumerate(donors):
        rest = donors[i + 1:] + donors[:i]
        out.append((test, sorted(rest[1:]), rest[0]) if len(rest) > 1 else (test, rest, ""))
    return out


def units_of(volumes: list[Volume], plan: Plan) -> tuple[list[Unit], np.ndarray]:
    """The units of all volumes and how many labeled voxels of each class they hold (units, classes). Sections without any
    labeled voxel are kept only next to labeled ones: far away nobody would label them."""
    units, counts = [], []
    for v, volume in enumerate(volumes):
        shape = volume.pyramid.spatial_shape(plan.level)
        w = volume.view(plan.level, (0, 0, 0), shape)
        labels = np.where(w.known, w.labels, 0)
        k = len(volume.set.names)
        if plan.unit == "acquisition":
            units.append(Unit(w.specimen, v))
            counts.append(np.bincount(labels.ravel(), minlength=k)[1:])
            continue
        n = max(1, round(plan.section_um / w.voxel_um[plan.axis]))
        edges = list(range(0, shape[plan.axis], n))
        ends = [min(a + n, shape[plan.axis]) for a in edges]
        found = [np.bincount(labels.take(range(a, b), plan.axis).ravel(), minlength=k)[1:] for a, b in zip(edges, ends)]
        some = np.array([c.sum() > 0 for c in found])
        near = some | np.append(some[1:], False) | np.insert(some[:-1], 0, False)
        for a, b, c, keep in zip(edges, ends, found, near):
            if keep:
                units.append(Unit(w.specimen, v, plan.axis, a, b))
                counts.append(c)
    return units, np.array(counts)


def drawing_order(counts: np.ndarray, seed: int) -> list[int]:
    """All units in the order in which they are drawn: each time one at random among those with the class that is rarest in what
    was drawn so far, relative to its total. Any beginning of the list is a draw, so larger fractions contain smaller ones."""
    rng, left = np.random.default_rng(seed), list(range(len(counts)))
    total, have, order = counts.sum(0), np.zeros(counts.shape[1]), []
    while left:
        share = np.where(total > 0, have / np.maximum(total, 1), np.inf)
        rows = left
        for k in np.argsort(share, kind="stable"):
            if np.isfinite(share[k]) and (rows := [i for i in left if counts[i, k] > 0]):
                break
        else:
            rows = left
        i = rows[int(rng.integers(len(rows)))]
        order.append(i)
        have += counts[i]
        left.remove(i)
    return order


def assign(units: list[Unit], counts: np.ndarray, split: tuple[str, list[str], str], fraction: float,
           seed: int) -> tuple[list[int], list[int], list[int], float]:
    """Indices of the training, validation and test units, and the fraction of the training units that is used."""
    test, train, val = split
    pool = [i for i, u in enumerate(units) if u.donor in train]
    held = [i for i, u in enumerate(units) if val and u.donor == val]
    if not val:
        if len(pool) < 2:
            raise ValueError("one training donor with one acquisition leaves nothing to validate on: use sections as units")
        first = [pool[i] for i in drawing_order(counts[pool], 10_000)]  # the same for every seed and fraction
        held = first[:max(1, round(len(pool) / 5))]
        pool = [i for i in pool if i not in held]
    order = [pool[i] for i in drawing_order(counts[pool], seed)]
    n = max(1, round(fraction * len(pool)))
    return order[:n], held, [i for i, u in enumerate(units) if u.donor == test], n / len(pool)


# ----- views


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


class Views:
    """Crops of the volumes with their labels, as inputs of a model."""

    def __init__(self, volumes: list[Volume], units: list[Unit], plan: Plan, cfg: Config):
        self.volumes, self.units, self.plan, self.cfg = volumes, units, plan, cfg
        s = volumes[0].set
        self.ontology: Ontology = s.ontology
        self.modality = cfg.model.modalities.index(s.modality)
        self.places: dict[int, dict[int, np.ndarray]] = {}  # unit -> class (0: any known voxel) -> voxels
        self.stats: dict[int, tuple[float, float]] = {}

    def _places(self, u: int) -> dict[int, np.ndarray]:
        if u not in self.places:
            unit, level = self.units[u], self.plan.level
            volume = self.volumes[unit.volume]
            shape, start = list(volume.pyramid.spatial_shape(level)), [0, 0, 0]
            if unit.axis >= 0:
                start[unit.axis], shape[unit.axis] = unit.lo, unit.hi - unit.lo
            w = volume.view(level, start, shape)
            rng, out = np.random.default_rng(0), {}
            for k in range(len(self.ontology) + 1):
                at = np.flatnonzero(w.known & ((w.labels == k) if k else True))
                if len(at):
                    at = at if len(at) <= 20000 else rng.choice(at, 20000, replace=False)
                    out[k] = np.stack(np.unravel_index(at, shape), 1) + start
            self.places[u] = out
        return self.places[u]

    def _stats(self, v: int) -> tuple[float, float] | None:
        if self.cfg.data.normalization != "acquisition":
            return None
        if v not in self.stats:
            volume = self.volumes[v]
            last = len(volume.pyramid.levels) - 1
            x = volume.view(last, (0, 0, 0), volume.pyramid.spatial_shape(last)).image
            a, b, c = np.quantile(np.log1p(x[x > 0].astype(np.float64)), [0.16, 0.5, 0.84])
            self.stats[v] = float(b), float((c - a) / 2)
        return self.stats[v]

    def cut(self, v: int, start, thin: int, only: list[Unit] | None = None) -> tuple[View, np.ndarray]:
        """A view with its thin axis first, and its known voxels, restricted to the units `only`."""
        w = self.volumes[v].view(self.plan.level, start, orient_shape(self.plan.crop, thin))
        known = w.known
        if only is not None and all(u.axis >= 0 for u in only):
            inside = np.zeros_like(known)
            for u in only:
                a, b = (min(max(e - start[u.axis], 0), known.shape[u.axis]) for e in (u.lo, u.hi))
                inside[tuple(slice(a, b) if i == u.axis else slice(None) for i in range(3))] = True
            known = known & inside
        order = ORIENTATIONS["zyx"[thin]]
        turned = View(w.image.transpose(order), w.labels.transpose(order), known.transpose(order),
                      tuple(w.voxel_um[i] for i in order), tuple(w.origin_um[i] for i in order), w.specimen, w.level,
                      None if w.instances is None else w.instances.transpose(order))
        return turned, turned.known

    def random(self, chosen: list[int], rng: np.random.Generator) -> tuple[int, list[int], int]:
        """Volume, start and thin axis of a crop: two of three around a voxel of a class drawn evenly, the others anywhere in
        the labeled units."""
        plan = self.plan
        u = chosen[int(rng.integers(len(chosen)))]
        k = 0
        if rng.random() < 2 / 3:
            classes = sorted({c for i in chosen for c in self._places(i)} - {0})
            if classes:
                k = classes[int(rng.integers(len(classes)))]
                having = [i for i in chosen if k in self._places(i)]
                u = having[int(rng.integers(len(having)))]
        at = self._places(u)[k]
        at = at[int(rng.integers(len(at)))]
        thin = int(rng.integers(3)) if len(set(plan.crop)) > 1 else 0
        volume = self.units[u].volume
        start = []
        for x, c, n in zip(at, orient_shape(plan.crop, thin), self.volumes[volume].pyramid.spatial_shape(plan.level)):
            o = int(x) - int(rng.integers(c // 4, c - c // 4)) if c > 1 else int(x)
            start.append(min(max(o, 0), n - c) if n >= c else (n - c) // 2)
        return volume, start, thin

    def bent(self, v: int, start, thin: int, only: list[Unit] | None, cfg: dict,
             seed: int) -> tuple[View, np.ndarray, tuple | None]:
        """`cut`, distorted by `cfg` (`data.distort`), and the place of a strip joint for `augment.draw`. Image and labels are
        read with a margin of half a crop around them and get the same field, labels by nearest neighbor. Voxels in a gap are not
        known. The voxel size is the mean over the crop."""
        plan, order = self.plan, ORIENTATIONS["zyx"[thin]]
        pad = [(c + 1) // 2 if c > 1 else 8 for c in plan.crop]  # thin axis first
        wide = replace(plan, crop=tuple(c + 2 * p for c, p in zip(plan.crop, pad)))
        views = copy.copy(self)
        views.plan = wide
        w, known = views.cut(v, [s - pad[order.index(i)] for i, s in enumerate(start)], thin, only)
        s = self.volumes[v].set
        voxel = np.array(w.voxel_um)
        f = distort.draw(cfg, w.image.shape, voxel, plan.crop, 1.0, (np.array(pad) + np.array(plan.crop) / 2) * voxel, s.modality,
                         order, np.random.default_rng([seed, 5]), mirror=not distort.sided(self.ontology.names))
        if f is None:
            return *self.cut(v, start, thin, only), None

        def bend(x: np.ndarray, **kw) -> np.ndarray:
            return distort.warp(torch.from_numpy(np.ascontiguousarray(x)), f, **kw).numpy()
        image = bend(w.image.astype(np.float32))
        known = bend(known, nearest=True, blank=False)
        origin = np.array(w.origin_um) + f.centre - (np.array(plan.crop) / 2) * f.spacing + (f.spacing - voxel) / 2
        out = View(image, bend(w.labels, nearest=True), known, tuple(f.voxel_um().tolist()), tuple(origin.tolist()), w.specimen,
                   w.level, None if w.instances is None else bend(w.instances, nearest=True))
        return out, known, f.seam()

    def batch(self, places: list[tuple[int, list[int], int]], only: list[Unit] | None, seeds: list[int], augment: dict,
              device, distorted: dict | None = None) -> tuple[dict, torch.Tensor, torch.Tensor | None, list[View]]:
        """The input of a model, the labels for `label_loss`, the object densities for sets of objects, and the views. With
        `distorted` (`data.distort`) image and labels are distorted alike."""
        views, params, images, labels, dens = [], [], [], [], []
        for (v, start, thin), seed in zip(places, seeds):
            mine = [u for u in only if u.volume == v] if only is not None else None
            w, known, seam = (self.bent(v, start, thin, mine, distorted, seed) if distorted else
                              (*self.cut(v, start, thin, mine), None))
            x = torch.from_numpy(np.ascontiguousarray(w.image).astype(np.float32))
            images.append(x)
            params.append(draw(x, self.volumes[v].set.modality, augment, np.random.default_rng(seed), w.level, self._stats(v),
                               self.cfg.data.normalization, seam=seam))
            y = np.where(w.labels > 0, w.labels - 1, BACKGROUND)
            labels.append(np.where(known, y, UNKNOWN))
            views.append(w)
            if w.instances is not None:
                dens.append(self._density(w, known))
        spacing = torch.tensor(np.array([w.voxel_um for w in views]), dtype=torch.float32)
        g = {"image": render(torch.stack(images).to(device), torch.from_numpy(np.stack(params)))[:, None],
             "spacing_um": spacing.to(device), "level": torch.tensor([w.level for w in views], device=device),
             "modality": torch.full((len(views),), self.modality, device=device), "patch": list(self.plan.patch)}
        return (g, torch.from_numpy(np.stack(labels)).long().to(device),
                torch.from_numpy(np.stack(dens)).to(device) if dens else None, views)

    def _density(self, w: View, known: np.ndarray) -> np.ndarray:
        """Objects per mm^3 in each patch for the class of the objects; NaN in patches that are not fully known."""
        plan = self.plan
        centers = []
        for i in np.unique(w.instances[w.instances > 0]):
            centers.append(np.argwhere(w.instances == i).mean(0))
        d = density(np.array(centers).reshape(-1, 3), plan.crop, plan.patch, w.voxel_um)
        grid = [c // p for c, p in zip(plan.crop, plan.patch)]
        whole = known.reshape(grid[0], plan.patch[0], grid[1], plan.patch[1], grid[2], plan.patch[2]).all((1, 3, 5))
        return np.where(whole, d, np.nan)[None].repeat(len(self.ontology), 0).astype(np.float32)

    def tiles(self, chosen: list[int], limit: int = 0) -> list[tuple[int, list[int], int]]:
        """Neighboring crops that cover the labels of the chosen units, thin axis z. With a limit, a fixed random part."""
        plan, out = self.plan, []
        for v in sorted({self.units[i].volume for i in chosen}):
            at = np.concatenate([p for i in chosen if self.units[i].volume == v for k, p in self._places(i).items() if k] or
                                [self._places(i)[0] for i in chosen if self.units[i].volume == v])
            shape = self.volumes[v].pyramid.spatial_shape(plan.level)
            ranges = []
            for ax, (c, n) in enumerate(zip(plan.crop, shape)):
                lo, hi = int(at[:, ax].min()), int(at[:, ax].max()) + 1
                m = max(1, math.ceil((hi - lo) / c))
                first = (lo + hi - m * c) // 2
                first = min(max(first, 0), n - m * c) if n >= m * c else (n - m * c) // 2
                ranges.append([first + i * c for i in range(m)])
            out += [(v, [z, y, x], 0) for z in ranges[0] for y in ranges[1] for x in ranges[2]]
        if limit and len(out) > limit:
            keep = np.random.default_rng(plan.seed_of_views).permutation(len(out))[:limit]
            out = [out[i] for i in sorted(keep)]
        return out


# ----- model, training and scores


class Segmenter(nn.Module):
    """An encoder and a decoder. With `frozen` the encoder keeps its weights and stays in evaluation mode."""

    def __init__(self, encoder: nn.Module, head: nn.Module, frozen: bool, taps: list[int] | None):
        super().__init__()
        self.encoder, self.head, self.frozen, self.taps = encoder, head, frozen, taps
        self.encoder.requires_grad_(not frozen)

    def train(self, mode: bool = True) -> Segmenter:
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, g: dict) -> dict[str, torch.Tensor]:
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            maps = self.encoder.features(g, self.taps)
        return self.head(g, maps)


def build(encoder: nn.Module, cfg: Config, plan: Plan, classes: int, frozen: bool, seed: int, sample: dict) -> Segmenter:
    """The encoder with a decoder whose first weights depend on the seed only."""
    taps = None
    if cfg.model.name in ("vit", "primus_m"):  # four depths, evenly spaced
        n = len(encoder.blocks)
        taps = sorted({max(1, round(n * i / 4)) for i in (1, 2, 3, 4)})
    with torch.no_grad():
        maps = encoder.eval().features(sample, taps)
    torch.manual_seed(_seed("head", seed))
    channels = [m.shape[1] for m, _ in maps]
    head = LinearProbe(channels, classes) if plan.head == "linear" else QueryDecoder(channels, classes)
    return Segmenter(encoder, head.to(sample["image"].device), frozen, taps)


def predicted_labels(prob: np.ndarray, ontology: Ontology) -> np.ndarray:
    """The label of each voxel: among the classes with a probability of one half or more the most specific one, then the most
    likely; 0 (background) if there is none."""
    depth = ontology.paths().sum(1) - 1
    value = np.where(prob >= 0.5, prob + depth[:, None, None, None], 0)
    return np.where(value.max(0) > 0, value.argmax(0) + 1, 0)


@torch.no_grad()
def score(model: Segmenter, views: Views, places: list, only: list[Unit] | None, device, batch: int = 4,
          keep: int = 0) -> tuple[dict, list[dict]]:
    """Counts per acquisition over the given views, turned into scores, and the first `keep` views with their predictions."""
    model.eval()
    ont = views.ontology
    paths = ont.paths().astype(bool)
    acc: dict[int, dict] = {}
    kept, loss, n = [], 0.0, 0
    for i in range(0, len(places), batch):
        part = places[i:i + batch]
        g, labels, dens, cut = views.batch(part, only, [_seed("plain", *p) for p in part], PLAIN, device)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            out = model(g)
        if (labels != UNKNOWN).any():
            loss += float(label_loss(out, labels, [ont.names] * len(part), ont, density=dens)[0]) * len(part)
            n += len(part)
        prob = log_probabilities(out["mask"], ont).exp().cpu().numpy()
        for j, ((v, start, _), w) in enumerate(zip(part, cut)):
            known = labels[j].cpu().numpy() != UNKNOWN
            pred = predicted_labels(prob[j], ont)
            a = acc.setdefault(v, {"cm": 0, "hist": 0, "objects": np.zeros(3, int), "counts": []})
            a["cm"] = a["cm"] + confusion(pred, w.labels, known, len(ont))
            positive = np.concatenate([np.zeros((1, len(ont)), bool), paths])[w.labels].transpose(3, 0, 1, 2)
            a["hist"] = a["hist"] + histograms(prob[j], positive, known)
            if w.instances is not None:
                a["objects"] = a["objects"] + match_instances(components((pred > 0) & known), np.where(known, w.instances, 0))
                if "density" in out and dens is not None:
                    d, have = torch.expm1(out["density"][j, 0].float()), ~dens[j, 0].isnan()
                    if have.any():
                        a["counts"].append((float(d[have].mean()), float(dens[j, 0][have].mean())))
            if len(kept) < keep:
                kept.append({"volume": v, "start": start, "image": g["image"][j, 0].cpu().numpy().astype(np.float16),
                             "labels": w.labels, "known": known, "predicted": pred.astype(np.int16)})
    per = {}
    for v, a in acc.items():
        s = scores(a["cm"], a["hist"], ont.names)
        s["donor"], s["acquisition"] = views.volumes[v].case.specimen, views.volumes[v].case.image
        if a["objects"].any():
            s["instance_f1"] = f1(*a["objects"].tolist())
        if a["counts"]:
            p, t = np.array(a["counts"]).T
            s["density_error_log2"] = float(np.median(np.abs(np.log2((p + 1) / (t + 1)))))
        per[v] = s
    dice = [s["mean_dice"] for s in per.values() if s["mean_dice"] is not None]
    mean = float(np.mean(dice)) if dice else 0.0
    return {"loss": loss / max(n, 1), "mean_dice": mean, "acquisitions": list(per.values())}, kept


def rate(step: int, steps: int) -> float:
    """Share of the learning rate: 5 % of the steps up, then along a cosine to 0."""
    return min((step + 1) / max(1, steps // 20), 0.5 + 0.5 * math.cos(math.pi * min(step / max(steps, 1), 1)))


def fit(make: Callable[[], Segmenter], views: Views, chosen: list[int], held: list[int], seed: int, device,
        log=print) -> tuple[Segmenter, dict]:
    """Train once per learning rate and keep the model with the best validation Dice (the lower loss when equal)."""
    plan = views.plan
    only, val_only = [views.units[i] for i in chosen], [views.units[i] for i in held]
    val_places = views.tiles(held, plan.validation_views)
    best, curve = None, []
    for lr in plan.learning_rates:
        model = make()
        torch.manual_seed(_seed("train", seed))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=plan.weight_decay)
        at = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: rate(i, plan.steps))
        for step in range(1, plan.steps + 1):
            model.train()
            rng = np.random.default_rng(_seed("crops", seed, step))  # the same crops for every arm and learning rate
            places = [views.random(chosen, rng) for _ in range(plan.batch)]
            seeds = [int(rng.integers(2**63)) for _ in places]
            g, labels, dens, _ = views.batch(places, only, seeds, {**views.cfg.data.augment, **KEEP}, device,
                                             plan.distort)
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                out = model(g)
            loss, _ = label_loss(out, labels, [views.ontology.names] * len(places), views.ontology, density=dens)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            at.step()
            if step % plan.check_every == 0 or step == plan.steps:
                s, _ = score(model, views, val_places, val_only, device, plan.batch)
                curve.append({"lr": lr, "step": step, "train_loss": float(loss.detach()), "loss": s["loss"],
                              "dice": s["mean_dice"]})
                rank = (s["mean_dice"], -s["loss"])
                if best is None or rank > best[0]:
                    best = rank, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}), lr, step
        log(f"  lr {lr:g}: validation Dice {max(c['dice'] for c in curve if c['lr'] == lr):.3f}")
    model.load_state_dict(best[1])
    return model, {"lr": best[2], "step": best[3], "validation_dice": best[0][0], "curve": curve}


def fresh(cfg: Config, seed: int) -> nn.Module:
    """The architecture of a config with new weights, or with those of `model.init`."""
    torch.manual_seed(_seed("encoder", seed))
    encoder = build_encoder(cfg.model, [g.patch for g in cfg.data.geometries])
    if cfg.model.init:
        encoder.started_from = initialize(encoder, cfg.model.init, expand_env(cfg.model.init_file))
    return encoder


def run_one(volumes: list[Volume], arm: str, encoder: Callable[[int], tuple[nn.Module, Config]], split, fraction: float,
            seed: int, mode: str, plan: Plan, device, keep_views: int = 2, log=print) -> tuple[dict, list[dict], Segmenter]:
    """One cell of the grid. `encoder(seed)` gives the weights of the arm and the config with its architecture."""
    device = torch.device(device)
    units, counts = units_of(volumes, plan)
    train, held, test, true = assign(units, counts, split, fraction, seed)
    first, cfg = encoder(seed)
    first = first.to(device)
    views = Views(volumes, units, plan, cfg)
    sample = views.batch([views.random(train, np.random.default_rng(0))], None, [0], PLAIN, device)[0]
    model, chosen = fit(lambda: build(copy.deepcopy(first), cfg, plan, len(views.ontology), mode == "frozen", seed, sample),
                        views, train, held, seed, device, log)
    result, kept = score(model, views, views.tiles(test, plan.test_views), None, device, plan.batch, keep_views)
    s = volumes[0].set
    voxel = sample["spacing_um"][0].tolist()
    shown = dict(zip(views.ontology.names, views.ontology.shown(voxel, plan.crop, s.modality)))
    return {"set": s.id, "arm": arm, "mode": mode, "fraction": fraction, "true_fraction": true, "seed": seed,
            "reference": describe(cfg.model.name), "init": getattr(first, "started_from", None),
            "encoder_sha256": getattr(first, "file_sha256", ""),
            "test_donor": split[0], "train_donors": split[1],
            "validation": split[2] or f"{len(held)} of {len(held) + round(len(train) / true)} units of {split[1][0]}",
            "unit": plan.unit, "train_units": len(train), "provenance": s.provenance, "report_as": s.report_as,
            "voxel_um": voxel, "rule_for_view": shown, "plan": asdict(plan), "chosen": chosen,
            "test": result}, kept, model


def write_run(out: Path, name: str, result: dict, kept: list[dict], model: Segmenter | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if kept:
        np.savez_compressed(out / f"{name}.views.npz", **{f"{k}_{i}": v for i, view in enumerate(kept) for k, v in view.items()})
    if model is not None:
        torch.save(model.state_dict(), out / f"{name}.pt")
    part = out / f".{name}.{os.getpid()}"
    part.write_text(json.dumps(result, indent=1))
    part.replace(out / f"{name}.json")  # last: a run counts as done when this file exists


def encoder_from(path: str | None, cfg: Config) -> Callable[[int], tuple[nn.Module, Config]]:
    """The encoder of a finished run (`encoder.pt`); with no path, the encoder of `cfg` as `fresh` makes it."""
    if path is None:
        return lambda seed: (fresh(cfg, seed), cfg)
    sha = file_sha256(path)

    def load(seed: int) -> tuple[nn.Module, Config]:
        encoder, trained = load_encoder(path, trainable=True)
        encoder.file_sha256 = sha
        return encoder, trained
    return load


def random_weights(cfg: Config) -> Callable[[int], tuple[nn.Module, Config]]:
    """The architecture of a config from random weights, also if the config names published ones."""
    cfg = copy.deepcopy(cfg)
    cfg.model.init = cfg.model.init_file = ""
    return encoder_from(None, cfg)


def scratch_of(path: str) -> Callable[[int], tuple[nn.Module, Config]]:
    """The architecture of a finished run from random weights."""
    return random_weights(load_encoder(path)[1])


def arms_of(cfg: Config) -> dict[str, Callable[[int], tuple[nn.Module, Config]]]:
    """The arms of a config without a finished run: a reference; published weights and their counterpart; or random weights."""
    m = cfg.model
    if describe(m.name):
        return {m.name: encoder_from(None, cfg)}
    if m.init:
        return {m.init: encoder_from(None, cfg), f"{m.init}-scratch": random_weights(cfg)}
    return {"scratch": encoder_from(None, cfg)}


def plan_from(items: list[str]) -> Plan:
    """A plan with some fields given as key=value; values are read as YAML."""
    given = {}
    for item in items:
        key, _, value = item.partition("=")
        value = yaml.safe_load(value)
        if key not in Plan.__dataclass_fields__ or value is None:
            raise ValueError(f"{item}: a plan has the fields {list(Plan.__dataclass_fields__)}")
        if key == "distort" and isinstance(value, str):
            value = yaml.safe_load(Path(value).read_text())["data"]["distort"]
            distort.check(value)
        given[key] = tuple(float(x) if key == "learning_rates" else x for x in value) if isinstance(value, list) else value
    plan = Plan(**given)
    if plan.unit not in ("section", "acquisition") or plan.head not in ("query", "linear"):
        raise ValueError(f"unit is section or acquisition and head is query or linear, not {plan.unit}, {plan.head}")
    return plan


def restore(weights: Path, encoder: str | Path, device) -> tuple[Segmenter, Config, Plan, Ontology, dict]:
    """The model of a run made with --keep-weights (NAME.pt, beside NAME.json), its config, plan and classes, and the record of
    the run. `encoder` is the encoder.pt that gives the architecture."""
    from .evalsets import load_sets
    r = json.loads(Path(weights).with_suffix(".json").read_text())
    s = load_sets()[r["set"]]
    plan = Plan(**{k: tuple(v) if isinstance(v, list) else v for k, v in r["plan"].items()})
    net, cfg = load_encoder(encoder)
    g = plain_input([np.ones(plan.crop, np.float32)], r["voxel_um"], plan.patch, cfg.model.modalities.index(s.modality), device)
    model = build(net.to(device), cfg, plan, len(s.ontology), True, 0, g)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.eval(), cfg, plan, s.ontology, {**r, "modality": s.modality}


def plain_input(crops: list[np.ndarray], voxel_um, patch, modality: int, device, level: int = 0, stats=None,
                normalization: str = "window", kind: str = "unknown") -> dict:
    """Raw crops of one size, thin axis first, as the input of a model, displayed as in `score`."""
    x = torch.from_numpy(np.stack([np.ascontiguousarray(c).astype(np.float32) for c in crops]))
    p = np.stack([draw(c, kind, PLAIN, np.random.default_rng(0), level, stats, normalization) for c in x])
    n = len(x)
    return {"image": render(x.to(device), torch.from_numpy(p))[:, None], "patch": list(patch),
            "spacing_um": torch.tensor([list(voxel_um)] * n, dtype=torch.float32, device=device),
            "level": torch.full((n,), level, dtype=torch.long, device=device),
            "modality": torch.full((n,), modality, dtype=torch.long, device=device)}


def eval_model():
    """The model of a finished run as an `EvalModel` of sensein/allineate, for the checks without labels in `hwseg.evaluate`
    (neighboring levels, monotone intensity maps, empty views): `--model python:anyzoom.finetune:eval_model`.

    ANYZOOM_FINETUNED names the weights of a run made with --keep-weights (NAME.pt, beside NAME.json), and ANYZOOM_ENCODER the
    encoder.pt that gives the architecture. Views are padded to the crop of the plan.
    """
    from hwseg.evaluate.models import EvalModel

    weights = Path(os.environ["ANYZOOM_FINETUNED"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, plan, ontology, r = restore(weights, os.environ["ANYZOOM_ENCODER"], device)
    modality = cfg.model.modalities.index(r["modality"])

    @torch.no_grad()
    def predict(volume: np.ndarray, voxel_um) -> np.ndarray:
        shape = volume.shape
        size = [max(p * math.ceil(n / p), p) for n, p in zip(shape, plan.patch)]
        padded = np.pad(volume, [(0, s - n) for s, n in zip(size, shape)])
        mask = model(plain_input([padded], voxel_um, plan.patch, modality, device))["mask"]
        p = log_probabilities(mask, ontology).exp()[0].cpu().numpy()
        return predicted_labels(p, ontology)[tuple(slice(n) for n in shape)].astype(np.int32)

    return EvalModel(predict, ["background", *ontology.names], name=weights.stem,
                     object_classes=[c.name for c in ontology.classes if c.countable], info={"run": weights.name})


# ----- report


def report(results: list[dict]) -> str:
    """Markdown: Dice per arm, mode and fraction with its interval over donors, the paired differences between a pretrained arm
    and its counterpart from random weights (`NAME` and `NAME-scratch`), and the scores per class."""
    if not results:
        return "No results.\n"
    r0 = results[0]
    donors = sorted({r["test_donor"] for r in results})
    acquisitions = sorted({a["acquisition"] for r in results for a in r["test"]["acquisitions"]})
    kind = r0["report_as"]
    lines = [f"# {r0['set']}: label efficiency", "",
             f"Scores are **{kind}** with labels of the kind: {r0['provenance']}. Resampling unit of the intervals: the donor. "
             f"Test donors: {len(donors)} ({', '.join(donors)}); test acquisitions: {len(acquisitions)}. "
             f"Label budget in units of one {r0['unit']}"
             + (f" of {r0['plan']['section_um'] / 1000:g} mm" if r0["unit"] == "section" else "") + ". "
             + ("With fewer than three donors no interval is given." if len(donors) < 3 else "Intervals: 95 %, bootstrap."), ""]

    def by_donor(rows: list[dict], value: Callable[[dict], float | None]) -> list[float | None]:
        """One value per donor: the mean over the seeds, which are not independent samples of brains."""
        out = []
        for d in donors:
            x = [v for r in rows if r["test_donor"] == d and (v := value(r)) is not None]
            out.append(float(np.mean(x)) if x else None)
        return out

    def text(i: dict) -> str:
        if i["mean"] is None:
            return "none"
        return f"{i['mean']:.3f}" + (f" ({i['low']:.3f} to {i['high']:.3f})" if i["low"] is not None else "")

    def dice(r: dict) -> float | None:
        return r["test"]["mean_dice"]

    cells = sorted({(r["mode"], r["true_fraction"]) for r in results})
    arms = sorted({r["arm"] for r in results})
    about = {r["arm"]: r["reference"] for r in results if r.get("reference")}
    title = {a: f"{a} (reference)" if a in about else a for a in arms}
    if about:
        lines += ["References, not candidates: " + "; ".join(f"`{a}`: {t}" for a, t in sorted(about.items())) + ".", ""]
    lines += ["## Mean Dice", "", "| Arm | Mode | Labels used | Training units | Mean Dice | Per donor | Runs |",
              "| --- |" + " --- |" * 6]
    for arm in arms:
        for mode, f in cells:
            rows = [r for r in results if (r["arm"], r["mode"], r["true_fraction"]) == (arm, mode, f)]
            if rows:
                v = by_donor(rows, dice)
                lines.append(f"| {title[arm]} | {mode} | {f:.1%} | {'/'.join(sorted({str(r['train_units']) for r in rows}))} | "
                             f"{text(interval(v))} | {', '.join('none' if x is None else f'{x:.3f}' for x in v)} | {len(rows)} |")
    lines += ["", "## Pretrained minus random weights", "",
              "Pairs with the same donor split, seed, mode and labels. p: two-sided sign-flip test over donors, not corrected "
              "for the number of rows; none with fewer than five donors.", "",
              "| Arm | Mode | Labels used | Difference in mean Dice | p | Per donor | Pairs |", "| --- |" + " --- |" * 6]

    def key(r: dict) -> tuple:
        return r["mode"], r["fraction"], r["seed"], r["test_donor"]
    for arm in arms:
        other = {key(r): r for r in results if r["arm"] == arm + "-scratch"}
        for mode, f in cells:
            pairs = [(r, other[key(r)]) for r in results
                     if (r["arm"], r["mode"], r["true_fraction"]) == (arm, mode, f) and key(r) in other]
            if pairs:
                v = by_donor([{**a, "gap": dice(a) - dice(b)} for a, b in pairs if None not in (dice(a), dice(b))],
                             lambda r: r["gap"])
                p = sign_flip(v)
                lines.append(f"| {arm} | {mode} | {f:.1%} | {text(interval(v))} | {'none' if p is None else f'{p:.4f}'} | "
                             f"{', '.join('none' if x is None else f'{x:+.3f}' for x in v)} | {len(pairs)} |")
    top, modes = max(f for _, f in cells), sorted({m for m, _ in cells})
    lines += ["", f"## Classes, with {top:.0%} of the labels", "",
              "`Rule` is what the ontology expects of a view with this voxel size (outline, density, none).", "",
              "| Class | Rule | Prevalence | " + " | ".join(f"{title[a]}, {m}" for a in arms for m in modes) + " |",
              "| --- |" + " --- |" * (2 + len(arms) * len(modes))]
    for name, how in r0["rule_for_view"].items():
        def of(r: dict, what: str, name: str = name) -> float | None:
            x = [a["classes"][name][what] for a in r["test"]["acquisitions"] if a["classes"][name][what] is not None]
            return float(np.mean(x)) if x else None
        row = []
        for a in arms:
            for m in modes:
                rows = [r for r in results if (r["arm"], r["mode"], r["true_fraction"]) == (a, m, top)]
                row.append(text(interval(by_donor(rows, lambda r: of(r, "dice")))))
        share = interval(by_donor(results, lambda r: of(r, "prevalence")))["mean"]
        lines.append(f"| {name} | {how} | {'none' if share is None else f'{share:.2e}'} | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
