"""Reconstruction loss on held-out tissue against the loss on validation tissue of the training donors (issue 27).

`anyzoom transfer-draw` reads blocks of named entries of `configs/heldout.yaml` into `<root>/runs/transfer`, apart from the pool,
and chooses fixed crops from them once. `anyzoom transfer` scores the newest checkpoint of a finished run on these crops and on
the validation crops of its shard list. Training never reads that directory, and the loaders refuse held-out tissue in any case.
The result is reported and never used to choose a setting.

`anyzoom overfit` makes the same comparison between blocks that the run trains on and the validation crops, both shown without
augmentation. A loss that is lower on the training blocks, by more and more, means that the run learns these blocks by heart.

`anyzoom distorted` compares the validation crops with a distorted copy of them (data/distort.py), which is the same for all runs.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .config import Config, config_from_dict
from .heldout import HeldOut
from .storage import Layout
from .train.validate import RATIOS, FixedCrops
from .validation import Region

ENTRIES = ("000108-SChmi53", "001278-Hb1")  # docs/pilot-analysis.md
NAME = "heldout"
_ANYWHERE = Region("heldout", "", ("*",))


class OnlyHeldOut(HeldOut):
    """Selects the assets of some entries where the list removes them."""

    def __init__(self, ids):
        full = HeldOut.load()
        if unknown := set(ids) - {e.id for e in full.entries}:
            raise ValueError(f"not in configs/heldout.yaml: {sorted(unknown)}")
        super().__init__([e for e in full.entries if e.id in ids], full.sha256)

    def split(self, assets: list) -> tuple[list, dict[str, int]]:
        return [a for a in assets if self.find(a.dandiset, a.path)], {}

    def region_of(self, meta: dict) -> Region | None:
        return _ANYWHERE if self.find_name(str(meta.get("asset", ""))) else None


def folder(cfg: Config) -> Path:
    return Layout.from_config(cfg).runs / "transfer"


def draw(cfg: Config, fetcher, ids=ENTRIES, blocks: int = 1500, crops: int = 1000, workers: int = 0, log=print) -> Path:
    """Read blocks of the entries `ids` and choose the crops, once for all runs. Returns the list."""
    from .pool.fill import Filler
    from .pool.pins import pins_dir, write_pin
    only, pool = OnlyHeldOut(ids), folder(cfg) / "blocks"
    if (path := pins_dir(pool) / f"{NAME}.json").exists():
        raise FileExistsError(f"{path} exists; all runs are scored on the same crops")
    if any(not ds.dandiset for ds in cfg.sources.datasets):
        raise ValueError("held-out tissue is named by dandiset; the config lists other sources")
    filler = Filler(cfg, fetcher, pool, heldout=only)
    try:
        filler.run(max_blocks=blocks, log=log)
    finally:
        filler.close()
    return write_pin(pool, NAME, check=True, workers=workers, log=log, data=cfg.data, crops=crops, where=only.region_of)


def cell(meta: dict) -> tuple[str, str, int]:
    """What has to agree for two losses to be compared: the modality, the geometry, and the voxel size to a factor of two."""
    return meta["modality"], meta["geometry"], round(math.log2(float(np.prod(meta["voxel_um"])) ** (1 / 3)))


def compare(held: list[tuple[tuple, float]], known: list[tuple[tuple, float]], least: int = 5, name: str = "heldout") -> dict:
    """Mean losses over the cells that hold at least `least` crops of both, every cell with the same weight, by modality.
    `name` is what the first set is called."""
    a, b = defaultdict(list), defaultdict(list)
    for out, rows in ((a, held), (b, known)):
        for c, loss in rows:
            out[c].append(loss)
    shared = sorted(c for c in a if min(len(a[c]), len(b.get(c, []))) >= least)
    result = {}
    for modality in sorted({c[0] for c in a}):
        cells = [c for c in shared if c[0] == modality]
        h, k = (float(np.mean([np.mean(x[c]) for c in cells])) if cells else None for x in (a, b))
        result[modality] = {
            name: h, "validation": k, "difference": h - k if cells else None,
            f"crops_{name}": sum(len(a[c]) for c in cells), "crops_validation": sum(len(b[c]) for c in cells),
            "crops_without_counterpart": sum(len(v) for c, v in a.items() if c[0] == modality and c not in cells),
            "cells": [{"geometry": c[1], "voxel_um": 2.0 ** c[2], name: float(np.mean(a[c])),
                       "validation": float(np.mean(b[c])), "crops": [len(a[c]), len(b[c])]} for c in cells]}
    return result


def _load(rd: Path, device: str) -> tuple[Config, torch.nn.Module, int]:
    """The config, the model, and the step of the newest checkpoint of a run over a pinned list."""
    from .model.build import build_model
    from .train import checkpoint
    cfg = config_from_dict(json.loads((rd / "config.yaml").read_text()))
    if cfg.student.teacher:
        raise ValueError(f"{rd.name}: a student fills in no patches")
    saved = checkpoint.checkpoints(rd)
    if not saved or not cfg.data.shard_list:
        raise ValueError(f"{rd.name}: needs a checkpoint and a pinned shard list")
    model = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill)
    step = checkpoint.load_model(saved[-1], model)
    return cfg, model.to(device), step


def _losses(cfg: Config, model, device: str, root: Path, crops: list[dict], heldout: HeldOut | None = None,
            distorted: dict | None = None):
    """For each mask ratio the (cell, loss) of every crop, and the crops that fit the run."""
    from .train.loop import inputs
    fixed = FixedCrops(root, crops, cfg.data, cfg.model.modalities, cfg.model.markers, cfg.sources.allowed_licenses, heldout,
                       distorted=distorted)
    if not fixed.crops:
        raise ValueError(f"{root}: no crop fits this run")
    loss, ok = fixed.losses(model, lambda b: inputs(b, device), lambda: torch.autocast(
        torch.device(device).type, dtype=torch.bfloat16, enabled=device != "cpu" and cfg.train.amp == "bf16"))
    return [[(cell(c["meta"]), float(x)) for c, x, o in zip(fixed.crops, loss[r], ok[r]) if o]
            for r in range(len(RATIOS))], fixed.crops


def _validation(cfg: Config, model, device: str, distorted: dict | None = None):
    from .config import resolve_path
    return _losses(cfg, model, device, Layout.from_config(cfg).pool,
                   json.loads(resolve_path(cfg.data.shard_list).read_text()).get("validation", []), distorted=distorted)[0]


def score(rd: Path, device: str = "cpu", crops: Path | None = None) -> dict:
    """Held-out tissue against the validation crops for the newest checkpoint of `rd`, at the mask ratios of the validation."""
    from .config import resolve_path
    from .pool.pins import file_sha256
    cfg, model, step = _load(rd, device)
    listed = crops or folder(cfg) / "blocks" / "pins" / f"{NAME}.json"
    # the held-out list is set aside for this set only, which goes to the scores and nowhere else
    found, used = _losses(cfg, model, device, listed.parents[1], json.loads(listed.read_text())["validation"], HeldOut([]))
    held = HeldOut.load()
    entries = Counter(held.find_name(c["meta"]["asset"]).id for c in used)
    return {"run": rd.name, "step": step, "entries": dict(entries), "crops_sha256": file_sha256(listed),
            "shard_list_sha256": file_sha256(resolve_path(cfg.data.shard_list)),
            "ratios": {str(r): compare(a, b) for r, a, b in zip(RATIOS, found, _validation(cfg, model, device))}}


def score_training(rd: Path, device: str = "cpu", count: int = 2000) -> dict:
    """Blocks that the run trains on against the validation crops, for the newest checkpoint of `rd`. The crops are chosen like
    those of the validation, so they are the same for every checkpoint and every run on a list."""
    from .config import resolve_path
    from .data.dataset import _Crops
    from .pool.pins import file_sha256, read_index
    from .validation import choose
    cfg, model, step = _load(rd, device)
    pool, listed = Layout.from_config(cfg).pool, resolve_path(cfg.data.shard_list)
    known = _Crops(cfg.data, cfg.model.modalities, 0, cfg.sources.allowed_licenses, None)
    index = [list(b) for blocks in read_index(pool, listed, known.usable).values() for b in blocks
             if known.rules.kept(b[3]) == 1]  # the crops are shown without blanking
    chosen, _ = choose(index, {}, cfg.data, count, where=lambda _: _ANYWHERE)
    found, _ = _losses(cfg, model, device, pool, chosen)
    return {"run": rd.name, "step": step, "samples": step * cfg.train.global_batch, "shard_list_sha256": file_sha256(listed),
            "ratios": {str(r): compare(a, b, name="training") for r, a, b in zip(RATIOS, found, _validation(cfg, model, device))}}


def score_distorted(rd: Path, distort: dict, device: str = "cpu") -> dict:
    """The validation crops distorted by `distort`, the content of `data.distort`, against the same crops without distortion, for
    the newest checkpoint of `rd`. The distortion of a crop depends on its number in the list alone."""
    from .config import resolve_path
    from .data.distort import check
    from .pool.pins import file_sha256
    if not distort:
        raise ValueError("needs a config with data.distort, such as configs/distort.yaml")
    check(distort)
    cfg, model, step = _load(rd, device)
    a, b = _validation(cfg, model, device, distort), _validation(cfg, model, device)
    return {"run": rd.name, "step": step, "samples": step * cfg.train.global_batch, "distort": distort,
            "shard_list_sha256": file_sha256(resolve_path(cfg.data.shard_list)),
            "ratios": {str(r): compare(x, y, name="distorted") for r, x, y in zip(RATIOS, a, b)}}


def table(results: list[dict], ratio: float = 0.75, name: str = "heldout") -> str:
    def n(x) -> str:
        return "" if x is None else f"{x:.4f}"
    first = "Held-out" if name == "heldout" else name.capitalize()
    rows = [f"| Run | Modality | {first} | Validation | Difference | Crops |", "|---|---|---|---|---|---|"]
    for r in results:
        for m, v in r["ratios"][str(ratio)].items():
            rows.append(f"| {r['run']} | {m} | {n(v[name])} | {n(v['validation'])} | {n(v['difference'])} | "
                        f"{v[f'crops_{name}']} and {v['crops_validation']} |")
    return "\n".join(rows)
