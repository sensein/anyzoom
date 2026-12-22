"""Reconstruction loss on held-out tissue against the loss on validation tissue of the training donors (issue 27).

`anyzoom transfer-draw` reads blocks of named entries of `configs/heldout.yaml` into `<root>/runs/transfer`, apart from the pool,
and chooses fixed crops from them once. `anyzoom transfer` scores the newest checkpoint of a finished run on these crops and on
the validation crops of its shard list. Training never reads that directory, and the loaders refuse held-out tissue in any case.
The result is reported and never used to choose a setting.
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


def compare(held: list[tuple[tuple, float]], known: list[tuple[tuple, float]], least: int = 5) -> dict:
    """Mean losses over the cells that hold at least `least` crops of both, every cell with the same weight, by modality."""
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
            "heldout": h, "validation": k, "difference": h - k if cells else None,
            "crops_heldout": sum(len(a[c]) for c in cells), "crops_validation": sum(len(b[c]) for c in cells),
            "crops_without_counterpart": sum(len(v) for c, v in a.items() if c[0] == modality and c not in cells),
            "cells": [{"geometry": c[1], "voxel_um": 2.0 ** c[2], "heldout": float(np.mean(a[c])),
                       "validation": float(np.mean(b[c])), "crops": [len(a[c]), len(b[c])]} for c in cells]}
    return result


def score(rd: Path, device: str = "cpu", crops: Path | None = None) -> dict:
    """The comparison for the newest checkpoint of the run in `rd`, at the mask ratios of the validation."""
    from .config import resolve_path
    from .model.build import build_model
    from .pool.pins import file_sha256
    from .train import checkpoint
    from .train.loop import inputs
    cfg = config_from_dict(json.loads((rd / "config.yaml").read_text()))
    if cfg.student.teacher:
        raise ValueError(f"{rd.name}: a student fills in no patches")
    saved = checkpoint.checkpoints(rd)
    if not saved or not cfg.data.shard_list:
        raise ValueError(f"{rd.name}: needs a checkpoint and a pinned shard list")
    listed = crops or folder(cfg) / "blocks" / "pins" / f"{NAME}.json"
    model = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill)
    step = checkpoint.load_model(saved[-1], model)
    model.to(device)
    both, used = [], []
    # the held-out list is set aside for the first set only, which goes to the scores and nowhere else
    for root, path, heldout in ((listed.parents[1], listed, HeldOut([])),
                                (Layout.from_config(cfg).pool, resolve_path(cfg.data.shard_list), None)):
        chosen = json.loads(Path(path).read_text()).get("validation", [])
        fixed = FixedCrops(root, chosen, cfg.data, cfg.model.modalities, cfg.model.markers, cfg.sources.allowed_licenses, heldout)
        if not fixed.crops:
            raise ValueError(f"{path}: no crop fits this run")
        loss, ok = fixed.losses(model, lambda b: inputs(b, device), lambda: torch.autocast(
            torch.device(device).type, dtype=torch.bfloat16, enabled=device != "cpu" and cfg.train.amp == "bf16"))
        both.append([[(cell(c["meta"]), float(x)) for c, x, o in zip(fixed.crops, loss[r], ok[r]) if o]
                     for r in range(len(RATIOS))])
        used.append(fixed.crops)
    held = HeldOut.load()
    entries = Counter(held.find_name(c["meta"]["asset"]).id for c in used[0])
    return {"run": rd.name, "step": step, "entries": dict(entries), "crops_sha256": file_sha256(listed),
            "shard_list_sha256": file_sha256(resolve_path(cfg.data.shard_list)),
            "ratios": {str(r): compare(a, b) for r, a, b in zip(RATIOS, *both)}}


def table(results: list[dict], ratio: float = 0.75) -> str:
    def n(x) -> str:
        return "" if x is None else f"{x:.4f}"
    rows = ["| Run | Modality | Held-out | Validation | Difference | Crops |", "|---|---|---|---|---|---|"]
    for r in results:
        for m, v in r["ratios"][str(ratio)].items():
            rows.append(f"| {r['run']} | {m} | {n(v['heldout'])} | {n(v['validation'])} | {n(v['difference'])} | "
                        f"{v['crops_heldout']} and {v['crops_validation']} |")
    return "\n".join(rows)
