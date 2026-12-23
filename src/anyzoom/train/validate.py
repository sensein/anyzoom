"""Scores the fixed validation crops of a shard list (`validation.py`) during a run.

The crops are shown without augmentation: a window from the 1st to the 99th percentile, or the scale of the acquisition with
`data.normalization: acquisition`. They have the crop size of their geometry and no context, also in runs that train with packed
batches or a context, and they are not distorted. `anyzoom distorted` scores a second copy of them, distorted alike for every
run. Every model is scored at the same mask ratios, whatever it was trained with, and the masks are the same each time, so losses
of different runs can be compared. The exception is runs with different normalization, whose targets differ.
"""

from __future__ import annotations

import dataclasses
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ..data.dataset import _Crops, crop_block
from ..pool.pins import read_at
from ..sources.light import DONE
from ..validation import octave

RATIOS = (0.5, 0.75)
BATCH = 32  # fixed, because the masks of a crop depend on its place in the batch
PLAIN = {"log_prob": 0.0, "window_lo": [1.0, 1.0], "window_hi": [99.0, 99.0], "gamma": [1.0, 1.0], "quantize8_prob": 0.0,
         "bias_prob": 0.0, "seam_prob": 0.0, "noise_prob": 0.0, "missing_prob": 0.0, "invert_prob": 0.0, "monotone_prob": 0.0}


def means(loss: np.ndarray, ok: np.ndarray, names: list[str]) -> dict[str, dict[str, float]]:
    """Name -> mask ratio -> mean loss of the crops (ratios, crops) with that name that had anything to predict."""
    names = np.array(names)
    return {str(n): {str(r): float(x[at].sum() / max(o[at].sum(), 1)) for r, x, o in zip(RATIOS, loss, ok)}
            for n in np.unique(names) for at in [names == n]}


class FixedCrops(_Crops):
    """The crops that `rank` of `world` processes scores, read into memory once."""

    def __init__(self, pool_root, crops: list[dict], data, modalities: list[str], markers: list[str],
                 allowed_licenses: list[str] | None = None, heldout=None, rank: int = 0, world: int = 1,
                 distorted: dict | None = None):
        data = dataclasses.replace(data, augment=PLAIN, distort=distorted or {})
        super().__init__(data, modalities, 0, allowed_licenses, heldout)
        self.markers, self.root = markers, Path(pool_root)
        self.crops = [c for c in crops if self.allowed(c["meta"]) and self._fits(c)]
        by_geometry = defaultdict(list)
        for i, c in enumerate(self.crops):
            by_geometry[c["meta"]["geometry"]].append(i)
        parts = [ids[a:a + BATCH] for _, ids in sorted(by_geometry.items()) for a in range(0, len(ids), BATCH)]
        self.batches = []
        with ThreadPoolExecutor(8) as pool:
            for j in range(rank, len(parts), world):
                samples = list(pool.map(self._load, parts[j]))
                self.batches.append((j, self.collate(samples, self.geom[self.crops[parts[j][0]]["meta"]["geometry"]])))

    def _fits(self, c: dict) -> bool:
        """Whether the run has the geometry of a crop, with a patch that divides it."""
        g = self.geom.get(c["meta"]["geometry"])
        return g is not None and all(n % p == 0 for n, p in zip(c["crop"], g.patch))

    def _load(self, i: int) -> tuple:
        c = self.crops[i]
        meta = c["meta"]
        block = self.decoded(read_at(self.root / c["path"], c["offset"], c["bytes"]), meta)
        meta = self.measured(meta)
        block, place = block[0] if block.ndim == 4 else block, (c["origin"], c["region"])
        bend = self.bend(block.shape, meta, c["crop"], place, np.random.default_rng([124, i])) if self.data.distort else None
        t, vox, _, base = crop_block(block, np.asarray(meta["voxel_um"]), c["crop"], meta["thin_axis"], None, place=place,
                                     offset=self.data.crop_offset, bend=bend)
        modality = meta.get("modality", "unknown")
        params = self._params(t, modality, meta["level"], meta, i, base)
        more = {"marker": self._marker(meta.get("markers")), "channels": []}
        return t, params, vox, meta["level"], self._mod(modality), i, self.geom[meta["geometry"]].patch, None, more

    def score(self, model, prepare, autocast) -> dict:
        """Mean losses, over all crops and for each dataset, level and geometry, and by even light. `prepare` makes the model's
        input of a batch. Every process has to call this."""
        t0 = time.monotonic()
        loss, ok = self.losses(model, prepare, autocast)
        out = {"loss": means(loss, ok, ["all"] * len(self.crops)).get("all")}
        for key in ("dataset", "level", "geometry"):
            out[f"loss_by_{key}"] = means(loss, ok, [str(c["meta"][key]) for c in self.crops])
        if self.light:  # slabs with even light, and those for which there is no correction
            how = [self.light.state(c["meta"]) if c["meta"].get("modality") == "lightsheet" else "other" for c in self.crops]
            out["loss_by_light"] = means(loss, ok, how)

        def by_cell(key: str, names: list[str], at) -> dict:
            at = list(at)
            names = [names[i] for i in at]
            scored = Counter(n for n, x in zip(names, ok[:, at].min(0)) if x)  # with something to predict at both ratios
            return {f"loss_by_dataset_and_{key}": means(loss[:, at], ok[:, at], names),
                    f"crops_by_dataset_and_{key}": dict(sorted(Counter(names).items())),
                    f"scored_by_dataset_and_{key}": {n: scored[n] for n in sorted(set(names))}}
        for key, of in (("octave", octave), ("level", lambda c: c["meta"]["level"])):  # for score R (compare.py)
            names = [f"{c['meta']['dataset']}|{of(c)}" for c in self.crops]
            out |= by_cell(key, names, range(len(names)))
            if self.light and key == "octave":  # the light-sheet crops with even light by themselves
                out["even_light_only"] = by_cell(key, names, [i for i, x in enumerate(how) if x == DONE])
        return {**out, "crops": len(self.crops), "seconds": round(time.monotonic() - t0, 2)}

    @torch.no_grad()
    def losses(self, model, prepare, autocast) -> tuple[np.ndarray, np.ndarray]:
        """The loss of every crop at each of `RATIOS`, and whether it had anything to predict, both (ratios, crops)."""
        was = model.training
        model.eval()
        core = getattr(model, "mae", model)  # of a self-distillation model, the reconstruction
        found = torch.zeros(2, len(RATIOS), len(self.crops), device=next(model.parameters()).device)
        for j, batch in self.batches:
            groups = prepare(batch)
            for r, ratio in enumerate(RATIOS):
                torch.manual_seed(1_000_003 * (j + 1) + r)
                with autocast():
                    _, info = core(groups, mask_ratio=ratio)
                for g, (loss, ok) in zip(batch.get("groups", [batch]), info["each"]):
                    at = g["block"].to(loss.device)  # `block` holds the numbers of the crops here
                    found[0, r, at], found[1, r, at] = loss.float() * ok, ok.float()
        model.train(was)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(found)
        loss, ok = found.cpu().double().numpy()
        return loss, ok
