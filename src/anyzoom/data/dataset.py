"""Batches of crops from the block pool, with per-crop voxel size, level and modality.

All samples of one optimizer step share a geometry (a 2-D plane, a slab or a near-cubic crop, chosen by weight), so
tensors stack and every GPU does the same work. A crop comes only from a block stored for its geometry, with the thin
axis (xy, xz or yz view) that the block was sampled for. Each crop is drawn at a random magnification f, log-uniform in
`data.zoom` and equal on every axis: a region of f times the crop size is resampled to the crop size, so the crop's
voxel size is the block's voxel size times f, covering zooms between pyramid levels. f is never below 1, so no axis is
upsampled.

Two loaders:

* `PoolBatches` reads whatever shards the pool holds while the filler works. Every block serves `crops_per_block`
  crops before it leaves the in-memory buffer. What a run sees depends on when it runs.
* `PinnedBatches` reads the shards of a pinned list (pool/pins.py). Sample i is a function of (seed, i) alone, so runs
  can be compared, interrupted and continued on another number of GPUs or workers with the same data.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import math
import random
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from ..config import DataConfig, resolve_path
from ..heldout import HeldOut
from ..pool.faults import data_share, lacks_data, misplaced
from ..pool.pins import Blocks, read_at, read_index
from ..pool.shards import decode_block, list_shards, read_shard
from ..sources.heights import Heights
from ..sources.light import Light
from ..validation import rules_of
from . import distort, fast
from .augment import draw, plain
from .sampling import Weights
from .shapes import ORIENTATIONS, crop_shapes, draw_region, draw_shape, max_zoom, patch_for, spread


def block_id(meta: dict) -> int:
    """A stable 63-bit id of a pool block, from its read and its part of that read."""
    name = json.dumps([meta.get("key"), meta.get("part", 0), meta.get("asset"), meta.get("origin_vox")])
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "big") >> 1


class ReuseCounter:
    """How many crops each pool block has served, from the block ids that come with every batch."""

    def __init__(self):
        self.ids = np.zeros(0, np.int64)
        self.counts = np.zeros(0, np.int64)
        self._new: list[np.ndarray] = []

    def add(self, ids) -> None:
        self._new.append(np.asarray(ids, dtype=np.int64))

    def _merge(self) -> None:
        if self._new:
            ids = np.concatenate([self.ids, *self._new])
            n = np.concatenate([self.counts, np.ones(len(ids) - len(self.ids), np.int64)])
            self.ids, inverse = np.unique(ids, return_inverse=True)
            self.counts = np.bincount(inverse, weights=n).astype(np.int64)
            self._new = []

    def summary(self) -> dict:
        self._merge()
        if not len(self.ids):
            return {}
        return {"blocks_seen": len(self.ids), "reuse_mean": float(self.counts.mean()),
                "reuse_p95": float(np.percentile(self.counts, 95))}

    def state_dict(self) -> dict:
        self._merge()
        return {"ids": torch.from_numpy(self.ids.copy()), "counts": torch.from_numpy(self.counts.copy())}

    def load_state_dict(self, state: dict) -> None:
        self.ids, self.counts, self._new = state["ids"].numpy(), state["counts"].numpy(), []


def wait_for_pool(pool_root: Path, min_shards: int, timeout_s: float = 6 * 3600, log=print) -> None:
    t0 = time.time()
    while len(list_shards(pool_root)) < min_shards:
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"pool {pool_root} has fewer than {min_shards} shards after {timeout_s} s")
        log(f"waiting for the pool: {len(list_shards(pool_root))}/{min_shards} shards")
        time.sleep(60)


def _resample(t: torch.Tensor, crop) -> torch.Tensor:
    if crop[0] == 1:  # a plane: resample in 2-D
        return F.interpolate(t[None], size=tuple(crop[1:]), mode="bilinear", align_corners=False)[0]
    return F.interpolate(t[None, None], size=tuple(crop), mode="trilinear", align_corners=False)[0, 0]


def _middle(x: np.ndarray) -> float:
    """What to subtract from a crop before it is rounded to half precision, whose steps grow with the value: the median of voxels
    with data on a grid of about 16 x 16 x 16, a whole number. 0 up to 2048, where whole numbers are exact anyway."""
    v = x[tuple(slice(None, None, max(n // 16, 1)) for n in x.shape)]
    v = v[v > 0]
    m = float(np.round(np.median(v))) if v.size else 0.0
    return m if m > 2048 else 0.0


def _lowered(t: torch.Tensor, base: float) -> torch.Tensor:
    """The crop less `base`, in half precision. A voxel with data stays different from 0."""
    v = t - base
    return torch.where(t > 0, torch.where(v == 0, 2.0**-14, v), 0.0).clamp(-65504, 65504).half()


def crop_block(block: np.ndarray, voxel: np.ndarray, crop: list[int], thin_axis: str | None, zoom,
               rng: np.random.Generator | None = None, place=None, offset: bool = False, bend=None
               ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, float]:
    """Crop and resample one z, y, x block, at `place` (origin and size of the source region) or at random. Returns the crop,
    its voxel size in um and the position of its first corner in um from the first corner of the block, all thin axis first, and
    what was subtracted from its voxels with data (with `offset`, else 0). With `bend`, a `distort.Field` for this block, the
    crop is distorted, and the voxel size is the mean over the crop. The compiled code gives half precision, in which batches are
    kept anyway."""
    order = ORIENTATIONS[thin_axis or "z"]
    x = np.transpose(block, order)
    vox = np.asarray(voxel, dtype=np.float64)[list(order)]
    origin, region = place or draw_region(x.shape, crop, zoom, rng)
    sub = x[tuple(slice(o, o + r) for o, r in zip(origin, region))]
    base = _middle(sub) if offset else 0.0
    size, corner = vox * np.array(region) / np.array(crop), vox * np.array(origin)
    if bend is not None:
        size = bend.voxel_um()
        if x.dtype == np.int16 and x.min() >= 0:  # MRI: the same bytes, for which there is compiled code
            x = x.view(np.uint16)
        if fast.available(x.dtype):
            t = torch.empty(list(crop), dtype=torch.half)
            fast.warp(x, bend.lattice(), distort.STEP, bend.kind, t.numpy(), base)
            return t, size, corner, base
        t = distort.warp(torch.from_numpy(np.ascontiguousarray(x).astype(np.float32)), bend)
        return _lowered(t, base) if base else t, size, corner, base
    if fast.available(sub.dtype):
        t = torch.empty(list(crop), dtype=torch.half)
        fast.resample(sub, crop, t.numpy(), base)
        return t, size, corner, base
    t = torch.from_numpy(np.ascontiguousarray(sub).astype(np.float32))
    if list(t.shape) != list(crop):
        full = np.count_nonzero(sub) == sub.size
        share = None if full else _resample((t != 0).float(), crop)
        t = _resample(t, crop)
        if not full:  # do not mix no-data (0) into its neighbours
            t = torch.where(share > 0.5, t / share.clamp_min(0.5), torch.zeros_like(t))
    return _lowered(t, base) if base else t, size, corner, base


def crop_context(context: dict, crop: list[int], thin_axis: str | None, centre_um, offset: bool = False
                 ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, float]:
    """A crop of the context around a point (z, y, x in um), with voxels without data (0) beyond its edge. Returns the crop,
    its voxel size and the position of its first corner in um, thin axis first, and what was subtracted from it (as `crop_block`).
    The centre is off by at most half a voxel."""
    order = list(ORIENTATIONS[thin_axis or "z"])
    x = np.transpose(context["voxels"], order)
    vox, origin = np.asarray(context["voxel_um"], float)[order], np.asarray(context["origin_um"], float)[order]
    at = np.round((np.asarray(centre_um, float)[order] - origin) / vox - (np.array(crop) - 1) / 2).astype(int)
    out = np.zeros(crop, np.float32)
    a, b = np.maximum(at, 0), np.minimum(at + crop, x.shape)
    if (b > a).all():
        out[tuple(slice(i - o, j - o) for i, j, o in zip(a, b, at))] = x[tuple(slice(i, j) for i, j in zip(a, b))]
    base, t = _middle(out) if offset else 0.0, torch.from_numpy(out)
    return _lowered(t, base) if base else t, vox, origin + (at - 0.5) * vox, base


def pad_to(block: np.ndarray, shape, rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    """The block with voxels without data (0) around it where it is smaller than `shape`, at a random place, and the number
    of voxels added before it on each axis."""
    short = [max(m - n, 0) for n, m in zip(block.shape, shape)]
    if not any(short):
        return block, [0, 0, 0]
    before = [int(rng.integers(0, s + 1)) for s in short]
    return np.pad(block, [(a, s - a) for a, s in zip(before, short)]), before


def step_geometries(weights, seed: int, start: int, n: int) -> np.ndarray:
    """The geometry index of optimizer steps start..start+n: a function of the seed and the step."""
    edges = np.cumsum(np.asarray(weights, float) / np.sum(weights))
    u = [np.random.default_rng([seed, 1, chunk]).random(4096) for chunk in range(start // 4096, (start + n - 1) // 4096 + 1)]
    u = np.concatenate(u)[start % 4096:start % 4096 + n]
    return np.minimum(np.searchsorted(edges, u, side="right"), len(edges) - 1)


def _same(fn, volumes: list[np.ndarray], *args, rng: np.random.Generator) -> list:
    """fn(volume, *args, rng) for the channels of one block, with the same random numbers for each of them."""
    state = rng.bit_generator.state
    out = [fn(volumes[0], *args, rng)]
    for v in volumes[1:]:
        again = np.random.default_rng()
        again.bit_generator.state = state
        out.append(fn(v, *args, again))
    return out


def _voxel(meta: dict) -> list[float]:
    """A block's voxel size with the thin axis first."""
    return [meta["voxel_um"][i] for i in ORIENTATIONS[meta["thin_axis"] or "z"]]


class _Crops:
    """What both loaders share: which blocks may be used, and how a block becomes a sample."""

    markers: list[str] = []  # names with an embedding of their own (model.markers)
    second_view = False  # also draw another display of each crop, for self-distillation
    augmented = True  # off only to measure what the augmentation costs (anyzoom bench loader)

    def __init__(self, data: DataConfig, modalities: list[str], seed: int, allowed_licenses: list[str] | None,
                 heldout: HeldOut | None):
        self.data = data
        self.modalities = modalities
        self.seed = seed
        self.allowed_licenses = set(allowed_licenses or [])
        self.heldout = heldout or HeldOut.load()
        self.geom = {g.name: g for g in data.geometries}
        self.weights = np.array([g.weight for g in data.geometries], float)
        self.packed = data.batching == "packed"
        self.rules = rules_of(resolve_path(data.shard_list) if data.shard_list else "")  # which tissue is kept apart
        self.light = Light(resolve_path(data.even_light)) if data.even_light else None
        fast.compile_all()
        self.heights = Heights(data.voxel_heights) if data.voxel_heights else None

    def decoded(self, data: bytes, meta: dict, part: dict | None = None) -> np.ndarray:
        """The voxels of a block, or of its context `part`, with even light if the run uses that."""
        block = decode_block(data, part or meta)
        return self.light.apply(block, meta, part) if self.light else block

    def measured(self, meta: dict) -> dict:
        """The metadata of a block with the measured height of its voxels, if the run uses one. Regions are set aside by the
        positions that the archive states, so this comes afterwards."""
        return self.heights.apply(meta) if self.heights else meta

    def _mod(self, name: str) -> int:
        return self.modalities.index(name) if name in self.modalities else 0

    def _marker(self, names, i: int = 0) -> int:
        """The embedding of the i-th channel: 0 for unknown, or 1 + its place in `markers`."""
        return self.markers.index(names[i]) + 1 if names and names[i] in self.markers else 0

    def allowed(self, meta: dict) -> bool:
        """Whether a block may be shown to the model at all."""
        lic = [x for x in str(meta.get("license", "")).split(",") if x]
        if self.allowed_licenses and not (lic and all(x in self.allowed_licenses for x in lic)):
            return False  # a block from a source outside the license rule never reaches the model
        if self.heldout.find_name(meta.get("asset", "")):
            return False  # nor does held-out tissue in a pool filled before it was listed
        if misplaced(meta):
            return False  # nor strips joined at the wrong place
        return True

    def usable(self, shape, meta: dict) -> bool:
        """Whether a block may be trained on. Blocks of older pools name no geometry and are left out."""
        shape = shape[-3:]  # without channels
        if not self.allowed(meta) or self.rules.set_aside(meta):  # not the tissue on which runs are compared
            return False
        meta = self.measured(meta)
        g = self.geom.get(meta.get("geometry"))
        if g is None or g.oriented != (meta.get("thin_axis") is not None):
            return False
        shape = [shape[i] for i in ORIENTATIONS[meta["thin_axis"] or "z"]]
        if self.packed:  # a block down to half the smallest crop is padded
            return all(2 * n >= m for n, m in zip(shape, g.low or g.crop)) and bool(
                crop_shapes(g, shape, _voxel(meta), self.data.max_tokens))
        return all(n >= c for n, c in zip(shape, g.crop)) and max_zoom(shape, g.crop) >= self.data.zoom[0]

    def sample(self, block: np.ndarray, meta: dict, g, rng: np.random.Generator) -> tuple:
        meta = self.measured(meta)
        crop, patch = g.crop, g.patch
        use = [0]
        if block.ndim == 4:  # some of the channels, at least one, in random order
            use = [int(c) for c in rng.permutation(len(block))]
            use = use[:1] + [c for c in use[1:] if rng.random() >= self.data.channel_dropout]
        volumes = [block[c] for c in use] if block.ndim == 4 else [block]
        if self.packed:
            order = ORIENTATIONS[meta["thin_axis"] or "z"]
            crop, patch = draw_shape(g, [volumes[0].shape[i] for i in order], _voxel(meta), self.data.max_tokens, rng)
            padded = _same(pad_to, volumes, [crop[order.index(i)] for i in range(3)], rng=rng)
            volumes, before = [v for v, _ in padded], padded[0][1]
        else:
            before = [0, 0, 0]
        bend = None
        if self.data.distort:
            order = ORIENTATIONS[meta["thin_axis"] or "z"]
            place = draw_region([volumes[0].shape[i] for i in order], crop, self.data.zoom, rng)
            bend = self.bend(volumes[0].shape, meta, crop, place, np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]))
            cut = functools.partial(crop_block, offset=self.data.crop_offset, place=place, bend=bend)
        else:
            cut = functools.partial(crop_block, offset=self.data.crop_offset)
        crops = _same(cut, volumes, np.asarray(meta["voxel_um"]), crop, meta["thin_axis"], self.data.zoom, rng=rng)
        t, vox, corner, base = crops[0]
        # the scale of expanded or shrunken tissue is known to about 10 %
        jitter = math.exp(rng.uniform(-1, 1) * math.log(1.1)) if any(s != 1 for s in meta.get("tissue_scale", ())) else 1.0
        modality = meta.get("modality", "unknown")
        context = meta.get("context") if self.data.context_prob and rng.random() < self.data.context_prob else None
        seed = int(rng.integers(2**63))
        level = meta["level"] + math.log2(bend.zoom if bend else max(float(vox[2]) / _voxel(meta)[2], 1.0))
        seam = bend.seam() if bend else None
        whole = meta
        if use[0]:  # the statistics of the acquisition are those of its first channel
            meta = {**meta, "log_stats": None}
        others = {**meta, "log_stats": None}
        out = (t, self._params(t, modality, level, meta, seed, base, seam), vox * jitter, meta["level"], self._mod(modality),
               block_id(whole), patch)
        # from a generator of its own, so that all other numbers stay the same
        names = meta.get("markers")
        more = {"of": (whole["dataset"], whole["level"], g.name) if "dataset" in whole else None,
                "marker": self._marker(names, use[0]),
                "again": self._params(t, modality, level, meta, [seed, 1], base, seam) if self.second_view else None,
                "channels": [(x, self._params(x, modality, level, others, [seed, 2, c], b, seam), self._marker(names, c))
                             for c, (x, *_, b) in zip(use[1:], crops[1:])]}
        if not context:
            return *out, None, more
        order = list(ORIENTATIONS[meta["thin_axis"] or "z"])
        # corner of the crop, in the frame in which the store gives the centres of voxels
        corner = (np.array(meta["origin_um"]) - (np.array(before) + 0.5) * meta["voxel_um"])[order] + corner
        centre = np.empty(3)
        centre[order] = corner + vox * crop / 2
        around = context["voxels"]
        coarse = [crop_context({**context, "voxels": around[c] if around.ndim == 4 else around}, g.crop, meta["thin_axis"],
                               centre, self.data.crop_offset) for c in use]
        c, c_vox, c_corner, base = coarse[0]
        c_patch = patch_for(c_vox, g.crop[0]) if self.packed else g.patch
        # the same seed, so that both crops are shown alike: the same window, polarity and defects
        more["context"] = [(x, self._params(x, modality, context["level"], others, [seed, 2, i], b)) for i, (x, *_, b) in
                           zip(use[1:], coarse[1:])]
        around = (c, self._params(c, modality, context["level"], meta, seed, base), c_vox * jitter, context["level"],
                  (c_corner - corner) * jitter, c_patch)
        return *out, around, more

    def bend(self, shape, meta: dict, crop, place, rng: np.random.Generator) -> distort.Field | None:
        """The distortion of the crop at `place` (origin and size, thin axis first) of a block, or None."""
        order = ORIENTATIONS[meta["thin_axis"] or "z"]
        origin, region = (np.array(v, float) for v in place)
        zoom = max(r / c for r, c in zip(region, crop) if c > 1)
        return distort.draw(self.data.distort, [shape[i] for i in order], _voxel(meta), crop, zoom,
                            (origin + region / 2) * _voxel(meta), meta.get("modality", "unknown"), order, rng)

    def _params(self, t: torch.Tensor, modality: str, level: float, meta: dict, seed, base: float = 0.0, seam=None) -> np.ndarray:
        if not self.augmented:
            return plain(base)
        return draw(t, modality, self.data.augment, np.random.default_rng(seed), level, meta.get("log_stats"),
                    self.data.normalization, base, seam)

    def collate(self, samples: list[tuple], g=None, into: torch.Tensor | None = None) -> dict:
        """A batch of equal shapes; or, for packed batches and with contexts, `groups` of such batches, one per shape of
        crop, patch and context."""
        if not self.packed and not self.data.context_prob and not any(len(s) > 8 and s[8]["channels"] for s in samples):
            return self._stack(samples, g.name, into)
        same: dict[tuple, list[tuple]] = {}
        for s in samples:
            key = (*s[0].shape, *s[6], *((*s[7][0].shape, *s[7][5]) if s[7] else ()), len(s[8]["channels"]) if len(s) > 8 else 0)
            same.setdefault(key, []).append(s)
        name = "mixed" if self.packed else g.name
        groups = [self._stack(same[k], name) for k in sorted(same)]
        return {"groups": groups, "geometry": name, "block": torch.cat([b["block"] for b in groups])}

    @staticmethod
    def _stack(samples: list[tuple], name: str, into: torch.Tensor | None = None) -> dict:
        """`image` holds raw intensities in half precision (11 significant bits), because the copy to the trainer's process
        takes much of a worker's time. `augment` is what `augment.render` needs to make the model's input of them. With `into`,
        the images are written there and are not part of the result."""
        imgs, params, spacing, level, modality, ids, patches, around, *more = zip(*samples)
        more, context = more[0] if more else ({},) * len(samples), {}
        if more[0].get("of"):
            context["of"] = [m["of"] for m in more]  # dataset, level and geometry, for the log
        if any(m.get("marker") for m in more):
            context["marker"] = torch.tensor([m["marker"] for m in more], dtype=torch.long)

        def further(name: str, of) -> list[dict]:
            """The other channels: for each its images and parameters, and the markers where they are given."""
            return [{"image": torch.stack([m[name][i][0].clamp_max(65504).half() for m in more])[:, None],
                     "augment": torch.from_numpy(np.stack([m[name][i][1] for m in more])), **of(i)}
                    for i in range(len(more[0].get(name, ())))]
        if more[0].get("channels"):
            context["channels"] = further("channels", lambda i: {
                "marker": torch.tensor([m["channels"][i][2] for m in more], dtype=torch.long)})
        if around[0]:
            c, c_params, c_spacing, c_level, offset, c_patch = zip(*around)
            context["context"] = {
                "image": torch.stack([x.clamp_max(65504).half() for x in c])[:, None],
                "augment": torch.from_numpy(np.stack(c_params)),
                "spacing_um": torch.tensor(np.stack(c_spacing), dtype=torch.float32),
                "level": torch.tensor(c_level, dtype=torch.float32),
                "offset_um": torch.tensor(np.stack(offset), dtype=torch.float32),  # its corner from that of the crop
                "patch": torch.tensor(c_patch[0], dtype=torch.long)}
            if more[0].get("context"):
                context["context"]["channels"] = further("context", lambda i: {})
        if more[0].get("again") is not None:
            context["augment_local"] = torch.from_numpy(np.stack([m["again"] for m in more]))
        if into is None:
            context["image"] = torch.stack([x.clamp_max(65504).half() for x in imgs])[:, None]
        else:
            for x, place in zip(imgs, into):
                place.copy_(x.clamp_max(65504))
        return {
            **context,
            "augment": torch.from_numpy(np.stack(params)),
            "spacing_um": torch.tensor(np.stack(spacing), dtype=torch.float32),
            "level": torch.tensor(level, dtype=torch.float32),
            "modality": torch.tensor(modality, dtype=torch.long),
            "patch": torch.tensor(patches[0], dtype=torch.long),
            "geometry": name,
            "block": torch.tensor(ids, dtype=torch.long),
        }


class PoolBatches(_Crops, IterableDataset):
    """Endless batches for one process: `accumulate` batches of `batch_size` for each optimizer step from `start_step`."""

    def __init__(self, pool_root: str | Path, data: DataConfig, modalities: list[str], batch_size: int,
                 seed: int = 0, rank: int = 0, world: int = 1, start_step: int = 0, buffer_blocks: int = 256,
                 allowed_licenses: list[str] | None = None, wait_s: float = 3600.0, log=print,
                 heldout: HeldOut | None = None, accumulate: int = 1):
        super().__init__(data, modalities, seed, allowed_licenses, heldout)
        self.pool_root = Path(pool_root)
        self.batch_size = batch_size
        self.rank = rank
        self.world = world
        self.start_step = start_step
        self.accumulate = accumulate
        # blocks each geometry keeps in memory, in proportion to its share of the crops
        p = self.weights / self.weights.sum()
        self.target = {g.name: max(1, math.ceil(buffer_blocks / 2 * q)) for g, q in zip(data.geometries, p)}
        self.wait_s = wait_s  # how long to wait for a block of a geometry the pool does not hold yet
        self.log = log

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        stream = self.rank * nw + wid
        n_streams = max(1, nw * self.world)
        rng = np.random.default_rng([self.seed, self.start_step, stream])
        prng = random.Random(f"{self.seed}:{self.start_step}:{stream}")
        buffers: dict[str, list[list]] = {n: [] for n in self.geom}  # name -> [block, meta, uses left]
        shards: list[Path] = []
        all_shards: list[Path] = []
        last_list = 0.0

        def refill(name: str) -> None:
            """Read shards until `name` has its share of the buffer. Waits when the pool holds no such block."""
            nonlocal shards, all_shards, last_list
            waited, t0 = 0.0, time.monotonic()
            while len(buffers[name]) < self.target[name]:
                if time.monotonic() - last_list > 60 or not shards or waited:
                    all_shards = list_shards(self.pool_root)
                    shards = all_shards[stream % max(1, min(len(all_shards), n_streams))::n_streams] or all_shards
                    last_list = time.monotonic()
                # this worker's own shards first, then any shard: a small share may not hold every geometry
                for path in prng.sample(shards, len(shards)) + prng.sample(all_shards, len(all_shards)):
                    for block, meta in read_shard(path, context=self.data.context_prob > 0):
                        g = meta.get("geometry")
                        # a pool whose shares differ from this run's must not fill memory with the other geometries
                        if g in buffers and len(buffers[g]) < 4 * self.target[g] and self.usable(block.shape, meta) \
                                and not lacks_data(data_share(block), meta):
                            buffers[g].append([block, meta, self.data.crops_per_block])
                    if len(buffers[name]) >= self.target[name]:
                        return
                if buffers[name]:
                    return  # fewer distinct blocks than wanted, but enough to go on
                waited = time.monotonic() - t0
                if waited > self.wait_s:
                    raise TimeoutError(f"pool {self.pool_root} has no usable {name!r} block after {waited:.0f} s")
                self.log(f"waiting for a {name!r} block: none usable in {len(all_shards)} shards")
                time.sleep(min(5.0, self.wait_s / 10))
                waited = max(waited, 1e-9)

        mixed = spread(self.weights, 1024)  # packed: the geometry of each sample, over all batches of this process
        n = wid  # workers take turns, so worker `wid` makes batches wid, wid + nw, ... of this process
        while True:
            step = self.start_step + n // self.accumulate
            g = self.data.geometries[int(step_geometries(self.weights, self.seed, step, 1)[0])]
            samples = []
            for i in range(self.batch_size):
                if self.packed:
                    g = self.data.geometries[mixed[(n * self.batch_size + i) % len(mixed)]]
                buffer = buffers[g.name]
                if len(buffer) < self.target[g.name]:
                    refill(g.name)
                j = int(rng.integers(len(buffer)))
                block, meta, _uses = buffer[j]
                samples.append(self.sample(block, meta, g, rng))
                buffer[j][2] -= 1
                if buffer[j][2] <= 0:
                    buffer[j] = buffer[-1]
                    buffer.pop()
            yield self.collate(samples, g)
            n += nw


class BatchBuffers:
    """Images of `count` batches in memory that all workers and the trainer share. Workers write their part of a batch where it
    belongs, so the trainer neither puts parts together nor allocates memory for each batch. Batch n uses buffer n % `count`. The
    reader must be done with batch n before the workers may begin batch n + `count` (`train.loop.Batches`)."""

    def __init__(self, count: int, batch_size: int, crops: list[list[int]]):
        self.count, self.batch_size = count, batch_size
        self.values = torch.empty(count, batch_size * max(math.prod(c) for c in crops), dtype=torch.half).share_memory_()

    def images(self, n: int, crop) -> torch.Tensor:
        """The images (B, D, H, W) of batch `n`."""
        return self.values[n % self.count, :self.batch_size * math.prod(crop)].view(self.batch_size, *crop)


class PinnedBatches(_Crops, IterableDataset):
    """Batches over a pinned shard list. Each worker yields its part of every batch; `join` puts the parts together.

    Take the steps of one geometry in order, k = 0, 1, ..., and the positions p = 0 .. global_batch - 1 within a step.
    Position p uses one block for `crops_per_block` such steps, then takes the next one. The change comes at another
    step for each p, so few of the `global_batch` blocks of a batch change from one step to the next. With `data.sampling: blocks`
    they are all different.
    The blocks follow a new permutation in every pass over the list. With `data.sampling: tissue` a pass draws as many blocks by
    their weights (`sampling.py`), so a block can come several times in a pass or not at all, and twice in one batch.

    Which blocks are needed is known in advance, so every worker reads those of the next `AHEAD` parts on `READERS` threads.
    Storage that answers slowly then costs little, and the samples are the same as without.
    """
    AHEAD, READERS = 24, 8
    buffers: BatchBuffers | None = None  # with it, workers write the images there; a part then names its batch as `batch`

    def __init__(self, pool_root: str | Path, data: DataConfig, modalities: list[str], global_batch: int, steps: int,
                 seed: int = 0, rank: int = 0, world: int = 1, start_step: int = 0, accumulate: int = 1,
                 allowed_licenses: list[str] | None = None, heldout: HeldOut | None = None):
        super().__init__(data, modalities, seed, allowed_licenses, heldout)
        self.global_batch, self.steps, self.start_step = global_batch, steps, start_step
        self.rank, self.world, self.accumulate = rank, world, accumulate
        self.batch_size = global_batch // world // accumulate
        self.index = read_index(pool_root, data.shard_list, self.usable)
        # what buffers can hold: batches of one shape, without contexts or further channels
        self.plain = not self.packed and not data.context_prob and all(
            len(b[3]["shape"]) == 3 for blocks in self.index.values() for b in blocks)
        self.index = {name: Blocks(blocks) for name, blocks in self.index.items()}
        if self.light:
            self.light.check(data.shard_list, (b[3] for blocks in self.index.values() for b in blocks))
        missing = [g.name for g in data.geometries if g.weight > 0 and not self.index.get(g.name)]
        if missing:
            raise ValueError(f"{data.shard_list} holds no usable blocks for {missing}")
        self.drawn = Weights(self.index, data, self.rules) if data.sampling == "tissue" else None
        self.schedule = step_geometries(self.weights, seed, 0, steps)
        # packed: position p of every batch belongs to geometry order[p] and is its rank[p]-th position
        self.order = spread(self.weights, global_batch) if self.packed else []
        self.rank_in = [self.order[:p].count(gi) for p, gi in enumerate(self.order)]
        if self.packed and len(set(self.order)) < sum(self.weights > 0):
            raise ValueError(f"train.global_batch {global_batch} is too small to hold every geometry")

    def blocks(self) -> dict[str, int]:
        return {name: len(v) for name, v in self.index.items()}

    def sources(self) -> dict[str, dict]:
        """What the blocks of the list come from, per dataset: number, licenses, specimens, and the number of each asset."""
        out: dict[str, dict] = {}
        for blocks in self.index.values():
            for _, _, _, m in blocks:
                d = out.setdefault(m.get("dataset", ""), {"modality": m.get("modality", ""), "blocks": 0, "licenses": set(),
                                                          "specimens": set(), "assets": collections.Counter()})
                d["blocks"] += 1
                d["licenses"].update(x for x in str(m.get("license", "")).split(",") if x)
                d["specimens"].update(re.findall(r"(?:^|/)(sub-[^/_]+)/", m.get("asset", "")))
                d["assets"][m.get("asset", "")] += 1
        return {k: {**d, "licenses": sorted(d["licenses"]), "specimens": sorted(d["specimens"]),
                    "assets": dict(sorted(d["assets"].items()))} for k, d in sorted(out.items())}

    def block_for(self, gi: int, k: int, p: int, width: int) -> int:
        """Index of the block that position p of `width` uses at the k-th step of geometry gi."""
        n = len(self.index[self.data.geometries[gi].name])
        turn, i = divmod((k + p % self.data.crops_per_block) // self.data.crops_per_block * width + p, n)
        key = (gi, turn)
        if key not in self._order:
            if len(self._order) > 8:
                self._order.clear()
            self._order[key] = (self.drawn.order(self.data.geometries[gi].name, [self.seed, 4, gi, turn]) if self.drawn else
                                np.random.default_rng([self.seed, 2, gi, turn]).permutation(n))
        return int(self._order[key][i])

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        self._order: dict[tuple[int, int], np.ndarray] = {}
        taken = [int((self.schedule[: self.start_step] == gi).sum()) for gi in range(len(self.data.geometries))]
        part = range(wid * self.batch_size // nw, (wid + 1) * self.batch_size // nw)
        ahead: collections.deque = collections.deque()
        pool = ThreadPoolExecutor(self.READERS)
        try:
            for n, one in enumerate(self._plan(taken, part, pool)):
                ahead.append((*one, n, part))
                if len(ahead) > self.AHEAD:
                    yield self._part(*ahead.popleft())
            while ahead:
                yield self._part(*ahead.popleft())
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _part(self, name: str, step: int, items: list[tuple], n: int, part: range) -> dict | None:
        """The samples of this worker for the n-th forward pass since the start: the places `part` of the batch."""
        samples = []
        for gi, p, block in items:
            rng = np.random.default_rng([self.seed, 3, step * self.global_batch + p])
            samples.append(self.sample(*block.result(), self.data.geometries[gi], rng))
        if not samples or not self.buffers:
            return self.collate(samples, self.geom[name]) if samples else None
        out = self.collate(samples, self.geom[name], self.buffers.images(n, self.geom[name].crop)[part.start:part.stop])
        # as arrays, because every tensor would go through a shared file of its own
        return {"batch": n, **{k: v.numpy() if torch.is_tensor(v) else v for k, v in out.items()}}

    def _read(self, name: str, b: int) -> tuple[np.ndarray, dict]:
        path, offset, size, meta = self.index[name][b]
        block = self.rules.blank(self.decoded(read_at(path, offset, size), meta), meta)  # by the stated positions
        c = meta.get("context") if self.data.context_prob else None
        if c:
            voxels = self.decoded(read_at(path, *c["at"]), meta, c)
            meta = {**meta, "context": {**c, "voxels": self.rules.blank(voxels, {**c, "asset": meta.get("asset")})}}
        return block, meta

    def _plan(self, taken: list[int], part: range, pool: ThreadPoolExecutor):
        """For every forward pass from `start_step` on, its geometry, its step, and (geometry, position, block to come) of each
        sample. A block is read when the plan first names it, and stays in memory as long as a pass that uses it is ahead."""
        held: dict[tuple[int, int], tuple[int, Future]] = {}  # (geometry, position) -> its block
        for step in range(self.start_step, self.steps):
            gi = int(self.schedule[step])
            k = taken[gi]
            taken[gi] += 1
            for a in range(self.accumulate):
                first = (self.rank * self.accumulate + a) * self.batch_size
                items = []
                for p in (first + q for q in part):
                    if self.packed:  # every step uses every geometry
                        gi, k = self.order[p], step
                        b = self.block_for(gi, k, self.rank_in[p], self.order.count(gi))
                    else:
                        b = self.block_for(gi, k, p, self.global_batch)
                    if held.get((gi, p), (-1,))[0] != b:
                        held[(gi, p)] = b, pool.submit(self._read, self.data.geometries[gi].name, b)
                    items.append((gi, p, held[(gi, p)][1]))
                yield self.data.geometries[gi].name, step, items

    @staticmethod
    def join(parts: list[dict | None]) -> dict:
        parts = [p for p in parts if p is not None]
        if "batch" in parts[0]:  # the images are in the buffers
            if len({p["batch"] for p in parts}) > 1:
                raise RuntimeError(f"parts of different batches: {[p['batch'] for p in parts]}")
            parts = [{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in p.items()} for p in parts]
        if "groups" in parts[0]:
            same: dict[tuple, list[dict]] = {}
            for g in (g for p in parts for g in p["groups"]):
                key = [n for x in (g, g.get("context")) if x for n in (*x["image"].shape[2:], *x["patch"].tolist())]
                key += [len(g.get("channels", ())), "marker" in g]
                same.setdefault(tuple(key), []).append(g)
            groups = [PinnedBatches.join(same[k]) for k in sorted(same)]
            return {"groups": groups, "geometry": parts[0]["geometry"], "block": torch.cat([g["block"] for g in groups])}
        per_sample = ("image", "augment", "augment_local", "spacing_um", "level", "modality", "block", "offset_um", "marker")
        out = {k: torch.cat([p[k] for p in parts]) if k in per_sample else v for k, v in parts[0].items()}
        if "of" in out:
            out["of"] = [x for p in parts for x in p["of"]]
        if "channels" in out:
            out["channels"] = [PinnedBatches.join([p["channels"][i] for p in parts]) for i in range(len(out["channels"]))]
        if "context" in out:
            out["context"] = PinnedBatches.join([p["context"] for p in parts])
        return out
