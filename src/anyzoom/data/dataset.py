"""Batches of crops from the block pool, with per-crop voxel size, level and modality.

Each batch has one geometry (a 2-D plane, a slab or a near-cubic crop, chosen by weight) so its tensors stack. A crop
comes only from a block stored for its geometry, with the thin axis (xy, xz or yz view) that the block was sampled
for. Each crop is drawn at a random magnification f, log-uniform in `data.zoom` and equal on every axis: a region of
f times the crop size is resampled to the crop size, so the crop's voxel size is the block's voxel size times f,
covering zooms between pyramid levels. f is never below 1, so no axis is upsampled. Every block serves
`crops_per_block` crops before it leaves the in-memory buffer.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from ..config import DataConfig
from ..heldout import HeldOut
from ..pool.shards import list_shards, read_shard
from .augment import augment

# axis orders that put the thin axis first: xy (z normal), xz (y normal), yz (x normal)
ORIENTATIONS = {"z": (0, 1, 2), "y": (1, 0, 2), "x": (2, 0, 1)}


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


def max_zoom(shape, crop) -> float:
    """The largest common magnification at which a crop still fits a block (both thin axis first)."""
    return min(n / c for n, c in zip(shape, crop) if c > 1)


def draw_region(shape, crop, zoom, rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """Origin and size of the source region for one crop. Shapes are thin axis first; `zoom` is (low, high).

    The region has at least as many voxels as the crop on every axis; a block too small for that is an error.
    """
    top = min(max_zoom(shape, crop), zoom[1])
    if top < zoom[0] or any(n < c for n, c in zip(shape, crop)):
        raise ValueError(f"block {tuple(shape)} is too small for crop {tuple(crop)} at magnification {zoom[0]}")
    f = math.exp(rng.uniform(math.log(zoom[0]), math.log(top)))
    region = [1 if c == 1 else min(max(round(c * f), c), n) for c, n in zip(crop, shape)]
    origin = [int(rng.integers(0, n - r + 1)) for n, r in zip(shape, region)]
    return origin, region


def crop_block(block: np.ndarray, voxel: np.ndarray, crop: list[int], thin_axis: str | None, zoom,
               rng: np.random.Generator) -> tuple[torch.Tensor, np.ndarray]:
    """Crop and resample one z, y, x block. Returns the crop and its voxel size in um, both thin axis first."""
    order = ORIENTATIONS[thin_axis or "z"]
    x = np.transpose(block, order)
    vox = np.asarray(voxel, dtype=np.float64)[list(order)]
    origin, region = draw_region(x.shape, crop, zoom, rng)
    sub = x[tuple(slice(o, o + r) for o, r in zip(origin, region))]
    t = torch.from_numpy(np.ascontiguousarray(sub).astype(np.float32))
    if list(t.shape) != list(crop):
        if crop[0] == 1:  # a plane: resample in 2-D
            t = F.interpolate(t[None], size=tuple(crop[1:]), mode="bilinear", align_corners=False)[0]
        else:
            t = F.interpolate(t[None, None], size=tuple(crop), mode="trilinear", align_corners=False)[0, 0]
    return t, vox * np.array(region) / np.array(crop)


class PoolBatches(IterableDataset):
    def __init__(self, pool_root: str | Path, data: DataConfig, modalities: list[str], batch_size: int,
                 seed: int = 0, rank: int = 0, world: int = 1, start_step: int = 0, buffer_blocks: int = 256,
                 allowed_licenses: list[str] | None = None, wait_s: float = 3600.0, log=print,
                 heldout: HeldOut | None = None):
        self.pool_root = Path(pool_root)
        self.data = data
        self.modalities = modalities
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world = world
        self.start_step = start_step
        self.buffer_blocks = buffer_blocks
        self.allowed_licenses = set(allowed_licenses or [])
        self.geom_p = np.array([g.weight for g in data.geometries], float)
        self.geom_p /= self.geom_p.sum()
        self.geom = {g.name: g for g in data.geometries}
        # blocks each geometry keeps in memory, in proportion to its share of the crops
        self.target = {g.name: max(1, math.ceil(buffer_blocks / 2 * p)) for g, p in zip(data.geometries, self.geom_p)}
        self.wait_s = wait_s  # how long to wait for a block of a geometry the pool does not hold yet
        self.log = log
        self.heldout = heldout or HeldOut.load()

    def _mod(self, name: str) -> int:
        return self.modalities.index(name) if name in self.modalities else 0

    def usable(self, block: np.ndarray, meta: dict) -> bool:
        """Whether a block may serve its geometry. Blocks of older pools name no geometry and are left out."""
        lic = [x for x in str(meta.get("license", "")).split(",") if x]
        if self.allowed_licenses and not (lic and all(x in self.allowed_licenses for x in lic)):
            return False  # a block from a source outside the license rule never reaches the model
        if self.heldout.find_name(meta.get("asset", "")):
            return False  # nor does held-out tissue in a pool filled before it was listed
        g = self.geom.get(meta.get("geometry"))
        if g is None or g.oriented != (meta.get("thin_axis") is not None):
            return False
        shape = [block.shape[i] for i in ORIENTATIONS[meta["thin_axis"] or "z"]]
        return all(n >= c for n, c in zip(shape, g.crop)) and max_zoom(shape, g.crop) >= self.data.zoom[0]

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
                    for block, meta in read_shard(path):
                        g = meta.get("geometry")
                        # a pool whose shares differ from this run's must not fill memory with the other geometries
                        if g in buffers and len(buffers[g]) < 4 * self.target[g] and self.usable(block, meta):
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

        while True:
            g = self.data.geometries[int(rng.choice(len(self.data.geometries), p=self.geom_p))]
            buffer = buffers[g.name]
            imgs, spacing, level, modality, ids = [], [], [], [], []
            for _ in range(self.batch_size):
                if len(buffer) < self.target[g.name]:
                    refill(g.name)
                j = int(rng.integers(len(buffer)))
                block, meta, _uses = buffer[j]
                t, vox = crop_block(block, np.asarray(meta["voxel_um"]), g.crop, meta["thin_axis"], self.data.zoom, rng)
                imgs.append(augment(t, meta.get("modality", "unknown"), self.data.augment, rng))
                spacing.append(vox)
                level.append(meta["level"])
                ids.append(block_id(meta))
                modality.append(self._mod(meta.get("modality", "unknown")))
                buffer[j][2] -= 1
                if buffer[j][2] <= 0:
                    buffer[j] = buffer[-1]
                    buffer.pop()
            yield {
                "image": torch.stack(imgs)[:, None],
                "spacing_um": torch.tensor(np.stack(spacing), dtype=torch.float32),
                "level": torch.tensor(level, dtype=torch.float32),
                "modality": torch.tensor(modality, dtype=torch.long),
                "patch": torch.tensor(g.patch, dtype=torch.long),
                "geometry": g.name,
                "block": torch.tensor(ids, dtype=torch.long),
            }
