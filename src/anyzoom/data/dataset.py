"""Batches of crops from the block pool, with per-crop voxel size, level and modality.

Each batch has one geometry (a 2-D plane, a slab or a near-cubic crop, chosen by weight) so its tensors stack. Planes
and slabs take a random orientation (xy, xz or yz), as the viewer shows. Each crop is drawn at a random magnification
f, log-uniform in `data.zoom`: a region of f times the crop size is resampled to the crop size, so the crop's voxel
size is the block's voxel size times f, covering zooms between pyramid levels. Every block serves
`crops_per_block` crops before it leaves the in-memory buffer.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from ..config import DataConfig
from ..pool.shards import list_shards, read_shard
from .augment import augment

# axis orders that put the plane (or slab) normal first: xy (z normal), xz (y normal), yz (x normal)
ORIENTATIONS = [(0, 1, 2), (1, 0, 2), (2, 0, 1)]


def wait_for_pool(pool_root: Path, min_shards: int, timeout_s: float = 6 * 3600, log=print) -> None:
    t0 = time.time()
    while len(list_shards(pool_root)) < min_shards:
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"pool {pool_root} has fewer than {min_shards} shards after {timeout_s} s")
        log(f"waiting for the pool: {len(list_shards(pool_root))}/{min_shards} shards")
        time.sleep(60)


def crop_block(block: np.ndarray, voxel: np.ndarray, crop: list[int], orient: tuple, zoom: float,
               rng: np.random.Generator) -> tuple[torch.Tensor, np.ndarray]:
    """Crop and resample one block. Returns (crop tensor D,H,W) and its voxel size in um (z, y, x after orient)."""
    x = np.transpose(block, orient)
    vox = voxel[list(orient)].astype(np.float64)
    out_vox = np.empty(3)
    region = []
    for ax in range(3):
        want = crop[ax] * zoom if crop[ax] > 1 else 1
        r = int(max(1, min(round(want), x.shape[ax])))
        region.append(r)
    origin = [int(rng.integers(0, x.shape[ax] - region[ax] + 1)) for ax in range(3)]
    sub = x[origin[0]:origin[0] + region[0], origin[1]:origin[1] + region[1], origin[2]:origin[2] + region[2]]
    t = torch.from_numpy(np.ascontiguousarray(sub).astype(np.float32))
    if list(t.shape) != list(crop):
        if crop[0] == 1:  # a plane: resample in 2-D
            t = F.interpolate(t[None], size=tuple(crop[1:]), mode="bilinear", align_corners=False)[0]
        else:
            t = F.interpolate(t[None, None], size=tuple(crop), mode="trilinear", align_corners=False)[0, 0]
    for ax in range(3):
        out_vox[ax] = vox[ax] * region[ax] / crop[ax]
    return t, out_vox


class PoolBatches(IterableDataset):
    def __init__(self, pool_root: str | Path, data: DataConfig, modalities: list[str], batch_size: int,
                 seed: int = 0, rank: int = 0, world: int = 1, start_step: int = 0, buffer_blocks: int = 256,
                 allowed_licenses: list[str] | None = None):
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

    def _mod(self, name: str) -> int:
        return self.modalities.index(name) if name in self.modalities else 0

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        stream = self.rank * nw + wid
        rng = np.random.default_rng([self.seed, self.start_step, stream])
        prng = random.Random(f"{self.seed}:{self.start_step}:{stream}")
        buffer: list[list] = []  # [block, meta, uses_left]
        shards: list[Path] = []
        last_list = 0.0
        while True:
            if time.monotonic() - last_list > 60 or not shards:
                all_shards = list_shards(self.pool_root)
                shards = all_shards[stream % max(1, min(len(all_shards), nw * self.world))::max(1, nw * self.world)] \
                    or all_shards
                last_list = time.monotonic()
            while len(buffer) < self.buffer_blocks // 2 and shards:
                for block, meta in read_shard(prng.choice(shards)):
                    lic = [x for x in str(meta.get("license", "")).split(",") if x]
                    if self.allowed_licenses and not (lic and all(x in self.allowed_licenses for x in lic)):
                        continue  # a block from a source outside the license rule never reaches the model
                    buffer.append([block, meta, self.data.crops_per_block])
            if not buffer:
                time.sleep(5)
                continue
            g = self.data.geometries[int(rng.choice(len(self.data.geometries), p=self.geom_p))]
            orient = ORIENTATIONS[int(rng.integers(3))] if g.crop[0] < g.crop[1] else (0, 1, 2)
            imgs, spacing, level, modality = [], [], [], []
            for _ in range(self.batch_size):
                j = int(rng.integers(len(buffer)))
                block, meta, _uses = buffer[j]
                zoom = math.exp(rng.uniform(math.log(self.data.zoom[0]), math.log(self.data.zoom[1])))
                t, vox = crop_block(block, np.asarray(meta["voxel_um"]), g.crop, orient, zoom, rng)
                imgs.append(augment(t, meta.get("modality", "unknown"), self.data.augment, rng))
                spacing.append(vox)
                level.append(meta["level"])
                modality.append(self._mod(meta.get("modality", "unknown")))
                buffer[j][2] -= 1
                if buffer[j][2] <= 0:
                    buffer[j] = buffer[-1]
                    buffer.pop()
                    if not buffer:
                        break
            if len(imgs) < self.batch_size:
                continue
            yield {
                "image": torch.stack(imgs)[:, None],
                "spacing_um": torch.tensor(np.stack(spacing), dtype=torch.float32),
                "level": torch.tensor(level, dtype=torch.float32),
                "modality": torch.tensor(modality, dtype=torch.long),
                "patch": torch.tensor(g.patch, dtype=torch.long),
                "geometry": g.name,
            }
