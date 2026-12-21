"""Sample blocks from the configured sources and write them to the pool.

Sampling follows the plan:

* dataset: probability proportional to (bytes in its selected assets) ** `dataset_power`, times its `weight`, with at
  least `min_share` for every modality, so DANDI:000108 (360 TB) does not crowd out the smaller instruments;
* asset: proportional to its size within the dataset;
* geometry: planes, slabs and cubes in the shares of `data.geometries`, each with its own block template; planes and
  slabs also draw their thin axis (z, y or x), so every orientation is stored at measured resolution;
* level: a target voxel size drawn log-uniformly over the levels large enough for the crop in that orientation, read
  from the coarsest level at or finer than it (the trainer resamples crops continuously on top of this);
* position: with probability `tissue_fraction` around a voxel of the asset's tissue mask (pool/tissue.py), such that at
  least half of the block is tissue; otherwise uniform over the positions with data and less tissue than that
  (any position with data if the dataset has no others), because the viewer shows edges, background and empty views
  too. The tissue share of every block is in its metadata.

Block i of filler w in refresh r comes from a generator seeded by (seed, r, w, i), so a filler restarted after
preemption continues the same sequence from the block after the last sealed shard. That position is stored in the
pool manifest, because shards that were evicted no longer show how far the sequence got.
"""

from __future__ import annotations

import math
import random
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import zarr

from ..cache.fetcher import Fetcher
from ..cache.zarrstore import CachedHTTPStore
from ..config import Config
from ..heldout import HeldOut
from ..sources.dandi import Asset, dandiset_license, list_assets, select
from ..sources.ngff import IncompletePyramidError, Pyramid, read_pyramid
from .shards import ShardWriter
from .tissue import MaskStore, tissue_fraction


@dataclass
class SourceSet:
    name: str
    modality: str
    weight: float
    assets: list[Asset]
    license: str = ""

    @property
    def bytes(self) -> int:
        return sum(a.size for a in self.assets)


MIN_DATA = 0.25  # share of a block's voxels that must hold data; the padding around an X-ray field of view holds none


class LicenseError(ValueError):
    pass


def check_license(name: str, declared: list[str], allowed: list[str]) -> str:
    """The dataset's license if every declared license is allowed; LicenseError otherwise."""
    if not declared or not all(lic in allowed for lic in declared):
        raise LicenseError(
            f"dataset {name!r} is licensed {declared or 'without a stated license'}, not one of {allowed}. "
            "Training on it would bind the model weights to its terms; leave it out or change "
            "sources.allowed_licenses deliberately.")
    return ",".join(declared)


def resolve_sources(cfg: Config, log=print, heldout: HeldOut | None = None) -> list[SourceSet]:
    """The assets each dataset selects, without held-out tissue (configs/heldout.yaml), after the license check."""
    heldout = heldout or HeldOut.load()
    out = []
    for ds in cfg.sources.datasets:
        name = ds.name or ds.dandiset
        if ds.dandiset:
            declared = dandiset_license(ds.dandiset, ds.version, cfg.sources.s3_base)
            if ds.license and [ds.license] != declared:
                raise LicenseError(f"dataset {name!r}: config says {ds.license}, DANDI says {declared}")
            lic = check_license(name, declared, cfg.sources.allowed_licenses)
            assets = select(list_assets(ds.dandiset, ds.version, cfg.sources.s3_base), ds.include, ds.exclude)
            assets, removed = heldout.split([a for a in assets if a.kind == "zarr"])
            empty = [a for a in assets if a.size == 0]  # an upload that has not finished
            if empty:
                log(f"{name}: {len(empty)} assets of size 0 left out, e.g. {empty[0].path}")
                assets = [a for a in assets if a.size > 0]
            for entry, n in removed.items():
                log(f"{name}: {n} assets removed as held out ({entry})")
            assets = assets[: ds.max_assets] if ds.max_assets else assets
        else:
            lic = check_license(name, [ds.license] if ds.license else [], cfg.sources.allowed_licenses)
            if any("dandiarchive" in u for u in ds.urls):
                raise ValueError(f"dataset {name!r}: name DANDI assets by dandiset, so that the held-out list applies")
            assets = [Asset("", u, u.rstrip("/") + "/", "zarr", u, 1) for u in ds.urls]
        if not assets:
            raise ValueError(f"dataset {name!r} selects no Zarr assets")
        out.append(SourceSet(name, ds.modality, ds.weight, assets, lic))
    return out


def dataset_probs(sets: list[SourceSet], power: float, min_share: float) -> np.ndarray:
    """Sampling probability per dataset. Every modality gets at least `min_share` in the result."""
    w = np.array([max(s.bytes, 1) ** power * s.weight for s in sets], dtype=float)
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(sets):
        groups.setdefault(s.modality, []).append(i)
    share = {m: w[idx].sum() / w.sum() for m, idx in groups.items()}
    floor = min(min_share, 1.0 / len(groups))
    low: set[str] = set()
    while True:  # raising one share lowers the others, so repeat until none is below the floor
        rest = sum(v for m, v in share.items() if m not in low)
        scale = (1 - floor * len(low)) / rest if rest else 0.0
        new = {m for m, v in share.items() if m not in low and v * scale < floor * (1 - 1e-12)}
        if not new:
            break
        low |= new
    p = np.zeros(len(sets))
    for m, idx in groups.items():
        p[idx] = w[idx] / w[idx].sum() * (floor if m in low else share[m] * scale)
    return p


def orient_shape(shape, thin_axis: int) -> list[int]:
    """A thin-first shape in z, y, x order: the thin extent on `thin_axis`, the other two in order."""
    out = list(shape[1:])
    out.insert(thin_axis, shape[0])
    return out


def coarsest_fitting_level(pyr: Pyramid, need: list[int]) -> int:
    """The coarsest level at least as large as `need` (z, y, x) on every axis; -1 if even level 0 is smaller."""
    best = -1
    for lv in pyr.levels:
        if all(s >= n for s, n in zip(pyr.spatial_shape(lv.index), need)):
            best = lv.index
    return best


class Sampler:
    def __init__(self, cfg: Config, sets: list[SourceSet], fetcher: Fetcher, mask_root=None):
        self.cfg = cfg
        self.sets = sets
        self.fetcher = fetcher
        self.probs = dataset_probs(sets, cfg.pool.dataset_power, cfg.pool.min_share)
        self.asset_probs = [np.array([a.size for a in s.assets], float) / max(s.bytes, 1) for s in sets]
        self.geometries = cfg.data.geometries
        w = np.array([g.weight for g in self.geometries], float)
        self.geom_probs = w / w.sum()  # every block serves the same number of crops, so block shares are crop shares
        self.masks = MaskStore(mask_root)
        self._pyramids: dict[str, tuple[zarr.Group, Pyramid]] = {}
        self._lock = threading.Lock()
        self.unusable: dict[str, str] = {}  # asset name -> why it is skipped

    def usable(self, asset: Asset) -> bool:
        """False for a store without complete NGFF metadata or levels. Network errors are raised, not remembered."""
        if asset.name in self.unusable:
            return False
        try:
            self.pyramid(asset)
        except (IncompletePyramidError, KeyError, FileNotFoundError) as exc:  # no group, or no multiscales in it
            self.unusable[asset.name] = repr(exc)
            print(f"skipping {asset.name}: {exc}", flush=True)
            return False
        return True

    def pyramid(self, asset: Asset) -> tuple[zarr.Group, Pyramid]:
        with self._lock:
            hit = self._pyramids.get(asset.url)
        if hit is None:
            g = zarr.open_group(store=CachedHTTPStore(asset.url, self.fetcher), mode="r")
            hit = (g, read_pyramid(g, asset.url))
            with self._lock:
                self._pyramids[asset.url] = hit
        return hit

    def place(self, asset: Asset, modality: str, level: int, size: list[int], want_tissue: bool,
              nrng: np.random.Generator) -> tuple[list[int], float | None] | None:
        """Origin and tissue share of a block, or None if the asset has no position that fits."""
        group, pyr = self.pyramid(asset)
        shape = pyr.spatial_shape(level)
        packed = self.masks.get(asset.url, group, pyr, modality)
        if not want_tissue:
            found = None
            mask, data = (None, None) if packed is None else (packed.array(), packed.data())
            for _ in range(16):
                origin = [int(nrng.integers(0, n - b + 1)) for n, b in zip(shape, size)]
                if mask is None:
                    return origin, None
                if tissue_fraction(data, origin, size, shape) < MIN_DATA:
                    continue
                found = origin, tissue_fraction(mask, origin, size, shape)
                if found[1] < 0.5:  # otherwise tissue would exceed its share in assets that are mostly tissue
                    break
            return found
        if packed is None or packed.fraction == 0:
            return None
        mask = packed.array()
        voxels = np.flatnonzero(mask)
        for _ in range(16):
            at = np.unravel_index(int(voxels[nrng.integers(len(voxels))]), mask.shape)
            centre = [(i + nrng.random()) * n / k for i, n, k in zip(at, shape, mask.shape)]
            origin = [int(min(max(round(c - b / 2), 0), n - b)) for c, b, n in zip(centre, size, shape)]
            f = tissue_fraction(mask, origin, size, shape)
            if f >= 0.5:
                return origin, f
        return None

    def plan(self, key: tuple) -> tuple[Asset, dict]:
        """Everything about block `key` except its voxels."""
        rng = random.Random(repr(key))
        nrng = np.random.default_rng(rng.getrandbits(64))
        want_tissue = rng.random() < self.cfg.pool.tissue_fraction
        gi = int(nrng.choice(len(self.geometries), p=self.geom_probs))  # fixed over retries, so its share is kept
        geom = self.geometries[gi]
        si = int(nrng.choice(len(self.sets), p=self.probs))  # likewise
        s = self.sets[si]
        spare = None  # a block that is mostly tissue although another kind was wanted
        for attempt in range(32):
            asset = s.assets[int(nrng.choice(len(s.assets), p=self.asset_probs[si]))]
            if not self.usable(asset):
                continue
            _, pyr = self.pyramid(asset)
            thin = rng.randrange(3) if geom.oriented else 0
            # A level smaller than the crop would need padding, which waits for variable token counts (issue 15).
            top = coarsest_fitting_level(pyr, orient_shape(geom.crop, thin))
            if top < 0:
                continue
            finest = max(pyr.levels[0].voxel_um)
            coarsest = min(max(pyr.levels[top].voxel_um), self.cfg.pool.max_level_voxel_um)
            target = math.exp(rng.uniform(math.log(finest), math.log(max(coarsest, finest))))
            level = min(pyr.finest_level_for(target), top)
            lv = pyr.levels[level]
            template = orient_shape(self.cfg.data.template(geom), thin)
            size = [min(b, n) for b, n in zip(template, pyr.spatial_shape(level))]
            placed = self.place(asset, s.modality, level, size, want_tissue, nrng)
            if placed is None:
                continue
            origin, fraction = placed
            plan = asset, {
                "geometry": geom.name, "thin_axis": "zyx"[thin] if geom.oriented else None,
                "dataset": s.name, "modality": s.modality, "license": s.license, "asset": asset.name, "url": asset.url,
                "level": level, "voxel_um": list(lv.voxel_um), "origin_vox": origin,
                "origin_um": [t + o * v for t, o, v in zip(lv.translation_um, origin, lv.voxel_um)],
                "shape": size, "target_um": target, "key": list(key), "attempt": attempt,
                "tissue_draw": want_tissue, "tissue_fraction": None if fraction is None else round(fraction, 4)}
            if want_tissue or fraction is None or fraction < 0.5:
                return plan
            spare = plan  # an asset inside the sample shows no background; another one may
        if spare is not None:
            return spare
        raise ValueError(f"{s.name}: 32 draws gave no asset with {'tissue and ' if want_tissue else ''}room for a "
                         f"{geom.name} crop {geom.crop}")

    def read(self, asset: Asset, meta: dict) -> np.ndarray:
        group, pyr = self.pyramid(asset)
        lv = pyr.levels[meta["level"]]
        index: list = [0] * len(lv.shape)
        for ax, o, b in zip(pyr.spatial, meta["origin_vox"], meta["shape"]):
            if ax >= 0:
                index[ax] = slice(o, o + b)
        return np.asarray(group[lv.path][tuple(index)]).reshape(meta["shape"])

    def sample(self, key: tuple) -> tuple[np.ndarray, dict]:
        asset, meta = self.plan(key)
        block = self.read(asset, meta)
        return block, {**meta, "dtype": str(block.dtype)}


class Filler:
    """Fill the pool continuously until stopped (SIGTERM/SIGUSR1/SIGINT) or `max_blocks` is reached."""

    def __init__(self, cfg: Config, fetcher: Fetcher, pool_root, worker: int = 0, n_workers: int = 1,
                 refresh_id: int = 0):
        self.cfg = cfg
        sizes = cfg.storage.sizes()
        self.writer = ShardWriter(pool_root / f"w{worker:02d}", max_bytes=sizes["pool_bytes"] // n_workers,
                                  shard_bytes=sizes["pack_bytes"], refresh_id=refresh_id)
        self.sampler = Sampler(cfg, resolve_sources(cfg), fetcher, mask_root=pool_root.parent / "masks")
        self.worker = worker
        self.refresh_id = refresh_id
        self.stop = threading.Event()
        self.next_index = self.writer.next_index
        self.blocks = 0

    def install_signals(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
            signal.signal(sig, lambda *_: self.stop.set())

    def run(self, max_blocks: int = 0, log=print) -> None:
        t0 = time.time()
        readers = max(1, self.cfg.pool.readers)
        with ThreadPoolExecutor(max_workers=readers) as pool:
            pending = []
            def room() -> bool:
                return not max_blocks or self.blocks + len(pending) < max_blocks
            while not self.stop.is_set() and (pending or room()):
                while len(pending) < readers * 2 and room():
                    key = (self.cfg.pool.seed, self.refresh_id, self.worker, self.next_index)
                    self.next_index += 1
                    pending.append((key[3], pool.submit(self.sampler.sample, key)))
                index, fut = pending.pop(0)  # in index order, so every lower index has a known outcome
                try:
                    block, meta = fut.result()
                except Exception as exc:  # a failed read loses one block, not the job
                    self.writer.outcome(index, failed=True)
                    log(f"block {index} failed ({self.writer.failed} so far): {exc!r}")
                    continue
                self.writer.outcome(index)
                self.writer.add(block, meta)
                self.blocks += 1
                if self.blocks % 100 == 0:
                    rate = self.blocks / (time.time() - t0)
                    log(f"blocks {self.blocks} ({rate:.1f}/s), pool {self.writer.sealed_bytes / 1e9:.1f} GB, "
                        f"fetch {self.sampler.fetcher.counts}")
            for _, fut in pending:
                fut.cancel()
        self.writer.seal()

    def close(self) -> None:
        self.writer.close()
