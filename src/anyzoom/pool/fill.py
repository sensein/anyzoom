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

Reads cover whole chunks, so nothing is fetched that is not used or at least decoded once. Planes and slabs are thinner
than a chunk, so one read yields up to `pool.blocks_per_read` of them; they share a `read_id`, because neighbouring
blocks are correlated.

Read i of filler w in refresh r comes from a generator seeded by (seed, r, w, i), so a filler restarted after
preemption continues the same sequence from the read after the last sealed shard. That position is stored in the
pool manifest, because shards that were evicted no longer show how far the sequence got.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import random
import re
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import zarr

from ..cache.fetcher import Fetcher
from ..cache.zarrstore import CachedHTTPStore
from ..config import Config, DatasetConfig, resolve_path
from ..convert import converted_path, is_nifti
from ..heldout import HeldOut
from ..sources.dandi import Asset, dandiset_license, list_assets, select
from ..sources.ngff import IncompletePyramidError, Pyramid, read_pyramid
from ..sources.slab import Slab, SlabAsset, group_strips
from ..storage import FileSystemFullError, check_free
from ..timing import StageClock
from ..units import parse_bytes
from .faults import data_share, lacks_data, strips_apart
from .shards import PoolPinnedError, ShardWriter, block_codec, encode_block, samples_drawn
from .tissue import MaskStore, tissue_fraction

# names of maps whose values are directions or depend on them: eigenvectors, fiber orientations, spherical harmonics
VECTORS = re.compile(r"(^|[^a-z])(v[1-3]|dirs?|directions?|e?vecs?|vectors?|orientations?|fodf?|odf|sh|dec|tensor)([^a-z]|$)",
                     re.I)


class SourceError(ValueError):
    """The config does not say how to read an asset. Stops the filler."""


@dataclass
class SourceSet:
    name: str
    modality: str
    weight: float
    assets: list[Asset]
    license: str = ""
    spec: DatasetConfig = field(default_factory=DatasetConfig)

    def __post_init__(self):
        for name in self.spec.channels.values():
            if VECTORS.search(name):
                raise SourceError(f"dataset {self.name!r}: channel {name!r} holds directions. They would have to turn with the "
                                  "image when the axes of a crop are exchanged, which is not implemented. Use scalar maps")

    def marker(self, asset: Asset) -> str:
        """What a single-channel asset shows, or ""."""
        if not self.spec.marker.startswith("path:"):
            return self.spec.marker
        m = re.search(self.spec.marker[5:], asset.path)
        return m.group(1) if m else ""

    @property
    def bytes(self) -> int:
        return sum(a.size for a in self.assets)


READ_DEPTH = 128  # voxels read along a thin axis: one chunk of DANDI:000108, two of the sharded stores
POLL_S = 30.0  # seconds between two looks at what trainers have used
AHEAD = 4  # reads in progress or done per reader thread; blocks are written in order, and one slow read must not stop the rest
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


def _readable(assets: list[Asset], converted: Path | None, name: str, log, planned: bool = False) -> list[Asset]:
    """The Zarr assets and the NIfTI assets that `anyzoom convert` has converted, or with `planned` all NIfTI assets. Says what
    is left out."""
    out, skipped = [], collections.Counter()
    for a in assets:
        if a.kind == "zarr":
            out.append(a)
        elif is_nifti(a.path) and converted and (local := converted_path(converted, a) / "zarr.json").exists():
            out.append(dataclasses.replace(a, kind="converted", url=local.parent.as_uri() + "/"))
        elif planned and is_nifti(a.path):
            out.append(a)
        else:
            skipped["NIfTI, not converted yet (anyzoom convert)" if is_nifti(a.path) else "." + a.path.split(".", 1)[-1]] += 1
    for kind, n in skipped.items():
        log(f"{name}: {n} assets left out because of their type: {kind}")
    return out


def resolve_sources(cfg: Config, log=print, heldout: HeldOut | None = None, planned: bool = False) -> list[SourceSet]:
    """The assets each dataset selects, without held-out tissue (configs/heldout.yaml), after the license check. `planned` is for
    a list only: it includes NIfTI assets that have to be converted before they can be read."""
    heldout = heldout or HeldOut.load()
    try:
        converted = resolve_path(cfg.storage.root) / "converted"
    except KeyError:  # ANYZOOM_ROOT is not set: listing the sources works without it
        converted = None
    out = []
    for ds in cfg.sources.datasets:
        name = ds.name or ds.dandiset
        if ds.dandiset:
            declared = dandiset_license(ds.dandiset, ds.version, cfg.sources.s3_base)
            if ds.license and [ds.license] != declared:
                raise LicenseError(f"dataset {name!r}: config says {ds.license}, DANDI says {declared}")
            lic = check_license(name, declared, cfg.sources.allowed_licenses)
            assets = select(list_assets(ds.dandiset, ds.version, cfg.sources.s3_base), ds.include, ds.exclude)
            assets, removed = heldout.split(assets)
            assets = _readable(assets, converted, name, log, planned)
            empty = [a for a in assets if a.size == 0]  # an upload that has not finished
            if empty:
                log(f"{name}: {len(empty)} assets of size 0 left out, e.g. {empty[0].path}")
                assets = [a for a in assets if a.size > 0]
            for entry, n in removed.items():
                log(f"{name}: {n} assets removed as held out ({entry})")
            if ds.stitch == "slab":
                assets = group_strips(assets, empty, strips_apart())
            elif ds.stitch:
                raise ValueError(f"dataset {name!r}: stitch must be empty or slab, not {ds.stitch!r}")
            assets = assets[: ds.max_assets] if ds.max_assets else assets
        else:
            lic = check_license(name, [ds.license] if ds.license else [], cfg.sources.allowed_licenses)
            if any("dandiarchive" in u for u in ds.urls):
                raise ValueError(f"dataset {name!r}: name DANDI assets by dandiset, so that the held-out list applies")
            for u in ds.urls:
                if entry := heldout.find_url(u):
                    raise ValueError(f"dataset {name!r}: {u} shows a held-out specimen ({entry.id})")
            each = max(1, parse_bytes(ds.url_bytes) // len(ds.urls)) if ds.url_bytes and ds.urls else 1
            assets = [Asset("", u, u.rstrip("/") + "/", "zarr", u, each) for u in ds.urls]
        if not assets:
            raise ValueError(f"dataset {name!r} selects no assets that can be read")
        out.append(SourceSet(name, ds.modality, ds.weight, assets, lic, ds))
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


class ReadError(RuntimeError):
    """The voxels of a planned read could not be had. Names the asset and the region."""


class MissingDataError(RuntimeError):
    """A read that holds far less data than its tissue mask promises. Trying again does not help."""


class Sampler:
    def __init__(self, cfg: Config, sets: list[SourceSet], fetcher: Fetcher, mask_root=None):
        self.cfg = cfg
        self.sets = sets
        self.fetcher = fetcher
        self.probs = dataset_probs(sets, cfg.pool.dataset_power, cfg.pool.min_share)
        self.asset_probs = [np.array([a.size for a in s.assets], float) / max(s.bytes, 1) for s in sets]
        self.geometries = cfg.data.geometries
        # One read of whole chunks yields several thin blocks. Reads are drawn in proportion to weight over blocks per
        # read, so that blocks have the shares of the crops; every block serves the same number of crops.
        self.blocks_per_read = [min(cfg.pool.blocks_per_read, max(1, READ_DEPTH // cfg.data.template(g)[0])) if g.oriented
                                else 1 for g in self.geometries]
        w = np.array([g.weight / n for g, n in zip(self.geometries, self.blocks_per_read)], float)
        self.geom_probs = w / w.sum()
        self.masks = MaskStore(mask_root)
        self.specs = {a.url: s for s in sets for a in s.assets}
        self.clock = getattr(fetcher, "clock", None) or StageClock()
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
            with self.clock("open"):
                if isinstance(asset, SlabAsset):
                    strips = [s for s in asset.strips if self.usable(s)]
                    slab = Slab([self.pyramid(s) for s in strips], asset.url,
                                missing=len(asset.strips) - len(strips) + len(asset.absent))
                    hit = (slab, slab.pyramid)
                    if any(self.channel_axis(p)[1] > 1 for _, p in slab.strips):
                        raise SourceError(f"{asset.name}: strips with several channels cannot be joined")
                else:
                    local = asset.url.startswith("file://")
                    g = zarr.open_group(store=url2pathname(urlparse(asset.url).path) if local else
                                        CachedHTTPStore(asset.url, self.fetcher), mode="r")
                    hit = (g, read_pyramid(g, asset.url))
                if asset.url in self.specs:
                    hit = hit[0], self.described(asset, hit[1])
            with self._lock:
                self._pyramids[asset.url] = hit
        return hit

    @staticmethod
    def channel_axis(pyr: Pyramid) -> tuple[int, int]:
        """The index of the channel axis (-1 if there is none) and the number of channels. Another axis that is not of space
        and is longer than 1, such as time, is an error."""
        at, n = -1, 1
        for i, (name, size) in enumerate(zip(pyr.axes, pyr.levels[0].shape)):
            if i in pyr.spatial or size == 1:
                continue
            if at >= 0 or name not in ("c", "channel"):
                raise SourceError(f"{pyr.url}: axis {name!r} has {size} entries, and only channels can be chosen")
            at, n = i, size
        return at, n

    def described(self, asset: Asset, pyr: Pyramid) -> Pyramid:
        """The pyramid with what the config says of the asset: other voxel sizes, and the scale of the tissue."""
        spec = self.specs[asset.url].spec
        n = self.channel_axis(pyr)[1]
        if n > 1 and not spec.channels:
            raise SourceError(f"{asset.name} has {n} channels; name those to use in `channels` of its dataset")
        if spec.channels and max(spec.channels) >= n:
            raise SourceError(f"{asset.name} has {n} channels, and `channels` names number {max(spec.channels)}")
        factor = np.ones(3)
        for pattern, size in spec.voxel_um.items():
            if fnmatch(asset.path, pattern):
                factor = np.array(size, float) / pyr.levels[0].voxel_um
        if spec.tissue_scale:
            factor = factor / np.array(spec.tissue_scale, float)
        if (factor == 1).all():
            return pyr
        return dataclasses.replace(pyr, levels=[dataclasses.replace(
            lv, voxel_um=tuple((np.array(lv.voxel_um) * factor).tolist()),
            translation_um=tuple((np.array(lv.translation_um) * factor).tolist())) for lv in pyr.levels])

    def region(self, level_shape, chunks, template: list[int], thin: int, count: int, centre,
               grid=(0, 0, 0)) -> tuple[list, list]:
        """Start and end of the read, on chunk boundaries (or the edge of the level), as close to `centre` as they allow.

        The read holds `count` blocks along the thin axis and one along each other axis. `grid` is the position of one
        chunk boundary on each axis: the strips of a slab start anywhere.
        """
        lo, hi = [], []
        for ax, (n, c, b) in enumerate(zip(level_shape, chunks, template)):
            before = -grid[ax] % c  # voxels of the first chunk that lie before the level
            extent = min(b * count if ax == thin else b, n)
            k = math.ceil(extent / c)
            last = max(math.ceil((n + before) / c) - k, 0)
            j = min(max(round((centre[ax] + before - extent / 2) / c), 0), last)
            while min((j + k) * c - before, n) - max(j * c - before, 0) < min(b, n):  # the outer chunks can be short
                j -= j > 0
                k += 1
            lo.append(max(j * c - before, 0))
            hi.append(min((j + k) * c - before, n))
        return lo, hi

    def cut(self, lo, hi, template: list[int], thin: int, nrng: np.random.Generator) -> list[tuple[list, list]]:
        """Origins and sizes of blocks that do not overlap along the thin axis, in random order. They share their
        position on the other axes, which is random where the read is larger than the block."""
        size = [min(b, h - o) for b, o, h in zip(template, lo, hi)]
        at = [o + int(nrng.integers(0, h - o - z + 1)) for o, h, z in zip(lo, hi, size)]
        steps = nrng.permutation((hi[thin] - lo[thin]) // size[thin])
        return [([lo[thin] + int(i) * size[thin] if ax == thin else at[ax] for ax in range(3)], size) for i in steps]

    def place(self, asset: Asset, modality: str, level: int, template: list[int], thin: int, count: int,
              want_tissue: bool, nrng: np.random.Generator):
        """A read and the blocks to keep from it: (lo, hi, [(origin, size, tissue share)]). None if nothing fits."""
        group, pyr = self.pyramid(asset)
        shape = pyr.spatial_shape(level)
        chunks = [pyr.levels[level].chunks[i] if i >= 0 else 1 for i in pyr.spatial]
        with self.clock("mask"):
            packed = self.masks.get(self.mask_key(asset, group), group, pyr, modality, (self.channels(asset) or [0])[0])
        if packed is None:
            if want_tissue:
                return None
            lo, hi = self.region(shape, chunks, template, thin, count, [nrng.random() * n for n in shape])
            return lo, hi, [(o, z, None) for o, z in self.cut(lo, hi, template, thin, nrng)[:count]]
        if want_tissue and packed.fraction == 0:
            return None
        mask, data = packed.array(), packed.data()
        voxels = np.flatnonzero(mask) if want_tissue else None
        spare = None  # blocks that are mostly tissue although another kind was wanted
        for _ in range(16):
            if want_tissue:
                at = np.unravel_index(int(voxels[nrng.integers(len(voxels))]), mask.shape)
                centre = [(i + nrng.random()) * n / k for i, n, k in zip(at, shape, mask.shape)]
            else:
                centre = [nrng.random() * n for n in shape]
            lo, hi = self.region(shape, chunks, template, thin, count, centre,
                                 group.grid(level, centre) if isinstance(group, Slab) else (0, 0, 0))
            blocks = [(o, z, tissue_fraction(mask, o, z, shape)) for o, z in self.cut(lo, hi, template, thin, nrng)
                      if tissue_fraction(data, o, z, shape) >= MIN_DATA]
            good = [b for b in blocks if (b[2] >= 0.5) == want_tissue][:count]
            if good:
                return lo, hi, good
            if blocks and not want_tissue:
                spare = lo, hi, blocks[:count]
                if packed.fraction > 0.98 * packed.data_fraction:
                    break  # nothing else in this asset
        return spare

    @staticmethod
    def mask_key(asset: Asset, group) -> str:
        """Masks are kept by URL. A slab whose strips were moved has another shape than in the masks made before."""
        moved = "" if getattr(group, "positions", "as stated") == "as stated" else "#moved"
        return asset.url + moved

    def channels(self, asset: Asset) -> list[int]:
        """The channels to read of an asset with a choice of them, in order."""
        return sorted(self.specs[asset.url].spec.channels) if asset.url in self.specs else []

    def plan(self, key: tuple) -> tuple[Asset, tuple[list, list], list[dict]]:
        """Everything about read `key` except its voxels: the asset, the region and the metadata of its blocks."""
        rng = random.Random(repr(key))
        nrng = np.random.default_rng(rng.getrandbits(64))
        want_tissue = rng.random() < self.cfg.pool.tissue_fraction
        gi = int(nrng.choice(len(self.geometries), p=self.geom_probs))  # fixed over retries, so its share is kept
        geom, count = self.geometries[gi], self.blocks_per_read[gi]
        si = int(nrng.choice(len(self.sets), p=self.probs))  # likewise
        s = self.sets[si]
        spare, spares = None, 0
        for attempt in range(32):
            asset = s.assets[int(nrng.choice(len(s.assets), p=self.asset_probs[si]))]
            if not self.usable(asset):
                continue
            group, pyr = self.pyramid(asset)
            # the size of a slab counts overlaps twice; this keeps it in proportion to the volume it covers
            if isinstance(group, Slab) and nrng.random() > group.covered_share:
                continue
            thin = rng.randrange(3) if geom.oriented else 0
            # Packed batches take smaller crops from a level that does not hold a full one, and pad one down to half of
            # the smallest crop. Runs with fixed crops leave such blocks out.
            need = [math.ceil(n / 2) for n in geom.low] or geom.crop
            top = coarsest_fitting_level(pyr, orient_shape(need, thin))
            if top < 0:
                continue
            finest = max(pyr.levels[0].voxel_um)
            coarsest = min(max(pyr.levels[top].voxel_um), self.cfg.pool.max_level_voxel_um)
            target = math.exp(rng.uniform(math.log(finest), math.log(max(coarsest, finest))))
            level = min(pyr.finest_level_for(target), top)
            lv = pyr.levels[level]
            template = orient_shape(self.cfg.data.template(geom), thin)
            placed = self.place(asset, s.modality, level, template, thin, count, want_tissue, nrng)
            if placed is None:
                continue
            lo, hi, blocks = placed
            plan = asset, (lo, hi), [{
                "geometry": geom.name, "thin_axis": "zyx"[thin] if geom.oriented else None,
                "dataset": s.name, "modality": s.modality, "license": s.license, "asset": asset.name, "url": asset.url,
                "level": level, "voxel_um": list(lv.voxel_um), "origin_vox": origin,
                "origin_um": [t + o * v for t, o, v in zip(lv.translation_um, origin, lv.voxel_um)],
                "shape": size, "target_um": target, "key": list(key), "part": part, "attempt": attempt,
                "read_id": "-".join(str(k) for k in key), "tissue_draw": want_tissue,
                "tissue_fraction": None if fraction is None else round(fraction, 4)}
                for part, (origin, size, fraction) in enumerate(blocks)]
            for m in plan[2]:
                if s.spec.channels:
                    m["markers"] = [s.spec.channels[i] for i in self.channels(asset)]
                elif name := s.marker(asset):
                    m["markers"] = [name]
                if s.spec.tissue_scale:
                    m["tissue_scale"] = list(s.spec.tissue_scale)
                if any(fnmatch(asset.path, p) for p in s.spec.voxel_um):
                    m["voxel_from"] = "config"
            if isinstance(group, Slab):
                for m in plan[2]:
                    m["seams_y"] = group.seams(level, m["origin_vox"], [o + n for o, n in zip(m["origin_vox"], m["shape"])])
                    m["strips"], m["strips_missing"] = len(group.strips), group.missing
                    m["positions"] = group.positions
            mask = self.masks.get(self.mask_key(asset, group), group, pyr, s.modality, (self.channels(asset) or [0])[0])
            if mask is not None and mask.stats:
                for m in plan[2]:
                    m["log_stats"] = [round(x, 4) for x in mask.stats]
            if nrng.random() < self.cfg.pool.context_share:
                context = self.context(pyr, level, lo, hi, orient_shape(self.cfg.data.context_template(geom, count), thin))
                for m in plan[2]:
                    m["context"] = context  # None: no such level
            fraction = blocks[0][2]
            if want_tissue or fraction is None or fraction < 0.5:
                return plan
            spare, spares = plan, spares + 1  # an asset inside the sample shows no background; another one may
            if spares == 8:
                break
        if spare is not None:
            return spare
        raise ValueError(f"{s.name}: 32 draws gave no asset with {'tissue and ' if want_tissue else ''}room for a "
                         f"{geom.name} crop {geom.low or geom.crop}")

    @staticmethod
    def context(pyr: Pyramid, level: int, lo, hi, shape) -> dict | None:
        """A box around the centre of a read, from the level whose voxels are closest to four times as large. The box ends
        where that level ends."""
        here = pyr.levels[level]
        times = {lv.index: math.prod(a / b for a, b in zip(lv.voxel_um, here.voxel_um)) ** (1 / 3) for lv in pyr.levels}
        best = min(times, key=lambda i: abs(math.log(times[i] / 4)))
        if not 2.8 < times[best] < 5.7:
            return None
        lv, n = pyr.levels[best], pyr.spatial_shape(best)
        origin, size = [], []
        for ax in range(3):
            centre = here.translation_um[ax] + (lo[ax] + hi[ax] - 1) / 2 * here.voxel_um[ax]
            at = round((centre - lv.translation_um[ax]) / lv.voxel_um[ax] - (shape[ax] - 1) / 2)
            a, b = min(max(at, 0), n[ax] - 1), max(min(at + shape[ax], n[ax]), 1)
            origin.append(a)
            size.append(max(b - a, 1))
        return {"level": best, "voxel_um": list(lv.voxel_um), "origin_vox": origin, "shape": size,
                "origin_um": [t + o * v for t, o, v in zip(lv.translation_um, origin, lv.voxel_um)]}

    def read(self, asset: Asset, level: int, lo, hi) -> np.ndarray:
        group, pyr = self.pyramid(asset)
        lv = pyr.levels[level]
        index: list = [0] * len(lv.shape)
        for ax, o, e in zip(pyr.spatial, lo, hi):
            if ax >= 0:
                index[ax] = slice(o, e)
        shape = [e - o for o, e in zip(lo, hi)]
        axis, _ = self.channel_axis(pyr)
        channels = self.channels(asset)
        if axis < 0 or not channels:
            return np.asarray(group[lv.path][tuple(index)]).reshape(shape)
        parts = []
        for c in channels:
            index[axis] = c
            parts.append(np.asarray(group[lv.path][tuple(index)]).reshape(shape))
        return np.stack(parts) if len(parts) > 1 else parts[0]

    def sample(self, key: tuple) -> list[tuple[np.ndarray, dict]]:
        """The blocks of one read. Where a block has `context`, its `voxels` are the same array for the whole read."""
        with self.clock("plan"):
            asset, (lo, hi), metas = self.plan(key)
        context, level, a, b = metas[0].get("context"), metas[0]["level"], lo, hi
        try:
            with self.clock("read"):
                x = self.read(asset, level, a, b)
            if context:
                level, a = context["level"], context["origin_vox"]
                b = [o + n for o, n in zip(a, context["shape"])]
                with self.clock("context"):
                    around = self.read(asset, level, a, b)
        except Exception as exc:
            raise ReadError(f"{asset.name} ({asset.url}), level {level}, voxels {list(a)} to {list(b)}: {exc!r}") from exc
        if context:
            context = {**context, "voxels": around}
        out, blank = [], []
        for m in metas:
            inner = tuple(slice(o - a, o - a + n) for o, a, n in zip(m["origin_vox"], lo, m["shape"]))
            block = x[(..., *inner)]
            share = data_share(block)
            if lacks_data(share, m):
                blank.append(share)
            else:
                out.append((block, {**m, "dtype": str(x.dtype), "data_fraction": round(share, 4), "context": context}))
        if not out:
            raise MissingDataError(f"{asset.name} ({asset.url}), level {metas[0]['level']}, voxels {list(lo)} to {list(hi)}: "
                                   f"{max(blank):.0%} of the voxels have data where the mask shows "
                                   f"{metas[0]['tissue_fraction'] or 0:.0%} tissue. Chunks may be missing in the archive")
        return out


class Filler:
    """Fill the pool continuously until stopped (SIGTERM/SIGUSR1/SIGINT) or at least `max_blocks` are written."""

    def __init__(self, cfg: Config, fetcher: Fetcher, pool_root, worker: int = 0, n_workers: int = 1,
                 refresh_id: int = 0, heldout: HeldOut | None = None):
        self.cfg = cfg
        sizes = cfg.storage.sizes()
        self.writer = ShardWriter(pool_root / f"w{worker:02d}", max_bytes=sizes["pool_bytes"] // n_workers,
                                  shard_bytes=sizes["pack_bytes"], refresh_id=refresh_id,
                                  codec=block_codec(cfg.pool.compression, cfg.pool.compression_level))
        self.sampler = Sampler(cfg, resolve_sources(cfg, heldout=heldout), fetcher, mask_root=pool_root.parent / "masks")
        self.worker = worker
        self.n_workers = n_workers
        self.pool_root = pool_root
        self.refresh_id = refresh_id
        self.stop = threading.Event()
        self.next_index = self.writer.next_index
        self.retried: collections.deque = collections.deque()  # (index, error) of reads that needed a second try
        self.blocks = 0

    def _encoded(self, key: tuple) -> tuple[list[tuple[bytes, dict, dict]], tuple[bytes, dict] | None]:
        """The blocks of one read and their context, compressed. Runs on the reader threads, so that compression uses
        several cores."""
        for last in (False, True):  # a fault on the way from the source is seldom there a second time
            try:
                blocks = self.sampler.sample(key)
                break
            except ReadError as exc:
                if last:
                    raise
                self.retried.append((key[3], str(exc)))
        with self.sampler.clock("compress"):
            context = blocks[0][1].get("context")
            if context:
                data, how = encode_block(context["voxels"], self.writer.codec)
                context = data, {**{k: v for k, v in context.items() if k != "voxels"}, **how}
            return [(*encode_block(x, self.writer.codec), {k: v for k, v in m.items() if k != "context"})
                    for x, m in blocks], context or None

    def _may_write(self) -> bool:
        """False while the pool is full and trainers have not used its oldest blocks often enough."""
        old, least = self.writer.replaces, self.cfg.storage.min_crops_per_block
        if not old or not least:
            return True
        return (self.writer.retired + old) * self.n_workers * least <= samples_drawn(self.pool_root)

    def _wait_for_use(self, log) -> None:
        said = False
        while not self.stop.is_set() and not self._may_write():
            if not said:
                log(f"the pool is full; waiting until trainers have drawn {self.cfg.storage.min_crops_per_block} crops per block "
                    f"(so far {samples_drawn(self.pool_root)} samples, {self.writer.retired} blocks replaced)")
                said = True
            self.writer.lock.heartbeat()
            self.stop.wait(POLL_S)

    def install_signals(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
            signal.signal(sig, lambda *_: self.stop.set())

    def run(self, max_blocks: int = 0, log=print) -> None:
        check_free(self.cfg)
        t0 = time.time()
        readers = max(1, self.cfg.pool.readers)
        with ThreadPoolExecutor(max_workers=readers) as pool:
            pending = []
            def room() -> bool:
                return not max_blocks or self.blocks + len(pending) < max_blocks
            while not self.stop.is_set() and (pending or room()):
                while len(pending) < readers * AHEAD and room():
                    key = (self.cfg.pool.seed, self.refresh_id, self.worker, self.next_index)
                    self.next_index += 1
                    pending.append((key[3], pool.submit(self._encoded, key)))
                while self.retried:
                    i, why = self.retried.popleft()
                    log(f"read {i} is tried again: {why}")
                index, fut = pending.pop(0)  # in index order, so every lower index has a known outcome
                try:
                    blocks, context = fut.result()
                except SourceError:  # the same error would come for every read of the asset
                    raise
                except Exception as exc:  # a failed read loses its blocks, not the job
                    self.writer.outcome(index, failed=True)
                    log(f"read {index} failed ({self.writer.failed} so far): {exc!r}")
                    continue
                self._wait_for_use(log)
                if self.stop.is_set():
                    break  # not recorded, so the next filler reads it again
                self.writer.outcome(index)
                try:
                    with self.sampler.clock("write"):
                        self.writer.add_read(blocks, context)
                except PoolPinnedError as exc:
                    log(f"filler stopped: {exc}")
                    break
                self.blocks += len(blocks)
                if self.blocks // 100 > (self.blocks - len(blocks)) // 100:
                    rate = self.blocks / (time.time() - t0)
                    log(f"blocks {self.blocks} ({rate:.1f}/s), pool {self.writer.sealed_bytes / 1e9:.1f} GB, "
                        f"fetch {self.sampler.fetcher.counts}")
                    try:
                        check_free(self.cfg)
                    except FileSystemFullError as exc:
                        log(f"filler stopped: {exc}")
                        break
            for _, fut in pending:
                fut.cancel()
        self.writer.seal()

    def close(self) -> None:
        self.writer.close()
