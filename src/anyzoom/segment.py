"""Label a whole volume with an encoder and a decoder of `anyzoom finetune` (`anyzoom segment`, issue 33).

The volume is read at one level of its pyramid and cut into overlapping crops of the size that the decoder was trained with.
Where crops overlap, their probabilities are averaged with weights that fall toward the edge of a crop. The result is an
OME-Zarr label image (NGFF 0.5) at the place of the source: 0 is background, and k is the k-th class of `image-label`, which
also names its ontology term. A class is labeled if a view of this voxel size can show its outline (`Ontology.shown`), or if the
decoder was scored on it with voxels of about this size (`scored`). For countable classes below that size the density in objects
per mm^3 is written instead, one image per class under `density/`.

The work is done in blocks of the output that do not depend on each other. A block that is finished leaves a mark beside the
output, so several jobs can share a volume (`--task`, `--of`) and a stopped job goes on where it was. The job that finishes the
last block adds the coarser levels and gives the output its name.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.request import url2pathname

import numpy as np
import torch
import zarr

from . import finetune as ft
from .cache.zarrstore import CachedHTTPStore
from .convert import CHUNK, halved, pyramid_steps
from .data.dataset import ORIENTATIONS
from .evalsets import COLORS
from .model.decoder import log_probabilities
from .ontology import Ontology
from .pool.fill import orient_shape
from .sources.dandi import list_assets
from .sources.ngff import Pyramid, read_pyramid
from .sources.slab import Slab, group_strips

BLOCK = 256  # voxels per axis of a block, at least
STALE_S = 1800  # a job that writes the coarser levels and has given no sign for so long was stopped


@dataclass
class Source:
    name: str
    group: object  # a Zarr group, or the strips of a slab
    pyramid: Pyramid

    def read(self, level: int, lo, hi) -> np.ndarray:
        """A box (z, y, x); 0 outside the volume."""
        shape, lv = self.pyramid.spatial_shape(level), self.pyramid.levels[level]
        out = np.zeros([b - a for a, b in zip(lo, hi)], np.dtype(lv.dtype).newbyteorder("="))
        a, b = [min(max(x, 0), n) for x, n in zip(lo, shape)], [min(max(x, 0), n) for x, n in zip(hi, shape)]
        if all(q > p for p, q in zip(a, b)):
            index: list = [0] * len(lv.shape)
            for ax, p, q in zip(self.pyramid.spatial, a, b):
                if ax >= 0:
                    index[ax] = slice(p, q)
            x = np.asarray(self.group[lv.path][tuple(index)]).reshape([q - p for p, q in zip(a, b)])
            out[tuple(slice(p - o, q - o) for p, q, o in zip(a, b, lo))] = x
        return out


def open_source(name: str, fetcher) -> Source:
    """`dandi:<dandiset>/<path>`, where a path without `_chunk-<n>` names all strips of a slab of DANDI:000108, or the address
    or the directory of an OME-Zarr image."""
    def one(url: str) -> tuple[zarr.Group, Pyramid]:
        store = CachedHTTPStore(url, fetcher) if url.startswith(("http://", "https://")) else url
        group = zarr.open_group(store=store, mode="r")
        return group, read_pyramid(group, url)
    if not name.startswith("dandi:"):
        group, pyr = one(url2pathname(name[7:]) if name.startswith("file://") else name)
        return Source(name, group, pyr)
    dandiset, _, path = name[6:].partition("/")
    assets = [a for a in list_assets(dandiset) if a.kind == "zarr" and a.size]
    if found := [a for a in assets if a.path == path]:
        group, pyr = one(found[0].url)
        return Source(name, group, pyr)
    slabs = [g for g in group_strips([a for a in assets if a.path.split("_chunk-")[0] == path.rsplit("_", 1)[0]])
             if g.path == path]
    if not slabs:
        raise FileNotFoundError(f"{name}: no OME-Zarr asset with this path")
    slab = Slab([one(a.url) for a in slabs[0].strips], name)
    return Source(name, slab, slab.pyramid)


def starts(n: int, crop: int, stride: int, patch: int) -> list[int]:
    """Where crops start along an axis of n voxels: every `stride`, on multiples of the patch, so that the last one reaches the
    end."""
    last = patch * math.ceil(max(n - crop, 0) / patch)
    return [*range(0, last, stride), last]


def window(crop) -> np.ndarray:
    """Weights of a crop: 1 in the middle, falling to a small value at the edge."""
    out = np.ones(crop, np.float32)
    for ax, n in enumerate(crop):
        d = np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) / (n / 2)
        w = np.clip(np.sin(np.pi / 2 * d) ** 2, 1e-2, 1).astype(np.float32) if n > 1 else np.ones(1, np.float32)
        out = out * w.reshape([-1 if i == ax else 1 for i in range(3)])
    return out


def scored(run: dict, voxel_um) -> list[str]:
    """The classes with a Dice in the test of a run, if its voxels are at most 1.5 times larger or smaller than these."""
    a, b = (sorted(float(v) for v in x) for x in (run["voxel_um"], voxel_um))
    if max(max(p / q, q / p) for p, q in zip(a, b)) > 1.5:
        return []
    return sorted({n for x in run["test"]["acquisitions"] for n, c in x["classes"].items() if c["dice"] is not None})


def _sha(path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(2**24):
            d.update(part)
    return d.hexdigest()


class Labeler:
    """Labels blocks of a volume. `box` is the part of the level to label, (start, end) in its voxels."""

    def __init__(self, model, cfg, plan: ft.Plan, ontology: Ontology, modality: str, source: Source, level: int, device,
                 thin: str = "z", overlap: float = 0.25, batch: int = 8, box=None, labeled=()):
        self.model, self.plan, self.ontology, self.source, self.level = model, plan, ontology, source, level
        self.cfg, self.modality, self.device, self.batch = cfg, modality, torch.device(device), batch
        shape, lv = source.pyramid.spatial_shape(level), source.pyramid.levels[level]
        self.lo, hi = box or ([0, 0, 0], list(shape))
        if any(not 0 <= a < b <= n for a, b, n in zip(self.lo, hi, shape)):
            raise ValueError(f"box {self.lo} to {hi}: level {level} has the shape {list(shape)}")
        self.shape = [b - a for a, b in zip(self.lo, hi)]
        axis = "zyx".index(thin)
        self.order = ORIENTATIONS[thin]  # native axes to thin axis first
        self.back = tuple(np.argsort(self.order))
        self.crop, self.patch = orient_shape(plan.crop, axis), orient_shape(plan.patch, axis)
        self.voxel, self.origin = np.array(lv.voxel_um, float), np.array(lv.translation_um) + np.array(self.lo) * lv.voxel_um
        stride = [max(p, p * int(c * (1 - overlap) / p)) for c, p in zip(self.crop, self.patch)]
        self.starts = [starts(n, c, s, p) for n, c, s, p in zip(self.shape, self.crop, stride, self.patch)]
        self.block = [math.lcm(CHUNK, p) * math.ceil(max(BLOCK, c) / math.lcm(CHUNK, p)) for c, p in zip(self.crop, self.patch)]
        self.grid = [math.ceil(n / b) for n, b in zip(self.shape, self.block)]
        self.shown = dict(zip(ontology.names, ontology.shown([self.voxel[i] for i in self.order], plan.crop, modality)))
        self.shown.update({n: "outline" for n in labeled})
        self.outlines = np.array([how == "outline" for how in self.shown.values()])
        self.counted = [i for i, how in enumerate(self.shown.values()) if how == "density"]
        depth = ontology.paths().sum(1) - 1
        self.depth = torch.tensor(depth, dtype=torch.float32, device=self.device)[:, None, None, None]
        self.weight = torch.from_numpy(window(self.crop)).to(self.device)
        self.stats = self._stats() if cfg.data.normalization == "acquisition" else None

    def _stats(self) -> tuple[float, float]:
        """The median and robust scale of the acquisition, as in `finetune.Views`."""
        last = len(self.source.pyramid.levels) - 1
        x = self.source.read(last, [0, 0, 0], self.source.pyramid.spatial_shape(last))
        a, b, c = np.quantile(np.log1p(x[x > 0].astype(np.float64)), [0.16, 0.5, 0.84])
        return float(b), float((c - a) / 2)

    def blocks(self) -> list[tuple[int, int, int]]:
        return list(itertools.product(*(range(n) for n in self.grid)))

    def places(self, block) -> list[tuple[int, int, int]]:
        """Starts of the crops that reach into a block."""
        near = [[s for s in st if s < (i + 1) * b and s + c > i * b]
                for st, i, b, c in zip(self.starts, block, self.block, self.crop)]
        return list(itertools.product(*near))

    @torch.inference_mode()
    def label(self, block) -> tuple[np.ndarray, np.ndarray | None]:
        """The labels of a block, and the density of the counted classes in each patch. Voxels without data are background."""
        a = [i * b for i, b in zip(block, self.block)]
        size = [min(b, n - o) for b, n, o in zip(self.block, self.shape, a)]
        places = self.places(block)
        first = [min(p[ax] for p in places) for ax in range(3)]
        end = [max(p[ax] for p in places) + self.crop[ax] for ax in range(3)]
        x = self.source.read(self.level, [f + o for f, o in zip(first, self.lo)], [e + o for e, o in zip(end, self.lo)])
        inner = tuple(slice(o - f, o - f + n) for o, f, n in zip(a, first, size))
        coarse = [math.ceil(n / p) for n, p in zip(size, self.patch)]
        labels = np.zeros(size, np.uint8)
        dens = np.zeros([len(self.counted), *coarse], np.float32) if self.counted else None
        if not x[inner].any():
            return labels, dens
        k = len(self.ontology)
        total = torch.zeros([k, *size], device=self.device)
        weight = torch.zeros(size, device=self.device)
        counts, times = torch.zeros([len(self.counted), *coarse], device=self.device), torch.zeros(coarse, device=self.device)

        def cut(p):
            return x[tuple(slice(s - f, s - f + c) for s, f, c in zip(p, first, self.crop))]
        places = [p for p in places if cut(p).any()]
        for i in range(0, len(places), self.batch):
            part = places[i:i + self.batch]
            g = ft.plain_input([cut(p).transpose(self.order) for p in part], [self.voxel[j] for j in self.order], self.plan.patch,
                               self.cfg.model.modalities.index(self.modality), self.device, self.level, self.stats,
                               self.cfg.data.normalization, self.modality)
            with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
                out = self.model(g)
            prob = log_probabilities(out["mask"], self.ontology).exp().permute(0, 1, *(2 + j for j in self.back))
            d = (torch.expm1(out["density"][:, self.counted].float()).permute(0, 1, *(2 + j for j in self.back))
                 if self.counted and "density" in out else None)
            for j, p in enumerate(part):
                at, of = self._common(p, self.crop, a, size)
                total[(slice(None), *at)] += prob[j][(slice(None), *of)] * self.weight[of]
                weight[at] += self.weight[of]
                if d is not None:
                    scale = [c // n for c, n in zip(self.crop, d.shape[2:])]
                    if scale == list(self.patch):
                        at, of = self._common([s // q for s, q in zip(p, scale)], d.shape[2:], [o // q for o, q in zip(a, scale)],
                                              coarse)
                        counts[(slice(None), *at)] += d[j][(slice(None), *of)]
                        times[at] += 1
        prob = total / weight.clamp_min(1e-9)
        prob[torch.from_numpy(~self.outlines)] = 0
        value = torch.where(prob >= 0.5, prob + self.depth, 0)
        best, which = value.max(0)
        labels = torch.where(best > 0, which + 1, 0).to(torch.uint8).cpu().numpy()
        labels[x[inner] == 0] = 0
        return labels, None if dens is None else (counts / times.clamp_min(1)).cpu().numpy()

    @staticmethod
    def _common(start, crop, at, size) -> tuple[tuple, tuple]:
        """The part that a crop shares with a block, in voxels of the block and of the crop."""
        lo = [max(s, o) for s, o in zip(start, at)]
        hi = [min(s + c, o + n) for s, c, o, n in zip(start, crop, at, size)]
        return (tuple(slice(p - o, q - o) for p, q, o in zip(lo, hi, at)),
                tuple(slice(p - s, q - s) for p, q, s in zip(lo, hi, start)))


def _axes() -> list[dict]:
    return [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]


def _dataset(path: str, voxel, origin) -> dict:
    return {"path": path, "coordinateTransformations": [{"type": "scale", "scale": [float(v) for v in voxel]},
                                                        {"type": "translation", "translation": [float(v) for v in origin]}]}


def segment(job: Labeler, out: Path, record: dict, task: int = 0, of: int = 1, log=print) -> bool:
    """Label the blocks of this task that are not done yet. True when the whole output is complete."""
    if (out / "zarr.json").exists():
        log(f"{out} is complete")
        return True
    if not job.outlines.any() and not job.counted:
        raise ValueError(f"with voxels of {job.voxel.round(3).tolist()} um none of the classes can be shown: {job.shown}")
    part, marks = out.with_name(f".{out.name}.part"), out.with_name(f".{out.name}.done")
    marks.mkdir(parents=True, exist_ok=True)
    same = {"record": record, "shape": job.shape, "level": job.level, "block": job.block}
    stated = marks / "job.json"
    if not stated.exists():
        draft = marks / f".job.{os.getpid()}"
        draft.write_text(json.dumps(same, sort_keys=True))
        try:
            os.link(draft, stated)  # only one of several jobs that start together
        except FileExistsError:
            pass
        draft.unlink()
    if json.loads(stated.read_text()) != json.loads(json.dumps(same)):
        raise ValueError(f"{marks} belongs to another job (model, source, level or box): remove it and {part}, or name another "
                         "output")
    _create(job, part)
    group = zarr.open_group(str(part), mode="r+")
    mine = [b for i, b in enumerate(job.blocks()) if i % of == task and not (marks / _mark(b)).exists()]
    log(f"{len(mine)} of {len(job.blocks())} blocks of {job.block} voxels to label; classes: {job.shown}")
    with ThreadPoolExecutor(1) as pool:  # writes one block while the next is labeled
        def write(b, labels, dens):
            at = tuple(slice(i * s, i * s + n) for i, s, n in zip(b, job.block, labels.shape))
            group["0"][at] = labels
            for k, d in zip(job.counted, dens if dens is not None else []):
                at = tuple(slice(i * s // p, i * s // p + n) for i, s, p, n in zip(b, job.block, job.patch, d.shape))
                group[f"density/{job.ontology.names[k]}/0"][at] = d
            (marks / _mark(b)).touch()
        last = None
        for i, b in enumerate(mine):
            done = job.label(b)
            if last:
                last.result()
            last = pool.submit(write, b, *done)
            if (i + 1) % max(1, len(mine) // 20) == 0:
                log(f"  {i + 1} of {len(mine)} blocks")
        if last:
            last.result()
    if not all((marks / _mark(b)).exists() for b in job.blocks()):
        return False
    busy = marks / "finishing"
    try:
        busy.mkdir()  # by one job only
    except FileExistsError:
        if time.time() - busy.stat().st_mtime < STALE_S:
            log("another job writes the coarser levels")
            return False
        busy.touch()  # that job was stopped
    try:
        _finish(job, group, record, busy.touch)
        part.rename(out)
    except BaseException:
        busy.rmdir()
        raise
    shutil.rmtree(marks)
    log(f"wrote {out}")
    return True


def _mark(b) -> str:
    return ".".join(map(str, b))


def _create(job: Labeler, part: Path) -> None:
    """The arrays, made by the first of several jobs."""
    if (part / "zarr.json").exists():
        return
    draft = part.with_name(f"{part.name}.{os.getpid()}")
    g = zarr.create_group(store=str(draft), zarr_format=3)
    g.create_array("0", shape=job.shape, dtype=np.uint8, chunks=(CHUNK,) * 3, shards=tuple(job.block), fill_value=0)
    for k in job.counted:
        name = job.ontology.names[k]
        d = g.create_array(f"density/{name}/0", shape=[math.ceil(n / p) for n, p in zip(job.shape, job.patch)],
                           dtype=np.float32, chunks=[b // p for b, p in zip(job.block, job.patch)], fill_value=0)
        g[f"density/{name}"].attrs["ome"] = {"version": "0.5", "multiscales": [{"name": name, "axes": _axes(), "datasets": [
            _dataset("0", job.voxel * job.patch, job.origin + (np.array(job.patch) - 1) * job.voxel / 2)]}]}
        g[f"density/{name}"].attrs["anyzoom"] = {"unit": "objects per mm^3", "ontology": job.ontology.classes[k].term}
        assert d.shape
    try:
        draft.rename(part)
    except OSError:  # another job was first
        shutil.rmtree(draft)


def _finish(job: Labeler, group: zarr.Group, record: dict, alive=lambda: None) -> None:
    """Coarser levels, one block at a time, and the metadata. Calls `alive` after each block."""
    voxel, sets, below = job.voxel, [_dataset("0", job.voxel, job.origin)], group["0"]
    for i, steps in enumerate(pyramid_steps(job.shape, job.voxel), 1):
        shape = [math.ceil(n / s) for n, s in zip(below.shape, steps)]
        size = [CHUNK * math.ceil(BLOCK / CHUNK)] * 3
        if str(i) in group:
            del group[str(i)]
        level = group.create_array(str(i), shape=shape, dtype=np.uint8, chunks=(CHUNK,) * 3, shards=tuple(size), fill_value=0)
        for b in itertools.product(*(range(0, n, s) for n, s in zip(shape, size))):
            x = below[tuple(slice(o * s, (o + n) * s) for o, n, s in zip(b, size, steps))]
            if x.any():
                x = halved(x, steps, labels=True)
                level[tuple(slice(o, o + n) for o, n in zip(b, x.shape))] = x
            alive()
        voxel = voxel * steps
        sets.append(_dataset(str(i), voxel, job.origin))
        below = level
    classes = [(k + 1, c) for k, c in enumerate(job.ontology.classes)]
    group.attrs["ome"] = {
        "version": "0.5", "multiscales": [{"name": "labels", "axes": _axes(), "datasets": sets}],
        "image-label": {
            "colors": [{"label-value": k, "rgba": [*COLORS[(k - 1) % 10 + 1].astype(int).tolist(), 255]} for k, _ in classes],
            "properties": [{"label-value": k, "class": c.name, "label": c.label, "ontology": c.term, "parent": c.parent,
                            "shown": job.shown[c.name]} for k, c in classes]}}
    group.attrs["anyzoom"] = {**record, "shown": job.shown, "level": job.level, "start": list(job.lo), "crop": list(job.crop)}


def record_of(weights: Path, encoder: Path, run: dict, source: str, commit: dict) -> dict:
    """What the output says of its origin: the source, the code and both weight files."""
    return {"source": source, "code": commit, "encoder_sha256": _sha(encoder), "decoder": weights.name,
            "decoder_sha256": _sha(weights), "labels_from": run["set"], "trained_on": run["train_donors"],
            "tested_on": run["test_donor"], "test_dice": run["test"]["mean_dice"]}
