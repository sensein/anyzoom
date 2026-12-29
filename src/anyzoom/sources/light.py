"""Even illumination of light-sheet slabs, applied to a block when it is loaded (`data.even_light`).

sensein/allineate stores for each slab how its light varies: with the strip, with the row of a strip, with the depth below the
surface, and with both (datasets/000108/illumination/*.json, CC-BY-4.0, from DANDI:000108; its docs/models/ILLUMINATION.md).
Its viewer divides each strip by that and then fades the strips into each other. The pool holds slabs that were joined without
it. Because the fade is an average of log intensities with known weights, the same average of the corrections turns a joined
block into what the viewer shows, so the pool is not written again.

`build` writes one file with everything this needs: for each slab its strips, their places and sizes at every level, the smooth
differences that `Slab` took out of the overlaps, and the correction. A block stays as stored if its slab has no correction, if
one of its strips has none, or if its strips were joined in another way than the file says; `record` counts these. What this
does not do: the fade still mixes the blurred rim of a strip into the overlap.
"""

from __future__ import annotations

import functools
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..data import fast
from ..pool.pins import file_sha256
from .slab import FEATHER_UM, Slab

DONE = "corrected"
NO_SLAB, NO_STRIP, OTHER = ("as stored: slab without correction", "as stored: strip without correction",
                            "as stored: strips joined in another way")
_CHUNK = 1 << 17  # voxels worked on at a time, so that they stay in the processor's cache
_NAME = re.compile(r"sub-([^/_]+)/.*ses-([^/_]+)/.*sample-([^_]+)_stain-([^_]+)")
_KEEP = ("width_um", "background", "log_reference", "clamp", "strip_log", "rows", "rows_depth", "depth", "faces")


def _curve(v: np.ndarray, t: np.ndarray, length: float) -> np.ndarray:
    return np.interp(t, (np.arange(len(v)) + 0.5) * length / len(v), v)


def _surface(s: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Bilinear values at (y, x), in units of the grid. Values at the border go on outside."""
    y, x = np.clip(y, 0, s.shape[0] - 1), np.clip(x, 0, s.shape[1] - 1)
    y0, x0 = (np.minimum(np.floor(q).astype(int), max(n - 2, 0)) for q, n in zip((y, x), s.shape))
    fy, fx = (y - y0)[:, None], (x - x0)[None]
    y1, x1 = np.minimum(y0 + 1, s.shape[0] - 1), np.minimum(x0 + 1, s.shape[1] - 1)
    return (s[y0][:, x0] * (1 - fx) + s[y0][:, x1] * fx) * (1 - fy) + (s[y1][:, x0] * (1 - fx) + s[y1][:, x1] * fx) * fy


class _Strip:
    """The correction of one strip: log gain = along_y + tilt * (2 deep - 1) + depth(deep)."""

    def __init__(self, layer: dict, i: int):
        at = np.array([s["origin_um"] for s in layer["strips"]], float)
        self.shift = at[i] - at.min(0)
        self.offset = layer["strip_log"][i] - layer["log_reference"]
        self.rows, self.tilt, self.depth = (np.array(layer[k], float) for k in ("rows", "rows_depth", "depth"))
        self.width, self.clamp, self.background = layer["width_um"], layer["clamp"], float(layer["background"])
        f = layer["faces"]
        self.step = f["step_um"]
        self.top, self.thick = (np.reshape(f[k], f["shape"]).cumsum(0).cumsum(1) * float(f["unit_um"])
                                for k in ("top", "thickness"))

    def on(self, a: np.ndarray, b: np.ndarray, voxel: np.ndarray) -> tuple:
        """What the gain of the voxels `a` to `b` of the strip is made of: see `_gain`."""
        z, y, x = ((np.arange(p, q) + 0.5) * v for p, q, v in zip(a, b, voxel))
        rows, k = self.rows, int(round(voxel[1] / (self.width / len(self.rows))))
        if k > 1 and len(rows) % k == 0:  # rows of a coarser level are means of fine ones
            rows = rows.reshape(-1, k).mean(1)
        where = (y + self.shift[1]) / self.step, (x + self.shift[2]) / self.step
        per_um = 1 / np.maximum(_surface(self.thick, *where), 1.0)
        start, n = (self.shift[0] - _surface(self.top, *where)) * per_um, len(self.depth)
        tilt = _curve(self.tilt, y, self.width)
        # depth(deep) between two entries of the table, as a line in t = deep * n - 0.5
        slope = np.r_[np.diff(self.depth), 0.0]
        base = self.depth - slope * np.arange(n)
        low, high = (np.float32(v) for v in self.clamp)
        z, along, tilt, per_um, start, slope, base = (
            np.array(v, np.float32) for v in
            (z, self.offset + _curve(rows, y, self.width) - tilt, 2 * tilt, per_um, start, slope, base))
        return z, along, tilt, per_um, start, low, high, slope, base


def _gain(z, along, tilt, per_um, start, low, high, slope, base) -> torch.Tensor:
    """The log gain (z, y, x): along the strip, with the depth, and with both."""
    n, deep = len(slope), (z[:, None, None] * per_um).add_(start).clamp_(float(low), float(high))
    t = (deep * n - 0.5).clamp_(0, n - 1)
    i = t.int().reshape(-1)
    line = slope.index_select(0, i).view_as(t).mul_(t).add_(base.index_select(0, i).view_as(t))
    return deep.mul_(tilt[:, None]).add_(along[:, None]).add_(line)


class _Joined:
    """A slab as `Slab` joins it: places and sizes of its strips, and what was taken out of the overlaps."""

    _correction = Slab._correction

    def __init__(self, info: dict, arrays, layers: list[dict]):
        self.positions, self.count, self.missing = info["positions"], len(info["strips"]), info["missing"]
        self.offsets, self.shapes = np.array(info["offsets"]), np.array(info["shapes"])  # (levels, strips, 3)
        self.voxel = np.array(info["voxel_um"])
        self.corrections = {int(i): {**c, "d": arrays[c["d"]]} for i, c in info["overlaps"].items()}
        place = {s["zarr"]: (q, i) for q in layers for i, s in enumerate(q["strips"])}
        self.light = [_Strip(*place[s]) if s in place else None for s in info["strips"]]

    def near(self, level: int, lo, hi) -> list[int]:
        off, size = self.offsets[level], self.shapes[level]
        return np.flatnonzero(((off < hi) & (off + size > lo)).all(1)).tolist()


class Light:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        with np.load(self.path) as f:
            text = json.loads(f["slabs"].tobytes())
            self.arrays = {k: f[k] for k in f.files if k != "slabs"}
        self.source, self.shard_list = text["source"], text["shard_list_sha256"]
        self.slabs = {k: json.dumps(v) for k, v in text["slabs"].items()}
        self._of = functools.lru_cache(maxsize=None)(self._open)

    def _open(self, asset: str) -> _Joined | None:
        s = self.slabs.get(asset)
        if s is None:
            return None
        s = json.loads(s)
        return _Joined(s["slab"], self.arrays, s["layers"]) if s["layers"] else None

    def check(self, shard_list: str | Path, metas) -> None:
        """Stop if the file was made for another pinned list, or lacks a slab of it. Its blocks would silently stay as stored."""
        if file_sha256(Path(shard_list)) != self.shard_list:
            raise SystemExit(f"{self.path} was made for another list than {shard_list}; make one with `anyzoom light-table`")
        gone = sorted({m["asset"] for m in metas if m.get("modality") == "lightsheet" and "strips" in m} - set(self.slabs))
        if gone:
            raise SystemExit(f"{self.path} lacks {len(gone)} slabs of {shard_list}, e.g. {gone[0]}")

    def state(self, meta: dict, part: dict | None = None) -> str:
        """Whether a block can be corrected, or why it stays as stored. `part` is its context, if that is meant."""
        slab, part = self._of(str(meta.get("asset", ""))), part or meta
        if slab is None:
            return NO_SLAB
        lo = np.array(part["origin_vox"])
        near = slab.near(part["level"], lo, lo + part["shape"][-3:]) if part["level"] < len(slab.offsets) else []
        if (meta.get("positions", "as stated"), meta.get("strips"), meta.get("strips_missing")) != (
                slab.positions, slab.count, slab.missing) or not near:
            return OTHER
        return NO_STRIP if any(slab.light[i] is None for i in near) else DONE

    def apply(self, block: np.ndarray, meta: dict, part: dict | None = None) -> np.ndarray:
        """The block with even light, in the type of the block. Voxels without data stay 0, and the others stay above 0."""
        if meta.get("modality") != "lightsheet" or self.state(meta, part) != DONE:
            return block
        slab, part = self._of(meta["asset"]), part or meta
        level, lo = part["level"], np.array(part["origin_vox"])
        hi, voxel, off = lo + block.shape, slab.voxel[level], slab.offsets[level]
        near = slab.near(level, lo, hi)
        feather = max(2, round(FEATHER_UM / voxel[1]))
        strips, alone = [], len(near) == 1 and near[0] not in slab.corrections
        for i in near:
            a, n = np.maximum(lo - off[i], 0), slab.shapes[level][i]
            b = np.minimum(hi - off[i], n)
            y = np.arange(a[1], b[1])
            w, taken = np.ones(len(y), np.float32), np.zeros((len(y), b[2] - a[2]), np.float32)
            if not alone:  # the weights of `Slab.read`, and what it took out of the overlap
                t = np.clip(np.minimum(y + 1, n[1] - y) / feather, 1e-3, 1.0)
                w = (t * t * (3 - 2 * t) + 1e-3).astype(np.float32)
                taken = np.array(np.broadcast_to(slab._correction(i, level, a, b), (1, *taken.shape))[0], np.float32)
            place = tuple(slice(int(p + o - q), int(e + o - q)) for p, e, o, q in zip(a, b, off[i], lo))
            strips.append((place, (*slab.light[i].on(a, b, voxel), w, taken)))
        background = slab.light[near[0]].background
        if fast.available(block.dtype):
            return fast.even(block, strips, background)
        return self._apply(block, strips, background)

    @staticmethod
    def _apply(block: np.ndarray, strips: list[tuple], background: float) -> np.ndarray:
        out, integer = np.empty_like(block), np.issubdtype(block.dtype, np.integer)
        top, step = np.iinfo(block.dtype).max if integer else np.inf, max(1, _CHUNK // max(block[0].size, 1))
        strips = [(s, [torch.from_numpy(v) if isinstance(v, np.ndarray) else v for v in values]) for s, values in strips]
        for p in range(0, len(block), step):
            q = min(p + step, len(block))
            v = torch.from_numpy(block[p:q].astype(np.float32))
            g, weight = torch.zeros_like(v), torch.zeros_like(v)
            for (sz, sy, sx), (z, *rest, w, taken) in strips:
                c, d = max(p, sz.start), min(q, sz.stop)
                if c >= d:
                    continue
                at, w = (slice(c - p, d - p), sy, sx), w[:, None]
                g[at] += (_gain(z[c - sz.start:d - sz.start], *rest) - taken) * w
                weight[at] += w
            g /= weight.clamp_min(1e-6)
            new = (v - background).mul_(g.neg_().exp_()).add_(background).clamp_(1, top)
            if integer:
                new.round_()
            out[p:q] = new.mul_(v > 0).numpy()
        return out

    def record(self, metas) -> dict:
        """For run.json: which file was used, and how many light-sheet blocks are corrected or stay as stored."""
        n = Counter(self.state(m) for m in metas if m.get("modality") == "lightsheet")
        return {"file": self.path.name, "sha256": file_sha256(self.path), "source": self.source, "blocks": dict(n.most_common())}


def build(sampler, folder: str | Path, names, out: str | Path, source: str, shard_list: str | Path, log=print) -> dict:
    """Write the file for the slabs `names` of a pinned list. `folder` is datasets/000108/illumination of sensein/allineate, and
    `source` names its version."""
    assets = {a.name: a for s in sampler.sets for a in s.assets}
    arrays, slabs = {}, {}
    if gone := sorted(set(names) - set(assets)):  # held-out tissue is not among the assets, nor in a list
        raise SystemExit(f"{len(gone)} slabs of the list are not among the sources of this config: {', '.join(gone)}")

    def one(name: str):
        slab, _ = sampler.pyramid(assets[name])
        if not isinstance(slab, Slab):
            return name, None, None
        m = _NAME.search(name)
        f = Path(folder) / ("_".join(m.groups()) + ".json") if m else None
        layers = [q for q in json.loads(f.read_text())["layers"] if not q.get("error")] if f and f.exists() else []
        return name, slab, [{**{k: q[k] for k in _KEEP}, "strips": [{k: s[k] for k in ("zarr", "origin_um")}
                                                                    for s in q["strips"]]} for q in layers]
    with ThreadPoolExecutor(8) as pool:
        for name, slab, layers in pool.map(one, sorted(names)):
            if slab is None:
                continue
            levels, overlaps = range(len(slab.offsets)), {}
            for i, c in slab.corrections.items():
                key = f"{len(slabs)}/{i}"
                arrays[key] = c["d"].astype(np.float32)
                overlaps[i] = {**c, "d": key}
            slabs[name] = {"layers": layers, "slab": {
                "strips": [re.search(r"/zarr/([0-9a-f-]{36})", p.url)[1] for _, p in slab.strips],
                "positions": slab.positions, "missing": slab.missing, "overlaps": overlaps,
                "voxel_um": [slab.pyramid.levels[v].voxel_um for v in levels],
                "offsets": [np.asarray(slab.offsets[v]).tolist() for v in levels],
                "shapes": [[list(map(int, p.spatial_shape(v))) for _, p in slab.strips] for v in levels]}}
            log(f"{name}: {len(slab.strips)} strips, {'corrected' if layers else 'no correction'}")
    text = json.dumps({"source": source, "shard_list_sha256": file_sha256(Path(shard_list)), "slabs": slabs}).encode()
    with open(out, "wb") as f:
        np.savez_compressed(f, slabs=np.frombuffer(text, np.uint8), **arrays)
    return {"slabs": len(slabs), "with a correction": sum(bool(s["layers"]) for s in slabs.values()), "sha256": file_sha256(out)}
