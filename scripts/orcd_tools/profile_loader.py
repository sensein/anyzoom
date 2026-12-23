"""Where the time of a sample goes, with the pool, list and geometry mix of a run. CPU only.

    python profile_loader.py PIN.json [processes=20] [blocks=48] [config ...]

Each process takes other blocks from the list, reads and decompresses them, and draws `crops_per_block` samples from each, one
step at a time, all processes at once as in a loader. Then the same for the hand-over: stacking a worker's part, the copy
through shared memory and `join`. Prints milliseconds per sample (and per block) for each geometry and the mix.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from anyzoom.config import load_config
from anyzoom.data.augment import draw
from anyzoom.data.dataset import PinnedBatches, _resample, _voxel
from anyzoom.data.shapes import ORIENTATIONS, draw_region
from anyzoom.pool.pins import read_at
from anyzoom.pool.shards import decode_block


def stages(ds, seed: int, blocks: int, start, out) -> None:
    torch.set_num_threads(1)
    rng, took, clock = np.random.default_rng(seed), defaultdict(float), time.perf_counter
    size = defaultdict(float)
    start.wait()
    for g in ds.data.geometries:
        index = ds.index[g.name]
        for b in rng.integers(0, len(index), blocks):
            path, offset, n, meta = index[b]
            t = clock()
            data = read_at(path, offset, n)
            took[g.name, "read"] += clock() - t
            t = clock()
            block = decode_block(data, meta)
            took[g.name, "decompress"] += clock() - t
            size[g.name, "stored_mb"] += n / 1e6
            size[g.name, "raw_mb"] += block.nbytes / 1e6
            samples = []
            for _ in range(ds.data.crops_per_block):
                r = np.random.default_rng(int(rng.integers(2**60)))
                t = clock()
                x = np.transpose(block, ORIENTATIONS[meta["thin_axis"] or "z"])
                origin, region = draw_region(x.shape, g.crop, ds.data.zoom, r)
                sub = x[tuple(slice(o, o + k) for o, k in zip(origin, region))]
                full = np.count_nonzero(sub) == sub.size
                took[g.name, "crop: count voxels without data"] += clock() - t
                t = clock()
                raw = torch.from_numpy(np.ascontiguousarray(sub).astype(np.float32))
                took[g.name, "crop: copy to float"] += clock() - t
                t = clock()
                c = _resample(raw, g.crop)
                if not full:
                    share = _resample((raw != 0).float(), g.crop)
                    c = torch.where(share > 0.5, c / share.clamp_min(0.5), torch.zeros_like(c))
                took[g.name, "resample"] += clock() - t
                t = clock()
                p = draw(c, meta["modality"], ds.data.augment, r, meta["level"])
                took[g.name, "draw augmentation"] += clock() - t
                samples.append((c, p, np.array(_voxel(meta)), meta["level"], 1, 0, g.patch, None, {}))
            t = clock()
            for i in range(0, len(samples), 13):
                ds._stack(samples[i:i + 13], g.name)
            took[g.name, "stack and half"] += clock() - t
    out.put((dict(took), dict(size)))


def main() -> None:
    pin, procs, blocks = sys.argv[1], int((sys.argv[2:] + ["20"])[0]), int((sys.argv[3:] + ["48"])[0])
    here = Path(__file__).resolve().parents[2] / "configs"
    cfg = load_config(sys.argv[4:] or [str(here / "pilot.yaml"), str(here / "pilot1_vits_mae_stable.yaml")],
                      [f"data.shard_list={pin}"])
    ds = PinnedBatches(Path(pin).parents[1], cfg.data, cfg.model.modalities, 256, 10**5,
                       allowed_licenses=cfg.sources.allowed_licenses)
    ctx = mp.get_context("fork")
    out, start = ctx.Queue(), ctx.Barrier(procs)
    ps = [ctx.Process(target=stages, args=(ds, 1000 * int(time.time()) + i, blocks, start, out)) for i in range(procs)]
    for p in ps:
        p.start()
    got = [out.get() for _ in ps]
    n = procs * blocks
    weight = {g.name: g.weight for g in cfg.data.geometries}
    steps = list(dict.fromkeys(k for t, _ in got for _, k in t))
    table = {s: {g: 1e3 * sum(t[g, s] for t, _ in got) / n / cfg.data.crops_per_block for g in weight} for s in steps}
    for s, row in table.items():
        print(f"{s:34s}" + "".join(f"{v:9.3f}" for v in row.values()) + f"{sum(weight[g] * v for g, v in row.items()):9.3f}")
    total = {g: sum(r[g] for r in table.values()) for g in weight}
    mix = sum(weight[g] * v for g, v in total.items())
    print(f"{'total':34s}" + "".join(f"{v:9.3f}" for v in total.values()) + f"{mix:9.3f}  ({procs * 1e3 / mix:.0f} samples/s)")
    print(json.dumps({"ms_per_sample": table, "columns": [*weight, "mix"], "processes": procs,
                      **{k: {g: round(sum(s[g, k] for _, s in got) / n, 2) for g in weight} for k in ("stored_mb", "raw_mb")}}))


if __name__ == "__main__":
    main()
