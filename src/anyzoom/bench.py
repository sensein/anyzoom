"""`anyzoom bench`: measured rates of the filler, the loader and the model (issue 11).

Every benchmark prints one JSON object per case, so that the output of a job can be put into a table. Nothing is written
outside `<root>/bench`, and the filler's test pool and cache there are removed at the end.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .config import Config
from .storage import Layout


def machine() -> dict:
    """Where the numbers come from: host, job, CPUs this process may use, commit."""
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except OSError:
        commit = ""
    return {"host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
            "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(), "commit": commit}


def _emit(rec: dict) -> dict:
    print(json.dumps(rec), flush=True)
    return rec


# ----- fill -----
def bench_fill(cfg: Config, datasets: list[str], blocks: int = 200, assets: int = 8) -> list[dict]:
    """Per dataset: the one-time cost of an asset (metadata and tissue mask), then blocks per second in steady state.

    The steady state is measured twice over the same reads: from the network, with an empty cache, and from the cache,
    which shows the rate that the CPU and the file system allow. With mirror copies in use, `objects.local` counts the
    objects read from them. `hours` extrapolates to the pool in the config for one filler.
    """
    out = []
    for ds in cfg.sources.datasets:
        name = ds.name or ds.dandiset
        if not datasets or name in datasets:
            out.append(_emit(_bench_dataset(cfg, ds, name, blocks, assets)))
    if not out:
        raise ValueError(f"no dataset named {datasets}")
    return out


def _bench_dataset(cfg: Config, ds, name: str, blocks: int, n_assets: int) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    from .fetchd import make_fetcher
    from .pool.fill import Filler
    parent = Layout.from_config(cfg).root / "bench"
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="fill-", dir=parent))
    c = copy.deepcopy(cfg)
    c.sources.datasets = [ds]
    c.storage.root = str(root)
    c.storage.cache_bytes, c.storage.pool_bytes, c.storage.runs_reserve_bytes = "16GB", "8GB", "1GB"
    c.storage.max_bytes = "25GB"
    rec: dict = {"bench": "fill", "dataset": name, **machine(), "readers": c.pool.readers,
                 "fetch_workers": c.sources.fetch_workers}
    fetcher = make_fetcher(c, "writer")
    try:
        first = Filler(c, fetcher, root / "network" / "pool")
        sampler, (source,) = first.sampler, first.sampler.sets
        rec["assets_in_dataset"] = len(source.assets)
        rng = np.random.default_rng(c.pool.seed)
        pick = rng.choice(len(source.assets), size=min(n_assets, len(source.assets)), replace=False, p=sampler.asset_probs[0])
        source.assets = [source.assets[i] for i in sorted(pick)]

        fetcher.clock.reset()

        def prepare(asset) -> bool:
            if not sampler.usable(asset):
                return False
            with sampler.clock("mask"):
                sampler.masks.get(asset.url, *sampler.pyramid(asset), source.modality)
            return True

        with ThreadPoolExecutor(c.pool.readers) as ex:
            ready = list(ex.map(prepare, source.assets))
        source.assets = [a for a, ok in zip(source.assets, ready) if ok]
        if not source.assets:
            return {**rec, "error": "none of the drawn assets can be used"}
        sampler.asset_probs = [np.array([a.size for a in source.assets], float) / source.bytes]
        rec["prepare"] = {"assets": len(ready), "usable": len(source.assets), **fetcher.clock.summary()}
        for case in ("network", "cache"):
            filler = first
            if case == "cache":
                filler = Filler(c, fetcher, root / "cache" / "pool")
                filler.sampler = sampler
            before = dict(fetcher.counts)
            fetcher.clock.reset()
            filler.run(max_blocks=blocks, log=lambda _m: None)
            t = fetcher.clock.summary()
            filler.close()
            rec[case] = {"blocks": filler.blocks, "failed_reads": filler.writer.failed,
                         "blocks_per_s": round(filler.blocks / t["seconds"], 2),
                         "pool_mb_per_s": round(filler.writer.sealed_bytes / t["seconds"] / 1e6, 1),
                         "mb_per_block": round(filler.writer.sealed_bytes / max(filler.blocks, 1) / 1e6, 2),
                         "objects": {k: v - before[k] for k, v in fetcher.counts.items() if v > before[k]}, **t}
        per_asset = rec["prepare"]["seconds"] / len(ready)
        pool_blocks = cfg.storage.sizes()["pool_bytes"] / 1e6 / max(rec["network"]["mb_per_block"], 1e-9)
        rec["hours"] = {"prepare_all_assets": round(per_asset * rec["assets_in_dataset"] / 3600, 2),
                        "fill_pool_from_this_dataset": round(pool_blocks / rec["network"]["blocks_per_s"] / 3600, 1)}
        return rec
    finally:
        fetcher.close()
        shutil.rmtree(root)


# ----- loader -----
def bench_loader(cfg: Config, workers: list[int], seconds: float = 10.0, batch_size: int = 64, blocks: int = 16,
                 geometries: list[str] | None = None) -> list[dict]:
    """Crops per second against the number of workers, per geometry, with and without augmentation. CPU only.

    `crops_per_s` counts cropping, resampling, the parameters of the augmentation (which itself runs in the trainer, see
    `bench model`) and transport to the main process, for blocks that are in
    memory. `read_s_per_block` is the time to read and decompress a block, on one thread. `with_reads` combines the two
    for `data.crops_per_block` uses of each block; the loader also decompresses blocks it then has no room for, which is
    not in it.
    """
    import torch
    from torch.utils.data import DataLoader

    from .data.dataset import _Crops
    from .pool.shards import list_shards, read_shard
    shards = list_shards(Layout.from_config(cfg).pool)
    if not shards:
        raise ValueError(f"no shards in {Layout.from_config(cfg).pool}; run `anyzoom fill` first")
    crops = _Crops(cfg.data, cfg.model.modalities, 0, cfg.sources.allowed_licenses, None)
    cases = [g for g in cfg.data.geometries if g.weight > 0 and (not geometries or g.name in geometries)]
    held: dict[str, list] = {g.name: [] for g in cases}
    t, n_read = time.perf_counter(), 0
    for path in shards:
        for x, meta in read_shard(path, context=cfg.data.context_prob > 0):
            n_read += 1
            mine = held.get(meta.get("geometry"))
            if mine is not None and len(mine) < blocks and crops.usable(x.shape, meta):
                mine.append((x, meta))
        if all(len(v) == blocks for v in held.values()):
            break
    read_s = (time.perf_counter() - t) / max(n_read, 1)
    out = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for g, augmented, nw in itertools.product(cases, (True, False), workers):
        if not held[g.name]:
            raise ValueError(f"the pool holds no usable {g.name!r} block")
        crops.augmented = augmented
        loader = DataLoader(_Repeat(crops, g, held[g.name], batch_size), batch_size=None, num_workers=nw,
                            prefetch_factor=2 if nw else None, worker_init_fn=_one_thread if nw else None)
        it = iter(loader)
        for _ in range(max(1, 3 * nw)):  # until every worker is running and the queue is not being filled for the first time
            next(it)
        t, n = time.perf_counter(), 0
        while time.perf_counter() - t < seconds:
            n += next(it)["image"].shape[0]
        rate = n / (time.perf_counter() - t)
        del it
        k = max(nw, 1)
        out.append(_emit({"bench": "loader", "geometry": g.name, "crop": list(g.crop), "augmented": augmented, "workers": nw,
                          "batch_size": batch_size, "crops_per_s": round(rate, 1), "crops_per_s_per_worker": round(rate / k, 1),
                          "read_s_per_block": round(read_s, 4), "crops_per_block": cfg.data.crops_per_block,
                          "with_reads": round(1 / (1 / rate + read_s / cfg.data.crops_per_block / k), 1), **machine()}))
    torch.set_num_threads(threads)
    for augmented, nw in itertools.product((True, False), workers if len(cases) > 1 else []):
        r = {x["geometry"]: x["with_reads"] for x in out if (x["augmented"], x["workers"]) == (augmented, nw)}
        _emit({"bench": "loader", "geometry": "mix of the config", "augmented": augmented, "workers": nw,
               "with_reads": round(_mix(cases, r), 1), **machine()})
    return out


def bench_pinned(cfg: Config, workers: list[int], seconds: float = 60.0, seed: int | None = None) -> list[dict]:
    """Crops per second of the loader that training uses, over the list in `data.shard_list`, with reads from storage.

    Every case starts at a random place of a run, so that its blocks are not in memory yet. `first_s` is the time to the first
    batch.
    """
    from torch.utils.data import DataLoader

    from .data.dataset import BatchBuffers, PinnedBatches
    from .train.loop import micro_batches
    rng, out = np.random.default_rng(seed), []
    for nw in workers:
        ds = PinnedBatches(Layout.from_config(cfg).pool, cfg.data, cfg.model.modalities, cfg.train.global_batch, 10**6,
                           start_step=int(rng.integers(5 * 10**5)), allowed_licenses=cfg.sources.allowed_licenses)
        if nw and ds.plain:  # as in training, where the images do not pass through the trainer
            ds.buffers = BatchBuffers(6, ds.batch_size, [g.crop for g in cfg.data.geometries])
        t = time.perf_counter()
        it = micro_batches(DataLoader(ds, batch_size=None, num_workers=nw, prefetch_factor=4 if nw else None,
                                      worker_init_fn=_one_thread if nw else None))
        next(it)
        first = time.perf_counter() - t
        for _ in range(8):  # those made while the first blocks were read
            next(it)
        t, n = time.perf_counter(), 0
        while time.perf_counter() - t < seconds:
            n += len(next(it)["block"])
        rate = n / (time.perf_counter() - t)
        del it
        out.append(_emit({"bench": "loader", "geometry": "pinned list", "workers": nw, "batch_size": cfg.train.global_batch,
                          "crops_per_s": round(rate, 1), "first_s": round(first, 1),
                          "crops_per_block": cfg.data.crops_per_block, **machine()}))
    return out


def _mix(geometries, rates: dict[str, float]) -> float:
    """Samples per second when the geometries come in the shares of their weights."""
    return sum(g.weight for g in geometries) / sum(g.weight / rates[g.name] for g in geometries)


class _Repeat:
    """Practically endless batches of one geometry from the same blocks, which the workers share by fork."""

    def __init__(self, crops, g, blocks: list, batch_size: int):
        self.crops, self.g, self.blocks, self.batch_size = crops, g, blocks, batch_size

    def __len__(self) -> int:
        return 2**40

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng([1, i])
        pick = rng.integers(0, len(self.blocks), self.batch_size)
        return self.crops.collate([self.crops.sample(*self.blocks[j], self.g, rng) for j in pick], self.g)


def _one_thread(_worker_id: int) -> None:
    import torch
    torch.set_num_threads(1)


# ----- model -----
def bench_model(cfg: Config, sizes: list[str], seconds: float = 10.0, max_batch: int = 4096, compiled: list[bool] | None = None,
                start_batch: int = 16, packed: bool = True) -> list[dict]:
    """Samples and tokens per second and peak memory of training steps on synthetic batches, one process.

    For each size and case the batch doubles from `start_batch` until the memory is full, `max_batch` is reached or the
    rate gains less than 3 %. The record keeps every batch size tried. The cases are the fixed shape of each geometry and,
    with `packed`, batches of mixed crop sizes with each of the two ways to run them (`model.attention`). A last record
    per size gives the rate for the mix of fixed shapes in the config: the harmonic mean of the best rates, weighted by
    the shares of the geometries. Compare `tokens_per_s` of the packed cases with that of the mix.
    """
    import torch

    from .model.build import build_model
    from .model.vit import compile_blocks
    from .model.vit import compiled as compiled_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    where = {"device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "torch": torch.__version__, **machine()}
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = cfg.train.amp == "bf16" and device.type == "cuda"
    patches = [g.patch for g in cfg.data.geometries]
    out = []
    for size, comp in itertools.product(sizes, compiled if compiled is not None else [False, True]):
        best: dict[str, dict] = {}
        model_cfg = copy.deepcopy(cfg.model)
        if size.startswith("vit_"):
            model_cfg.name, model_cfg.size, model_cfg.dim, model_cfg.depth, model_cfg.heads = "vit", size, 0, 0, 0
        elif size != "config":
            model_cfg.name, model_cfg.channels, model_cfg.blocks = size, [], []
        vit = model_cfg.name == "vit"
        ways = ("groups", "mask") if vit and not comp else ("groups",)
        for kind in ("per_shape", "shared") if packed else ("per_shape",):
            model_cfg.patch_embed = kind
            torch.manual_seed(0)
            model = build_model(model_cfg, patches).to(device)
            net = model
            if comp and vit and kind == "shared":
                compile_blocks(model)
            elif comp:
                net = compiled_model(model)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device.type == "cuda")
            for case in cfg.data.geometries if kind == "per_shape" else ways:
                name = case.name if not isinstance(case, str) else f"packed, {case}" if vit else "packed"
                if isinstance(case, str) and vit:
                    model.encoder.attention = case
                tried = []
                batch = start_batch
                while batch <= max_batch:
                    data = _synthetic(cfg, None if isinstance(case, str) else case, batch, device)
                    r = _time_steps(net, model, opt, data, device, amp, seconds)
                    tried.append(r or {"batch": batch, "error": "out of memory"})
                    if r is None or (len(tried) > 1 and r["samples_per_s"] < 1.03 * tried[-2]["samples_per_s"]):
                        break
                    batch *= 2
                best[name] = max((r for r in tried if "error" not in r), key=lambda r: r["samples_per_s"], default={})
                out.append(_emit({"bench": "model", "size": size, "compile": comp, "amp": "bf16" if amp else "none",
                                  "case": name, **({} if isinstance(case, str) else {"crop": list(case.crop)}),
                                  "encoder_params_m": round(sum(p.numel() for p in model.encoder.parameters()) / 1e6, 1),
                                  **{k: v for k, v in best[name].items() if k != "batch"}, "tried": tried, **where}))
            del net, model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if all(best[g.name] for g in cfg.data.geometries):
            mixed = _mix(cfg.data.geometries, {k: v["samples_per_s"] for k, v in best.items() if v})
            total = sum(g.weight for g in cfg.data.geometries)
            tokens = sum(g.weight * best[g.name]["tokens"] for g in cfg.data.geometries) / total
            out.append(_emit({"bench": "model", "size": size, "compile": comp, "case": "mix of the fixed shapes",
                              "samples_per_s": round(mixed, 1), "tokens": round(tokens, 1),
                              "tokens_per_s": round(mixed * tokens), "gpu_hours_for_the_run":
                              round(cfg.train.samples / mixed / 3600, 1), **where}))
    return out


def _synthetic(cfg: Config, g, batch: int, device) -> dict:
    """A batch as the loader makes it, with random intensities: one geometry, or packed crops for `g` None."""
    import torch

    from .data.augment import draw
    from .data.dataset import _Crops
    from .data.shapes import draw_shape, spread
    data = copy.deepcopy(cfg.data)
    data.batching = "fixed" if g else "packed"
    data.context_prob = 0.0
    crops = _Crops(data, cfg.model.modalities, 0, None, None)
    rng = np.random.default_rng(0)
    samples = []
    for i, k in enumerate([0] * batch if g else spread(crops.weights, batch)):
        h = g or data.geometries[k]
        voxel = [(10.0, 10.0, 10.0), (7.25, 5.128, 5.128), (5.128, 7.25, 5.128)][i % 3]
        crop, patch = (h.crop, h.patch) if g else draw_shape(h, data.template(h), voxel, data.max_tokens, rng)
        x = 100 + 1000 * torch.rand(*crop)
        samples.append((x, draw(x, "lightsheet", data.augment, rng), np.array(voxel), i % 4, i % len(crops.modalities),
                        i, patch, None))
    b = crops.collate(samples, g)

    def move(d: dict) -> dict:  # the augmentation parameters stay on the CPU, as in training
        return {k: v.to(device) if torch.is_tensor(v) and k not in ("augment", "patch") else v for k, v in d.items()}

    return {**b, "groups": [move(x) for x in b["groups"]]} if "groups" in b else move(b)


def _time_steps(net, model, opt, data: dict, device, amp: bool, seconds: float) -> dict | None:
    """Training steps for `seconds` after three warm-up steps, with the augmentation that runs on the device and its share
    of the time. None if the batch does not fit in memory."""
    import torch

    from .train.loop import inputs
    cuda = device.type == "cuda"
    batch = len(data["block"])
    try:
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        n, t = -3, time.perf_counter()
        while n < 1 or time.perf_counter() - t < seconds:
            if n == 0:
                if cuda:
                    torch.cuda.synchronize()
                t = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss, info = net(inputs(data, device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n += 1
            if cuda and n % 4 == 0:
                torch.cuda.synchronize()  # the clock must not run ahead of the device
        if cuda:
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / n
        t = time.perf_counter()
        for _ in range(5):
            inputs(data, device)
        if cuda:
            torch.cuda.synchronize()
        share = (time.perf_counter() - t) / 5 / dt
        return {"batch": batch, "samples_per_s": round(batch / dt, 1), "tokens": info["tokens"],
                "tokens_per_s": round(batch * info["tokens"] / dt), "augment_share": round(share, 3),
                **({"peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)} if cuda else {})}
    except torch.cuda.OutOfMemoryError:
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return None
