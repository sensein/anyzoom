"""Loader of a run over a pinned list, the same call at any commit (PYTHONPATH=<checkout>/src), to compare two commits.

  bench: crops per second of the loader that training uses (PinnedBatches, real reads from storage, a random start step
         per case so the blocks are not in memory), with the peak process memory and the file cache gained, from the cgroup.
  hash:  SHA-256 of the first three batches from step 1000 (every tensor and field) and the config hash. Equal hashes at two
         commits mean the same samples. (Hashes can differ between node types, for example by AVX-512 rounding.)

usage:  python scripts/orcd_tools/loader_bench_commit.py bench|hash PIN WORKERS SECONDS     run from the repository root
Use loader_bench_commits.sbatch to run both commits, new and old, twice, in one job."""
import hashlib, json, os, sys, threading, time
import numpy as np, torch
from torch.utils.data import DataLoader
from anyzoom.config import load_config
from anyzoom.storage import Layout
from anyzoom.data.dataset import PinnedBatches
from anyzoom.train.loop import micro_batches

mode, pin, nw, seconds = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
cfg = load_config(["configs/pilot.yaml", "configs/pilot1_vits_mae.yaml"], [f"data.shard_list={pin}"])  # as run 1a
CG = "/sys/fs/cgroup/memory" + [l for l in open("/proc/self/cgroup") if ":memory:" in l][0].strip().split(":")[2]

def mem():
    d = dict(l.split() for l in open(CG + "/memory.stat"))
    return int(d["total_rss"]) / 2**30, int(d["total_cache"]) / 2**30

def mk(start):
    return PinnedBatches(Layout.from_config(cfg).pool, cfg.data, cfg.model.modalities, cfg.train.global_batch, 10**6,
                         start_step=start, allowed_licenses=cfg.sources.allowed_licenses)

def digest(o, h):
    if isinstance(o, torch.Tensor): h.update(str((o.dtype, tuple(o.shape))).encode()); h.update(o.contiguous().numpy().tobytes())
    elif isinstance(o, dict):
        for k in sorted(o): h.update(str(k).encode()); digest(o[k], h)
    elif isinstance(o, (list, tuple)):
        for v in o: digest(v, h)
    else: h.update(repr(o).encode())

if mode == "hash":
    ds = mk(1000)
    it = micro_batches(DataLoader(ds, batch_size=None, num_workers=nw, prefetch_factor=2))
    hs, n = [], 0
    for _ in range(3):
        b = next(it); h = hashlib.sha256(); digest(b, h); hs.append(h.hexdigest()[:16]); n += len(b["block"])
    print(json.dumps({"config_hash": cfg.hash(), "samples": n, "batch_hashes": hs}))
else:
    rng = np.random.default_rng(int(os.environ.get("SEED", "1")))
    start = int(rng.integers(5 * 10**5)); rss0, c0 = mem()
    ds = mk(start); t = time.perf_counter()
    it = micro_batches(DataLoader(ds, batch_size=None, num_workers=nw, prefetch_factor=4, pin_memory=False))
    next(it); first = time.perf_counter() - t
    for _ in range(8): next(it)
    peak = [0, 0]; stop = False
    def watch():
        while not stop:
            r, c = mem(); peak[0] = max(peak[0], r); peak[1] = max(peak[1], c); time.sleep(2)
    th = threading.Thread(target=watch, daemon=True); th.start()
    t, n = time.perf_counter(), 0
    while time.perf_counter() - t < seconds: n += len(next(it)["block"])
    rate = n / (time.perf_counter() - t); stop = True
    print(json.dumps({"crops_per_s": round(rate, 1), "first_s": round(first, 1), "start_step": start, "workers": nw,
                      "rss_peak_gb": round(peak[0], 1), "cache_gain_gb": round(peak[1] - c0, 1), "rss_start_gb": round(rss0, 1),
                      "cpus": len(os.sched_getaffinity(0))}))
