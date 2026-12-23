"""Speed of training steps with the real loader, model and optimizer, without a run directory or checkpoints. One GPU.

    python step_probe.py PIN.json [workers=20] [seconds=120] [start_step] [key=value ...]

Uses the loader and `inputs` of the trainer of whatever commit is on PYTHONPATH. Prints samples/s, the share of time spent
waiting for `next(batch)`, the share of a step in which the GPU has work, what nvidia-smi reports, and process memory.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from anyzoom.config import load_config
from anyzoom.data.dataset import PinnedBatches
from anyzoom.model.build import build_model
from anyzoom.model.vit import compile_blocks
from anyzoom.train import loop


def memory() -> dict[str, float]:
    """GB of this process and its children: private and shared (each shared page counted once per process that maps it)."""
    me, out = os.getpid(), {"private": 0.0, "shared": 0.0, "main": 0.0}
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if int(d.name) != me and int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]) != me:
                continue
            s = {k: int(v.split()[0]) / 1e6 for k, _, v in (x.partition(":") for x in (d / "smaps_rollup").read_text().splitlines()[1:])}
        except (OSError, ValueError, IndexError):
            continue
        private = s["Private_Clean"] + s["Private_Dirty"]
        out["private"] += private
        out["shared"] += s["Pss"] - private
        out["main"] += private if int(d.name) == me else 0
    return {k: round(v, 1) for k, v in out.items()}


class Smi(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.seen, self.on = [], False

    def run(self) -> None:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        with subprocess.Popen(["nvidia-smi", f"--id={gpu}", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
                              stdout=subprocess.PIPE, text=True) as p:
            for line in p.stdout:
                if self.on and line.strip().isdigit():
                    self.seen.append(int(line))


def main() -> None:
    args = [a for a in sys.argv[2:] if "=" not in a]
    pin, workers, seconds = sys.argv[1], int((args + ["20"])[0]), float((args[1:] + ["120"])[0])
    start = int(args[2]) if len(args) > 2 else int(np.random.default_rng().integers(5 * 10**5))
    here = Path(__file__).resolve().parents[2] / "configs"
    cfg = load_config([str(here / "pilot.yaml"), str(here / "pilot1_vits_mae_stable.yaml")],
                      [f"data.shard_list={pin}", *[a for a in sys.argv[2:] if "=" in a]])
    device, n = torch.device("cuda"), cfg.train.global_batch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    model = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill, cfg.student).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.95), fused=True)
    net = torch.compile(model, dynamic=True) if cfg.data.batching == "fixed" else model
    if net is model:
        compile_blocks(model)
    ds = PinnedBatches(Path(pin).parents[1], cfg.data, cfg.model.modalities, n, 10**6, start_step=start,
                       allowed_licenses=cfg.sources.allowed_licenses)
    it = loop.Batches(ds, workers, device) if hasattr(loop, "Batches") else loop.micro_batches(DataLoader(
        ds, batch_size=None, num_workers=workers, pin_memory=True, persistent_workers=True, prefetch_factor=4))
    smi = Smi()
    smi.start()

    def step(batch) -> None:
        opt.zero_grad(set_to_none=True)
        groups = loop.inputs(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = net(groups)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    def measure(seconds: float, batches) -> dict:
        torch.cuda.synchronize()
        smi.seen, smi.on, k, wait, t0 = [], True, 0, 0.0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            t = time.perf_counter()
            batch = next(batches)
            wait += time.perf_counter() - t
            step(batch)
            k += 1
        torch.cuda.synchronize()
        dt, smi.on = time.perf_counter() - t0, False
        return {"samples_per_s": round(k * n / dt, 1), "data_wait": round(wait / dt, 3),
                "nvidia_smi": round(float(np.mean(smi.seen or [0])), 1), "memory_gb": memory()}

    held = {}  # one batch of each geometry stays on the GPU, for the speed without a loader
    t = time.perf_counter()
    for i in range(150):
        batch = next(it)
        if i == 0:
            first = time.perf_counter() - t
        step(batch)
        if len(held) < 3:
            held.setdefault(batch["geometry"], {k: v.to(device) if torch.is_tensor(v) and k not in ("augment", "patch", "block") else v
                                                for k, v in batch.items()})
    order = [ds.data.geometries[int(g)].name for g in ds.schedule[start:start + 1000]]
    record = {"device": torch.cuda.get_device_name(), "cpus": len(os.sched_getaffinity(0)), "workers": workers, "start_step": start,
              "first_batch_s": round(first, 1),
              "no_loader": measure(20, iter([held.get(g, batch) for g in order] * 100))}
    for _ in range(40):  # what was queued meanwhile
        step(next(it))
    record["with_loader"] = [measure(seconds / 2, it) for _ in range(2)]
    record["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    print(json.dumps(record), flush=True)
    for w in multiprocessing.active_children():  # a worker that lives on would keep the memory of the GPU
        w.kill()
    os._exit(0)


if __name__ == "__main__":
    main()
