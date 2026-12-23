"""Hashes of the batches that a run gets, to compare two commits, two worker counts, or a restart.

    PYTHONPATH=<checkout>/src python batch_hashes.py PIN.json START_STEP STEPS WORKERS [cuda|cpu] [train] [validation] [key=value ...]

One line per step: step, geometry, and SHA-256 over every tensor of the batch as the model's input is made of it. A line of a run
that began at step 0 and that of one restarted before it must be equal. With `train`, the model makes a training step with each batch, and the hash is taken
afterwards. With `validation`, the hash of all validation crops is printed first and once more at the end.
"""

import hashlib
import json
import multiprocessing
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from anyzoom.config import load_config
from anyzoom.data.dataset import PinnedBatches
from anyzoom.model.build import build_model
from anyzoom.train import loop
from anyzoom.train.validate import FixedCrops


def digest(batches) -> str:
    h = hashlib.sha256()
    for batch in batches:
        for k in ("image", "augment", "spacing_um", "level", "modality", "patch", "block"):
            h.update(batch[k].cpu().contiguous().numpy().tobytes())
        h.update(repr(batch.get("of")).encode())
    return h.hexdigest()[:20]


def main() -> None:
    pin, start, steps, workers = sys.argv[1], *map(int, sys.argv[2:5])
    words = sys.argv[5:]
    device = torch.device("cpu" if "cpu" in words else "cuda")
    here = Path(__file__).resolve().parents[2] / "configs"
    cfg = load_config([str(here / "pilot.yaml"), str(here / "pilot1_vits_mae_stable.yaml")], [f"data.shard_list={pin}", *[w for w in words if "=" in w]])
    ds = PinnedBatches(Path(pin).parents[1], cfg.data, cfg.model.modalities, cfg.train.global_batch, start + steps,
                       start_step=start, allowed_licenses=cfg.sources.allowed_licenses)
    it = loop.Batches(ds, workers, device) if hasattr(loop, "Batches") else loop.micro_batches(
        DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda", prefetch_factor=4))
    model = opt = fixed = None
    if "train" in words:
        torch.manual_seed(0)
        model = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill, cfg.student).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if "validation" in words:
        fixed = FixedCrops(Path(pin).parents[1], json.loads(Path(pin).read_text())["validation"], cfg.data, cfg.model.modalities,
                           cfg.model.markers, cfg.sources.allowed_licenses)
        print("validation", len(fixed.crops), digest(b for _, b in fixed.batches), flush=True)
    for step in range(start, start + steps):
        batch = next(it)
        if model:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss, _ = model(loop.inputs(batch, device))
            loss.backward()
            opt.step()
        print(step, batch["geometry"], digest([batch]), flush=True)
    if fixed:
        print("validation", len(fixed.crops), digest(b for _, b in fixed.batches), flush=True)
    for w in multiprocessing.active_children():  # a worker that lives on would keep the memory of the GPU
        w.kill()
    os._exit(0)


if __name__ == "__main__":
    main()
