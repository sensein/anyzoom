"""Hashes of the batches that a run gets, to compare two commits, two worker counts, or a restart.

    PYTHONPATH=<checkout>/src python batch_hashes.py PIN.json START_STEP STEPS WORKERS [cuda|cpu]

One line per step: step, geometry, and SHA-256 over every tensor of the batch as the model's input is made of it. A line of a run
that began at step 0 and that of one restarted before it must be equal.
"""

import hashlib
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from anyzoom.config import load_config
from anyzoom.data.dataset import PinnedBatches
from anyzoom.train import loop


def main() -> None:
    pin, start, steps, workers = sys.argv[1], *map(int, sys.argv[2:5])
    device = torch.device((sys.argv[5:] + ["cuda"])[0])
    here = Path(__file__).resolve().parents[2] / "configs"
    cfg = load_config([str(here / "pilot.yaml"), str(here / "pilot1_vits_mae_stable.yaml")], [f"data.shard_list={pin}"])
    ds = PinnedBatches(Path(pin).parents[1], cfg.data, cfg.model.modalities, cfg.train.global_batch, start + steps,
                       start_step=start, allowed_licenses=cfg.sources.allowed_licenses)
    it = loop.Batches(ds, workers, device) if hasattr(loop, "Batches") else loop.micro_batches(
        DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda", prefetch_factor=4))
    for step in range(start, start + steps):
        batch, h = next(it), hashlib.sha256()
        for k in ("image", "augment", "spacing_um", "level", "modality", "patch", "block"):
            h.update(batch[k].cpu().contiguous().numpy().tobytes())
        h.update(repr(batch["of"]).encode())
        print(step, batch["geometry"], h.hexdigest()[:20], flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
