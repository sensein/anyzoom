"""Loss and gradients with and without torch.compile, on the same weights, batches and masks (issue 112). One GPU.

    python compile_check.py PIN.json [steps=6] [key=value ...]

Every line is one step: the losses, and the relative difference of the gradients between compiled and not compiled, and between
two passes that are not compiled, which shows what rounding alone does. Training goes on with the gradients of the compiled pass.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
from pathlib import Path

import torch

from anyzoom.config import load_config
from anyzoom.data.dataset import PinnedBatches
from anyzoom.model.build import build_model
from anyzoom.train import loop


def main() -> None:
    torch._inductor.config.fallback_random = True  # the same masks as without compiling
    args = [a for a in sys.argv[2:] if "=" not in a]
    here = Path(__file__).resolve().parents[2] / "configs"
    cfg = load_config([str(here / "pilot.yaml"), str(here / "pilot1_vits_mae_stable.yaml")],
                      [f"data.shard_list={sys.argv[1]}", *[a for a in sys.argv[2:] if "=" in a]])
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    model = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill, cfg.student).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), fused=True)
    net = torch.compile(model, dynamic=True)
    ds = PinnedBatches(Path(sys.argv[1]).parents[1], cfg.data, cfg.model.modalities, cfg.train.global_batch, 10**6,
                       allowed_licenses=cfg.sources.allowed_licenses)
    batches, seen, worst = loop.Batches(ds, 12, device), set(), 0.0

    def once(f, batch, amp: bool):
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(7)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, _ = f(loop.inputs(batch, device))
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten().float() for p in model.parameters() if p.grad is not None])
    for step in range(int((args + ["6"])[0])):
        batch = next(batches)
        seen.add(batch["geometry"])
        for amp in (False, True):
            (a, x), (b, y), (c, z) = once(model, batch, amp), once(model, batch, amp), once(net, batch, amp)
            row = {"step": step, "geometry": batch["geometry"], "bfloat16": amp, "loss": a, "loss_compiled": c,
                   "loss_again": b, "grad_norm": x.norm().item(), "grad_difference": ((x - z).norm() / x.norm()).item(),
                   "grad_difference_again": ((x - y).norm() / x.norm()).item(), "finite": bool(torch.isfinite(z).all())}
            worst = max(worst, row["grad_difference"])
            print(json.dumps(row), flush=True)
        opt.step()
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__, "geometries": sorted(seen),
                      "worst_grad_difference": worst}), flush=True)
    for w in multiprocessing.active_children():  # a worker that lives on would keep the memory of the GPU
        w.kill()
    os._exit(0)


if __name__ == "__main__":
    main()
