"""Checkpoints of a run, as one file from rank 0 or as a directory that all processes write (`train.ckpt_format`).

A directory (`torch.distributed.checkpoint`) divides the tensors over the processes, which shortens the pause for large models.
Both hold the same, can be read by any number of processes, and get their final name only when they are complete.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def checkpoints(rd: Path) -> list[Path]:
    """Complete checkpoints of a run, oldest first."""
    return sorted(p for p in (rd / "checkpoints").glob("ckpt-*") if p.suffix in (".pt", ".dcp"))


def remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _parallel() -> bool:
    return dist.is_available() and dist.is_initialized()


def _tensors(model: torch.nn.Module, opt: torch.optim.Optimizer, state: dict) -> dict[str, torch.Tensor]:
    """All tensors under flat names; those of the optimizer by the number of the parameter."""
    out = {f"model/{k}": v for k, v in model.state_dict().items()}
    return {**out, **{f"opt/{i}/{k}": v for i, s in state.items() for k, v in s.items()}}


def save(rd: Path, step: int, model: torch.nn.Module, opt: torch.optim.Optimizer, extra: dict, sharded: bool = False) -> None:
    """Call it on every process with `sharded`, and on rank 0 otherwise. `extra` is taken from rank 0."""
    name = rd / "checkpoints" / f"ckpt-{step:08d}"
    if not sharded:
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), **extra}, name.with_suffix(".pt"))
        return
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
    path, tmp = name.with_suffix(".dcp"), name.with_suffix(".tmp")
    main = not _parallel() or dist.get_rank() == 0
    if main and tmp.exists():
        shutil.rmtree(tmp)
    if _parallel():
        dist.barrier()
    od = opt.state_dict()
    dcp.save(_tensors(model, opt, od["state"]), checkpoint_id=tmp, no_dist=not _parallel(),
             planner=DefaultSavePlanner(dedup_save_to_lowest_rank=False))  # replicated tensors are divided evenly
    if main:
        extra = {**extra, "param_groups": od["param_groups"], "opt_state": {i: list(s) for i, s in od["state"].items()}}
        atomic_save(extra, tmp / "extra.pt")
        if path.exists():
            shutil.rmtree(path)
        os.replace(tmp, path)
    if _parallel():
        dist.barrier()


def _load(path: Path, model: torch.nn.Module, opt: torch.optim.Optimizer) -> dict:
    if path.suffix == ".pt":
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state.pop("model"))
        opt.load_state_dict(state.pop("opt"))
        return state
    import torch.distributed.checkpoint as dcp
    extra = torch.load(path / "extra.pt", map_location="cpu", weights_only=False)
    params = [p for g in opt.param_groups for p in g["params"]]
    state = {i: {k: torch.zeros(()) if k == "step" else torch.zeros_like(params[i]) for k in names}
             for i, names in extra.pop("opt_state").items()}
    tensors = _tensors(model, opt, state)
    dcp.load(tensors, checkpoint_id=path, no_dist=not _parallel())  # into the tensors of the model and of `state`
    model.load_state_dict({k.removeprefix("model/"): v for k, v in tensors.items() if k.startswith("model/")})
    opt.load_state_dict({"state": state, "param_groups": extra.pop("param_groups")})
    return extra


def load_model(path: Path, model: torch.nn.Module) -> int:
    """The weights of a checkpoint without the optimizer, on one process. Returns the step."""
    if path.suffix == ".pt":
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        return state["step"]
    import torch.distributed.checkpoint as dcp
    tensors = {f"model/{k}": v for k, v in model.state_dict().items()}
    dcp.load(tensors, checkpoint_id=path, no_dist=True)
    model.load_state_dict({k.removeprefix("model/"): v for k, v in tensors.items()})
    return torch.load(path / "extra.pt", map_location="cpu", weights_only=False)["step"]


def load_latest(rd: Path, model: torch.nn.Module, opt: torch.optim.Optimizer, log) -> dict | None:
    """Continue from the newest checkpoint that can be read. Returns what was saved as `extra`."""
    from torch.distributed.checkpoint.api import CheckpointException  # not an Exception
    for path in reversed(checkpoints(rd)):
        try:
            return _load(path, model, opt)
        except (Exception, CheckpointException) as exc:
            log(f"checkpoint {path.name} unreadable ({exc!r}); trying the previous one")
    return None
