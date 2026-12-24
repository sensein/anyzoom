"""MAE pretraining loop: single GPU or DDP (torchrun), restart-safe on preemptible partitions.

Follows allineate's training conventions (train/README.md there):

* The run directory is `run.root/run.name-<hash[:10]>` (or `run.id`), with the hash of the config and the pinned shard
  list; resubmitting a config resumes it, and a finished run (DONE.json) exits at once. On every start `run.json` must
  match both.
* The config gives the run length and the batch in samples over all GPUs. The share per GPU and the number of
  accumulated passes follow from the number of GPUs and `train.max_batch_per_gpu`, so a job can resume on any GPU count
  that divides the global batch.
* With a pinned shard list the data depend on the seed and the sample index only (data/dataset.py), and the masks on the
  seed, the step and the split over GPUs, so an interrupted run repeats an uninterrupted one on the same hardware.
* Checkpoints every `ckpt_every_s` seconds, fsynced then renamed; `keep_ckpts` kept, and further ones every `keep_every`
  samples; an unreadable newest checkpoint falls back to the previous one. Preemption on mit_preemptable is a hard kill,
  so this interval bounds the loss.
* A STOP file in the run directory (touched by the batch script on the time-limit signal) makes the trainer
  checkpoint at the next step and exit with code 3, and the script requeues the job.
* Checkpoints and logs are checked against `storage.runs_reserve_bytes`, part of the 2 TB budget.
* A step whose gradient is not finite changes no weights (guard.py). It still counts as a step: the learning rate, the momentum of
  a teacher and the data go on as if it had been taken. `skipped.jsonl` names the blocks of its batch. Too many such steps stop
  the run with `ABORTED.json`.
"""

from __future__ import annotations

import contextlib
import datetime
import functools
import hashlib
import json
import math
import os
import platform
import queue
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ..config import Config, expand_env, load_config, resolve_path
from ..data import fast
from ..data.augment import raw as intensities
from ..data.augment import render
from ..data.dataset import BatchBuffers, PinnedBatches, PoolBatches, ReuseCounter, wait_for_pool
from ..heldout import HeldOut
from ..init import initialize
from ..model.build import build_model
from ..model.vit import ViTEncoder, check_rope, compile_blocks, compiled, patchify, recompute_blocks
from ..pool.pins import file_sha256
from ..pool.shards import pool_digest, record_usage
from ..sources import heights
from ..storage import Layout, reserve_bytes
from ..validation import sha256 as validation_sha256
from . import checkpoint
from .card import model_card
from .guard import StepGuard
from .validate import FixedCrops

EXIT_REQUEUE = 3
EXIT_NO_POOL = 4  # the pool stayed below data.min_pool_shards for data.pool_wait_s; no requeue, the GPU would only idle


def pool_ready(pool_root, min_shards: int, timeout_s: float, ddp: bool, is_main: bool, log=print,
               wait=wait_for_pool) -> bool:
    """Rank 0 waits for the pool and broadcasts the result, so that all ranks continue or all give up (a rank that
    timed out alone would leave the others hanging in their first collective call). The broadcast uses a gloo
    group whose timeout exceeds the wait, because the default group's 10 minute timeout is shorter than 900 s."""
    ok = 1
    if not ddp or is_main:
        try:
            wait(pool_root, min_shards, timeout_s=timeout_s, log=log)
        except TimeoutError as exc:
            log(str(exc))
            ok = 0
    if ddp:
        group = dist.new_group(backend="gloo", timeout=datetime.timedelta(seconds=timeout_s + 600))
        flag = torch.tensor([ok])
        dist.broadcast(flag, src=0, group=group)
        ok = int(flag.item())
    return bool(ok)


def run_dir(cfg: Config) -> Path:
    ident = cfg.hash()
    if cfg.data.shard_list:  # the same config on another shard list is another run
        ident = hashlib.sha256((ident + file_sha256(resolve_path(cfg.data.shard_list))).encode()).hexdigest()
    if cfg.data.even_light:
        ident = hashlib.sha256((ident + file_sha256(resolve_path(cfg.data.even_light))).encode()).hexdigest()
    if cfg.data.voxel_heights:
        ident = hashlib.sha256((ident + heights.sha256(cfg.data.voxel_heights)).encode()).hexdigest()
    suffix = cfg.run.id or ident[:10]
    return resolve_path(cfg.run.root) / f"{cfg.run.name}-{suffix}"


def git_commit() -> dict:
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(here), "status", "--porcelain"], capture_output=True, text=True,
                                    timeout=10).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": "", "dirty": None}


def lr_at(samples: int, cfg: Config, base_lr: float) -> float:
    """Learning rate after `samples` training samples: linear warmup, then a cosine to zero."""
    t = cfg.train
    if samples < t.warmup_samples:
        return base_lr * (samples + t.global_batch) / (t.warmup_samples + t.global_batch)
    progress = (samples - t.warmup_samples) / max(1, t.samples - t.warmup_samples)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def passes(step: int, global_batch: int, every: int) -> bool:
    """Whether step number `step` reaches a multiple of `every` samples. Never with `every` 0."""
    return every > 0 and step * global_batch // every > (step - 1) * global_batch // every


def sizes(model: torch.nn.Module, groups: list[dict]) -> dict[str, float]:
    """For the log, before the gradients are clipped: how large the modulation is for the samples of this pass
    (`ViTEncoder.modulation_sizes`) and the gradient norm of parts of the encoder. Copied from the device once."""
    enc = model.encoder
    out = enc.modulation_sizes(groups) if isinstance(enc, ViTEncoder) and enc.conditioning else {}
    blocks = getattr(enc, "blocks", None)
    parts = {k: getattr(enc, k, None) for k in ("ada", "cond", "embed")} | {"block0": blocks[0] if blocks else None}
    for k, part in parts.items():
        grads = [p.grad for p in part.parameters() if p.grad is not None] if part is not None else []
        if grads:
            out[f"grad_norm_{k}"] = torch.nn.utils.get_total_norm(grads)
    return dict(zip(out, torch.stack([v.float() for v in out.values()]).tolist())) if out else {}


class GradAlarm:
    """Reports a gradient norm above 10 times its median in 3 logged steps in a row, for as long as it stays there. The median
    is that of the last 200 values that were not above this limit, so a build-up does not raise it."""

    TIMES, ROWS, LEAST = 10, 3, 10

    def __init__(self):
        self.usual: deque = deque(maxlen=200)
        self.high = 0  # logged steps above the limit until now

    def __call__(self, grad_norm: float) -> bool:
        if len(self.usual) >= self.LEAST and not grad_norm <= self.TIMES * statistics.median(self.usual):  # also not a number
            self.high += 1
        else:
            self.high = 0
            if math.isfinite(grad_norm):
                self.usual.append(grad_norm)
        return self.high >= self.ROWS

    def replay(self, log: Path, step: int, after: int) -> None:
        """Continue after a restart from the rows of `metrics.jsonl` up to `step`, from `after` samples on."""
        for line in log.read_text().splitlines() if log.exists() else []:
            try:
                r = json.loads(line)
            except ValueError:  # cut off when the job was killed
                continue
            if r["step"] <= step and r["samples"] > after:
                self(r["grad_norm"])


def micro_batches(loader: DataLoader, parts_of=None):
    """One batch per forward pass. Workers of a `PinnedBatches` loader each send a part of it, in worker order. `parts_of`: an
    iterator over the loader that exists already."""
    source = loader if parts_of is None else parts_of
    if not isinstance(loader.dataset, PinnedBatches):
        yield from source
        return
    n, parts = max(1, loader.num_workers), []
    for part in source:
        parts.append(part)
        if len(parts) == n:
            yield PinnedBatches.join(parts)
            parts = []


class Batches:
    """The batches of a run, with their images on `device`, made ahead of time by the loader's workers and copied by a thread.

    With a pinned list of plain blocks the workers write into `BatchBuffers`, which the GPU reads directly (page-locked memory).
    A worker begins batch n + PREFETCH when the thread has taken its part of batch n, and the thread takes no part of batch n + 1
    before batch n is on the GPU. So PREFETCH + 1 buffers are enough; one more is kept in reserve.
    Other batches (packed, with contexts or several channels) come through ordinary memory, so their copy is slower, but it too is
    made ahead of time.
    """
    PREFETCH, READY = 4, 2  # batches ahead of the thread for each worker, and batches waiting on the device

    def __init__(self, ds, workers: int, device: torch.device):
        self.ds, self.device, self.registered = ds, device, False
        if workers and getattr(ds, "plain", False) and device.type == "cuda":
            ds.buffers = BatchBuffers(self.PREFETCH + 2, ds.batch_size, [g.crop for g in ds.data.geometries])
        self.loader = DataLoader(ds, batch_size=None, num_workers=workers, persistent_workers=workers > 0,
                                 prefetch_factor=self.PREFETCH if workers else None,
                                 worker_init_fn=functools.partial(fast.start_worker, fast.choose("")))
        # the workers start here and not in the thread, because only the main thread notices when one of them dies
        self.batches = micro_batches(self.loader, iter(self.loader))
        self.thread = None
        if device.type == "cuda" and workers:
            self.stop, self.ready = threading.Event(), queue.Queue(self.READY)
            self.thread = threading.Thread(target=self._run, name="batches", daemon=True)
            self.thread.start()

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        if self.thread is None:
            return next(self.batches)
        batch = self.ready.get()
        if isinstance(batch, BaseException):
            self.ready.put(batch)  # for a further call
            raise batch
        return batch

    def _run(self) -> None:
        try:
            stream, main = torch.cuda.Stream(self.device), torch.cuda.default_stream(self.device)

            def moved(x: dict) -> dict:
                out = {k: moved(v) if isinstance(v, dict) else [moved(c) if isinstance(c, dict) else c for c in v]
                       if k in ("groups", "channels") else v for k, v in x.items()}
                if "image" in x:
                    out["image"] = x["image"].to(self.device, non_blocking=True)
                    out["image"].record_stream(main)
                return out

            for batch in self.batches:
                if "batch" in batch:
                    self._register()  # after the workers have started
                    crop = self.ds.geom[batch["geometry"]].crop
                    batch["image"] = self.ds.buffers.images(batch.pop("batch"), crop)[:, None]
                with torch.cuda.stream(stream):
                    batch = moved(batch)
                stream.synchronize()  # the buffer is free from here on
                if not self._put(batch):
                    return
            self._put(StopIteration())
        except BaseException as exc:  # noqa: BLE001  # raised again in the trainer
            self._put(exc)

    def _put(self, item) -> bool:
        while not self.stop.is_set():
            with contextlib.suppress(queue.Full):
                self.ready.put(item, timeout=0.5)
                return True
        return False

    def _register(self) -> None:
        if not self.registered:
            v = self.ds.buffers.values
            code = int(torch.cuda.cudart().cudaHostRegister(v.data_ptr(), v.nbytes, 0))
            if code:
                print(f"WARNING: batch buffers are not page-locked (cudaHostRegister: {code}); the copy to the GPU is slower")
            self.registered = True

    def close(self) -> None:
        """Stop the thread, before the process ends or the loader is dropped."""
        if self.thread is not None:
            self.stop.set()
            self.thread.join(60)


class LossBy:
    """Mean training loss for each dataset, level and geometry, from the losses of single samples of this process."""

    KEYS = ("dataset", "level", "geometry")

    def __init__(self):
        self.names, self.losses, self.counted = [], [], []

    def add(self, batch: dict, each: list) -> None:
        for g, (loss, ok) in zip(batch.get("groups", [batch]), each):
            if "of" in g:
                self.names += g["of"]
                self.losses.append(loss)
                self.counted.append(ok)

    def summary(self) -> dict:
        """key -> name -> [mean loss, number of samples] since the last call."""
        if not self.names:
            return {}
        loss, ok = torch.cat(self.losses).float().cpu().numpy(), torch.cat(self.counted).cpu().numpy()
        out = {}
        for key, names in zip(self.KEYS, zip(*self.names)):
            names = np.array([str(n) for n in names])
            out[f"loss_by_{key}"] = {str(n): [round(float(loss[at].mean()), 5), int(at.sum())]
                                     for n in np.unique(names) for at in [(names == n) & ok] if at.any()}
        self.__init__()
        return out


def teacher_record(file: Path) -> dict:
    """What a run keeps of its teacher: its file and what that was made of, because the student inherits it."""
    known = json.loads((file.parent / "run.json").read_text()) if (file.parent / "run.json").is_file() else {}
    return {"run": file.parent.name, "file": file.name, "sha256": file_sha256(file),
            **{k: known[k] for k in ("commit", "config_hash", "data", "init", "teacher") if k in known}}


def inputs(batch: dict, device) -> list[dict]:
    """The model's input for a batch: its groups of equal shape on `device`, rendered (data/augment.py)."""
    def one(g: dict) -> dict:
        raw = intensities(g["image"][:, 0].to(device, non_blocking=True), g["augment"])
        patch = g["patch"].tolist()
        out = {"image": render(raw, g["augment"])[:, None], "has_data": patchify((raw > 0)[:, None], patch)[0].any(-1),
               "patch": patch}
        if "augment_local" in g:
            out["image_local"] = render(raw, g["augment_local"])[:, None]
        for k in ("spacing_um", "level", "modality", "offset_um"):
            if k in g:
                out[k] = g[k].to(device, non_blocking=True)
        if "marker" in g:
            out["marker"] = g["marker"].to(device, non_blocking=True)
        if "channels" in g:
            out["channels"] = [one({**c, "patch": g["patch"]}) for c in g["channels"]]
        return {**out, "context": one(g["context"])} if "context" in g else out

    return [one(g) for g in batch.get("groups", [batch])]


def cpu_type() -> str:
    """Model of the processor and the instructions that PyTorch uses on it."""
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.exists() else []
    model = next((x.partition(":")[2].strip() for x in lines if x.startswith("model name")), platform.machine())
    return f"{model}, {torch.backends.cpu.get_cpu_capability()}"


def main(config: str | list, overrides: list[str], print_run_dir: bool = False, print_config: bool = False) -> int:
    cfg = load_config(config, overrides)
    rd = run_dir(cfg)
    if print_run_dir:
        print(rd)
        return 0
    if print_config:
        print(json.dumps({"hash": cfg.hash(), "steps": cfg.train.steps, "config": cfg.to_dict()}, indent=1))
        return 0

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    micro, accumulate = cfg.train.split(world)
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    is_main = rank == 0

    def log(msg: str) -> None:
        if is_main:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    lay = Layout.from_config(cfg)
    global_batch, n_steps = cfg.train.global_batch, cfg.train.steps
    pinned = resolve_path(cfg.data.shard_list) if cfg.data.shard_list else None
    if pinned:
        cfg.data.shard_list = str(pinned)
    identity = {"config_hash": cfg.hash(), "shard_list_sha256": file_sha256(pinned) if pinned else ""}
    if cfg.data.even_light:
        if not pinned:
            raise SystemExit("data.even_light needs data.shard_list: the file is made for the slabs of a pinned list")
        identity["even_light_sha256"] = file_sha256(resolve_path(cfg.data.even_light))
    identity["loader_code"] = fast.choose(cfg.data.loader_code)  # the two differ in the rounding of a crop
    if cfg.data.voxel_heights:
        identity["voxel_heights_sha256"] = heights.sha256(cfg.data.voxel_heights)
    if is_main:
        (rd / "checkpoints").mkdir(parents=True, exist_ok=True)
        (rd / "REQUEUE").unlink(missing_ok=True)
        (rd / "ABORTED.json").unlink(missing_ok=True)
        if (rd / "DONE.json").exists():
            log(f"{rd} is finished; nothing to do")
            return 0
        rj = rd / "run.json"
        if rj.exists():
            old = json.loads(rj.read_text())
            old.setdefault("loader_code", "torch")  # runs from before there was compiled code
            for k, v in identity.items():
                if old.get(k) != v:
                    hint = " (set data.loader_code)" if k == "loader_code" else ""
                    raise SystemExit(f"{rd}: {k} {old.get(k)} differs from this run's {v}{hint}; choose a new run.id")
        (rd / "config.yaml").write_text(json.dumps(cfg.to_dict(), indent=1))
    if ddp:
        dist.barrier()
        if (rd / "DONE.json").exists():
            return 0

    torch.manual_seed(cfg.train.seed)
    patches = [g.patch for g in cfg.data.geometries]
    model = build_model(cfg.model, patches, cfg.distill, cfg.student).to(device)
    encoder = model.encoder
    if cfg.model.name == "vit":
        for problem in check_rope(encoder.rope, cfg.data.geometries, cfg.model.rope_voxel_um, cfg.pool.max_level_voxel_um):
            log(f"WARNING: rotary position range: {problem}")
    started_from = initialize(encoder, cfg.model.init, expand_env(cfg.model.init_file), log) if cfg.model.init else None
    if started_from and cfg.distill.on:
        model.restart_teacher()
    n_params = sum(p.numel() for p in encoder.parameters())
    base_lr = cfg.train.lr * global_batch / 256
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    def decays(name: str, p: torch.Tensor) -> bool:  # not biases, norms, and the embeddings of instruments and markers
        return p.ndim >= 2 and "encoder.cond.modality" not in name and "marker.weight" not in name
    decay = [p for n, p in trained if decays(n, p)]
    no_decay = [p for n, p in trained if not decays(n, p)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.train.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=base_lr, betas=(0.9, 0.95),
                            fused=device.type == "cuda")
    step = 0
    reuse = ReuseCounter()  # of this process; workers of other processes read other shards
    guard = StepGuard()
    state = checkpoint.load_latest(rd, model, opt, log)
    if state is not None:
        step = state["step"]
        if "reuse" in state:
            reuse.load_state_dict(state["reuse"])
        if "guard" in state:
            guard.load_state_dict(state["guard"])
        log(f"resumed from step {step}")
    # a step does not use every parameter, for example the embedding and prediction layers of other patch shapes
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None,
                                                    find_unused_parameters=True) if ddp else model
    if cfg.train.recompute:
        recompute_blocks(model)
    if cfg.train.compile:
        if cfg.student.teacher:
            compile_blocks(model)
            compile_blocks(model.teacher)
        elif cfg.model.name in ("vit", "primus_m") and (
                cfg.data.batching == "packed" or cfg.data.context_prob or cfg.distill.on):
            compile_blocks(model)  # several token counts per batch
        else:
            net = compiled(net)

    heldout = HeldOut.load()
    if is_main:
        record = {**identity, **git_commit(), "encoder_params": n_params, "world_size": world,
                  "samples": cfg.train.samples, "global_batch": global_batch, "batch_per_gpu": micro,
                  "accumulate": accumulate, "sampling": "reproducible from the seed and the shard list" if pinned else
                  "not reproducible: depends on which shards the pool held", "pool_at_start": pool_digest(lay.pool),
                  "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
                  "restart": os.environ.get("SLURM_RESTART_COUNT", "0"), "resumed_step": step,
                  "torch": torch.__version__, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  "cpu": cpu_type(),  # batches are the same on one CPU type; others interpolate a little differently
                  "pool": str(lay.pool), "allowed_data_licenses": cfg.sources.allowed_licenses,
                  "heldout_sha256": heldout.sha256, "validation_sha256": validation_sha256(), "init": started_from,
                  "stability": cfg.stability()}
        if cfg.student.teacher:
            record["teacher"] = teacher_record(Path(expand_env(cfg.student.teacher)))
        (rd / "run.json").write_text(json.dumps(record, indent=1))
        with open(rd / "starts.jsonl", "a") as f:
            f.write(json.dumps({**record, "time": time.time()}) + "\n")
        log(f"run {rd}; encoder {n_params / 1e6:.1f} M parameters; global batch {global_batch} = "
            f"{world} x {accumulate} x {micro}; {n_steps} steps; base lr {base_lr:.2e}")

    common = {"seed": cfg.train.seed, "rank": rank, "world": world, "start_step": step, "accumulate": accumulate,
              "allowed_licenses": cfg.sources.allowed_licenses, "heldout": heldout}
    fixed = apart = None
    if pinned:
        if ddp and not is_main:
            dist.barrier()  # rank 0 scans the shards, the others read its index
        ds = PinnedBatches(lay.pool, cfg.data, cfg.model.modalities, global_batch, n_steps, **common)
        if ddp and is_main:
            dist.barrier()
        n = ds.blocks()
        log(f"pinned shard list {pinned.name}: blocks {n}, {n_steps * global_batch / sum(n.values()):.0f} crops from each")
        if is_main:  # what the weights are made of, for the license check and the model card
            data = ds.sources()
            (rd / "data.json").write_text(json.dumps(data, indent=1))
            record["even_light"] = {"training": ds.light.record(b[3] for v in ds.index.values() for b in v)} if ds.light else "no"
            if ds.light:
                log(f"even light, training blocks: {record['even_light']['training']['blocks']}")
            record["voxel_heights"] = {"training": ds.heights.record(b[3] for v in ds.index.values() for b in v)} \
                if ds.heights else "as stated"
            if ds.heights:
                log(f"voxel heights, training blocks: {record['voxel_heights']['training']['blocks']}")
            record["data"] = {k: {**d, "assets": len(d["assets"])} for k, d in data.items()}
            (rd / "run.json").write_text(json.dumps(record, indent=1))
        listed = json.loads(pinned.read_text())
        chosen, region = listed.get("validation", []), listed.get("heldout_region", [])
        if cfg.train.val_every and chosen:
            fixed = FixedCrops(lay.pool, chosen, cfg.data, cfg.model.modalities, cfg.model.markers, cfg.sources.allowed_licenses,
                               heldout, rank, world)
            if region:  # reported apart and never used to choose a setting
                apart = FixedCrops(lay.pool, region, cfg.data, cfg.model.modalities, cfg.model.markers,
                                   cfg.sources.allowed_licenses, heldout, rank, world)
            if is_main:
                for name, x in (("validation", fixed), ("heldout_region", apart)):
                    if x and x.light:
                        x.light.check(pinned, [c["meta"] for c in x.crops])
                        record["even_light"][name] = x.light.record(c["meta"] for c in x.crops)
                        log(f"even light, {name} crops: {record['even_light'][name]['blocks']}")
                    if x and x.heights:
                        record["voxel_heights"][name] = x.heights.record(c["meta"] for c in x.crops)
                        log(f"voxel heights, {name} crops: {record['voxel_heights'][name]['blocks']}")
                (rd / "run.json").write_text(json.dumps(record, indent=1))
            log(f"validation: {len(fixed.crops)} of the {len(chosen)} crops in the list, every {cfg.train.val_every} samples")
        elif cfg.train.val_every:
            log("WARNING: the shard list names no validation crops, so none are scored; write a new one with `anyzoom pin`")
    else:
        if not pool_ready(lay.pool, cfg.data.min_pool_shards, cfg.data.pool_wait_s, ddp, is_main, log=log):
            log(f"exiting {EXIT_NO_POOL} so the GPU is released (start the fetch daemon, then resubmit)")
            if ddp:
                dist.destroy_process_group()
            return EXIT_NO_POOL
        ds = PoolBatches(lay.pool, cfg.data, cfg.model.modalities, micro, **common)
    ds.second_view, ds.markers = cfg.distill.pooled > 0, cfg.model.markers
    amp = cfg.train.amp == "bf16" and device.type == "cuda"
    reserve = cfg.storage.sizes()["runs_reserve_bytes"]

    def save(final: bool = False) -> None:
        sharded = cfg.train.ckpt_format == "sharded"
        if not is_main and not sharded:
            return
        t0 = time.monotonic()
        checkpoint.save(rd, step, model, opt, {"step": step, "identity": identity, "reuse": reuse.state_dict(),
                                               "guard": guard.state_dict(),
                                               "samples": step * global_batch, "pool": pool_digest(lay.pool),
                                               "config": cfg.to_dict()}, sharded)
        if not is_main:
            return
        log(f"checkpoint at step {step} in {time.monotonic() - t0:.1f} s")
        for old in checkpoint.checkpoints(rd)[: -cfg.train.keep_ckpts]:
            if not passes(int(old.stem.split("-")[1]), global_batch, cfg.train.keep_every):
                checkpoint.remove(old)
        if final:
            record["skipped_steps"] = guard.skipped
            (rd / "run.json").write_text(json.dumps(record, indent=1))
            card = model_card(cfg, record, step * global_batch)
            checkpoint.atomic_save({"encoder": model.encoder.state_dict(), "config": cfg.to_dict(), "step": step, "card": card},
                                   rd / "encoder.pt")
            if cfg.distill.on:  # the moving average, usually the better of the two for later use
                checkpoint.atomic_save({"encoder": model.teacher.state_dict(), "config": cfg.to_dict(), "step": step,
                                        "card": card}, rd / "teacher.pt")
            (rd / "MODEL_CARD.md").write_text(card)
        used = reserve_bytes(lay)
        if used > reserve:
            log(f"WARNING: runs, logs and masks use {used / 1e9:.1f} GB, over the reserve of {reserve / 1e9:.0f} GB; "
                f"keeping only the newest checkpoint")
            for old in checkpoint.checkpoints(rd)[:-1]:
                checkpoint.remove(old)

    def validate() -> None:
        if not fixed or not fixed.crops:
            return
        how = model, lambda b: inputs(b, device), lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp)
        rec = {"step": step, "samples": step * global_batch, **fixed.score(*how)}
        if apart and apart.crops:
            rec["heldout_region"] = apart.score(*how)
        if is_main:
            with open(rd / "validation.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"validation at step {step}: loss {rec['loss']} in {rec['seconds']} s")

    every = cfg.train.val_every
    if step == 0:
        validate()
    last_ckpt = time.monotonic()
    t_log, n_log, wait_log, by = time.monotonic(), 0, 0.0, LossBy()
    alarm = GradAlarm()
    if is_main:
        alarm.replay(rd / "metrics.jsonl", step, cfg.train.warmup_samples)
    metrics = open(rd / "metrics.jsonl", "a") if is_main else None
    model.train()
    stop_flag = torch.zeros(1, device=device)
    with contextlib.closing(Batches(ds, cfg.train.num_workers, device)) as it:  # its thread ends however the training ends
        while step < n_steps:
            for group in opt.param_groups:
                group["lr"] = lr_at(step * global_batch, cfg, base_lr)
            logged = (step + 1) % cfg.train.log_every == 0 or step + 1 == n_steps
            if cfg.distill.on:
                model.progress, model.measure = step / n_steps, logged
            opt.zero_grad(set_to_none=True)
            total = 0.0
            blocks = []  # of the samples of this step, on this process
            for a in range(accumulate):
                t0 = time.monotonic()
                batch = next(it)
                wait_log += time.monotonic() - t0
                reuse.add(batch["block"])
                blocks.append(batch["block"])
                groups = inputs(batch, device)
                # masks and modality dropout: a function of the seed and the first sample of this pass
                torch.manual_seed((cfg.train.seed << 40) + step * global_batch + (rank * accumulate + a) * micro)
                sync = contextlib.nullcontext() if not ddp or a == accumulate - 1 else net.no_sync()
                with sync:
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                        loss, info = net(groups)
                    (loss / accumulate).backward()
                total += loss.detach() / accumulate
                by.add(batch, info["each"])
                n_log += len(batch["block"])
            parts = sizes(model, groups) if logged else {}
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            norm = gnorm.item()  # the same on every process, because the gradients were summed over them
            finite = guard(norm)
            if finite:
                opt.step()
                if cfg.distill.on:
                    model.after_step()
            step += 1
            if not finite:
                ids = torch.cat(blocks).tolist()
                if ddp:
                    every_rank: list = [None] * world
                    dist.all_gather_object(every_rank, ids)
                    ids = [i for part in every_rank for i in part]
                if is_main:
                    with open(rd / "skipped.jsonl", "a") as f:
                        f.write(json.dumps({"step": step, "samples": step * global_batch, "grad_norm": str(norm),
                                            "loss": str(float(total)), "skipped": guard.skipped, "blocks": ids}) + "\n")
                log(f"SKIPPED step {step}: the gradient norm is {norm}; weights unchanged, {guard.skipped} skipped so far")
                if reason := guard.problem(step):
                    if is_main:
                        (rd / "ABORTED.json").write_text(json.dumps({"step": step, "skipped": guard.skipped, "reason": reason}))
                    raise SystemExit(f"{rd}: stopped at step {step}: {reason}. See {rd / 'skipped.jsonl'} for the blocks.")
            if logged:
                dt = time.monotonic() - t_log
                rec = {"step": step, "samples": step * global_batch, "loss": float(total), "lr": opt.param_groups[0]["lr"],
                       "grad_norm": norm, "grad_norm_max": guard.window(), "skipped": guard.skipped, **parts,
                       "samples_per_s": n_log * world / dt, "data_wait": wait_log / dt,
                       "geometry": batch["geometry"], "tokens": info["tokens"],
                       **{k: float(v) for k, v in info.items() if k not in ("tokens", "visible", "each")}, **reuse.summary(),
                       **by.summary(), "time": time.time()}
                if device.type == "cuda":
                    rec["max_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                rec["grad_alarm"] = step * global_batch > cfg.train.warmup_samples and alarm(rec["grad_norm"])
                if rec["grad_alarm"] and alarm.high == alarm.ROWS:
                    log(f"ALARM: grad_norm {rec['grad_norm']:.3g} at step {step} has been above {alarm.TIMES} times its median, "
                        f"{statistics.median(alarm.usual):.3g}, for {alarm.ROWS} logged steps; the run goes on")
                if metrics:
                    metrics.write(json.dumps(rec) + "\n")
                    metrics.flush()
                    if not pinned:
                        record_usage(lay.pool, rd.name, step * global_batch)
                log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()
                             if k != "time" and not isinstance(v, dict)))
                t_log, n_log, wait_log = time.monotonic(), 0, 0.0
            if every and (step == n_steps or passes(step, global_batch, every)):
                validate()
                t_log, n_log, wait_log = time.monotonic(), 0, 0.0  # the rate is that of training
            # the stop / checkpoint decision is made on rank 0 and shared, so every rank takes the same step
            if is_main:
                want_stop = (rd / "STOP").exists()
                want_ckpt = (time.monotonic() - last_ckpt > cfg.train.ckpt_every_s
                             or passes(step, global_batch, cfg.train.keep_every))
                stop_flag.fill_(2.0 if want_stop else (1.0 if want_ckpt else 0.0))
            if ddp:
                dist.broadcast(stop_flag, 0)
            flag = int(stop_flag.item())
            if flag >= 1:
                save()
                last_ckpt = time.monotonic()
            if flag == 2:
                log(f"STOP: checkpointed at step {step}; exiting {EXIT_REQUEUE} for requeue")
                if is_main:
                    (rd / "STOP").unlink(missing_ok=True)
                    (rd / "REQUEUE").write_text(str(step))  # torchrun hides the exit code; the batch script reads this
                it.close()
                if ddp:
                    dist.barrier()
                    dist.destroy_process_group()
                return EXIT_REQUEUE
    save(final=True)
    if is_main:
        (rd / "DONE.json").write_text(json.dumps({"step": step, "time": time.time(), "skipped": guard.skipped}))
        log(f"done at step {step}, {guard.skipped} steps skipped; encoder weights in {rd / 'encoder.pt'}")
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main([sys.argv[1]], sys.argv[2:]))
