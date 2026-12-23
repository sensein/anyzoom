"""Pinned shard lists, restarts on another number of GPUs and reproducible sampling (issue 8)."""

import contextlib
import json
import multiprocessing
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, get_worker_info

from anyzoom.config import DataConfig, GeometryConfig, load_config
from anyzoom.data import dataset, fast
from anyzoom.data.augment import render
from anyzoom.data.dataset import PinnedBatches, step_geometries
from anyzoom.pool.pins import Blocks, write_pin
from anyzoom.pool.shards import PoolPinnedError, ShardWriter, block_codec, list_shards
from anyzoom.train import loop

GEOMS = [GeometryConfig("plane", 0.4, [1, 16, 16], [1, 8, 8]), GeometryConfig("slab", 0.6, [4, 16, 16], [4, 8, 8])]
CONFIG = """
storage: {{root: {root}, max_bytes: 2GB, cache_bytes: 200MB, pool_bytes: 1GB, runs_reserve_bytes: 500MB, pack_bytes: 8MiB}}
data:
  geometries:
    - {{name: plane, weight: 0.4, crop: [1, 16, 16], patch: [1, 8, 8]}}
    - {{name: slab, weight: 0.6, crop: [4, 16, 16], patch: [4, 8, 8]}}
  crops_per_block: 3
  shard_list: {root}/pool/pins/a.json
model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}}
train: {{samples: 64, global_batch: 8, num_workers: 0, log_every: 1, warmup_samples: 8, amp: none, ckpt_every_s: 1000}}
run: {{root: {root}/{runs}, name: t}}
"""


def _fill(root, n=40, shard_bytes=60_000, max_bytes=10**9, **kw):
    w = ShardWriter(root / "pool" / "w00", max_bytes=max_bytes, shard_bytes=shard_bytes, codec=block_codec("zstd", 1), **kw)
    rng = np.random.default_rng(0)
    for i in range(n):
        w.add(rng.integers(0, 4000, (16, 32, 32), dtype=np.uint16),
              {"geometry": ("plane", "slab")[i % 2], "thin_axis": "zyx"[0], "dataset": "d", "modality": "mri", "level": i % 3,
               "voxel_um": [50.0, 50.0, 50.0], "license": "spdx:CC-BY-4.0", "key": [0, 0, 0, i]})
    return w


@pytest.fixture
def pool(tmp_path):
    _fill(tmp_path).close()
    write_pin(tmp_path / "pool", "a")
    return tmp_path


def _seen(batch):
    """What the model gets from a batch."""
    return render(batch["image"][:, 0], batch["augment"])


def _batches(root, world=1, accumulate=1, workers=0, start=0, steps=12):
    data = DataConfig(geometries=GEOMS, crops_per_block=3, shard_list=str(root / "pool" / "pins" / "a.json"))
    out = {}
    for rank in range(world):
        ds = PinnedBatches(root / "pool", data, ["unknown", "mri"], 8, steps, seed=5, rank=rank, world=world,
                           start_step=start, accumulate=accumulate, allowed_licenses=["spdx:CC-BY-4.0"])
        loader = DataLoader(ds, batch_size=None, num_workers=workers)
        for i, b in enumerate(loop.micro_batches(loader)):
            step, a = start + i // accumulate, i % accumulate
            out[(step, rank * accumulate + a)] = b
    return {s: (out[(s, 0)]["geometry"], torch.cat([_seen(out[(s, j)]) for j in range(world * accumulate)]),
                torch.cat([out[(s, j)]["block"] for j in range(world * accumulate)])) for s in range(start, steps)}


@pytest.mark.parametrize("layout", [dict(world=2), dict(accumulate=4), dict(world=2, accumulate=2), dict(workers=3),
                                    dict(start=7), dict(world=4, workers=2, start=5)])
def test_sample_i_depends_on_the_seed_and_i_only(pool, layout):
    want, got = _batches(pool), _batches(pool, **layout)
    assert got.keys() == set(range(layout.get("start", 0), 12))
    for step, (g, x, ids) in got.items():
        assert g == want[step][0] and torch.equal(x, want[step][1]) and torch.equal(ids, want[step][2])


@pytest.mark.parametrize("ahead", [0, 1, 50])
def test_reading_ahead_changes_no_sample(pool, monkeypatch, ahead):
    """Neither the number of parts that are read ahead nor the order in which reads end matters, and no read is repeated."""
    want, read, reads = _batches(pool), dataset.read_at, []

    def late(path, offset, size):
        reads.append((path, offset))
        time.sleep(0.01 * (len(reads) % 3))
        return read(path, offset, size)
    monkeypatch.setattr(dataset, "read_at", late)
    monkeypatch.setattr(PinnedBatches, "AHEAD", ahead)
    got = _batches(pool)
    for step, (g, x, ids) in want.items():
        assert g == got[step][0] and torch.equal(x, got[step][1]) and torch.equal(ids, got[step][2])
    changes, last = 0, {}
    for g, _, ids in want.values():
        changes += int((ids != last[g]).sum()) if g in last else len(ids)
        last[g] = ids
    assert len(reads) == changes


def test_slow_storage_costs_little(pool, monkeypatch):
    read = dataset.read_at
    monkeypatch.setattr(dataset, "read_at", lambda *a: (time.sleep(0.02), read(*a))[1])
    fast.compile_all()  # once per process, and not what is timed here

    def seconds(ahead):
        monkeypatch.setattr(PinnedBatches, "AHEAD", ahead)
        monkeypatch.setattr(PinnedBatches, "READERS", 8 if ahead else 1)
        t = time.perf_counter()
        _batches(pool, steps=60)
        return time.perf_counter() - t
    assert seconds(24) < 0.6 * seconds(0)


def test_a_failed_read_ends_the_loader(pool, monkeypatch):
    def fail(*_):
        raise OSError("storage is away")
    monkeypatch.setattr(dataset, "read_at", fail)
    with pytest.raises(OSError, match="storage is away"):
        _batches(pool)


def test_blocks_are_used_evenly_and_change_gradually(pool):
    seen: dict = {"plane": [], "slab": []}
    for g, _, ids in _batches(pool, steps=120).values():
        seen[g].append(set(ids.tolist()))
    # different blocks within a batch, except where two passes over the 20 blocks meet
    assert np.mean([len(x) for steps in seen.values() for x in steps]) > 7
    for steps in seen.values():
        n = np.unique([i for s in steps for i in s], return_counts=True)[1]
        assert len(n) == 20 and n.max() <= 2 * n.min()
        assert 0 < np.mean([len(a & b) for a, b in zip(steps, steps[1:])]) < 8


def test_geometry_shares():
    g = step_geometries([0.3, 0.5, 0.2], 0, 0, 20_000)
    assert np.allclose(np.bincount(g) / 20_000, [0.3, 0.5, 0.2], atol=0.02)
    assert (step_geometries([0.3, 0.5, 0.2], 0, 5000, 100) == g[5000:5100]).all()


def test_pinned_shards_are_kept(tmp_path):
    kw = dict(shard_bytes=60_000, max_bytes=300_000)
    _fill(tmp_path, 10, **kw).close()
    pin = write_pin(tmp_path / "pool", "a", shards=2)
    with pytest.raises(FileExistsError):
        write_pin(tmp_path / "pool", "a")
    pinned = {s["path"].split("/")[1] for s in json.loads(pin.read_text())["shards"]}
    _fill(tmp_path, 60, **kw).close()
    names = {p.name for p in list_shards(tmp_path / "pool")}
    assert pinned <= names and len(names) > 2
    assert sum(p.stat().st_size for p in list_shards(tmp_path / "pool")) <= 300_000
    write_pin(tmp_path / "pool", "all")
    with pytest.raises(PoolPinnedError):
        _fill(tmp_path, 60, **kw)


def test_a_missing_shard_is_an_error(pool):
    list_shards(pool / "pool")[0].unlink()
    with pytest.raises(FileNotFoundError, match="names 1 shards"):
        _batches(pool)


def _run(cfg, world=1, stop_after=0):
    """Train in this process or under torchrun. `stop_after` leaves a STOP file for the first step."""
    if stop_after:
        rd = loop.run_dir(load_config(str(cfg)))
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "STOP").touch()
    if world == 1:
        return loop.main(str(cfg), [])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": str(world)}
    ps = [subprocess.Popen([sys.executable, "-m", "anyzoom.cli", "train", "-c", str(cfg)],
                           env={**env, "RANK": str(r), "LOCAL_RANK": str(r)}) for r in range(world)]
    return max(p.wait(timeout=120) for p in ps)


def _weights(cfg):
    return torch.load(loop.run_dir(load_config(str(cfg))) / "encoder.pt", weights_only=False)["encoder"]


def test_interrupted_run_equals_uninterrupted_run(pool):
    a, b = pool / "a.yaml", pool / "b.yaml"
    a.write_text(CONFIG.format(root=pool, runs="runs-a"))
    b.write_text(CONFIG.format(root=pool, runs="runs-b"))
    assert _run(a) == 0
    assert _run(b, stop_after=1) == loop.EXIT_REQUEUE
    assert _run(b) == 0
    wa, wb = _weights(a), _weights(b)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    rj = json.loads((loop.run_dir(load_config(str(a))) / "run.json").read_text())
    assert rj["sampling"].startswith("reproducible") and len(rj["shard_list_sha256"]) == 64
    assert rj["pool_at_start"]["refresh_ids"] == [0]


def test_resume_on_two_processes(pool):
    cfg = pool / "c.yaml"
    cfg.write_text(CONFIG.format(root=pool, runs="runs-c"))
    assert _run(cfg, stop_after=1) == loop.EXIT_REQUEUE
    assert _run(cfg, world=2) == 0
    rd = loop.run_dir(load_config(str(cfg)))
    starts = [json.loads(line) for line in (rd / "starts.jsonl").read_text().splitlines()]
    assert [(s["world_size"], s["resumed_step"], s["batch_per_gpu"]) for s in starts] == [(1, 0, 8), (2, 1, 4)]
    assert json.loads((rd / "DONE.json").read_text())["step"] == 8
    assert len(list((pool / "runs-c").iterdir())) == 1


def test_accumulation_matches_one_pass(pool):
    """Gradients add up: the learning rate, run length and data are unchanged, only masks differ between splits."""
    cfg = pool / "d.yaml"
    cfg.write_text(CONFIG.format(root=pool, runs="runs-d").replace("samples: 64", "samples: 64, max_batch_per_gpu: 2"))
    assert _run(cfg) == 0
    last = [json.loads(line) for line in (loop.run_dir(load_config(str(cfg))) / "metrics.jsonl").read_text().splitlines()][-1]
    assert last["step"] == 8 and last["samples"] == 64


def _dataset(root, start_step, steps):
    data = DataConfig(geometries=GEOMS, crops_per_block=3, shard_list=str(root / "pool" / "pins" / "a.json"))
    return PinnedBatches(root / "pool", data, ["unknown", "mri"], 8, steps, seed=5, start_step=start_step,
                         allowed_licenses=["spdx:CC-BY-4.0"])


@pytest.mark.parametrize("workers", [1, 3])
def test_batches_in_shared_buffers_are_the_same(pool, workers):
    """Images that workers write into the buffers, with a restart in between, against those that are put together."""
    def batches(start, steps, buffers):
        ds = _dataset(pool, start_step=start, steps=steps)
        assert ds.plain
        if buffers:
            ds.buffers = dataset.BatchBuffers(6, ds.batch_size, [g.crop for g in ds.data.geometries])
        for b in loop.micro_batches(DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4)):
            if buffers:
                b["image"] = ds.buffers.images(b.pop("batch"), ds.geom[b["geometry"]].crop)[:, None].clone()
            yield b
    want = list(batches(0, 30, False))
    for got in (list(batches(0, 30, True)), list(batches(0, 30, True))[:11] + list(batches(11, 30, True))):
        assert len(got) == len(want) == 30
        for a, b in zip(want, got):
            assert a.keys() == b.keys()
            assert all(torch.equal(v, b[k]) and v.dtype == b[k].dtype if torch.is_tensor(v) else v == b[k] for k, v in a.items())


def test_the_index_is_kept_as_text():
    blocks = [("/a/x.tar", 512 * i, 10 + i, {"voxel_um": [2.564, 3.625, 1 / 3], "asset": "ü", "n": i}) for i in range(5)]
    got = Blocks(blocks)
    assert list(got) == blocks and len(got) == 5 and got[3] == blocks[3]
    assert len(Blocks([])) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_batches_arrive_on_the_gpu(pool):
    ds = _dataset(pool, start_step=0, steps=40)
    want = list(loop.micro_batches(DataLoader(ds, batch_size=None, num_workers=2)))
    it = loop.Batches(_dataset(pool, start_step=0, steps=40), 2, torch.device("cuda"))
    got = list(it)
    it.close()
    assert len(got) == 40 and ds.buffers is None and it.ds.buffers is not None
    for a, b in zip(want, got):
        assert b["image"].device.type == "cuda" and torch.equal(a["image"], b["image"].cpu())
        assert torch.equal(a["augment"], b["augment"]) and torch.equal(a["block"], b["block"])


def _train_on(root, device: str, dies: bool) -> None:
    """Takes all batches in a process of its own, because torch may report a dead worker at any moment afterwards."""
    if dies:
        part = PinnedBatches._part

        def _part(self, name, step, *rest):
            if step == 9 and get_worker_info().id == 1:
                os._exit(1)  # as if killed for its memory
            return part(self, name, step, *rest)
        PinnedBatches._part = _part
    multiprocessing.set_start_method("fork", force=True)  # so that the workers have the change above
    with contextlib.closing(loop.Batches(_dataset(root, start_step=0, steps=40), 2, torch.device(device))) as it:
        n = len(list(it))
    os._exit(0 if n == 40 else 3)


@pytest.mark.parametrize("dies", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU"))])
def test_a_dead_worker_ends_the_training(pool, device, dies):
    p = multiprocessing.get_context("spawn").Process(target=_train_on, args=(pool, device, dies))
    p.start()
    p.join(120)
    assert p.exitcode == (1 if dies else 0)  # 1: an error that nothing caught; None: it hangs

