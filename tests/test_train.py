import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anyzoom.data.dataset import crop_block
from anyzoom.pool.shards import ShardWriter, list_shards, read_shard, samples_drawn
from anyzoom.train import loop

SMOKE = """
storage: {{root: {root}, max_bytes: 2GB, cache_bytes: 200MB, pool_bytes: 1GB, runs_reserve_bytes: 500MB, pack_bytes: 8MiB}}
data:
  geometries:
    - {{name: plane, weight: 0.5, crop: [1, 32, 32], patch: [1, 8, 8]}}
    - {{name: slab, weight: 0.5, crop: [8, 32, 32], patch: [4, 8, 8]}}
  crops_per_block: 2
  min_pool_shards: 1
model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}}
train: {{samples: {samples}, global_batch: 4, num_workers: 0, log_every: 2, warmup_samples: 4, amp: none, ckpt_every_s: 0}}
run: {{root: {root}/runs, name: t}}
"""


def _pool(root, n=12):
    w = ShardWriter(root / "pool" / "w00", max_bytes=10**9, shard_bytes=200_000)
    rng = np.random.default_rng(0)
    for i in range(n):
        w.add(rng.integers(0, 4000, (16, 48, 48), dtype=np.uint16),
              {"geometry": ("plane", "slab")[i % 2], "thin_axis": "z", "dataset": "d", "modality": "mri",
               "level": i % 3, "voxel_um": [50.0, 50.0, 50.0], "log_stats": [7.4, 0.8],
               "license": "spdx:CC-BY-4.0"})
    w.close()


def test_shard_eviction(tmp_path):
    w = ShardWriter(tmp_path / "w00", max_bytes=300_000, shard_bytes=100_000)
    for i in range(20):
        w.add(np.zeros((16, 32, 32), np.uint16), {"dataset": "d", "i": i})
    w.close()
    assert sum(p.stat().st_size for p in (tmp_path / "w00").glob("shard-*.tar")) <= 300_000
    blocks = [m["i"] for s in list_shards(tmp_path) for _, m in read_shard(s)]
    assert blocks and max(blocks) == 19 and 0 not in blocks


def test_crop_block_spacing():
    rng = np.random.default_rng(0)
    block = np.zeros((64, 16, 64), np.uint16)
    # a plane normal to y at a fixed magnification of 1.5: 48 source voxels become 32 on both in-plane axes
    t, vox, *_ = crop_block(block, np.array([2.0, 3.0, 4.0]), [1, 32, 32], "y", [1.5, 1.5], rng)
    assert t.shape == (1, 32, 32)
    assert np.allclose(vox, [3.0, 2.0 * 1.5, 4.0 * 1.5])
    with pytest.raises(ValueError, match="too small"):  # the same block cannot serve a plane normal to z
        crop_block(block, np.array([2.0, 3.0, 4.0]), [1, 32, 32], "z", [1.5, 1.5], rng)


def test_train_stop_resume_done(tmp_path, monkeypatch):
    _pool(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(SMOKE.format(root=tmp_path, samples=24))
    rd = loop.run_dir(loop.load_config(str(cfg)))
    rd.mkdir(parents=True)
    (rd / "STOP").touch()
    assert loop.main(str(cfg), []) == loop.EXIT_REQUEUE  # checkpoints at step 1, exits for requeue
    assert (rd / "REQUEUE").exists()
    with monkeypatch.context() as m:  # crops of the compiled code are rounded in another way than those of torch
        m.setattr(loop.fast, "numba", None if loop.fast.numba else object())
        with pytest.raises(SystemExit, match="loader_code"):
            loop.main(str(cfg), [])
    assert loop.main(str(cfg), []) == 0
    assert json.loads((rd / "DONE.json").read_text())["step"] == 6
    starts = [json.loads(line) for line in (rd / "starts.jsonl").read_text().splitlines()]
    assert [s["resumed_step"] for s in starts] == [0, 1]
    assert (rd / "encoder.pt").exists()
    assert samples_drawn(tmp_path / "pool") == 24  # noted for the filler
    assert loop.main(str(cfg), []) == 0  # finished runs exit at once
    cfg.write_text(SMOKE.format(root=tmp_path, samples=24).replace("global_batch: 4", "global_batch: 8"))
    rd2 = loop.run_dir(loop.load_config(str(cfg)))
    assert rd2 != rd  # batch size is in the hash, so it is a new run


def test_acquisition_normalization_trains(tmp_path):
    _pool(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(SMOKE.format(root=tmp_path, samples=8))
    a, b = (loop.run_dir(loop.load_config(str(cfg), [f"data.normalization={n}"])) for n in ("window", "acquisition"))
    assert a != b  # another normalization is another run
    assert loop.main(str(cfg), ["data.normalization=acquisition"]) == 0
    assert (b / "encoder.pt").exists()


def test_blocks_outside_the_license_rule_are_skipped(tmp_path):
    from anyzoom.config import DataConfig, GeometryConfig
    from anyzoom.data.dataset import PoolBatches

    w = ShardWriter(tmp_path / "pool" / "w00", max_bytes=10**9, shard_bytes=10**9)
    for lic in ("spdx:CC-BY-NC-4.0", "spdx:CC-BY-4.0"):
        w.add(np.full((8, 32, 32), 100 if "NC" in lic else 7, np.uint16),
              {"dataset": lic, "modality": "mri", "level": 0, "voxel_um": [1.0, 1.0, 1.0], "license": lic,
               "geometry": "slab", "thin_axis": "z"})
    w.close()
    data = DataConfig(geometries=[GeometryConfig("slab", 1.0, [8, 32, 32], [4, 8, 8])], crops_per_block=50)
    ds = PoolBatches(tmp_path / "pool", data, ["unknown", "mri"], batch_size=4,
                     allowed_licenses=["spdx:CC-BY-4.0"], buffer_blocks=4)
    it = iter(ds)
    for _ in range(5):
        assert (next(it)["image"] == 7).all()  # every crop is from the CC-BY block, none from the NC one


def _rank_wait(rank, world, port, timeouts, q):
    import os
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world)

    def fake_wait(pool, n, timeout_s=0, log=print):
        if timeouts:  # only rank 0 calls this; a rank that waited on its own would have disagreed
            raise TimeoutError("short pool")

    q.put((rank, loop.pool_ready("p", 1, 1.0, True, rank == 0, wait=fake_wait, log=lambda *a: None)))
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("timeouts", [True, False])
def test_pool_ready_all_ranks_agree(timeouts):
    import socket

    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_rank_wait, args=(r, 2, port, timeouts, q)) for r in range(2)]
    for p in procs:
        p.start()
    got = dict(q.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(30)
    assert got == {0: not timeouts, 1: not timeouts}


def test_pool_ready_single_rank_timeout():
    def fake_wait(pool, n, timeout_s=0, log=print):
        raise TimeoutError("short pool")
    assert loop.pool_ready("p", 1, 1.0, False, True, wait=fake_wait, log=lambda *a: None) is False
