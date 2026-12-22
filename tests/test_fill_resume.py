"""A restarted filler continues after the last block it stored, also once shards were evicted (issue 4)."""

import json

import numpy as np
import pytest

from anyzoom.config import load_config
from anyzoom.pool import fill
from anyzoom.pool.shards import ShardWriter, list_shards, pool_stats, read_shard_meta
from anyzoom.timing import StageClock


def _write(w, start, stop):
    for i in range(start, stop):
        w.outcome(i)
        w.add(np.zeros((16, 32, 32), np.uint16), {"dataset": "d", "key": [0, 0, 0, i]})


def test_index_survives_eviction(tmp_path):
    kw = dict(max_bytes=300_000, shard_bytes=100_000)
    w = ShardWriter(tmp_path / "w00", **kw)
    _write(w, 0, 40)
    w.close()
    assert sum(s["blocks"] for s in w.shards) < 40  # some shards were evicted
    w = ShardWriter(tmp_path / "w00", **kw)
    assert w.next_index == 40
    w.close()
    other = ShardWriter(tmp_path / "w00", refresh_id=1, **kw)  # a new refresh starts its own sequence
    assert other.next_index == 0
    other.close()


def test_blocks_of_an_unsealed_shard_are_drawn_again(tmp_path):
    w = ShardWriter(tmp_path / "w00", max_bytes=10**9, shard_bytes=100_000)
    _write(w, 0, 5)
    sealed = sum(s["blocks"] for s in w.shards)
    assert 0 < sealed < 5
    w.lock.release()  # killed: the open shard is lost
    w = ShardWriter(tmp_path / "w00", max_bytes=10**9, shard_bytes=100_000)
    assert w.next_index == sealed
    w.close()


def test_manifest_without_the_index_still_opens(tmp_path):
    kw = dict(max_bytes=300_000, shard_bytes=100_000)
    w = ShardWriter(tmp_path / "w00", **kw)
    _write(w, 0, 40)
    w.close()
    path = tmp_path / "w00" / "manifest.json"
    m = json.loads(path.read_text())
    del m["progress"]
    path.write_text(json.dumps(m))
    w = ShardWriter(tmp_path / "w00", **kw)
    assert w.next_index == 40
    w.close()


class FlakySampler:
    """Every third read fails."""

    def __init__(self, cfg, sets, fetcher, mask_root=None):
        self.fetcher = type("F", (), {"counts": {}})()
        self.clock = StageClock()

    def sample(self, key):
        if key[3] % 3 == 2:
            raise OSError("no route")
        return [(np.zeros((16, 32, 32), np.uint16), {"dataset": "d", "key": list(key)})]


@pytest.mark.parametrize("blocks", [(7, 9), (1, 30)])
def test_no_index_is_written_twice_after_failed_reads(tmp_path, monkeypatch, blocks):
    monkeypatch.setattr(fill, "Sampler", FlakySampler)
    monkeypatch.setattr(fill, "resolve_sources", lambda cfg, **_: [])
    cfg = load_config(overrides=[f"storage.root={tmp_path}", "storage.pack_bytes=100kB", "pool.readers=2"])
    messages = []
    for n in blocks:
        f = fill.Filler(cfg, None, tmp_path / "pool")
        f.run(max_blocks=n, log=messages.append)
        f.close()
    written = [m["key"][3] for s in list_shards(tmp_path / "pool") for m in read_shard_meta(s)]
    assert len(written) == sum(blocks) == len(set(written))
    assert all(i % 3 != 2 for i in written) and sorted(written) == [i for i in range(max(written) + 1) if i % 3 != 2]
    assert pool_stats(tmp_path / "pool")["failed_reads"] == len(messages) > 0
