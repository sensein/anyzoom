"""`anyzoom bench` on small inputs, and a full pool that waits until trainers have used it (issue 11)."""

import functools
import http.server
import json
import threading
import time

import numpy as np
import pytest
import zarr

from anyzoom import cli
from anyzoom.config import load_config
from anyzoom.pool import fill
from anyzoom.pool.shards import ShardWriter, list_shards, read_shard_meta, record_usage, samples_drawn
from anyzoom.timing import StageClock

CONFIG = """
storage: {{root: {root}, max_bytes: 40GB, cache_bytes: 200MB, pool_bytes: 1GB, runs_reserve_bytes: 500MB, pack_bytes: 8MiB}}
sources:
  use_mirror: never
  datasets: [{{name: local, urls: ["{url}"], modality: mri, license: "spdx:CC-BY-4.0"}}]
pool: {{readers: 2}}
data:
  geometries:
    - {{name: plane, weight: 0.5, crop: [1, 16, 16], patch: [1, 8, 8]}}
    - {{name: slab, weight: 0.5, crop: [4, 16, 16], patch: [4, 8, 8]}}
model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}}
"""


@pytest.fixture
def served(tmp_path):
    """A config whose only asset is a small OME-Zarr volume on a local web server."""
    g = zarr.open_group(tmp_path / "www" / "a.ome.zarr", mode="w", zarr_format=2)
    v = np.random.default_rng(0).normal(100, 3, (64, 80, 96))
    v[:, :, 40:] += 5000
    axes = [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]
    sets = []
    for i in range(2):
        g.create_array(str(i), data=v[:: 2**i, :: 2**i, :: 2**i].astype(np.uint16), chunks=(32, 32, 32))
        sets.append({"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": [10.0 * 2**i] * 3}]})
    g.attrs["multiscales"] = [{"version": "0.4", "axes": axes, "datasets": sets}]
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path / "www"))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cfg = tmp_path / "c.yaml"
    cfg.write_text(CONFIG.format(root=tmp_path / "root", url=f"http://127.0.0.1:{server.server_port}/a.ome.zarr"))
    yield cfg
    server.shutdown()


def _records(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def test_bench_fill_reports_stages_and_cleans_up(served, capsys):
    assert cli.main(["bench", "fill", "--blocks", "12", "--assets", "2", "-c", str(served)]) == 0
    (rec,) = _records(capsys)
    assert rec["dataset"] == "local" and rec["prepare"]["usable"] == 1 and rec["prepare"]["stages"]["mask"]["calls"] == 1
    net, cache = rec["network"], rec["cache"]
    assert net["blocks"] >= 12 and net["blocks_per_s"] > 0 and net["objects"]["fetched"] > 0
    assert {"plan", "read", "network", "compress", "write"} <= net["stages"].keys()
    assert "fetched" not in cache["objects"] and "network" not in cache["stages"]  # the same reads, all from the cache
    assert not list((served.parent / "root" / "bench").iterdir())


def test_bench_loader_and_model(served, capsys):
    pytest.importorskip("torch")
    c = ["-c", str(served)]
    assert cli.main(["fill", "--max-blocks", "40", *c]) == 0
    capsys.readouterr()
    assert cli.main(["bench", "loader", "--workers", "0", "2", "--seconds", "0.2", "--batch", "4", *c]) == 0
    recs = [r for r in _records(capsys) if r["geometry"] != "mix of the config"]
    assert {(r["geometry"], r["augmented"], r["workers"]) for r in recs} == {
        (g, a, w) for g in ("plane", "slab") for a in (True, False) for w in (0, 2)}
    assert all(0 < r["with_reads"] <= r["crops_per_s"] for r in recs)
    assert cli.main(["pin", "--name", "a", *c]) == 0
    capsys.readouterr()
    pin = next(served.parent.rglob("pins/a.json"))
    assert cli.main(["bench", "loader", "--pinned", "--workers", "0", "2", "--seconds", "0.2", *c, f"data.shard_list={pin}"]) == 0
    recs = _records(capsys)
    assert [(r["geometry"], r["workers"]) for r in recs] == [("pinned list", 0), ("pinned list", 2)]
    assert all(r["crops_per_s"] > 0 and r["first_s"] > 0 for r in recs)
    assert cli.main(["bench", "model", "--size", "config", "--compile", "off", "--seconds", "0.1", "--start-batch", "2",
                     "--max-batch", "4", *c]) == 0
    recs = _records(capsys)
    assert [r["case"] for r in recs] == ["plane", "slab", "packed, groups", "packed, mask", "mix of the fixed shapes"]
    assert min(r["samples_per_s"] for r in recs[:2]) <= recs[-1]["samples_per_s"] <= max(r["samples_per_s"] for r in recs[:2])
    assert all(r["tokens_per_s"] > 0 for r in recs)


def test_stage_clock():
    clock = StageClock()
    with clock("a"):
        time.sleep(0.02)
    clock.record("b", 1.0, n_bytes=10**6)
    s = clock.summary()["stages"]
    assert s["a"]["calls"] == 1 and s["a"]["s_per_call"] >= 0.02 and "mb_per_s" not in s["a"] and s["b"]["mb_per_s"] > 0


class Endless:
    def __init__(self, cfg, sets, fetcher, mask_root=None):
        self.fetcher = type("F", (), {"counts": {}})()
        self.clock = StageClock()

    def sample(self, key):
        return [(np.zeros((16, 32, 32), np.uint16), {"dataset": "d", "key": list(key)})]


@pytest.mark.parametrize("least,used,replaced", [(64, 0, False), (64, 10**6, True), (0, 0, True)])
def test_a_full_pool_is_replaced_only_as_fast_as_it_is_used(tmp_path, monkeypatch, least, used, replaced):
    monkeypatch.setattr(fill, "Sampler", Endless)
    monkeypatch.setattr(fill, "resolve_sources", lambda cfg, **_: [])
    monkeypatch.setattr(fill, "POLL_S", 0.01)
    cfg = load_config(overrides=[f"storage.root={tmp_path}", "storage.pack_bytes=100kB", "storage.pool_bytes=400kB",
                                 "pool.readers=2", "pool.compression=none", f"storage.min_crops_per_block={least}"])
    pool = tmp_path / "pool"
    record_usage(pool, "run-a", used // 2)
    record_usage(pool, "run-b", used - used // 2)
    assert samples_drawn(pool) == used
    messages = []
    f = fill.Filler(cfg, None, pool)
    t = threading.Thread(target=f.run, kwargs={"max_blocks": 60, "log": messages.append})
    t.start()
    if not replaced:
        while not any("the pool is full" in m for m in messages):
            time.sleep(0.01)
        time.sleep(0.05)
        f.stop.set()
    t.join(timeout=20)
    assert not t.is_alive()
    f.close()
    first = [m["key"][3] for s in list_shards(pool) for m in read_shard_meta(s)]
    assert (0 in first) is not replaced
    w = ShardWriter(pool / "w00", max_bytes=300_000, shard_bytes=100_000)
    assert (w.retired > 0) is replaced and w.next_index == max(first) + 1
    w.close()
