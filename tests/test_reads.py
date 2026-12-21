"""Chunk-aligned reads, compressed shards and block reuse (issue 9)."""

import io
import json
import tarfile

import numpy as np
import pytest
import zarr

from anyzoom.config import DataConfig, GeometryConfig, load_config
from anyzoom.pool.fill import Sampler, SourceSet, orient_shape
from anyzoom.pool.shards import ShardWriter, block_codec, decode_block, encode_block, list_shards, read_shard
from anyzoom.sources.dandi import Asset
from anyzoom.sources.ngff import Level, Pyramid


class CountingStore(zarr.storage.MemoryStore):
    async def get(self, key, prototype=None, byte_range=None):
        self.asked.append(key)
        return await super().get(key, prototype, byte_range)


@pytest.fixture
def sampler(tmp_path):
    cfg = load_config(overrides=[f"storage.root={tmp_path}"])
    cfg.data.geometries = [GeometryConfig("plane", 0.3, [1, 32, 32], [1, 8, 8]),
                           GeometryConfig("slab", 0.5, [8, 16, 16], [4, 8, 8]),
                           GeometryConfig("cube", 0.2, [20, 20, 20], [4, 4, 4])]
    s = Sampler(cfg, [SourceSet("d", "mri", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])], None, tmp_path / "masks")
    store = CountingStore()
    store.asked = []
    g = zarr.open_group(store=store, mode="w")
    rng = np.random.default_rng(0)
    v = rng.normal(100, 3, (150, 200, 210))
    v[:, :, 90:] += 5000
    g.create_array("0", data=v.astype(np.uint16), chunks=(32, 32, 32))
    s._pyramids["u/"] = (g, Pyramid("u", list("zyx"), [0, 1, 2], [Level(0, "0", v.shape, (32,) * 3, "uint16", (50.0,) * 3)]))
    return s, store, v.astype(np.uint16)


def test_reads_stay_on_whole_chunks(sampler):
    s, store, v = sampler
    seen = set()
    for i in range(120):
        asset, (lo, hi), metas = s.plan((0, 0, 0, i))
        assert all(o % 32 == 0 and (e % 32 == 0 or e == n) for o, e, n in zip(lo, hi, v.shape))
        store.asked.clear()
        blocks = s.sample((0, 0, 0, i))
        chunks = {tuple(int(x) for x in k.split("/")[-3:]) for k in store.asked if "/c/" in k}
        inside = {(a, b, c) for a in range(lo[0] // 32, -(-hi[0] // 32)) for b in range(lo[1] // 32, -(-hi[1] // 32))
                  for c in range(lo[2] // 32, -(-hi[2] // 32))}
        assert chunks == inside
        for block, m in blocks:
            assert (block == v[tuple(slice(o, o + n) for o, n in zip(m["origin_vox"], m["shape"]))]).all()
            assert all(a <= o and o + n <= b for o, n, a, b in zip(m["origin_vox"], m["shape"], lo, hi))
        g = next(g for g in s.geometries if g.name == metas[0]["geometry"])
        seen.add((g.name, len(blocks)))
        assert {m["read_id"] for _, m in blocks} == {f"0-0-0-{i}"} and [m["part"] for _, m in blocks] == list(range(len(blocks)))
        if len(blocks) > 1:  # thin blocks of one read do not overlap
            ax = "zyx".index(metas[0]["thin_axis"])
            at = sorted(m["origin_vox"][ax] for m in metas)
            assert min(np.diff(at)) >= metas[0]["shape"][ax]
    assert ("plane", 4) in seen and ("cube", 1) in seen and max(n for _, n in seen) == 4


def test_aligned_reads_need_fewer_chunks():
    """The default templates on 128^3 chunks: chunks decoded per stored block, aligned against uniform origins."""
    cfg = load_config()
    s = Sampler(cfg, [SourceSet("d", "mri", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])], None)
    assert s.blocks_per_read == [4, 2, 1]
    shape, rng, got = (4096, 4096, 4096), np.random.default_rng(0), {}
    for g, n in zip(cfg.data.geometries, s.blocks_per_read):
        t = orient_shape(cfg.data.template(g), 0)
        lo, hi = s.region(shape, (128,) * 3, t, 0, n, [2000.0] * 3)
        aligned = np.prod([(b - a) / 128 for a, b in zip(lo, hi)]) / n
        o = rng.integers(0, 3000, (2000, 3))
        uniform = np.prod((o + t - 1) // 128 - o // 128 + 1, axis=1).mean()
        got[g.name] = (aligned, uniform)
    assert got["plane"][0] == 4 and got["slab"][0] == 2 and got["cube"][0] == 8
    assert all(a < u for a, u in got.values()) and got["slab"][1] > 13


def test_a_short_last_chunk_still_gives_a_full_block():
    cfg = load_config()
    s = Sampler(cfg, [SourceSet("d", "mri", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])], None)
    lo, hi = s.region((2048, 2048, 2060), (128,) * 3, [64, 256, 256], 0, 2, [2000.0, 2000.0, 2055.0])
    assert hi[2] == 2060 and hi[2] - lo[2] >= 256
    assert s.region((100, 90, 300), (128,) * 3, [64, 256, 256], 0, 2, [50.0, 50.0, 299.0])[1][:2] == [100, 90]


@pytest.mark.parametrize("dtype", ["uint16", "int16", "float32", "uint8"])
def test_blocks_survive_compression(dtype, tmp_path):
    x = np.random.default_rng(0).normal(100, 9, (8, 32, 32)).astype(dtype)
    for codec in (None, block_codec("zstd", 1), block_codec("lz4", 5)):
        data, how = encode_block(x[:, ::2], codec)
        y = decode_block(data, json.loads(json.dumps(how)))
        assert y.dtype == x.dtype and (y == x[:, ::2]).all()
    w = ShardWriter(tmp_path / "w00", max_bytes=10**9, shard_bytes=10**9, codec=block_codec("zstd", 1))
    w.add(x, {"dataset": "d"})
    w.close()
    (y, meta), = read_shard(list_shards(tmp_path)[0])
    assert (y == x).all() and meta["codec"]["cname"] == "zstd"


def test_shards_of_earlier_versions_are_read(tmp_path):
    x = np.arange(64, dtype=np.uint16).reshape(4, 4, 4)
    buf = io.BytesIO()
    np.save(buf, x)
    with tarfile.open(tmp_path / "old.tar", "w") as tar:
        for name, payload in (("000000.npy", buf.getvalue()), ("000000.json", b'{"dataset": "d"}')):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    (y, meta), = read_shard(tmp_path / "old.tar")
    assert (y == x).all() and meta == {"dataset": "d"}


def test_reuse_is_counted(tmp_path):
    pytest.importorskip("torch")
    from anyzoom.data.dataset import PoolBatches, ReuseCounter

    w = ShardWriter(tmp_path / "pool" / "w00", max_bytes=10**9, shard_bytes=10**9)
    for i in range(4):
        w.add(np.ones((8, 32, 32), np.uint16), {"dataset": "d", "modality": "mri", "level": 0, "voxel_um": [1.0] * 3,
                                               "geometry": "slab", "thin_axis": "z", "key": [0, 0, 0, i // 2], "part": i % 2})
    w.close()
    data = DataConfig(geometries=[GeometryConfig("slab", 1.0, [8, 16, 16], [4, 8, 8])], crops_per_block=5)
    it = iter(PoolBatches(tmp_path / "pool", data, ["unknown"], batch_size=8, buffer_blocks=8))
    c = ReuseCounter()
    for _ in range(10):
        c.add(next(it)["block"])
    s = c.summary()
    assert s["blocks_seen"] == 4 and s["reuse_mean"] == 20 and s["reuse_p95"] >= 20
    d = ReuseCounter()
    d.load_state_dict(c.state_dict())
    d.add(next(it)["block"])
    assert d.summary()["reuse_mean"] == 22
