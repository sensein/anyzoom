"""Chunk-aligned reads, compressed shards and block reuse (issue 9)."""

import io
import json
import sys
import tarfile

import numpy as np
import pytest
import zarr

from anyzoom.config import DataConfig, GeometryConfig, load_config
from anyzoom.pool.fill import Sampler, SourceSet, orient_shape
from anyzoom.pool.pins import read_at, read_index, write_pin
from anyzoom.pool.shards import ShardWriter, block_codec, decode_block, encode_block, list_shards, pool_stats, read_shard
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


def check_verify(cfg, pool_root, mp, group):
    """`anyzoom verify` finds a chunk that the pool holds as zeros and the source does not."""
    from anyzoom.pool import verify

    mp.setattr(verify, "Sampler", sys.modules["anyzoom.pool.fill"].Sampler)
    mp.setattr(verify, "resolve_sources", lambda cfg, log=None: [
        SourceSet("d", "mri", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])])
    said = []
    r = verify.verify_blocks(cfg, None, pool_root, blocks=40, log=said.append)
    assert r["checked"] > 20 and not said and r["fillers"] == {"w00 equal": r["checked"]}
    assert verify.verify_blocks(cfg, None, pool_root, filler=1)["checked"] == 0
    assert verify.verify_blocks(cfg, None, pool_root, last_shard=0)["shards"] == 1
    old = group["0"][:]
    group["0"][:, :128] = old[:, :128] + 1  # as if the pool had read something else there
    r = verify.verify_blocks(cfg, None, pool_root, blocks=60, log=said.append)
    group["0"][:] = old
    assert 0 < r["different"] < 60 and r["different"] == len(said) and "level 0" in said[0]


def test_a_read_stores_its_surroundings_once(tmp_path):
    """The context is centred on the read, from the level with voxels four times as large, in one shard with its blocks."""
    cfg = load_config(overrides=[f"storage.root={tmp_path}", "pool.context_share=1", "storage.pack_bytes=300kB",
                                 "storage.pool_bytes=100MB", "pool.tissue_fraction=0.5"])
    cfg.data.geometries = [GeometryConfig("plane", 0.3, [1, 32, 32], [1, 8, 8]),
                           GeometryConfig("slab", 0.5, [8, 16, 16], [4, 8, 8]),
                           GeometryConfig("cube", 0.2, [16, 16, 16], [4, 4, 4])]
    g = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w")
    shape, levels = (128, 256, 256), []
    for i in range(4):
        n = [s // 2**i for s in shape]
        t = (2**i - 1) / 2  # centre of the first voxel, in voxels of level 0
        z, y, x = (np.arange(k) * 2**i + t for k in n)
        v = 1000 + 100 * z[:, None, None] + 10 * y[None, :, None] + x[None, None]  # the position is in the intensity
        g.create_array(str(i), data=v.astype(np.float32), chunks=(32, 32, 32))
        levels.append(Level(i, str(i), tuple(n), (32,) * 3, "float32", (10.0 * 2**i,) * 3, (10.0 * t,) * 3))

    class Sampled(Sampler):
        def __init__(self, cfg, sets, fetcher, mask_root=None):
            super().__init__(cfg, sets, type("F", (), {"counts": {}})(), mask_root)
            self._pyramids["u/"] = (g, Pyramid("u", list("zyx"), [0, 1, 2], levels))

    filler_module = pytest.importorskip("anyzoom.pool.fill")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(filler_module, "Sampler", Sampled)
        mp.setattr(filler_module, "resolve_sources",
                   lambda cfg, **_: [SourceSet("d", "mri", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])])
        f = filler_module.Filler(cfg, None, tmp_path / "pool")
        f.run(max_blocks=60, log=lambda m: None)
        f.close()
        check_verify(cfg, tmp_path / "pool", mp, g)

    def position(m, shape):  # the intensity expected at the centre of a box
        c = [o / 10 + (n - 1) / 2 * v / 10 for o, n, v in zip(m["origin_um"], shape, m["voxel_um"])]
        return 1000 + 100 * c[0] + 10 * c[1] + c[2]

    with_context, reads, n = 0, {}, 0
    for shard in list_shards(tmp_path / "pool"):
        here = {}
        for x, m in read_shard(shard, context=True):
            n += 1
            assert x.mean() == pytest.approx(position(m, x.shape), rel=1e-4)
            c = m.get("context")
            assert (c is None) == (m["level"] > 1)
            if c:
                with_context += 1
                v = c["voxels"]
                assert c["level"] == m["level"] + 2 and list(v.shape) == c["shape"]
                assert v.mean() == pytest.approx(position(c, v.shape), rel=1e-4)
                assert here.setdefault(m["read_id"], v) is v  # one array for all blocks of the read
                order = {"z": (0, 1, 2), "y": (1, 0, 2), "x": (2, 0, 1)}[m["thin_axis"] or "z"]
                geom = next(q for q in cfg.data.geometries if q.name == m["geometry"])
                for j, ax in enumerate(order):  # a crop around any crop of the block fits, except at the edge of the level
                    size, whole = v.shape[ax], levels[c["level"]].shape[ax]
                    for at in (0, x.shape[ax] - geom.crop[j]):
                        middle = (m["origin_um"][ax] + (at + (geom.crop[j] - 1) / 2) * m["voxel_um"][ax])
                        k = (middle - c["origin_um"][ax]) / c["voxel_um"][ax]
                        assert k - (geom.crop[j] - 1) / 2 >= -0.5 or c["origin_vox"][ax] == 0
                        assert k + (geom.crop[j] - 1) / 2 <= size - 0.5 or c["origin_vox"][ax] + size == whole
            reads.setdefault(m["read_id"], set()).add(shard)
    assert n >= 60 and with_context > 10 and all(len(s) == 1 for s in reads.values())
    assert 0 < pool_stats(tmp_path / "pool")["context_bytes"] < pool_stats(tmp_path / "pool")["bytes"] / 2
    assert all("voxels" not in (m.get("context") or {}) for _, m in read_shard(shard))  # left out unless asked for

    index = read_index(tmp_path / "pool", write_pin(tmp_path / "pool", "a"), lambda *a: True)
    for path, _, _, m in [b for blocks in index.values() for b in blocks][:20]:
        if m.get("context"):
            v = decode_block(read_at(path, *m["context"]["at"]), m["context"])
            assert v.mean() == pytest.approx(position(m["context"], v.shape), rel=1e-4)
