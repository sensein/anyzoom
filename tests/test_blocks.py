"""Block templates: every orientation is stored and cropped at measured resolution (issue 3)."""

import numpy as np
import pytest
import zarr

torch = pytest.importorskip("torch")

from anyzoom.config import DataConfig, GeometryConfig, load_config
from anyzoom.data.dataset import ORIENTATIONS, PoolBatches, crop_block, draw_region
from anyzoom.pool.fill import Sampler, SourceSet, coarsest_fitting_level, orient_shape
from anyzoom.pool.shards import ShardWriter
from anyzoom.sources.dandi import Asset
from anyzoom.sources.ngff import Level, Pyramid

DATA = DataConfig()
CASES = [(g, t) for g in DATA.geometries for t in (("z", "y", "x") if g.oriented else (None,))]


def _pyramid(shape, n=5, voxel=2.0, anisotropy=(1.0, 1.0, 1.0)):
    levels = [Level(i, str(i), tuple(max(s >> i, 1) for s in shape), (128,) * 3, "uint16",
                    tuple(voxel * a * 2**i for a in anisotropy)) for i in range(n)]
    return Pyramid("u", ["z", "y", "x"], [0, 1, 2], levels)


def test_default_templates():
    assert [DATA.template(g) for g in DATA.geometries] == [[16, 512, 512], [64, 256, 256], [160, 160, 160]]
    assert orient_shape([16, 512, 256], 0) == [16, 512, 256]
    assert orient_shape([16, 512, 256], 1) == [512, 16, 256]
    assert orient_shape([16, 512, 256], 2) == [512, 256, 16]


@pytest.mark.parametrize("geom,thin", CASES)
def test_no_axis_is_upsampled(geom, thin):
    rng = np.random.default_rng(0)
    full = DATA.template(geom)
    mags = []
    for _ in range(1000):
        origin, region = draw_region(full, geom.crop, DATA.zoom, rng)
        assert all(r >= c for r, c in zip(region, geom.crop))
        assert all(o >= 0 and o + r <= n for o, r, n in zip(origin, region, full))
        mags.append(region[2] / geom.crop[2])
        # a block cut short by the edge of a level: between the crop size and the template
        short = [int(rng.integers(c, n + 1)) for c, n in zip(geom.crop, full)]
        _, region = draw_region(short, geom.crop, DATA.zoom, rng)
        assert all(c <= r <= n for r, c, n in zip(region, geom.crop, short))
    assert min(mags) < 1.05 and max(mags) > 1.9


def test_small_block_is_an_error():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="too small"):
        draw_region([16, 255, 512], [1, 256, 256], [1.0, 2.0], rng)
    with pytest.raises(ValueError, match="too small"):
        draw_region([15, 256, 256], [16, 128, 128], [1.0, 2.0], rng)


@pytest.mark.parametrize("name,crop,template", [("plane", [1, 32, 32], [16, 64, 64]), ("slab", [8, 16, 16], [32, 32, 32]),
                                                ("cube", [16, 16, 16], [32, 32, 32])])
def test_ramp_gradient_per_micrometre(name, crop, template):
    """Intensity rises by a known amount per um on each axis; every crop must report the same gradients."""
    rng = np.random.default_rng(1)
    grad, voxel = np.array([3.0, 5.0, 7.0]), np.array([2.0, 3.0, 0.5])
    for thin in ("z", "y", "x") if name != "cube" else (None,):
        shape = orient_shape(template, "zyx".index(thin or "z"))
        axes = [np.arange(n) * v * g for n, v, g in zip(shape, voxel, grad)]
        block = 1 + axes[0][:, None, None] + axes[1][None, :, None] + axes[2][None, None, :]
        order = ORIENTATIONS[thin or "z"]
        for _ in range(20):
            t, vox, *_ = crop_block(block, voxel, crop, thin, [1.0, 2.0], rng)
            assert list(t.shape) == crop
            for ax in range(3):
                if crop[ax] == 1:
                    assert vox[ax] == voxel[order[ax]]
                    continue
                measured = torch.diff(t, dim=ax).numpy() / vox[ax]
                assert np.allclose(measured, grad[order[ax]], rtol=1e-2)


def test_level_must_hold_the_crop():
    strip = _pyramid((2048, 2048, 42371), n=8)
    assert coarsest_fitting_level(strip, [1, 256, 256]) == 3
    assert coarsest_fitting_level(strip, [16, 128, 128]) == 4
    assert coarsest_fitting_level(_pyramid((100, 100, 100)), [1, 256, 256]) == -1


def _sampler(shape, tmp_path, geometries=None, n_levels=4):
    cfg = load_config(overrides=[f"storage.root={tmp_path}", "pool.tissue_fraction=0"])
    if geometries:
        cfg.data.geometries = geometries
    s = Sampler(cfg, [SourceSet("d", "mri", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])], fetcher=None)
    g = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w")
    pyr = _pyramid(shape, n_levels)
    for lv in pyr.levels:
        g.create_array(lv.path, shape=lv.shape, chunks=(32, 32, 32), dtype="uint16", fill_value=1)
    s._pyramids["u/"] = (g, pyr)
    return cfg, s


def test_sampler_stores_every_template_and_orientation(tmp_path):
    geoms = [GeometryConfig("plane", 0.3, [1, 32, 32], [1, 8, 8]), GeometryConfig("slab", 0.5, [8, 16, 16], [4, 8, 8]),
             GeometryConfig("cube", 0.2, [16, 16, 16], [8, 8, 8])]
    cfg, s = _sampler((40, 160, 160), tmp_path, geoms)
    seen: dict = {}
    for i in range(300):
        block, meta = s.sample((0, 0, 0, i))[0]
        g = next(g for g in geoms if g.name == meta["geometry"])
        thin = meta["thin_axis"]
        assert (thin is None) == (g.name == "cube")
        shape = [block.shape[a] for a in ORIENTATIONS[thin or "z"]]
        assert all(c <= n <= t for c, n, t in zip(g.crop, shape, cfg.data.template(g)))
        seen[(g.name, thin)] = seen.get((g.name, thin), 0) + 1
    assert len(seen) == 7
    metas = [m for i in range(600) for m in s.plan((1, 0, 0, i))[2]]
    share = {g.name: np.mean([m["geometry"] == g.name for m in metas]) for g in geoms}
    assert all(abs(share[g.name] - g.weight) < 0.1 for g in geoms), share  # shares of blocks, not of reads


def test_small_levels_serve_packed_crops(tmp_path):
    """With a smallest crop, a level down to half of it in size is used; the block is then the whole level."""
    _, s = _sampler((20, 20, 20), tmp_path, [GeometryConfig("cube", 1.0, [32, 32, 32], [8, 8, 8], [24, 24, 24], [32, 32, 32])])
    block, meta = s.sample((0, 0, 0, 0))[0]
    assert block.shape == (20, 20, 20) and meta["shape"] == [20, 20, 20]


def test_sampler_refuses_an_asset_smaller_than_the_crop(tmp_path):
    _, s = _sampler((20, 20, 20), tmp_path, [GeometryConfig("plane", 1.0, [1, 32, 32], [1, 8, 8])])
    with pytest.raises(ValueError, match="room for a plane crop"):
        s.sample((0, 0, 0, 0))


def _add(w, value, geometry, thin, shape):
    meta = {"dataset": "d", "modality": "mri", "level": 0, "voxel_um": [1.0, 1.0, 1.0], "license": "spdx:CC-BY-4.0"}
    if geometry:
        meta |= {"geometry": geometry, "thin_axis": thin}
    w.add(np.full(shape, value, np.uint16), meta)


def test_loader_serves_each_geometry_from_its_own_blocks(tmp_path):
    w = ShardWriter(tmp_path / "pool" / "w00", max_bytes=10**9, shard_bytes=10**9)
    _add(w, 1, "plane", "y", (64, 16, 64))
    _add(w, 2, "slab", "x", (32, 32, 32))
    _add(w, 3, None, None, (64, 64, 64))  # a block of an older pool
    _add(w, 4, "plane", "z", (16, 31, 64))  # smaller than the crop
    _add(w, 5, "other", "z", (64, 64, 64))
    w.close()
    data = DataConfig(geometries=[GeometryConfig("plane", 0.4, [1, 32, 32], [1, 8, 8]),
                                  GeometryConfig("slab", 0.6, [8, 16, 16], [4, 8, 8])], crops_per_block=3)
    it = iter(PoolBatches(tmp_path / "pool", data, ["unknown", "mri"], batch_size=4, buffer_blocks=4))
    count = {"plane": 0, "slab": 0}
    for _ in range(60):
        b = next(it)
        assert (b["image"] == {"plane": 1, "slab": 2}[b["geometry"]]).all()
        assert (b["spacing_um"] >= 1.0).all()
        count[b["geometry"]] += 1
    assert 10 < count["plane"] < 40


def test_loader_reports_a_missing_geometry(tmp_path):
    w = ShardWriter(tmp_path / "pool" / "w00", max_bytes=10**9, shard_bytes=10**9)
    _add(w, 1, "plane", "y", (64, 16, 64))
    w.close()
    data = DataConfig(geometries=[GeometryConfig("slab", 1.0, [8, 16, 16], [4, 8, 8])])
    with pytest.raises(TimeoutError, match="slab"):
        next(iter(PoolBatches(tmp_path / "pool", data, ["unknown"], batch_size=1, wait_s=0.2, log=lambda m: None)))


def test_config_refuses_upsampling_and_small_blocks():
    with pytest.raises(ValueError, match="upsampled"):
        load_config(overrides=["data.zoom=[0.5, 2.0]"])
    with pytest.raises(ValueError, match="smaller than crop"):
        load_config(overrides=["data.geometries=[{name: a, crop: [1, 64, 64], patch: [1, 8, 8], block: [4, 32, 64]}]"])
