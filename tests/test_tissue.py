"""Tissue masks, block placement and dataset shares (issue 6)."""

import json

import numpy as np
import pytest
import zarr

from anyzoom.config import GeometryConfig, load_config
from anyzoom.pool.fill import Sampler, SourceSet, dataset_probs
from anyzoom.pool.shards import ShardWriter, pool_stats
from anyzoom.pool.tissue import MaskStore, mask_level, opening, otsu, tissue_fraction, tissue_mask
from anyzoom.sources.dandi import Asset
from anyzoom.sources.ngff import Level, Pyramid

RNG = np.random.default_rng(0)


def _volume(shape=(48, 48, 96), background=110.0, sd=5.0, tissue=900.0, start=62):
    """Camera background with tissue in the right third."""
    v = RNG.normal(background, sd, shape)
    v[:, :, start:] = RNG.normal(tissue, 60, (*shape[:2], shape[2] - start))
    return v.clip(1).astype(np.uint16)


def test_background_is_not_tissue():
    m = tissue_mask(_volume(), "lightsheet")
    assert tissue_fraction(m, [0, 0, 0], [48, 48, 48], [48, 48, 96]) == 0  # noisy background, every voxel nonzero
    assert tissue_fraction(m, [0, 0, 70], [48, 48, 26], [48, 48, 96]) == 1
    assert not tissue_mask(RNG.normal(110, 5, (32, 32, 32)).astype(np.uint16), "lightsheet").any()
    assert not tissue_mask(np.zeros((8, 8, 8), np.uint16), "mri").any()


def test_scattered_light_around_a_slab_is_not_tissue():
    """Background near 10, tissue near 900, and between them a zone that decays from 90 to 30, as in DANDI:000108."""
    z, _, x = np.mgrid[:40, :60, :80]
    tissue = (abs(z - 20) < 5) & (x > 12) & (x < 68)
    v = np.where((x > 12) & (x < 68), 12 + 80 * np.exp(-np.maximum(abs(z - 20) - 5, 0) / 9), 10.0)
    v = np.where(tissue, 900, v) * np.exp(RNG.normal(0, 0.15, v.shape))
    m = tissue_mask(v.astype(np.uint16), "lightsheet")
    assert (m & tissue).sum() > 0.95 * tissue.sum() and (m & ~tissue).sum() < 0.25 * tissue.sum()


def test_uneven_tissue_is_kept_whole():
    """Tissue whose intensity varies by a factor of two has no second class."""
    v = _volume((40, 40, 80), start=20)
    v[:, :20, 20:] = v[:, :20, 20:] // 2
    assert tissue_fraction(tissue_mask(v, "lightsheet"), [0, 0, 24], [40, 40, 56], v.shape) > 0.98


def test_volume_without_background_is_all_tissue():
    v = RNG.normal(20000, 1500, (40, 40, 40))
    yy, xx = np.mgrid[:40, :40] - 19.5
    inside = np.broadcast_to(yy**2 + xx**2 < 19**2, v.shape)  # a circular X-ray field of view in zero padding
    m = tissue_mask(np.where(inside, v, 0).astype(np.uint16), "xray")
    assert (m == inside).all()


def test_otsu_and_opening():
    x = np.concatenate([RNG.normal(0, 1, 5000), RNG.normal(10, 1, 5000)])
    t, sep, gap = otsu(x)
    assert 3 < t < 7 and sep > 0.9 and gap == pytest.approx(10, abs=0.3)
    assert otsu(RNG.normal(0, 1, 100_000))[1] == pytest.approx(2 / np.pi, abs=0.02)
    m = np.zeros((9, 9, 9), bool)
    m[2:7, 2:7, 2:7] = True
    speck = m.copy()
    speck[0, 0, 0] = True
    assert opening(speck).sum() < m.sum() + 1 and not opening(speck)[0, 0, 0] and opening(speck)[4, 4, 4]


def test_fraction_maps_levels_by_proportion():
    m = np.zeros((4, 4, 4), bool)
    m[:, :, 2:] = True
    assert tissue_fraction(m, [0, 0, 0], [8, 8, 32], [32, 32, 32]) == 0.5
    assert tissue_fraction(m, [0, 0, 12], [8, 8, 8], [32, 32, 32]) == 0.5
    assert tissue_fraction(m, [0, 0, 16], [8, 8, 16], [32, 32, 32]) == 1


def _pyr(shapes, um):
    return Pyramid("u", list("zyx"), [0, 1, 2], [Level(i, str(i), s, (32,) * 3, "uint16", (v,) * 3)
                                                 for i, (s, v) in enumerate(zip(shapes, um))])


def test_mask_level():
    assert mask_level(_pyr([(4000,) * 3, (400,) * 3, (200,) * 3], [10.0, 90.0, 180.0])) == 1
    assert mask_level(_pyr([(4000,) * 3, (2000,) * 3], [10.0, 20.0])) == -1


@pytest.fixture
def sampler(tmp_path):
    cfg = load_config(overrides=[f"storage.root={tmp_path}"])
    cfg.data.geometries = [GeometryConfig("slab", 1.0, [4, 8, 8], [4, 8, 8])]
    s = Sampler(cfg, [SourceSet("d", "lightsheet", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])], None, tmp_path / "masks")
    g = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w")
    g.create_array("0", data=_volume(), chunks=(32, 32, 32))
    s._pyramids["u/"] = (g, _pyr([(48, 48, 96)], [50.0]))
    return s


def test_blocks_are_placed_in_tissue(sampler, tmp_path):
    metas = [sampler.plan((0, 0, 0, i))[2][0] for i in range(400)]
    drawn = [m["tissue_fraction"] for m in metas if m["tissue_draw"]]
    assert 0.80 < len(drawn) / 400 < 0.90 and min(drawn) >= 0.5
    uniform = [m["tissue_fraction"] for m in metas if not m["tissue_draw"]]
    assert min(uniform) == 0 and max(uniform) < 0.5 and any(f > 0 for f in uniform)  # background and edges
    assert 0.8 <= np.mean([m["tissue_fraction"] >= 0.5 for m in metas]) <= 0.9
    assert len(list((tmp_path / "masks").glob("*.npz"))) == 1
    again = MaskStore(tmp_path / "masks").get("u/", None, None, "lightsheet")  # read from disk, not computed
    assert (again.array() == sampler.masks.get("u/", None, None, "lightsheet").array()).all()
    stats = sampler.masks.get("u/", None, None, "lightsheet").stats
    assert again.stats == stats and stats[1] > 0
    block, meta = sampler.sample((0, 0, 0, 0))[0]
    assert list(block.shape) == meta["shape"]
    assert meta["log_stats"] == [round(v, 4) for v in stats]  # for data.normalization: acquisition


def test_blocks_without_data_are_not_placed(sampler):
    v = _volume()
    v[:, :, :40] = 0  # padding outside the field of view
    g = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w")
    g.create_array("0", data=v, chunks=(32, 32, 32))
    sampler._pyramids["u/"] = (g, sampler._pyramids["u/"][1])
    for i in range(100):
        block, _ = sampler.sample((0, 0, 0, i))[0]
        assert np.count_nonzero(block) >= 0.2 * block.size


def test_an_unusable_store_is_skipped_once(sampler, capsys):
    from anyzoom.sources.ngff import IncompletePyramidError

    good = sampler.sets[0].assets[0]
    sampler.sets[0].assets = [Asset("", "broken", "b/", "zarr", "b", 1), good]
    sampler.asset_probs = [np.array([0.5, 0.5])]
    opened, real = [], sampler.pyramid

    def pyramid(asset):
        opened.append(asset.path)
        if asset.path == "broken":
            raise IncompletePyramidError("level 1 is missing")
        return real(asset)

    sampler.pyramid = pyramid
    assert all(sampler.plan((0, 0, 0, i))[2][0]["asset"].endswith("/a") for i in range(20))
    assert opened.count("broken") == 1 and capsys.readouterr().out.count("skipping") == 1


def test_pool_reports_the_tissue_share(tmp_path):
    w = ShardWriter(tmp_path / "w00", max_bytes=10**9, shard_bytes=10**9)
    for f in (0.0, 0.2, 0.7, 1.0, None):
        w.add(np.zeros((4, 4, 4), np.uint16), {"dataset": "d", "tissue_fraction": f})
    w.close()
    stats = pool_stats(tmp_path)["tissue_share"]["d"]
    assert stats["half_or_more"] == 0.5 and sum(stats["blocks_per_tenth"]) == 4
    json.dumps(stats)


def test_every_modality_gets_the_floor():
    def sets(*items):
        return [SourceSet(str(i), m, 1.0, [Asset("", "", "", "zarr", "", int(b))]) for i, (m, b) in enumerate(items)]

    p = dataset_probs(sets(("lightsheet", 376.7e12), ("mri", 3e9), ("xray", 5e12)), 0.5, 0.05)
    assert p.sum() == pytest.approx(1) and p.min() == pytest.approx(0.05) and p[2] > p[1]
    # the floor holds for the modality, not for each dataset in it
    p = dataset_probs(sets(("lightsheet", 376.7e12), ("mri", 3e9), ("mri", 3e9), ("xray", 5e12)), 0.5, 0.05)
    assert p[1] + p[2] == pytest.approx(0.05) and p[1] == pytest.approx(p[2])
    # raising one modality must not push another below the floor
    p = dataset_probs(sets(("a", 1e14), ("b", 1e6), ("c", 0.31e12)), 0.5, 0.05)
    assert min(p) >= 0.05 - 1e-12 and p.sum() == pytest.approx(1)
