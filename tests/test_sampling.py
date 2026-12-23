"""Weights by distinct tissue (data/sampling.py), and that the default order of the blocks has not changed."""

import collections

import numpy as np
import pytest

pytest.importorskip("torch")
from test_validation import GEOMS, MRI, QUIET, SLAB, _pool

from anyzoom.config import DataConfig, load_config
from anyzoom.data.dataset import PinnedBatches
from anyzoom.data.sampling import Weights, distinct, table
from anyzoom.pool.pins import write_pin
from anyzoom.validation import Rules

NONE = Rules(())


def _meta(origin, asset="a", level=0, voxel=1.0, shape=(16, 32, 32), dataset="d", **kw):
    return {"asset": asset, "level": level, "voxel_um": [voxel] * 3, "origin_um": list(origin), "shape": list(shape),
            "dataset": dataset, **kw}


def test_distinct_tissue_is_counted_once():
    same = [_meta((0, 0, 0))] * 4
    assert distinct(same, NONE) == pytest.approx([0.25] * 4)
    half = [_meta((0, 0, 0)), _meta((0, 0, 16))]  # 48 of 64 voxels along x are different ones
    assert distinct(half, NONE).sum() == pytest.approx(1.5)
    apart = [_meta((0, 0, 0)), _meta((0, 0, 0), asset="b"), _meta((0, 0, 0), level=1), _meta((0, 0, 32))]
    assert distinct(apart, NONE) == pytest.approx([1] * 4)
    # against a count on the voxels, with random blocks of two shapes
    rng, seen = np.random.default_rng(0), np.zeros((40, 80, 80), int)
    metas = [_meta(8 * rng.integers(0, (3, 6, 6)) if i % 2 else 8 * rng.integers(0, (2, 7, 7)),
                   shape=((16, 32, 32), (24, 24, 24))[i % 2]) for i in range(30)]
    for m in metas:
        seen[tuple(slice(int(o), int(o) + n) for o, n in zip(m["origin_um"], m["shape"]))] += 1
    exact = [(1 / seen[tuple(slice(int(o), int(o) + n) for o, n in zip(m["origin_um"], m["shape"]))]).mean() for m in metas]
    assert distinct(metas, NONE) == pytest.approx(exact, abs=0.06)
    assert distinct(metas, NONE).sum() == pytest.approx(sum(exact), rel=0.02)


def test_blanked_tissue_does_not_count():
    rules = Rules.of([{"id": "r", "dandiset": "000243", "patterns": ["*"], "box_mm": {"x": [0.0155, 1]}, "blank": True}])
    a, b = _meta((0, 0, 0), asset="dandi:000243/a"), _meta((0, 0, 0), asset="dandi:000243/b")
    assert rules.kept(a) == 0.5 and distinct([a, a, b], rules) == pytest.approx([0.25, 0.25, 0.5])
    # a box in the middle of a block, given in another scan
    unit = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    shared = {"unit_um": 1, "error_mm": 0, "gap_mm": 0, "gap_voxels": 0,
              "tissue": [{"id": "t", "scan": "s",
                          "box_mm": {"z": [0.0035, 0.0115], "y": [0.0075, 0.0235], "x": [0.0075, 0.0235]}}],
              "scans": [{"id": "s", "axes": "zyx", "pattern": "1/s", "matrix": unit},
                        {"id": "a", "axes": "zyx", "pattern": "1/a", "matrix": unit}]}
    inside = Rules.of([], [shared])
    a, s = _meta((0, 0, 0), asset="dandi:1/a"), _meta((0, 0, 0), asset="dandi:1/s")
    assert distinct([a, a, s], inside) == pytest.approx([7 / 16, 7 / 16, 1])


def _index():
    """Fine blocks side by side, coarse ones on top of each other, and a second dataset in one place only."""
    fine = [_meta((0, 0, 32 * i)) for i in range(400)]
    coarse = [_meta((0, 0, 32 * (i % 25)), level=3, voxel=8.0, asset="c") for i in range(200)]
    other = [_meta((0, 0, 0), dataset="e", asset="e")] * 100
    return {"plane": [("p", 0, 0, m) for m in fine[::2] + coarse[::2] + other],
            "slab": [("p", 0, 0, m) for m in fine[1::2] + coarse[1::2]]}


def test_shares_follow_distinct_tissue_up_to_the_cap():
    data = DataConfig(geometries=GEOMS, sampling="tissue", max_views=2.0)
    w = Weights(_index(), data, NONE)
    assert w.cells == [("d", 0), ("d", 3), ("e", 0)]
    assert w.reached == pytest.approx(w.share, abs=1e-6) and w.share.sum() == pytest.approx(1)
    assert w.distinct[0] == pytest.approx(400) and w.distinct[2] == pytest.approx(1)
    assert w.share[2] == pytest.approx(w.now[2])  # one place: not more than before
    assert w.share[1] <= max(2 * w.distinct[1] / w.distinct.sum(), w.now[1]) + 1e-9
    assert all(v.sum() == pytest.approx(1) for v in w.of_block.values())
    more = Weights(_index(), DataConfig(geometries=GEOMS, sampling="tissue", shares={"d": 0.5, "e": 0.5}), NONE)
    assert more.share[2] == pytest.approx(max(5 * more.distinct[2] / more.distinct.sum(), more.now[2]))  # the cap holds
    with pytest.raises(ValueError, match="shares"):
        Weights(_index(), DataConfig(geometries=GEOMS, sampling="tissue", shares={"d": 1}), NONE)
    assert table(1000, {"A0": None, "A1": w}, w).count("\n") == 1 + 3 + 2


def test_draws_have_their_weights_and_depend_on_the_seed_only():
    w = Weights(_index(), DataConfig(geometries=GEOMS, sampling="tissue"), NONE)
    n = len(w.of_block["plane"])
    count = np.zeros(n)
    for turn in range(200):
        one = np.bincount(w.order("plane", [0, 4, 0, turn]), minlength=n)
        assert one.sum() == n and (np.abs(one - w.of_block["plane"] * n) < 1).all()
        count += one
    assert count / count.sum() == pytest.approx(w.of_block["plane"], abs=2e-4)
    a, b, c = (w.order("plane", s) for s in ([3, 1], [3, 1], [3, 2]))
    assert (a == b).all() and (a != c).any()


def _loader(pool, pin, start=0, steps=24, **kw):
    data = DataConfig(geometries=GEOMS, crops_per_block=3, shard_list=str(pin), **kw)
    return PinnedBatches(pool, data, ["unknown", "mri", "lightsheet"], 8, steps, start_step=start,
                         allowed_licenses=["spdx:CC-BY-4.0"])


def test_a_run_with_weights_continues_after_a_restart_and_the_default_order_is_the_old_one(tmp_path):
    pool = _pool(tmp_path)
    pin = write_pin(pool, "a", data=DataConfig(geometries=GEOMS), crops=12, **QUIET)
    whole, rest = list(_loader(pool, pin, sampling="tissue")), list(_loader(pool, pin, start=10, sampling="tissue"))
    for a, b in zip(whole[10:], rest, strict=True):
        assert (a["block"] == b["block"]).all() and (a["image"] == b["image"]).all()
    ds = _loader(pool, pin)
    ds._order = {}
    for gi, g in enumerate(GEOMS):
        n = len(ds.index[g.name])
        for k in range(30):
            for p in range(8):
                turn, i = divmod((k + p % 3) // 3 * 8 + p, n)
                assert ds.block_for(gi, k, p, 8) == np.random.default_rng([0, 2, gi, turn]).permutation(n)[i]
    assert ds.drawn is None and collections.Counter(m["asset"] for v in ds.index.values() for *_, m in v).keys() == {
        MRI, SLAB.format("MITU01", "21")}


def test_settings_that_make_no_sense_are_refused():
    for over in (["data.sampling=other"], ["data.sampling=tissue"], ["data.shares={d: 1}"],
                 ["data.sampling=tissue", "data.shard_list=x", "data.max_views=0.5"]):
        with pytest.raises(ValueError, match="data"):
            load_config(overrides=[*over, "storage.root=/tmp/x"])
    base = load_config(overrides=["storage.root=/tmp/x"])
    assert base.hash() != load_config(overrides=["storage.root=/tmp/x", "data.sampling=tissue", "data.shard_list=x"]).hash()
