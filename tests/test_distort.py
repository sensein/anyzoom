"""Distortions of the tissue: where points land, the voxel size, labels, no data, and the two samplers against each other."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from anyzoom.config import DataConfig, GeometryConfig, load_config
from anyzoom.data import augment, distort, fast
from anyzoom.data.dataset import ORIENTATIONS, _Crops, crop_block

CONFIG = Path(__file__).parents[1] / "configs" / "distort.yaml"
ALL = yaml.safe_load(CONFIG.read_text())["data"]["distort"]
KINDS = ("rotate", "mirror", "stretch", "shear", "depth_shear", "bend", "joint", "crack", "tear",
         "squeeze", "wrong_size", "opening")
VOXEL = np.array([20.0, 28.0, 20.0])


def only(*kinds, **more):
    """Every crop gets these kinds and no others."""
    return {**ALL, **{f"{k}_prob": float(k in kinds) for k in KINDS}, **more}


def field(cfg, crop, seed=0, shape=None, zoom=1.0, voxel=VOXEL, thin="z", **kw):
    shape = shape or [max(2 * c, 16) for c in crop]
    return distort.draw(cfg, shape, voxel, crop, zoom, np.array(shape) / 2 * voxel, "lightsheet", ORIENTATIONS[thin],
                        np.random.default_rng(seed), **kw)


def coordinates(shape):
    """Three volumes that hold the z, y and x of each voxel, plus 1."""
    return [np.broadcast_to((np.arange(n, dtype=np.float32) + 1).reshape([-1 if a == i else 1 for a in range(3)]), shape).copy()
            for i, n in enumerate(shape)]


@pytest.mark.parametrize("crop", [[1, 64, 64], [16, 48, 48], [40, 40, 40]])
@pytest.mark.parametrize("kinds", [("rotate",), ("mirror",), ("stretch", "shear"), ("bend",),
                                   ("rotate", "stretch", "bend", "mirror")])
def test_a_grid_lands_where_the_field_says_and_the_inverse_finds_it(crop, kinds):
    for seed in range(4):
        f = field(only(*kinds), crop, seed, voxel=VOXEL * 8)
        volumes = coordinates([max(2 * c, 16) for c in crop])
        shown = np.stack([distort.warp(torch.from_numpy(v), f).numpy() for v in volumes], -1) - 1
        at = np.random.default_rng(seed).integers(0, crop, (200, 3))
        want = f.voxels(f.branches(f.points(at))[0])
        got = shown[tuple(at.T)]
        assert np.abs(got - want.clip(0)).max() < 0.15  # voxels: the field is linear between the points of the lattice
        back = f.inverse(want)
        assert np.abs(back - at).max() < 1e-3 and not np.isnan(back).any()


@pytest.mark.parametrize("kind", ["joint", "crack", "opening", "tear"])
def test_the_inverse_of_broken_tissue(kind):
    seen = 0
    for seed in range(12):
        f = field(only(kind, "rotate"), [16, 48, 48], seed, voxel=VOXEL * 4)
        at = np.random.default_rng(seed).integers(0, f.crop, (300, 3))
        a, b, s, t = f.branches(f.points(at))
        wa, wb = f.shares(s, t)
        assert set(np.round(wa + wb, 9)) <= {0, 1}
        for p, w in ((a, wa), (b, wb)):
            clear = w > 0.99
            back = f.inverse(f.voxels(p[clear]))
            one = np.abs(back - at[clear]).max(1) < 1e-3
            assert (one | (kind == "joint")).all() and not np.isnan(back).any()  # doubled tissue at a joint has two places
            seen += one.sum()
    assert seen > 1000


def test_image_and_labels_get_the_same_field():
    x = np.zeros((32, 96, 96), np.float32) + 100
    x[8:24, 20:50, 30:70] = 900
    labels = (x > 500).astype(np.int16) + 3
    for seed in range(6):
        f = field(only("rotate", "bend", "stretch", "crack"), [16, 48, 48], seed, shape=list(x.shape), voxel=VOXEL * 8)
        image = distort.warp(torch.from_numpy(x), f)
        y = distort.warp(torch.from_numpy(labels), f, nearest=True)
        assert y.dtype == torch.int16 and set(y.unique().tolist()) <= {0, 3, 4}
        assert ((y == 0) == (image == 0)).float().mean() == 1  # the gap
        clear = ((image - 100).abs() < 0.01) | ((image - 900).abs() < 0.01)
        assert clear.float().mean() > 0.5 and ((y == 4) == (image > 500))[clear & (y > 0)].all()


def test_the_model_is_told_the_mean_voxel_size():
    f = field(only("stretch"), [16, 48, 48], 3)
    factors = np.diag(f.matrix)
    assert np.abs(factors - 1).max() > 0.01 and np.allclose(f.voxel_um(), VOXEL * factors)
    v, base = coordinates([32, 96, 96]), f.spacing
    # measured on the picture: a step of one voxel of the crop, in um of the tissue
    for ax in range(3):
        shown = distort.warp(torch.from_numpy(v[ax]), f).numpy()
        assert np.isclose(np.diff(shown, axis=ax).mean() * VOXEL[ax], f.voxel_um()[ax], rtol=1e-4)
    # turned by 90 degrees the sizes change places, and any turn leaves the volume of a voxel about the same
    quarter = distort._spacing(distort.rotation([1, 0, 0], math.pi / 2), VOXEL)
    assert np.allclose(quarter, VOXEL[[0, 2, 1]]) and np.allclose(base, VOXEL)
    for seed in range(20):
        g = field(only("rotate", "stretch", "shear", "bend"), [16, 48, 48], seed, voxel=VOXEL * 8)
        size, cosine = g.local()
        assert np.allclose(size.mean(0), g.voxel_um()) and np.abs(size / g.voxel_um() - 1).max() < 0.25
        assert np.abs(cosine).max() < 0.35


def test_a_squeeze_is_told_and_a_wrong_size_is_not():
    alike = 0
    for seed in range(30):
        f, w = (field(only(kind), [16, 48, 48], seed) for kind in ("squeeze", "wrong_size"))
        by = np.diag(f.matrix)
        assert (by >= 0.89).all() and (by <= 1.08).all() and np.abs(by - 1).max() > 0 and np.allclose(f.voxel_um(), VOXEL * by)
        alike += by[0] == by[1] != 1 and by[2] == 1  # y and z
        assert np.allclose(w.voxel_um(), VOXEL) and np.allclose(w.local()[0], VOXEL * w.wrong)
        assert (w.wrong >= 0.89).all() and (w.wrong <= 1.08).all() and (w.wrong != 1).any()
    assert 3 < alike < 20


@pytest.mark.parametrize("strength", [1.0, 2.0, 4.0])
def test_bends_do_not_fold_over_at_any_strength(strength):
    for seed in range(20):
        crop, shape = [([40, 40, 40], [400] * 3), ([1, 256, 256], [16, 512, 512])][seed % 2]
        f = field(only("bend", bend_strength=strength), crop, seed, shape, voxel=np.full(3, 100.0))
        volume = np.linalg.det(f._steps() / f.spacing)
        assert f.zoom == 1 and np.abs(volume - 1).max() < 0.02  # and hardly compress


def test_beside_a_tear_the_tissue_is_pushed_aside_and_nothing_is_lost():
    several = 0
    for seed in range(40):
        f = field(only("opening"), [1, 256, 256], seed, voxel=np.full(3, 100.0))
        if f is None or not f.openings:
            continue
        several += len(f.openings) > 1
        for o in f.openings:
            across = o.centre + np.outer(np.linspace(-1.1, 1.1, 2001) * (o.half + o.reach), o.edge.normal)
            a, b, s, t = f.branches(across @ f.turn)
            wa, wb = f.shares(s, t)
            gap = (wa + wb) == 0
            step = 2.2 * (o.half + o.reach) / 2000
            assert abs(gap.sum() * step - 2 * o.half) < 3 * step and 2 * o.half <= min(2500, o.length / 5)
            place = np.where(wb[:, None] > 0, b, a)[~gap] @ o.edge.normal
            moves = np.diff(place)
            assert (moves > 0).all() and moves.max() < 2.6 * step + 1e-6  # in order, without a jump across the opening
            assert np.allclose(np.where(wb[:, None] > 0, b, a)[[0, -1]], across[[0, -1]])  # far from it nothing has moved
    assert several > 5


def test_a_bend_turns_a_fine_crop_and_bends_a_coarse_one():
    def bent(scale):
        """How far a crop is from a straight one, in voxels, and by how many degrees it is turned."""
        off, turned = [], []
        for seed in range(30):
            f = field(only("bend"), [1, 128, 128], seed, voxel=np.full(3, scale))
            q = f.points(np.stack(np.meshgrid([0], np.arange(0, 128, 8), np.arange(0, 128, 8), indexing="ij"), -1).reshape(-1, 3))
            p = f.branches(q)[0]
            fit, *_ = np.linalg.lstsq(np.c_[q, np.ones(len(q))], p, rcond=None)
            turned.append(np.degrees(np.abs(fit[1, 2] - fit[2, 1]) / 2))
            off.append(np.abs(np.c_[q, np.ones(len(q))] @ fit - p).max() / scale)
        return np.median(off), np.median(turned)
    (fine, a), (coarse, b) = bent(3.0), bent(200.0)
    assert fine < 0.1 and coarse > 10 * fine and coarse > 0.5 and a > 0.5 and b > 0.2


@pytest.mark.parametrize("thin", ["z", "y", "x"])
@pytest.mark.parametrize("crop", [[1, 64, 64], [16, 32, 32], [40, 40, 40]])
def test_the_compiled_sampler_is_the_same_to_the_rounding_of_half_precision(monkeypatch, crop, thin):
    pytest.importorskip("numba")
    rng, order = np.random.default_rng(0), ORIENTATIONS[thin]
    thick = [max(2 * c, 16) for c in crop]
    shape = [thick[order.index(i)] for i in range(3)]
    block = rng.integers(1, 40000, shape).astype(np.uint16)
    block[rng.random(shape) < 0.02] = 0
    block[:, :5] = 0
    for seed in range(12):
        kind = ("joint", "crack", "opening", "tear", "bend")[seed % 5]
        f = field(only("rotate", "mirror", "stretch", kind), crop, seed, thick, thin=thin)
        place = ([0, 0, 0], thick)
        a = crop_block(block, VOXEL, crop, thin, None, place=place, bend=f)
        with monkeypatch.context() as m:
            m.setattr(fast, "numba", None)
            b = crop_block(block, VOXEL, crop, thin, None, place=place, bend=f)
        signed = crop_block((block // 2).astype(np.int16), VOXEL, crop, thin, None, place=place, bend=f)[0]
        assert torch.equal(signed, crop_block(block // 2, VOXEL, crop, thin, None, place=place, bend=f)[0])
        assert a[0].dtype == torch.half and b[0].dtype == torch.float32 and np.array_equal(a[1], b[1])
        x, y = a[0].float(), b[0]
        assert ((x == 0) != (y == 0)).float().mean() < 1e-3
        both = (x > 0) & (y > 0)
        assert ((x - y).abs() / y)[both].max() < 1.1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_same_on_the_gpu():
    x = torch.from_numpy(np.random.default_rng(0).integers(1, 9000, (32, 96, 96)).astype(np.float32))
    for seed in range(10):
        f = field(only("rotate", "bend", ("joint", "crack")[seed % 2]), [16, 48, 48], seed)
        a, b = distort.warp(x, f), distort.warp(x.cuda(), f).cpu()
        assert ((a == 0) == (b == 0)).float().mean() > 0.9999 and (a - b).abs().max() < 1
        labels = (x > 4000).short()
        assert (distort.warp(labels, f, True) == distort.warp(labels.cuda(), f, True).cpu()).float().mean() > 0.9999


@pytest.mark.parametrize("code", ["compiled", "torch"])
def test_no_data_stays_no_data_and_is_not_mixed_in(monkeypatch, code):
    if code == "torch":
        monkeypatch.setattr(fast, "numba", None)
    elif fast.numba is None:
        pytest.skip("needs numba")
    block = np.full((32, 96, 96), 5000, np.uint16)
    block[:, :, :40] = 0
    for seed in range(10):
        f = field(only("rotate", "stretch", ("bend", "joint", "tear", "opening")[seed % 4]), [16, 48, 48], seed)
        t = crop_block(block, VOXEL, [16, 48, 48], "z", None, place=([0, 0, 0], [32, 96, 96]), bend=f)[0].float()
        assert ((t == 0) | ((t - 5000).abs() < 0.01)).all() and (t == 0).any() and (t > 0).any()


def test_corners_hold_tissue_and_a_full_block_only_turns_by_right_angles():
    block = np.full((160, 160, 160), 7, np.uint16)
    for seed in range(60):
        zoom = np.random.default_rng(seed).uniform(1, 2)
        crop = ([1, 64, 64], [16, 64, 64], [64, 64, 64])[seed % 3]
        shape = ([16, 128, 128], [64, 128, 128], [128, 128, 128])[seed % 3]
        f = field(only("rotate", "stretch", "bend", "shear"), crop, seed, shape, zoom)
        assert (distort.warp(torch.from_numpy(block[tuple(map(slice, shape))].astype(np.float32)), f) - 7).abs().max() < 1e-4
        a = np.moveaxis(f.lattice()[:3], 0, -1)
        inside = a[tuple(slice(0, None if c == 1 else -1) for c in crop)]
        assert inside.min() > -0.5 and (inside.reshape(-1, 3).max(0) < np.array(shape) - 0.5).all()
        assert 1 <= f.zoom <= zoom and f.zoom > 0.85 * zoom - 1e-9
    for seed in range(20):
        f = field(only("rotate"), [1, 64, 64], seed, [16, 128, 128], 2.0, voxel=np.full(3, 20.0))
        angle = np.degrees(np.arctan2(f.turn[1, 2], f.turn[2, 2])) % 90
        assert min(angle, 90 - angle) < 3


def test_a_block_no_larger_than_the_crop_is_left_alone():
    block, kept = np.full((64, 128, 256), 7, np.uint16), 0
    for seed in range(60):
        f = field({**ALL, "rotate_prob": 1.0}, [16, 128, 128], seed, block.shape)
        kept += f is None
        shown = np.full(1, 7) if f is None else distort.warp(torch.from_numpy(block.astype(np.float32)), f).numpy()
        assert ((shown == 0) | (np.abs(shown - 7) < 1e-3)).all()
    assert kept
    for seed in range(20):
        assert field(ALL, [80, 80, 80], seed, [80, 80, 80]) is None


def test_a_mirrored_crop_at_zoom_1_is_not_interpolated():
    x = np.random.default_rng(0).integers(1, 60000, (32, 96, 96)).astype(np.float32)
    f = field(only("mirror"), [16, 48, 48], 1)
    got, plain = distort.warp(torch.from_numpy(x), f).numpy(), x[8:24, 24:72, 24:72]
    assert any(np.array_equal(got, np.flip(plain, ax)) for ax in range(3))
    assert field(only("mirror"), [16, 48, 48], 1, mirror=False) is None
    assert distort.sided(["left_thalamus"]) and distort.sided(["ctx-rh-insula"])
    assert not distort.sided(["cleft", "thalamus", "bright"])


def test_the_shift_at_a_joint_is_as_measured():
    draws = (field(only("joint"), [40, 40, 40], i, shape=[400] * 3, voxel=np.full(3, 20.0)) for i in range(400))
    shifts = np.abs([f.shift for f in draws])
    assert np.allclose(np.median(shifts, 0), [30, 10, 40], rtol=0.35)
    assert (np.percentile(shifts, 95, 0) < [90, 460, 170]).all() and (np.percentile(shifts, 95, 0) > [50, 150, 90]).all()


def test_the_step_in_brightness_is_at_the_joint():
    rng = np.random.default_rng(0)
    x = rng.uniform(900, 1100, (16, 48, 48)).astype(np.float32)
    checked = 0
    for seed in range(20):
        f = field(only("rotate", "joint", joint_fade_um=[20.0, 40.0], joint_step=0.4), [16, 48, 48], seed)
        cfg = {"noise_prob": 0, "bias_prob": 0, "seam_prob": 0.15, "seam_step": 0.0}
        p = augment.draw(x, "lightsheet", cfg, np.random.default_rng(seed), seam=f.seam())
        step = p[augment._AT["seam_step"]]
        u = [v.numpy()[0] for v in augment.positions(x.shape)]
        gain = np.log(augment._instrument_at(np.ones(x.shape, np.float32), p, np.zeros(x.shape, np.float32), u)).reshape(x.shape)
        at = np.stack(np.meshgrid(*map(np.arange, x.shape), indexing="ij"), -1)
        s = f.branches(f.points(at))[2]
        far = np.abs(s) > 2
        if (s > 0).any() and (s < 0).any() and abs(step) > 0.05:
            assert np.allclose(gain[far], np.where(s > 0, step, -step)[far] / 2, atol=1e-3)
            checked += 1
        assert augment.draw(x, "lightsheet", {**cfg, "seam_prob": 0}, np.random.default_rng(seed),
                            seam=f.seam())[augment._AT["seam_step"]] == 0
    assert checked > 5


def _loader(distort_cfg):
    g = [GeometryConfig("slab", 1.0, [16, 32, 32], [4, 8, 8])]
    return _Crops(DataConfig(geometries=g, distort=distort_cfg), ["unknown", "lightsheet"], 0, None, None), g[0]


META = {"asset": "a", "voxel_um": [2.4, 3.4, 2.4], "origin_um": [0.0] * 3, "geometry": "slab", "thin_axis": "y", "level": 1,
        "modality": "lightsheet", "key": [0], "origin_vox": [0, 0, 0]}


def test_the_loader_gives_the_same_sample_for_the_same_seed_and_the_old_one_when_nothing_is_drawn():
    block = np.random.default_rng(0).integers(1, 5000, (64, 64, 64)).astype(np.uint16)
    (plain, g), (never, _), (bent, _) = _loader({}), _loader(only()), _loader(ALL)
    differ = 0
    for seed in range(12):
        a, b, c, d = (s.sample(block, META, g, np.random.default_rng([7, seed])) for s in (plain, never, bent, bent))
        assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        assert torch.equal(c[0], d[0]) and np.array_equal(c[1], d[1]) and np.array_equal(c[2], d[2])
        differ += not torch.equal(a[0], c[0])
        assert c[0].shape == a[0].shape and np.abs(np.log(c[2] / a[2])).max() < 0.5
    assert differ > 6


def test_the_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train: {samples: 256000}\n")
    base, on = load_config(p), load_config([p, CONFIG])
    assert base.data.distort == {} and on.data.distort == ALL
    assert base.hash() != on.hash() != load_config([p, CONFIG], ["data.distort.stretch=0.05"]).hash()
    old = dataclasses.replace(base)
    assert old.hash() == base.hash() and "distort" in base.to_dict()["data"]
    with pytest.raises(ValueError, match="missing"):
        load_config(p, ["data.distort={rotate_prob: 1.0}"])
    with pytest.raises(ValueError, match="context"):
        load_config([p, CONFIG], ["data.context_prob=0.5"])
