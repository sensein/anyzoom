"""Intensity augmentation: noise against voxel size, no-data voxels, output range and normalization (issue 14)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anyzoom.config import DataConfig, load_config
from anyzoom.data import augment as A
from anyzoom.data.dataset import crop_block
from anyzoom.pool.tissue import log_stats

CFG = DataConfig().augment
SHAPES = [(1, 64, 64), (16, 32, 32), (24, 24, 24)]


def _image(shape, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(6, 0.5, shape).astype(np.float32)
    x[..., : shape[-1] // 4] = 0  # no data
    return torch.from_numpy(x)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("modality", ["lightsheet", "xray", "mri"])
@pytest.mark.parametrize("normalization", ["window", "acquisition"])
def test_range_and_no_data(shape, modality, normalization):
    x = _image(shape)
    for i in range(20):
        y = A.augment(x.clone(), modality, CFG, np.random.default_rng(i), level=i % 7, stats=(6.0, 0.5),
                      normalization=normalization)
        assert y.shape == x.shape and y.dtype == torch.float32 and torch.isfinite(y).all()
        assert 0 <= y.min() and y.max() <= 1
        assert (y[x == 0] == 0).all()  # also after inversion, which would turn it to 1


def _draw(x, modality="mri", seed=0, stats=None, **cfg):
    """Parameters with every optional step off, except those in `cfg`."""
    off = {k: 0.0 for k in ("noise_prob", "bias_prob", "seam_prob", "invert_prob", "monotone_prob", "quantize8_prob",
                            "missing_prob")}
    p = A.draw(x, modality, {**CFG, **off, **cfg}, np.random.default_rng(seed), stats=stats)
    return torch.from_numpy(p)[None]


def test_the_window_does_not_depend_on_no_data_voxels():
    x = _image((1, 64, 64))
    for i in range(8):  # with and without the log
        whole, part = (A.render(v[None], _draw(v, seed=i))[0] for v in (x, x[..., 16:]))
        assert torch.allclose(whole[..., 16:], part, atol=1e-6)


def test_a_batch_is_rendered_as_its_samples_are_one_at_a_time(monkeypatch):
    everything = {k: 1.0 for k in ("noise_prob", "bias_prob", "seam_prob", "missing_prob", "monotone_prob")}
    xs, ps = [], []
    for i in range(6):
        x = _image((8, 32, 32), i)
        xs.append(x)
        ps.append(_draw(x, ("lightsheet", "mri", "xray")[i % 3], i, **(everything if i < 3 else {}))[0])
    xs, ps = torch.stack(xs), torch.stack(ps)
    whole = A.render(xs, ps)
    assert all(torch.equal(whole[i], A.render(xs[i:i + 1], ps[i:i + 1])[0]) for i in range(6))
    monkeypatch.setattr(A, "CHUNK", 2 * xs[0].numel())  # in parts of two samples
    assert torch.equal(whole, A.render(xs, ps))


def test_the_percentiles_come_from_the_changed_intensities():
    x = _image((1, 128, 128))
    p = _draw(x, noise_prob=1.0, bias_prob=1.0, window_lo=[5.0, 5.0], window_hi=[95.0, 95.0])
    y = A.render(x[None], p)[0][x > 0]
    assert 0.03 < (y == 0).float().mean() < 0.07 and 0.03 < (y == 1).float().mean() < 0.07


def test_noise_falls_with_the_level_and_rises_in_the_dark():
    def mean(level):
        return np.mean([A.noise_sigma(np.random.default_rng(i), CFG, level) for i in range(500)])
    s = [mean(level) for level in range(9)]
    assert all(a > b for a, b in zip(s, s[1:7])) and s[8] == pytest.approx(CFG["noise_floor"], rel=0.05)
    assert 0.06 <= s[0] <= 0.4 and 0.011 <= s[6] <= 0.05  # the ranges measured in allineate's zoom survey

    x = torch.full((1, 200, 200), 400.0)
    x[:, :100] = 20.0
    g = A.Params(_draw(x, stats=(float(np.log1p(400)), 1.0), noise_prob=1.0, noise_sigma=[0.1, 0.1], noise_contrast=9.0), 4)
    y = A._instrument(x[None], x[None] > 0, g, torch.randn(1, 1, 200, 200), A.positions((1, 200, 200)))[0]
    spread = (y / x).log()
    assert spread[:, 100:].std() == pytest.approx(0.1, rel=0.05) and spread[:, :100].std() > 0.3


def test_noise_does_not_hide_a_scan_with_little_contrast():
    rng = np.random.default_rng(0)
    base = torch.from_numpy(rng.normal(9.5, 0.08, (1, 128, 128)).astype(np.float32))  # as in HiP-CT, log units
    x = base.exp()
    cfg = {**CFG, "noise_prob": 1.0, "bias_prob": 0.0, "missing_prob": 0.0, "log_prob": 1.0, "gamma": [1.0, 1.0],
           "invert_prob": 0.0, "monotone_prob": 0.0, "quantize8_prob": 0.0}
    for i in range(5):
        y = A.augment(x.clone(), "xray", cfg, np.random.default_rng(i), stats=(9.5, 0.08))
        assert np.corrcoef(base.flatten(), y.flatten())[0, 1] > 0.7


def test_a_seam_is_one_smooth_step_in_lightsheet_only():
    x = torch.full((4, 64, 48), 500.0)
    for modality in ("lightsheet", "mri", "xray"):
        p = _draw(x, modality, seed=2, seam_prob=1.0, seam_step=0.5)
        y = A._instrument(x[None], x[None] > 0, A.Params(p, 4), torch.zeros(1, 4, 64, 48), A.positions(x.shape))[0]
        lines = [(y / x).log()[0, :, 0], (y / x).log()[0, 0, :]]
        steps = [float(line.max() - line.min()) for line in lines]
        if modality != "lightsheet":
            assert max(steps) == 0
            continue
        assert min(steps) == 0 and 0 < max(steps) <= 0.5
        d = torch.diff(lines[int(np.argmax(steps))])
        assert (d >= 0).all() or (d <= 0).all()


def test_acquisition_uses_the_statistics_of_the_scan():
    v = np.random.default_rng(0).lognormal(6, 0.5, 100_000)
    median, scale = log_stats(v)
    assert median == pytest.approx(6, abs=0.02) and scale == pytest.approx(0.5, abs=0.02)

    def shown(v):
        x = torch.from_numpy(v).float().reshape(1, 100, 1000)
        p = A.draw(x, "lightsheet", {**CFG, "noise_prob": 0, "bias_prob": 0, "seam_prob": 0, "missing_prob": 0},
                   np.random.default_rng(0), stats=(median, scale), normalization="acquisition")
        return A.render(x[None], torch.from_numpy(p)[None])

    y = shown(v)
    assert 0 < y.min() and y.max() < 1  # nothing is cut
    assert y.median() == pytest.approx(0.5, abs=0.01)
    bright = shown(v * 4)  # brighter tissue stays brighter
    assert bright.median() > 0.7
    assert log_stats(v[:3]) is None


def test_resampling_does_not_mix_in_no_data():
    block = np.full((8, 64, 64), 1000, np.uint16)
    block[:, :, :20] = 0
    t, *_ = crop_block(block, np.ones(3), [4, 32, 32], "z", [2.0, 2.0], np.random.default_rng(0))
    assert set(np.unique(t.float().numpy().round(2))) <= {0.0, 1000.0}


def test_unknown_normalization_is_refused():
    with pytest.raises(ValueError, match="normalization"):
        load_config(overrides=["data.normalization=zscore"])


def test_bias_field_of_a_crop_equals_that_of_its_voxels():
    """`render` computes the field from one factor per axis, `draw` voxel by voxel."""
    rng = np.random.default_rng(0)
    x = 100 + 1000 * torch.rand(4, 16, 24, 32)
    p = torch.from_numpy(np.stack([A.draw(c, "mri", {**CFG, "bias_prob": 1.0, "noise_prob": 0.0}, rng) for c in x]))
    u = A.positions(x.shape[1:], x.device)
    crop = A._instrument(x, x > 0, A.Params(p, 4), torch.zeros_like(x), u)
    points = [c.expand(1, *x.shape[1:]).reshape(1, -1) for c in u]
    flat = x.flatten(1)
    voxels = A._instrument(flat, flat > 0, A.Params(p, 2), torch.zeros_like(flat), points)
    assert torch.allclose(crop.flatten(1), voxels, rtol=1e-5) and not torch.allclose(crop, x, rtol=1e-2)
