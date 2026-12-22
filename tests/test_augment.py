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


def test_the_window_does_not_depend_on_no_data_voxels():
    x = _image((1, 64, 64))
    for i in range(8):  # with and without the log
        a = A.window(x, x > 0, CFG, np.random.default_rng(i))
        part = x[..., 16:]
        assert torch.allclose(a[..., 16:], A.window(part, part > 0, CFG, np.random.default_rng(i)), atol=1e-6)


def test_noise_falls_with_the_level_and_rises_in_the_dark():
    def mean(level):
        return np.mean([A.noise_sigma(np.random.default_rng(i), CFG, level) for i in range(500)])
    s = [mean(level) for level in range(9)]
    assert all(a > b for a, b in zip(s, s[1:7])) and s[8] == pytest.approx(CFG["noise_floor"], rel=0.05)
    assert 0.06 <= s[0] <= 0.4 and 0.011 <= s[6] <= 0.05  # the ranges measured in allineate's zoom survey

    x = torch.full((1, 200, 200), 400.0)
    x[:, :100] = 20.0
    y = A.add_noise(x, x > 0, 0.1, float(torch.log1p(torch.tensor(400.0))), np.random.default_rng(0))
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


def test_seams_are_for_lightsheet_only(monkeypatch):
    calls = []
    monkeypatch.setattr(A, "seam_field", lambda shape, step, rng: calls.append(1) or torch.zeros(shape))
    for modality in ("lightsheet", "mri", "xray"):
        A.augment(_image((1, 32, 32)), modality, {**CFG, "seam_prob": 1.0}, np.random.default_rng(0))
    assert len(calls) == 1


def test_a_seam_is_one_smooth_step():
    f = A.seam_field((4, 64, 48), 0.5, np.random.default_rng(1))
    lines = [f[0, :, 0], f[0, 0, :]]
    steps = [line.max() - line.min() for line in lines]
    assert min(steps) == 0 and 0 < max(steps) <= 0.5
    assert (torch.diff(lines[int(np.argmax(steps))]) >= 0).all()


def test_acquisition_uses_the_statistics_of_the_scan():
    v = np.random.default_rng(0).lognormal(6, 0.5, 100_000)
    median, scale = log_stats(v)
    assert median == pytest.approx(6, abs=0.02) and scale == pytest.approx(0.5, abs=0.02)
    y = A.acquisition(torch.from_numpy(v).float(), (median, scale))
    assert 0 < y.min() and y.max() < 1  # nothing is cut
    assert y.median() == pytest.approx(0.5, abs=0.01)
    bright = A.acquisition(torch.from_numpy(v * 4).float(), (median, scale))  # brighter tissue stays brighter
    assert bright.median() > 0.7
    assert log_stats(v[:3]) is None


def test_resampling_does_not_mix_in_no_data():
    block = np.full((8, 64, 64), 1000, np.uint16)
    block[:, :, :20] = 0
    t, _ = crop_block(block, np.ones(3), [4, 32, 32], "z", [2.0, 2.0], np.random.default_rng(0))
    assert set(np.unique(t.numpy().round(2))) <= {0.0, 1000.0}


def test_unknown_normalization_is_refused():
    with pytest.raises(ValueError, match="normalization"):
        load_config(overrides=["data.normalization=zscore"])
