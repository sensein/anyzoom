"""Zoom survey statistics (issue #9) on synthetic volumes with known answers. CPU only, a few seconds."""

import math

import numpy as np
import pytest
from scipy import ndimage as ndi

from anyzoom.checks import zoomstats as Z


def blobs(shape=(8, 128, 128), sigma=3.0, n=60, amp=2.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    v = np.zeros(shape, np.float32)
    idx = (rng.integers(0, shape[0], n), rng.integers(8, shape[1] - 8, n), rng.integers(8, shape[2] - 8, n))
    v[idx] = 1.0
    v = ndi.gaussian_filter(v, (0.5, sigma, sigma)) * (2 * math.pi * sigma**2) * amp
    return (3.0 + v + noise * rng.standard_normal(shape)).astype(np.float32)


def test_noise_sigma_recovers_white_noise():
    rng = np.random.default_rng(1)
    v = 3.0 + 0.1 * rng.standard_normal((6, 96, 96)).astype(np.float32)
    assert Z.noise_sigma(v) == pytest.approx(0.1, rel=0.1)


def test_noise_sigma_ignores_no_data_borders():
    rng = np.random.default_rng(4)
    v = 3.0 + 0.05 * rng.standard_normal((6, 96, 96)).astype(np.float32)
    full = Z.noise_sigma(v)
    v[:, :, :30] = 0  # a data / no-data border inside every plane
    v[:, 50:52, 60:70] = 0  # and a small hole
    assert Z.noise_sigma(v) == pytest.approx(full, rel=0.1)


def test_acf_length_recovers_known_lengths_and_flags_censoring():
    rng = np.random.default_rng(2)
    for L in (2.0, 4.0, 8.0):
        f = Z.gaussian_field((8, 64, 128), L, seed=int(L))
        est, cens = Z.acf_length(f + 10.0, 2)
        assert not cens and est == pytest.approx(L, rel=0.2), (L, est)
        noisy = f + 10.0 + 0.5 * rng.standard_normal(f.shape).astype(np.float32)
        en, _ = Z.acf_length(noisy, 2, noise=0.5)  # white-noise variance removed at lag 0
        assert en == pytest.approx(L, rel=0.25), (L, en)
    f = Z.gaussian_field((16, 32, 32), 32.0, seed=1)  # much longer than the 16-plane z axis
    est, cens = Z.acf_length(f + 10.0, 0)
    assert cens and est == 8.0
    f = Z.gaussian_field((8, 64, 128), 4.0, seed=3) + 10.0
    f[:, :, :40] = 0  # no-data voxels are excluded, not filled
    assert Z.acf_length(f, 2)[0] == pytest.approx(4.0, rel=0.2)
    assert Z.acf_length(rng.standard_normal((4, 64, 64)) + 10.0, 2)[0] < 1.0


def test_acf_validation_ceiling():
    rows, ceiling = Z.acf_validation((16, 32, 32), 0, seeds=2)
    assert 2.0 <= ceiling <= 8.0  # a 16-plane axis cannot resolve lengths near 8
    assert rows[0][0] == 1.0 and len(rows[0]) == 3


def test_blob_scale_and_count():
    v = blobs(sigma=4.0)
    e = Z.log_energy(v)
    s = Z.LOG_SIGMAS_VOX[int(np.argmax(e))]
    assert 4.0 <= s <= 8.0  # Gaussian blobs of sigma b: energy peaks at sqrt(2) b
    st = Z.view_stats(v, (2.0, 2.0, 2.0))
    assert st["blob_sigma_vox"] == s and st["blob_at_lo"] == 0 and st["blob_at_hi"] == 0
    assert st["blob_sigma_um"] == pytest.approx(2 * s)
    c, _ = Z.blob_count(v, 4.0, Z.noise_sigma(v), v > 0)
    rng = np.random.default_rng(5)
    w = 3.0 + 0.2 * rng.standard_normal((8, 128, 128)).astype(np.float32)
    e = Z.log_energy(w, noise=Z.noise_sigma(w))  # noise-corrected energy of pure noise is ~0 at every scale
    assert np.all(np.abs(e) < 0.2 * Z.log_energy(w)[0])
    assert 60 <= c <= 60 * 4  # 60 blobs, each seen in the 1-3 z planes it spans


def test_view_stats_scale_behaviour():
    """Downsampling by 2 (mean pooling, like the pyramid) halves feature sizes in voxels and keeps them in um."""
    v = blobs(shape=(8, 256, 256), sigma=6.0, n=200, noise=0.02)
    a = Z.view_stats(v, (2.0, 2.0, 2.0))
    d = v.reshape(4, 2, 128, 2, 128, 2).mean((1, 3, 5))
    b = Z.view_stats(d, (4.0, 4.0, 4.0))
    assert b["acf_x_vox"] == pytest.approx(a["acf_x_vox"] / 2, rel=0.3)
    assert b["acf_x_um"] == pytest.approx(a["acf_x_um"], rel=0.3)
    assert b["peak_excess"] <= a["peak_excess"] + 1e-6  # mean pooling cannot raise peaks
    for k in ("p50", "dyn_range", "noise", "snr", "aniso_zx", "spec_slope", "blobs2v_per_mm2", "peak_excess_adj"):
        assert np.isfinite(a[k]), k


def test_view_stats_handles_no_data_and_partial_coverage():
    assert Z.view_stats(np.zeros((4, 32, 32), np.float32), (1, 1, 1)) == {"coverage": 0.0}
    v = blobs(shape=(4, 64, 64))
    v[:, :, :20] = 0
    st = Z.view_stats(v, (1, 1, 1))
    assert st["coverage"] == pytest.approx(44 / 64)
    assert st["p1"] > 2.0  # zeros are not data


def test_cluster_bootstrap_and_helpers():
    rng = np.random.default_rng(3)
    vals = np.concatenate([rng.normal(m, 0.1, 50) for m in (0, 1, 2, 3)])
    cl = np.repeat(list("abcd"), 50)
    b = Z.cluster_bootstrap(vals, cl, n_boot=300)
    assert b["n_clusters"] == 4 and b["lo"] < b["est"] < b["hi"]
    assert b["hi"] - b["lo"] > 0.5  # cluster resampling sees between-cluster spread
    one = Z.cluster_bootstrap(vals[:50], cl[:50])
    assert one["n_clusters"] == 1 and math.isnan(one["lo"])
    assert Z.loglog_slope([1, 2, 4, 8], [3, 6, 12, 24]) == pytest.approx(1.0)
    assert Z.loglog_slope([1, 2, 4, 8], [5, 5, 5, 5]) == pytest.approx(0.0)
    sh = Z.variance_shares([0, 0, 1, 1, 5, 5, 6, 6], dict(a=list("aabbccdd")))
    assert sh["a"] == pytest.approx(1.0) and sh["residual"] == pytest.approx(0.0)
