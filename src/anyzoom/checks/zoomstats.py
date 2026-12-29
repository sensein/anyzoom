"""Zoom and content survey of the snapshot bank (issue #9): per-view image statistics and donor/acquisition-level
uncertainty.

Every function here is pure NumPy/SciPy and works on one view at a time: a (z, y, x) array of log(I+1) values as stored in
the bank, plus its voxel size in um. Zeros mean "no data" (outside the strips or missing chunks) and are excluded or
filled before any spatial statistic.

Statistics (see docs/zoom-survey.md for interpretation):

- intensity: coverage, quantiles of log intensity, dynamic range (p99 - p1, log units), RMS contrast (std of log I),
  Michelson contrast of linear intensity between p1 and p99, peak excess (p99.9 - p50, log units);
- noise: Immerkaer's Laplacian-difference estimator per z plane, evaluated only where the whole 3x3 neighbourhood is
  data (log units, so roughly relative noise of linear I), and SNR = sqrt(max(var - noise^2, 0)) / noise;
- spatial scale: autocorrelation length along z, y and x (1/e crossing) from a mask-aware, unbiased-lag estimator with
  one global mean and the white-noise variance removed at lag 0, in voxels and in um, with a censoring flag when the
  length is beyond what the estimator recovers on synthetic fields of known length (``acf_ceiling``); anisotropy
  ratios of those lengths in um; noise-corrected scale-normalised Laplacian-of-Gaussian energy over scales, whose
  argmax is the characteristic blob scale (for Gaussian blobs of std b it peaks at sqrt(2) b; for a scale-free 1/f^2
  texture it is flat), with flags when the argmax sits at either end of the scale range; slope of the radially
  averaged in-plane power spectrum;
- object density: bright LoG maxima above five times the noise-only response, at a fixed physical scale (cell-sized,
  r ~ 5 um) and at a fixed voxel scale (r ~ 2 voxels), per mm^2 of imaged plane and per 1e4 voxels.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

LOG_SIGMAS_VOX = tuple(float(2 ** (k / 2)) for k in range(0, 9))  # 1 .. 16 voxels, half-octave steps
CELL_RADIUS_UM = 5.0
ACF_THRESH = 1.0 / math.e
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


# ------------------------------------------------------------------------------------------------------- helpers


def log2d(v, s, mode="reflect"):
    """In-plane (y, x) Laplacian of Gaussian at scale s voxels for every z plane. (scipy's gaussian_laplace with a zero
    z sigma is not in-plane: its order-2 z term degenerates to the identity kernel, so it adds the in-plane smoothed
    image itself to the Laplacian.)"""
    v = np.asarray(v, np.float32)
    return ndi.gaussian_filter(v, (0, s, s), order=(0, 2, 0), mode=mode) + ndi.gaussian_filter(
        v, (0, s, s), order=(0, 0, 2), mode=mode
    )


def _filled(v):
    """Copy of v (float32) with no-data voxels (== 0) set to the mean of the data voxels, and the data mask."""
    v = np.asarray(v, np.float32)
    m = v > 0
    out = v.copy()
    out[~m] = float(v[m].mean()) if m.any() else 0.0
    return out, m


def noise_sigma(v, mask=None, min_voxels=1024):
    """Median over z planes of Immerkaer's (1996) noise estimate. The Laplacian-difference residual is used only where
    the whole 3x3 in-plane neighbourhood is data (an eroded mask), so data/no-data borders do not count as noise; planes
    with fewer than `min_voxels` such voxels are skipped. NaN when no plane qualifies."""
    v = np.asarray(v, np.float32)
    mask = (v > 0) if mask is None else np.asarray(mask, bool)
    if min(v.shape[1:]) < 3:
        return float("nan")
    s = []
    for z in range(v.shape[0]):
        ok = ndi.minimum_filter(mask[z].astype(np.uint8), size=3, mode="constant", cval=0)[1:-1, 1:-1] > 0
        if ok.sum() < min_voxels:
            continue
        r = ndi.convolve(v[z], _IMMERKAER, mode="reflect")[1:-1, 1:-1]
        s.append(math.sqrt(math.pi / 2) * np.abs(r[ok]).mean() / 6.0)
    return float(np.median(s)) if s else float("nan")


def acf_length(v, axis, noise=0.0, mask=None):
    """Autocorrelation length (voxels) along one axis: first lag where the ACF falls below 1/e (linear interpolation).

    The ACF is estimated with one mean over all data voxels (not per line), from data pairs only (mask-aware), and with
    the unbiased per-lag normalisation (sum of products / number of data pairs at that lag). White noise of std `noise`
    only adds to lag 0, so its variance is removed there. Lags up to half the axis length are searched.
    Returns (length, censored): censored is True when the ACF stays above 1/e up to that lag. Lengths beyond
    ``acf_ceiling(shape, axis)`` are biased low by the finite window even when not censored; ``view_stats`` flags those too."""
    v = np.asarray(v, np.float32)
    m = (v > 0) if mask is None else np.asarray(mask, bool)
    if m.sum() < 16:
        return float("nan"), False
    x = np.moveaxis(np.where(m, v - v[m].mean(), 0.0).astype(np.float64), axis, -1)
    w = np.moveaxis(m.astype(np.float64), axis, -1)
    n = x.shape[-1]
    fx, fw = np.fft.rfft(x, 2 * n, axis=-1), np.fft.rfft(w, 2 * n, axis=-1)
    num = np.fft.irfft(np.abs(fx) ** 2, axis=-1)[..., :n].reshape(-1, n).sum(0)
    cnt = np.rint(np.fft.irfft(np.abs(fw) ** 2, axis=-1)[..., :n].reshape(-1, n).sum(0))
    half = max(n // 2, 2)
    ac = np.where(cnt[:half] > 0, num[:half] / np.maximum(cnt[:half], 1), np.nan)
    ac0 = ac[0] - noise**2
    if not np.isfinite(ac0) or ac0 <= 1e-12:
        return float("nan"), False
    r = np.concatenate([[1.0], ac[1:] / ac0])
    below = np.nonzero(r < ACF_THRESH)[0]
    if not below.size:
        return float(half), True
    k = int(below[0])
    a, b = r[k - 1], r[k]
    return float(k - 1 + (a - ACF_THRESH) / (a - b)) if a != b else float(k), False


def gaussian_field(shape, length, seed=0):
    """Synthetic isotropic zero-mean field (unit std) whose ACF along every axis is exp(-k^2 / (4 s^2)) with
    s = length / 2, so the true 1/e length is `length` voxels. White noise is Gaussian-filtered on a grid twice the size
    and cropped, so the window is not periodic and its mean is as uncertain as in a real view."""
    big = [2 * n for n in shape]
    w = np.random.default_rng(seed).standard_normal(big)
    s = length / 2.0
    k2 = sum(np.meshgrid(*[np.fft.fftfreq(n) ** 2 for n in big], indexing="ij", sparse=True))
    f = np.fft.ifftn(np.fft.fftn(w) * np.exp(-2 * math.pi**2 * s**2 * k2)).real
    f = f[tuple(slice(0, n) for n in shape)]
    return (f / f.std()).astype(np.float32)


ACF_TRUE_LENGTHS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0)
_ACF_VALID: dict = {}


def acf_validation(shape, axis, seeds=8, tol=0.2):
    """Estimated vs true ACF length along `axis` on synthetic isotropic Gaussian fields of the given view shape.
    Returns (rows, ceiling): rows are (true, mean estimate, censored fraction); the ceiling is the largest true length up
    to which every mean estimate is within `tol` of the truth and no estimate is censored."""
    shape = tuple(n if i == axis else min(n, 64) for i, n in enumerate(shape))  # other axes capped for speed
    key = (shape, axis, seeds, tol)
    if key in _ACF_VALID:
        return _ACF_VALID[key]
    rows, ceiling, ok = [], 0.0, True
    for L in ACF_TRUE_LENGTHS:
        if L > shape[axis]:
            break
        est, cens = [], 0
        for sd in range(seeds):
            e, c = acf_length(gaussian_field(shape, L, seed=1000 * sd + int(L * 10)) + 10.0, axis)
            est.append(e)
            cens += int(c)
        me = float(np.nanmean(est))
        rows.append((L, round(me, 3), cens / seeds))
        if ok and cens == 0 and abs(me / L - 1) <= tol:
            ceiling = L
        else:
            ok = False
    _ACF_VALID[key] = (rows, ceiling)
    return rows, ceiling


def acf_ceiling(shape, axis):
    """Largest ACF length (voxels) that acf_length recovers within 20 % along `axis` of a view of this shape."""
    return acf_validation(tuple(shape), axis)[1]


def log_energy(v, sigmas=LOG_SIGMAS_VOX, noise=0.0):
    """Scale-normalised in-plane LoG energy mean((s^2 LoG_s * v)^2) per sigma (voxels), over all z planes, minus the
    expected energy of white noise of std `noise` at that scale (noise^2 * noise_log_std(s)^2)."""
    v = np.asarray(v, np.float32)
    e = np.array([float(np.mean((s * s * log2d(v, s)) ** 2)) for s in sigmas])
    if noise and np.isfinite(noise):
        e = e - np.array([(noise * noise_log_std(s)) ** 2 for s in sigmas])
    return e


_NOISE_LOG_STD: dict = {}


def noise_log_std(s):
    """Std of the scale-normalised LoG response of unit white noise at scale s (voxels), measured once and cached."""
    k = round(float(s), 3)
    if k not in _NOISE_LOG_STD:
        rng = np.random.default_rng(0)
        w = rng.standard_normal((4, 256, 256)).astype(np.float32)
        _NOISE_LOG_STD[k] = float((s * s * log2d(w, s, mode="wrap")).std())
    return _NOISE_LOG_STD[k]


def blob_count(v, s, noise, mask):
    """Bright blobs at LoG scale s (voxels): in-plane local maxima of -s^2 LoG above 5x the noise-only response std,
    counted inside the data mask. Returns (count, n_data_voxels)."""
    if not np.isfinite(noise) or noise <= 0:
        return float("nan"), int(mask.sum())
    r = -(s * s) * log2d(v, s)
    w = max(3, int(2 * round(s) + 1))
    peak = (r == ndi.maximum_filter(r, size=(1, w, w), mode="reflect")) & (r > 5.0 * noise * noise_log_std(s)) & mask
    return float(peak.sum()), int(mask.sum())


def spectrum_slope(v, spacing_um, lo=0.05, hi=0.35):
    """Slope of log power vs log radial frequency of the Hann-windowed in-plane spectrum, fitted between lo and hi
    cycles/voxel (x axis convention), averaged over z planes. Returns (slope, centroid cycles/voxel)."""
    v = np.asarray(v, np.float32)
    _, ny, nx = v.shape
    w = np.outer(np.hanning(ny), np.hanning(nx)).astype(np.float32)
    x = (v - v.mean(axis=(1, 2), keepdims=True)) * w
    p = (np.abs(np.fft.fft2(x)) ** 2).mean(0)
    fy, fx = np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx)[None, :]
    dy, dx = float(spacing_um[1]), float(spacing_um[2])
    fr = np.sqrt((fy * dx / dy) ** 2 + fx**2)  # radial frequency, in cycles per x-voxel
    bins = np.linspace(0.0, 0.5, 33)
    idx = np.digitize(fr.ravel(), bins)
    pr = np.array([p.ravel()[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins))])
    fc = 0.5 * (bins[1:] + bins[:-1])
    sel = (fc >= lo) & (fc <= hi) & np.isfinite(pr) & (pr > 0)
    slope = float(np.polyfit(np.log(fc[sel]), np.log(pr[sel]), 1)[0]) if sel.sum() >= 3 else float("nan")
    ok = np.isfinite(pr) & (fc > 0)
    centroid = float((fc[ok] * pr[ok]).sum() / pr[ok].sum()) if pr[ok].sum() > 0 else float("nan")
    return slope, centroid


# ---------------------------------------------------------------------------------------------------- one view


def view_stats(v, spacing_um):
    """All per-view statistics as a flat dict. v: (z, y, x) log(I+1); spacing_um: (dz, dy, dx)."""
    v = np.asarray(v, np.float32)
    dz, dy, dx = (float(s) for s in spacing_um)
    out = dict(coverage=float((v > 0).mean()))
    m = v > 0
    if m.sum() < 64:
        return out
    x = v[m]
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99, 99.9])
    for k, val in zip(("p1", "p5", "p25", "p50", "p75", "p95", "p99", "p999"), q):
        out[k] = float(val)
    lin1, lin99 = math.expm1(q[0]), math.expm1(q[6])
    out.update(
        dyn_range=float(q[6] - q[0]),
        rms_contrast=float(x.std()),
        peak_excess=float(q[7] - q[3]),
        michelson=float((lin99 - lin1) / (lin99 + lin1)) if lin99 + lin1 > 0 else float("nan"),
    )
    f, _ = _filled(v)
    sn = noise_sigma(v, m)
    out["noise"] = sn
    # p99.9 - p50 of pure Gaussian noise is 3.09 sigma: subtract it so pooling-driven noise loss is not read as peak loss
    out["peak_excess_adj"] = out["peak_excess"] - 3.09 * sn if np.isfinite(sn) else float("nan")
    var = float(f[m].var())
    out["snr"] = math.sqrt(max(var - sn**2, 0.0)) / sn if np.isfinite(sn) and sn > 0 else float("nan")
    nz = sn if np.isfinite(sn) else 0.0
    for ax, name, d in ((0, "z", dz), (1, "y", dy), (2, "x", dx)):
        L, cens = acf_length(v, ax, nz, mask=m)
        ceil = acf_ceiling(v.shape, ax)
        out[f"acf_{name}_vox"], out[f"acf_{name}_um"] = L, L * d
        out[f"acf_{name}_cens"] = int(cens or (np.isfinite(L) and L > ceil))
    if out["acf_x_um"] > 0:
        out["aniso_zx"] = out["acf_z_um"] / out["acf_x_um"]
        out["aniso_yx"] = out["acf_y_um"] / out["acf_x_um"]
    e = log_energy(f, noise=nz)
    for s, val in zip(LOG_SIGMAS_VOX, e):
        out[f"loge_{s:.2f}"] = float(val)
    k = int(np.argmax(e))
    pix_um = math.sqrt(dy * dx)
    out["blob_sigma_vox"] = LOG_SIGMAS_VOX[k]
    out["blob_sigma_um"] = LOG_SIGMAS_VOX[k] * pix_um
    out["blob_at_lo"] = int(k == 0)
    out["blob_at_hi"] = int(k == len(LOG_SIGMAS_VOX) - 1)
    out["spec_slope"], out["spec_centroid"] = spectrum_slope(f, (dz, dy, dx))
    area_mm2 = m.sum() * dy * dx * 1e-6
    s_cell = CELL_RADIUS_UM / math.sqrt(2) / pix_um  # LoG scale of a blob of radius r is r / sqrt(2)
    if s_cell >= 0.7:
        c, n = blob_count(f, s_cell, sn, m)
        out["cells_per_mm2"] = c / area_mm2 if area_mm2 > 0 else float("nan")
        out["cells_per_1e4vox"] = 1e4 * c / n
    c, n = blob_count(f, 2.0 / math.sqrt(2), sn, m)
    out["blobs2v_per_mm2"] = c / area_mm2 if area_mm2 > 0 else float("nan")
    out["blobs2v_per_1e4vox"] = 1e4 * c / n
    return out


# ------------------------------------------------------------------------------------------------- uncertainty


def cluster_bootstrap(values, clusters, stat=np.nanmedian, n_boot=2000, seed=0, level=0.95):
    """Percentile CI of `stat` over the pooled values, resampling whole clusters (acquisitions or donors) with
    replacement. Returns dict(est, lo, hi, n_clusters, n). With one cluster the CI is NaN: views from one acquisition
    are not independent replicates."""
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    labels = np.unique(c)
    res = dict(
        est=float(stat(v)) if v.size else float("nan"),
        lo=float("nan"),
        hi=float("nan"),
        n_clusters=int(labels.size),
        n=int(v.size),
    )
    if labels.size < 2:
        return res
    groups = [v[c == g] for g in labels]
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, labels.size, labels.size)
        bs[i] = stat(np.concatenate([groups[j] for j in pick]))
    a = (1 - level) / 2
    res["lo"], res["hi"] = float(np.nanquantile(bs, a)), float(np.nanquantile(bs, 1 - a))
    return res


def loglog_slope(scale, size):
    """Least-squares slope of log(size) vs log(scale). 1 = size grows with voxel size (fixed size in voxels, the image
    looks the same at every zoom); 0 = fixed physical size (size in um does not change with zoom)."""
    s, z = np.asarray(scale, float), np.asarray(size, float)
    ok = np.isfinite(s) & np.isfinite(z) & (s > 0) & (z > 0)
    if ok.sum() < 2 or np.ptp(np.log(s[ok])) == 0:
        return float("nan")
    return float(np.polyfit(np.log(s[ok]), np.log(z[ok]), 1)[0])


def variance_shares(y, factors):
    """Sequential (type I) shares of the variance of y explained by each categorical factor, in the given order,
    via group means of residuals. factors: dict name -> labels. Returns dict name -> share, plus 'residual'."""
    r = np.asarray(y, float).copy()
    ok = np.isfinite(r)
    r = r[ok]
    tot = float(((r - r.mean()) ** 2).sum())
    out = {}
    for name, lab in factors.items():
        lab = np.asarray(lab)[ok]
        fit = np.zeros_like(r)
        for g in np.unique(lab):
            sel = lab == g
            fit[sel] = r[sel].mean()
        out[name] = float(((fit - fit.mean()) ** 2).sum() / tot) if tot > 0 else float("nan")
        r = r - fit
    out["residual"] = float((r**2).sum() / tot) if tot > 0 else float("nan")
    return out
