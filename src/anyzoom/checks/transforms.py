"""Input perturbations for the contrast and empty-view families.

Intensity maps act on the *raw* intensity I = exp(logI) - 1 and are re-quantized to uint16, as a different exposure
would be; the names and definitions match ``gates.intensity.transforms`` in
``gates.json``, so the harness numbers can feed the registry's intensity gate. Voxels
with no data (0) stay 0 and voxels with data stay data (raw value at least 1), because 0 means "no data" in the bank:
a dimmer exposure makes values small, not missing.

Noise adds white Gaussian noise in log units so that the total noise is ``f`` times the view's own noise (Immerkaer's
estimate, ``anyzoom.checks.zoomstats.noise_sigma``): added std = sigma * sqrt(f^2 - 1).

Empty views: zeros, flat (the median everywhere), dark (I x 0.002), saturated (min(I, q30)).
"""

from __future__ import annotations

import math
import zlib

import numpy as np

from .zoomstats import noise_sigma


def _q(a):
    return np.log1p(np.clip(np.round(a), 1, 65535)).astype(np.float32)


def _lin(v):
    return np.expm1(np.asarray(v, np.float64)).clip(0)


def _keep_nodata(v, out):
    out = np.asarray(out, np.float32)
    out[v <= 0] = 0.0
    return out


def gain(f):
    return lambda v: _keep_nodata(v, _q(_lin(v) * f))


def gamma(g):
    def fn(v):
        i = _lin(v)
        imax = max(float(i.max()), 1.0)
        return _keep_nodata(v, _q(imax * (i / imax) ** g))

    return fn


def log_contrast(c):
    def fn(v):
        m = v > 0
        med = float(np.median(v[m])) if m.any() else 0.0
        return _keep_nodata(v, _q(np.expm1(med + c * (np.asarray(v, np.float64) - med))))

    return fn


INTENSITY = {
    "gain x0.25": gain(0.25),
    "gain x4": gain(4.0),
    "gamma 0.5": gamma(0.5),
    "gamma 2": gamma(2.0),
    "logc 0.5": log_contrast(0.5),
    "logc 2": log_contrast(2.0),
}


def view_noise(v):
    """The view's noise in log units, with a floor (1 % of the data range) when it cannot be estimated."""
    m = v > 0
    s = noise_sigma(v, m) if v.shape[0] >= 1 and m.sum() >= 64 else float("nan")
    if not np.isfinite(s) or s <= 0:
        s = 0.01 * float(np.ptp(v[m])) if m.any() else 0.0
    return float(max(s, 1e-3))


def noise(factor):
    def fn(v, seed=0):
        m = v > 0
        sd = view_noise(v) * math.sqrt(max(factor * factor - 1.0, 0.0))
        rng = np.random.default_rng([seed & 0xFFFFFFFF, zlib.crc32(f"noise{factor}".encode())])
        out = np.asarray(v, np.float32) + (sd * rng.standard_normal(v.shape)).astype(np.float32)
        out = np.maximum(out, 1e-3)  # stays > 0 where there is data
        out[~m] = 0.0
        return out

    return fn


NOISE = {"noise x2": noise(2.0), "noise x4": noise(4.0)}


def apply(name, v, seed=0):
    if name in INTENSITY:
        return INTENSITY[name](v)
    if name in NOISE:
        return NOISE[name](v, seed)
    raise ValueError(f"unknown transform {name!r}: one of {sorted(INTENSITY) + sorted(NOISE)}")


def empties(v):
    """Views with nothing to find, derived from a real view (same shape and voxel size)."""
    i = _lin(v)
    m = v > 0
    med = float(np.median(v[m])) if m.any() else 0.0
    q30 = float(np.quantile(i[m], 0.3)) if m.any() else 0.0
    return {
        "zeros": np.zeros_like(v, np.float32),
        "flat": np.where(m, med, 0.0).astype(np.float32),
        "dark": _keep_nodata(v, _q(i * 0.002)),
        "saturated": _keep_nodata(v, _q(np.minimum(i, q30))),
    }
