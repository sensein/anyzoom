"""The normalization of one view by itself: log intensity mapped so that its p01 is 0 and its p99 is 1. The networks were trained
with
it, and the browser does the same (packages/runtime/src/onnx.ts, ``viewStats``)."""

from __future__ import annotations

import json

import numpy as np

VIEW_MIN_RANGE = 0.5  # floor of p99 - p01 (log units): a flat view is not stretched into noise
VIEW_MIN_VOXELS = 16  # fewer voxels with data: no intensity reference (viewStatsOrNull)


def normalize(x, p01=None, p99=None, min_range=VIEW_MIN_RANGE):
    """Map log-intensity so p01 -> 0 and p99 -> 1 (bank rows carry their view's percentiles). The range has a floor
    (in log units) so near-empty views are not blown up into pure noise."""
    if p01 is None or p99 is None:
        p01, p99 = np.percentile(x, [1, 99])
    return ((x - float(p01)) / max(float(p99) - float(p01), min_range)).astype(np.float32)


def view_stats(image):
    """(p01, p99) of the log intensity over the voxels with data (> 0; 0 is "no data"), linear-interpolated
    percentiles; None when fewer than ``VIEW_MIN_VOXELS`` voxels hold data. The Python counterpart of the browser's
    ``viewStats`` (packages/runtime/src/onnx.ts; parity golden ``viewStats`` in packages/runtime/test/golden/view-stats.json)."""
    a = np.asarray(image, np.float32)
    a = a[a > 0].astype(np.float64)
    if a.size < VIEW_MIN_VOXELS:
        return None
    p01, p99 = np.percentile(a, [1, 99])
    return float(p01), float(p99)


def view_stats_golden(path):
    """Write the recorded view normalization that the runtime's tests read (``path``:
    packages/runtime/test/golden/view-stats.json):
    fixed inputs and this function's (center, scale) = (p01, max(p99 - p01, 0.5)), rounded to 4 decimals as the browser
    rounds; the TypeScript and Python tests both check them. Run prettier --write on the file
    afterwards (the repository's JSON style)."""
    rng = np.random.default_rng(157)
    cases = {
        "ramp with no-data voxels": [0.0] * 100 + [1 + k / 900 for k in range(900)],
        "log-normal, 20% no data": list(np.where(rng.random(1000) < 0.2, 0, rng.lognormal(1.8, 0.25, 1000))),
        "flat (range floor)": [4.0] * 64,
        "too few voxels with data": [0.0] * 90 + [5.0] * 10,
        "two populations": list(np.r_[rng.normal(5.0, 0.2, 700), rng.normal(8.0, 0.5, 60), np.zeros(40)]),
    }
    out = {}
    for name, vals in cases.items():
        v = [round(float(x), 4) for x in vals]
        st = view_stats(np.asarray(v, np.float32))
        out[name] = dict(
            values=v,
            stats=None if st is None else dict(center=round(st[0], 4), scale=round(max(st[1] - st[0], VIEW_MIN_RANGE), 4)),
        )
    with open(path, "w") as f:
        f.write(json.dumps({"viewStats": out}, indent=2) + "\n")
    return out
