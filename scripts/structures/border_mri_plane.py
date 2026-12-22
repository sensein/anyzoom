"""Gray and white matter of the MRI in the plane of a slab: two local means, followed over a few millimeters, so that the steep fall of the
coil and the dim far side do not matter. Position 0 = white matter, 1 = cortex; the border is halfway."""

import numpy as np
from scipy import ndimage as ndi


def position(m, T, P=0.12, wide=3.5, rounds=8):
    """m: log intensity of the MRI, T: its tissue"""
    f = lambda a, s: ndi.gaussian_filter(a.astype(np.float32), s / P, truncate=3)
    g = f(np.where(T, m, 0), 0.12) / np.maximum(f(T, 0.12), 0.05)
    d = ndi.distance_transform_edt(T) * P
    use = T & (d > 0.6)
    w = np.maximum(f(use, 4), 0.01)
    mu = f(np.where(use, g, 0), 4) / w
    sd = np.sqrt(np.maximum(f(np.where(use, (g - mu) ** 2, 0), 4) / w, 1e-6))
    t = 0.5 + (g - mu) / np.maximum(2 * sd, 0.05)
    t = np.where((d > 0.6) & (d < 1.8), np.maximum(t, 0.8), t)  # start: below the surface lies cortex
    for k in range(rounds):
        W = use & (t < 0.35) & (t > -1.0) & (d > 1.8)
        C = use & (t > 0.65) & (t < 2.2)
        a = []
        for q in (W, C):
            n = f(q, wide)
            far = f(q, 3 * wide)
            near = f(np.where(q, g, 0), wide) / np.maximum(n, 1e-4)
            back = f(np.where(q, g, 0), 3 * wide) / np.maximum(far, 1e-4)
            k_ = np.clip(n / 0.04, 0, 1)
            a.append(k_ * near + (1 - k_) * back)
        gap = np.maximum(a[1] - a[0], 0.06)
        t = (g - a[0]) / gap
    return np.where(T, t, 2.0), gap
