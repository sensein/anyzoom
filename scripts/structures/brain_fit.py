"""Cortex (2) and white matter (1) in MRI at about 500 um. The same code for the whole ex vivo brain and for the hemispheres with human labels."""

import os
import numpy as np
from scipy import ndimage as ndi
from anyzoom.structures.classes import *


def fit(
    v, z, air, white, gray, not_surface=None, not_gray_rim=None, leave_out=None, smooth=250.0, split=0.5, drift=(14000.0, 7000.0)
):
    """not_surface: fluid inside the brain. not_gray_rim: where the surface is not cortex (callosum, cut faces). leave_out: deep nuclei."""
    f = ndi.gaussian_filter(v.astype(np.float32), 200 / z)
    T = largest_parts(f > air, share=0.05)
    T = ndi.binary_closing(T, iterations=1) & (f > 0.85 * air)
    out = ~T
    if not_surface is not None:
        out &= ~not_surface
    l, _ = ndi.label(out)
    c = np.bincount(l.ravel())
    out &= (c > 30)[l]  # vessels are not surface
    d = ndi.distance_transform_edt(~out) * z
    rim = T & (d > 1.4 * z) & (d <= 1700)
    if not_gray_rim is not None:
        rim &= ~not_gray_rim
    q, t = gray_and_white(
        v, T, rim, white, gray, z, smooth, leave_out=leave_out, split=split, drift_um=drift, min_voxels=int(60 / (z / 1000) ** 3)
    )
    skin = T & (d <= 1.4 * z) & (~not_gray_rim if not_gray_rim is not None else True)
    q[skin & (q == 1)] = 2  # partial volume with air
    q[((t < -0.7) & (q > 0) & (d < 3000)) | ((t < -1.6) & (q > 0)) | (T & (f < 1.0 * air) & (d < 1500))] = (
        0  # darker than white matter: fluid, air or a vessel between gyri
    )
    return q, t, T, d


if __name__ == "__main__":
    W = os.environ["ANYZOOM_LABELS"] + "/"
    v = np.load(W + "exv/v500.npy")
    s = np.load(W + "exv/synthseg_g.npy")
    ven = ndi.binary_dilation(s == 3, iterations=2)
    other = np.isin(s, (4, 5, 6, 7, 8, 9, 10, 11, 12))
    # the callosum meets the midline fissure: SynthSeg calls it white matter and no cortex lies within 2.5 mm
    cal = (s == 1) & (ndi.distance_transform_edt(s != 2) * 500 > 2500)
    q, t, T, d = fit(v, 500.0, 9.5, 18.0, 31.0, not_surface=ven, not_gray_rim=other | cal | ven, leave_out=other | (s == 3))
    np.save(W + "exv/fit2_raw.npy", q)
    np.save(W + "exv/fit2_t.npy", t.astype(np.float16))
    r = q.copy()
    # cortex beside the deep nuclei: bits that hang on no gyrus are claustrum, striatal bridges or noise, and stay unknown
    near = ndi.distance_transform_edt(~np.isin(s, (4, 5, 6, 7, 8, 12))) * 500 < 9000
    core = ndi.binary_opening(q == 2, iterations=2)
    l, _ = ndi.label(core)
    c = np.bincount(l.ravel())
    c[0] = 0
    big = (c > 20000)[l]
    keep = ndi.binary_dilation(big, iterations=3) & (q == 2)
    r[(q == 2) & near & ~keep] = 0
    r[(q == 2) & (ndi.distance_transform_edt(~np.isin(s, (4, 5, 6, 7))) * 500 < 1200)] = 0
    dp = np.isin(s, range(3, 13)) & (T | (s == 3))
    r[dp] = s[dp]
    r[np.isin(s, (9, 10, 11, 12))] = 0
    far = ndi.distance_transform_edt(~np.isin(s, (1, 2))) * 500
    idx = ndi.distance_transform_edt(s == 0, return_distances=False, return_indices=True)
    hind = np.isin(s[tuple(idx)], (9, 10, 11, 12))
    r[np.isin(r, (1, 2)) & ((far > 3000) | hind)] = 0
    e = np.isin(r, (1, 2))
    l, _ = ndi.label(e)
    c = np.bincount(l.ravel())
    c[0] = 0
    r[e & (c < 20000)[l]] = 0
    low = slow_mean(v, T, 8000 / 500, 0.0)
    r[np.isin(r, (1, 2)) & (low < 14.5)] = 0
    print("dim share of labeled cerebrum", (np.isin(q, (1, 2)) & (low < 14.5) & (far < 3000)).sum() / np.isin(q, (1, 2)).sum())
    # the callosum has no cortical rim beside it to anchor the gain, so its back came out as cortex (found in review)
    g = ndi.gaussian_filter(v.astype(np.float32), 1.0)
    mid = np.zeros(v.shape, bool)
    mid[85:135, 95:265, 95:172] = True
    deepwm = (s == 1) & (ndi.distance_transform_edt(s != 2) * 500 > 2500)
    r[(r == 2) & mid & (s == 1) & (g < 29.5)] = 1  # seen in the views: callosum
    r[(r == 2) & ((mid & ~np.isin(s, (1, 2))) | deepwm)] = (
        0  # fornix, septum, and what SynthSeg calls deep white matter against this fit
    )
    hole = mid & (r == 0) & (s == 1) & (g < 29.5) & (g > 17.0)
    r[hole] = 1
    pal = np.zeros(v.shape, bool)
    pal[128:178, 160:218, 70:175] = True
    r[(r == 1) & pal & (g < 18.5)] = 0  # below and in front of the pallidum: too dark for white matter here, so missed pallidum
    print("cortex left inside the deep white matter of SynthSeg", int(((r == 2) & deepwm).sum()))
    np.save(W + "exv/fit2.npy", r)
    print(np.bincount(r.ravel()) * 0.125e-3)
