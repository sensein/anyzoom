"""Light-sheet, one strip of MITU01 slab 127: cells in YO (level 1) and vessels in LEC (level 1), arm A."""

import os
import numpy as np
from scipy import ndimage as ndi
from anyzoom.structures.blobs import *
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/lsm/"
d = np.load(W + "m127a_YO_L1.npz")
v = d["v"].astype(np.float32)
x = d["vox"]
S = [11 / 2.35 / q * 0.9 for q in x]
S = [max(s, 0.6) for s in S]
a, s = detect_blobs(v, S, 3.5)
m = blob_masks(v, a, S, reach=2.2, height=0.45)
print("cells", len(a), "per mm3 %.0f" % (len(a) / (np.prod(v.shape) * np.prod(x) / 1e9)), "sigma", S)
np.savez_compressed(W + "lab_YO.npz", m=m, a=a, s=s)
# vessels: bright ridges after removing the slow glow; hysteresis; keep parts longer than 40 um
e = np.load(W + "m127a_LEC_L1.npz")
u = np.log1p(e["v"].astype(np.float32))
y = e["vox"]
bg = ndi.gaussian_filter(u, [25 / q for q in y])
sd = np.sqrt(ndi.gaussian_filter((u - bg) ** 2, [80 / q for q in y]))
h = (ndi.gaussian_filter(u, [4 / q for q in y]) - bg) / sd


def ridge(h, um):
    r = np.zeros_like(h)
    s = [max(um / q, 0.6) for q in y]
    H = [
        [
            ndi.gaussian_filter(h, s, order=[(i == 0) + (j == 0), (i == 1) + (j == 1), (i == 2) + (j == 2)]) * s[i] * s[j]
            for j in range(3)
        ]
        for i in range(3)
    ]
    w = np.linalg.eigvalsh(np.stack([np.stack(q, -1) for q in H], -2))
    return np.where((w[..., 0] < 0) & (w[..., 1] < 0), np.sqrt(w[..., 0] * w[..., 1]) - np.maximum(w[..., 2], 0) * 0.0, 0)


r = np.maximum(ridge(h, 5), ridge(h, 9))
hi, lo = np.percentile(r, 98.3), np.percentile(r, 95.5)
l, n = ndi.label((r > lo) & (h > 0.4), np.ones((3, 3, 3)))
keep = np.unique(l[(r > hi) & (h > 1.1)])
keep = keep[keep > 0]
ext = ndi.find_objects(l)
ok = [k for k in keep if np.sqrt(sum(((q.stop - q.start) * t) ** 2 for q, t in zip(ext[k - 1], y))) > 45]
ves = np.isin(l, ok)
print("vessel fraction %.3f" % ves.mean(), len(ok))
np.savez_compressed(W + "lab_LEC.npz", m=ves)
ps = []
b = (slice(60, 240), slice(120, 370))
z = 4
for t, arr, lb in (
    (f"YO L1 plane", v[z], m[z]),
    ("LEC L1 plane", e["v"][z].astype(float), ves[z].astype(int)),
    ("LEC L1 max of 8 planes", e["v"].max(0).astype(float), ves.any(0).astype(int)),
):
    q = percentile_display(arr[b], (2, 99.7))
    ps += [
        panel(arr[b], (x[1], x[2]), q, t + " " + q.text(), None, 520),
        panel(arr[b], (x[1], x[2]), q, t + " + arm A", lb[b], 520),
    ]
sheet(ps, 2).save(os.environ["ANYZOOM_LABELS"] + "/renders/lsm/lab.png")
