"""HiP-CT: separation per level, and the window chosen on the hemisphere scan and tested on the slab scan (another scan of the same donor).
Gray and white regions are the cores of the labels, more than 0.7 mm from any border, so that the edge I drew does not decide."""

import os
import sys, json, numpy as np

sys.path.insert(0, "data")
from scipy import ndimage as ndi
from hipct_read import *
from anyzoom.structures.measure import *

W = os.environ["ANYZOOM_LABELS"] + "/"
out = {}


def crop(q, z, um=900):  # cores
    return {k: ndi.distance_transform_edt(q == k) * z > um for k in (1, 2)}


S = {"hemi": (4, (3, 4, 5, 6, 7), 251.7), "slab": (3, (2, 3), 188.9)}
V = {}
for n, (l0, ls, z) in S.items():
    q = np.load(W + f"hiplab/{n}_{l0}.npy")
    if n == "hemi":
        q[:, :, :][:] = q
        ex = np.zeros(q.shape, bool)
        ex[:215] = True
        ex[215:345, 95:235, 190:410] = True
        q = np.where(ex, 0, q)
    c = crop(q, z, 700)
    rng = np.random.default_rng(0)
    out[n] = {}
    for l in ls:
        k = 2.0 ** (l0 - l)
        a = level(n, l)
        s = a.shape
        r = {}
        for t in (1, 2):
            p = np.argwhere(c[t])
            p = p[rng.choice(len(p), min(6000, len(p)), False)]
            j = np.minimum(((p + 0.5) * k).astype(int), np.array(s) - 1)
            f = a[:] if l >= 3 or n == "slab" else None
            r[t] = f[tuple(j.T)].astype(np.float32)
        out[n][l] = dict(voxel_um=vox(n, l)[2], auc=auc(r[1], r[2]), cnr=cnr(r[1], r[2]))
        print(n, l, out[n][l], flush=True)
        if l == l0:
            V[n] = dict(inside=r[1], outside=r[2], tissue=np.r_[r[1], r[2]])
b, t = choose_display([V["hemi"]])
w = window_grid(V["slab"]["tissue"])
h = window_grid(V["hemi"]["tissue"])
out["display"] = dict(
    best=b,
    hemi_window=[h[b].lo, h[b].hi],
    slab_window=[w[b].lo, w[b].hi],
    hemi=t[b],
    slab=display_separation(V["slab"]["inside"], V["slab"]["outside"], w[b]),
)
for n, k in (("hemi_full_range", 4),):
    a = level("hemi", 5)[:]
    from anyzoom.structures.view import Display

    p = np.percentile(a[a > 0], [1, 99.5])
    d = Display(*map(float, p))
    out["display"]["hemi_image_p1_p99.5"] = display_separation(V["hemi"]["inside"], V["hemi"]["outside"], d)
    out["display"]["hemi_image_window"] = [float(x) for x in p]
    a = level("slab", 3)[:]
    p = np.percentile(a[a > 0], [1, 99.5])
    d = Display(*map(float, p))
    out["display"]["slab_image_p1_p99.5"] = display_separation(V["slab"]["inside"], V["slab"]["outside"], d)
    out["display"]["slab_image_window"] = [float(x) for x in p]
print(out["display"])
json.dump(out, open(W + "hiplab/measure.json", "w"), indent=1, default=float)
