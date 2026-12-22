"""Which stain separates cortex and white matter in which slab, and until which voxel size. The labels come from the same images, so this
shows the sign and size of the contrast and does not show that the labels are right."""

import json, os, numpy as np
from scipy import ndimage as ndi
from anyzoom.structures.measure import *

W = os.environ["ANYZOOM_LABELS"] + "/"
R = {}


def auc(w, c):
    r = np.argsort(np.argsort(np.r_[w, c]))
    return (r[: len(w)].mean() - (len(w) - 1) / 2) / len(c)


for n in (24, 127, 164):
    d0 = np.load(f"{W}slabs/final_{n}.npz")
    L = d0["L"]
    sp = d0["sp"][1:]
    for st in ("NN", "YO", "LEC"):
        f = f"{W}slabs/out/sub-MITU01_{n}_{st}_L5.npz"
        if not os.path.exists(f):
            continue
        c = np.nan_to_num(np.load(f)["c"])
        c = np.pad(c[: L.shape[0], : L.shape[1]], [(0, max(0, p - q)) for p, q in zip(L.shape, c.shape)])
        o = {}
        for um in (82, 164, 328, 656, 1300):
            g = lambda a: ndi.gaussian_filter(a.astype(float), um * 0.45 / sp) if um > 100 else a.astype(float)
            has = c > 0
            b = g(c) / np.maximum(g(has), 0.05)
            D = [ndi.distance_transform_edt(L != k, sampling=sp / 1000) for k in (1, 2)]
            w = (L == 1) & (D[1] < 2) & (D[1] > 0.2) & has
            k = (L == 2) & (D[0] < 2) & (D[0] > 0.2) & has
            o[um] = round(float(auc(b[w], b[k])), 2)
        R[f"{n} {st}"] = o
        print(n, st, "chance that a white voxel is brighter than a cortex voxel within 2 mm of the border:", o)
json.dump(R, open(W + "slabs/contrast.json", "w"), indent=1)
