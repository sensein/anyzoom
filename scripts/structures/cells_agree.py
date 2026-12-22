"""Do Cellpose-SAM (voxels as they are) and the blob detector name the same cells in YO and NN? Agreement, not accuracy."""

import os
import json, numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from anyzoom.structures.blobs import *

W = os.environ["ANYZOOM_LABELS"] + "/"
R = {}
for t in ("m127a_YO", "m164_YO", "m127a_NN", "m164_NN", "m24_NN", "m72_NN"):
    for l in (0, 1):
        d = np.load(f"{W}lsm/{t}_L{l}.npz")
        v = d["v"].astype(np.float32)
        x = d["vox"]
        a, s = detect_blobs(v, [4.6 / q for q in x], 3.0)
        m = np.load(f"{W}cells/{t}_L{l}_plain.npz")["m"]
        i, n = np.unique(m[m > 0], return_counts=True)
        vol = v.size * np.prod(x) / 1e9
        c = np.array(ndi.center_of_mass(m > 0, m, i)).reshape(-1, 3)
        e = lambda p, q: float((cKDTree(q * x).query(p * x)[0] < 10).mean()) if len(p) and len(q) else 0.0
        D = np.cbrt(n * np.prod(x) * 6 / np.pi)
        r = dict(
            voxel_um=float(x[2]),
            cellpose=len(c),
            blobs=len(a),
            cellpose_per_mm3=round(len(c) / vol),
            blobs_per_mm3=round(len(a) / vol),
            cellpose_near_blob=round(e(c, a), 2),
            blob_near_cellpose=round(e(a, c), 2),
            diameter_um=[round(float(q), 1) for q in np.percentile(D, [25, 50, 75])] if len(D) else None,
            labeled_share=round(float((m > 0).mean()), 2),
        )
        R[f"{t}_L{l}"] = r
        print(t, l, r)
json.dump(R, open(W + "cells/agree.json", "w"), indent=1)
