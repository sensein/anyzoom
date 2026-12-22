"""Places on the border of cortex and white matter for a person to judge: random along the border, chosen before looking at them."""

import os
import json, numpy as np
from skimage import measure
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"] + "/"


def border(n):
    """Polylines (mm: x, y) where cortex meets white matter, and where the labels end inside tissue."""
    d = np.load(f"{W}slabs/final_{n}.npz")
    L = d["L"]
    sp = d["sp"][1:] / 1000
    T = np.load(f"{W}slabs/fit_{n}.npz")["T"]
    out = {"line": [], "end": []}
    for v, ok, key in ((L == 2, L == 1, "line"), (L > 0, T & (L == 0), "end")):
        near = ndi.binary_dilation(ok, iterations=1)
        for c in measure.find_contours(v.astype(float), 0.5):
            i = np.round(c).astype(int)
            k = near[np.clip(i[:, 0], 0, L.shape[0] - 1), np.clip(i[:, 1], 0, L.shape[1] - 1)]
            k = ndi.binary_closing(k, iterations=2) | k
            p = (c + 0.5) * sp
            run = []
            for q, a in zip(p, k):
                if a:
                    run.append((q[1], q[0]))
                elif len(run) > 3:
                    out[key].append(np.array(run))
                    run = []
                else:
                    run = []
            if len(run) > 3:
                out[key].append(np.array(run))
    return out, sp, L


if __name__ == "__main__":
    R = {}
    rng = np.random.default_rng(56)
    for n in (24, 127, 164):
        b, sp, L = border(n)
        P = []
        for l in b["line"]:  # points every 0.1 mm along the border, so that each millimeter has the same chance
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]
            if s[-1] < 2:
                continue  # rims of specks
            t = np.arange(0, s[-1], 0.1)
            P.append(np.c_[np.interp(t, s, l[:, 0]), np.interp(t, s, l[:, 1])])
        P = np.concatenate(P)
        keep = []
        for i in rng.permutation(len(P)):
            if all(np.hypot(*(P[i] - k)) > 7 for k in keep):
                keep.append(P[i])
            if len(keep) == 9:
                break
        R[n] = [[round(float(a), 2), round(float(c), 2)] for a, c in keep]
        print(n, "border %.0f mm" % (len(P) * 0.1), R[n])
    json.dump(R, open(W + "review/places.json", "w"))
