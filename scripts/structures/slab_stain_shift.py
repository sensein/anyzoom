"""Do the stains of a slab lie on each other? Shift of each strip along x, and of the slab, from the outline of the tissue."""

import os
import json, numpy as np
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"] + "/"
out = {}


def mask(n, st):
    d = np.load(f"{W}slabs/out/sub-MITU01_{n}_{st}_L5.npz")
    c = np.nan_to_num(d["c"])
    t = np.median(c[d["tissue"]]) * 0.45 + 0.55 * float(d["bg"]) if st != "LEC" else np.median(c[d["tissue"]]) * 0.6
    return ndi.gaussian_filter((c > t).astype(np.float32), 1), d["sp"], d["origin"]


for n in (24, 72, 127, 164):
    have = [s for s in ("NN", "YO", "LEC") if (__import__("os").path.exists(f"{W}slabs/out/sub-MITU01_{n}_{s}_L5.npz"))]
    ref = have[0]
    a, sp, oa = mask(n, ref)
    for s in have[1:]:
        b, sb, ob = mask(n, s)
        f = json.load(open(f"{W}slabs/out/sub-MITU01_{n}_{s}_field.json"))
        dy, dx = (ob - oa)[1:] / sp[1:]
        rows = []
        for o in f["strip_origin_um"]:
            y0 = int(round((o[1] - ob[1]) / sb[1]))
            h = int(f["width_um"] / sb[1])
            B = b[y0 + 4 : y0 + h - 4]
            best = []
            for ty in range(-6, 7):
                ya = int(round(y0 + 4 + dy + ty))
                if ya < 0 or ya + len(B) > len(a):
                    continue
                A = a[ya : ya + len(B)]
                w = max(A.shape[1], B.shape[1]) + 400
                A, Q = (np.pad(q, ((0, 0), (0, w - q.shape[1]))) for q in (A, B))
                A = np.diff(A, axis=1)
                Q = np.diff(Q, axis=1)
                c = np.fft.ifft((np.fft.fft(A, axis=1) * np.conj(np.fft.fft(Q, axis=1))).sum(0)).real
                k = int(c.argmax())
                best.append((c[k] / np.sqrt((A**2).sum() * (Q**2).sum() + 1e-9), k if k < len(c) / 2 else k - len(c), ty))
            m = max(best) if best else (0, 0, 0)
            rows.append((round(float(m[0]), 2), round((m[1] - dx) * sp[2] / 1000, 2), round(m[2] * sp[1] / 1000, 2)))
        out[f"{n} {s} on {ref}"] = rows
        print(n, s, "on", ref, "origin diff (um)", (ob - oa).round(), "\n   correlation, shift x mm, shift y mm:", rows)
json.dump(out, open(W + "slabs/shift.json", "w"))
