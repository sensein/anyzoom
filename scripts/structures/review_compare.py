"""Answers of a person against the labels and against the border of the MRI: distances of the drawn lines, and where the errors are."""

import sys, re, json, numpy as np
from review_places import border
from contrast_base import *
from scipy.spatial import cKDTree
from skimage import measure as M

T = open("review/answers1.txt").read()
C = json.load(open("review/places.json"))
X = json.load(open("review/doubts.json"))
L = {}
for l in T.splitlines():
    m = re.match(r"(\d+)-(\d+)\*? ([^|]+)", l)
    if m:
        q = re.search(r"line (.+)$", l)
        L[m[1], int(m[2])] = (
            m[3].strip(),
            [np.array([[float(v) for v in p.split(",")] for p in s.split()]) for s in q[1].split(" ; ")] if q else [],
        )


def dense(l):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]
    t = np.arange(0, s[-1], 0.05)
    return np.c_[np.interp(t, s, l[:, 0]), np.interp(t, s, l[:, 1])]


def mri_border(n, session_stain):
    f = glob.glob(SA + f"sweep2/sub-MITU01_{n}_{session_stain}_*.npz")[0]
    d = np.load(f)
    m = mri_on_slab(n, d["cor"].shape, d["sp"])
    f_ = lambda a, s: ndi.gaussian_filter(a.astype(np.float32), s / PX)
    T_ = ndi.binary_opening(m > 19.5)
    l, k = ndi.label(T_)
    c = np.bincount(l.ravel())
    c[0] = 0
    T_ = (c > 25 / PX**2)[l]
    g = np.where(T_, np.log(np.maximum(m, 1)), 0)
    w = np.maximum(f_(T_, 4), 0.02)
    mu = f_(g, 4) / w
    sd = np.sqrt(np.maximum(f_(np.where(T_, (g - mu) ** 2, 0), 4) / w, 1e-6))
    z = np.where(T_, (f_(g, 0.2) - mu) / np.maximum(sd, 0.04), 1.0)
    dd = ndi.distance_transform_edt(T_) * PX
    out = []
    for c in M.find_contours(np.where(dd > 1.2, z, 1.0), 0.0):
        out.append((c[:, ::-1] + 0.5) * PX)
    return [o for o in out if np.hypot(*np.diff(o, axis=0).T).sum() > 3]


if __name__ == "__main__":
    for n, st in (("24", "NN"), ("127", "YO")):
        B = np.concatenate([dense(l) for l in border(int(n))[0]["line"] if len(l) > 3])
        R = np.concatenate([dense(l) for l in mri_border(n, st)])
        tb, tr = cKDTree(B), cKDTree(R)
        for (s, i), (a, ls) in L.items():
            if s != n:
                continue
            p = np.array((C[n] + X[n])[i - 1])
            txt = f"{n}-{i:<2} {a:14s} MRI border from place: {tr.query(p)[0]:.2f} mm"
            if ls:
                q = np.concatenate([dense(l) for l in ls])
                txt += f" | drawn line {len(q) * 0.05:.1f} mm: to my border median {np.median(tb.query(q)[0]):.2f} (90% {np.percentile(tb.query(q)[0], 90):.2f}); to the MRI border median {np.median(tr.query(q)[0]):.2f} (90% {np.percentile(tr.query(q)[0], 90):.2f})"
            print(txt)
