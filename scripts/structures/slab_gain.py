"""Does the illumination correction make structures? Gain of the correction over the tissue in the planes that were read, against its
median, and the corrected image against the stored one. A gain far from the median marks places where the depth model jumps."""

import sys, os, json, numpy as np
from scipy import ndimage as ndi

A = os.environ["ALLINEATE"]
sys.path[:0] = [A + "/scripts", A + "/src"]
# A record of a finished run: it needs allineate at dffe7fe7 (46095360 before its history was rewritten), where the package is `hwseg`.
import illumination_eval as E
from hwseg import illumination as IL
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/"
R = {}
ps = []
for n, st in ((24, "NN"), (24, "LEC"), (24, "YO"), (127, "YO"), (127, "LEC"), (164, "NN"), (164, "YO"), (164, "LEC")):
    f = IL.IlluminationField.from_json(open(f"{W}slabs/out/sub-MITU01_{n}_{st}_field.json").read())
    S = E.load(W + "slabs/cache", "sub-MITU01", str(n), st, 5)
    rec = json.load(open(f"{W}slabs/out/sub-MITU01_{n}_{st}.json"))
    S = [s for s in S if s["asset"] in rec["assets"]]
    sp = np.asarray(S[0]["scale"])
    d = np.load(f"{W}slabs/out/sub-MITU01_{n}_{st}_L5.npz")
    L = np.load(f"{W}slabs/final_{n}.npz")["L"]
    L = np.pad(L, [(0, max(0, p - q)) for p, q in zip(d["c"].shape, L.shape)])[: d["c"].shape[0], : d["c"].shape[1]]
    hi = np.zeros(d["c"].shape, np.float32)
    lo = np.full(d["c"].shape, np.inf, np.float32)
    G, K = [], []
    for i, s in enumerate(S):
        m, _ = f.fields(i, sp, [(0, k) for k in s["vol"].shape])
        o = np.round((np.asarray(s["tr"]) - f.origin_um) / sp).astype(int)
        ny, nx = m.shape[1:]
        sl = (slice(o[1], o[1] + ny), slice(o[2], o[2] + nx))
        lab = L[sl]
        ny, nx = lab.shape
        T = (f.top_um + f.bottom_um)[sl][:ny, :nx] / 2
        k = np.round(T / sp[0] - 0.5).astype(int) - o[0]
        y, x = np.nonzero(lab > 0)
        tis = f.tissue[sl][:ny, :nx][y, x]
        for q in (-1, 0, 1):  # the three labeled planes
            z = np.clip(k[y, x] + q, 0, m.shape[0] - 1)
            g = m[z, y, x]
            G.append(g)
            K.append(tis)
            np.maximum.at(hi[sl], (y, x), g)
            np.minimum.at(lo[sl], (y, x), g)
    g, tis = np.concatenate(G), np.concatenate(K)
    med = np.median(g[tis])
    a, b = d["raw"], d["c"]
    t = d["tissue"] & (L[: a.shape[0], : a.shape[1]] > 0) & (a > 0)
    bg = float(d["bg"])
    r = dict(
        gain_median=float(med),
        max_over_median_tissue=float(g[tis].max() / med),
        share_not_tissue=float((~tis).mean()),
        max_over_median=float(g.max() / med),
        min_over_median=float(g.min() / med),
        p01=float(np.percentile(g, 0.1) / med),
        p999=float(np.percentile(g, 99.9) / med),
        share_above_2x=float((g > 2 * med).mean()),
        corr_stored=float(np.corrcoef(np.log(a[t]), np.log(b[t]))[0, 1]),
    )
    R[f"{n} {st}"] = r
    print(n, st, {k: round(v, 3) for k, v in r.items()}, flush=True)
    gm = np.where(hi > 0, hi / med, 0)
    q = Display(*np.percentile(b[t], [1, 99]).round())
    q0 = Display(*np.percentile(a[t], [1, 99]).round())
    u = (sp[1], sp[2])
    ps += [
        panel(np.nan_to_num(a), u, q0, f"{n} {st} stored", None, 560),
        panel(np.nan_to_num(b), u, q, f"{n} {st} corrected", None, 560),
        panel(gm, u, Display(0, 3), "gain over median, 0 to 3", None, 560),
    ]
json.dump(R, open(W + "slabs/gain.json", "w"), indent=1)
sheet(ps[:12], 3).save(W + "renders/slabs/gain1.png")
sheet(ps[12:], 3).save(W + "renders/slabs/gain2.png")
