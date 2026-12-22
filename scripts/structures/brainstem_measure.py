import os
import numpy as np, json
from anyzoom.structures.measure import *
from anyzoom.ontology import MIN_VOXELS
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"]
L = np.load(W + "/mri/cand_b.npy")
R = json.load(open(W + "/mri/rec_b.json"))
V = {l: np.load(f"{W}/data/S01_L{l}.npy") for l in (1, 2, 3, 4, 5)}
t2 = V[2] > 3500
out = {}


def at(m, l):  # core/ring share resampled to a level: voxels fully inside
    s = V[l].shape
    k = 2.0 ** (2 - l)
    if l == 2:
        return m
    if l < 2:
        return np.repeat(np.repeat(np.repeat(m, 2, 0), 2, 1), 2, 2)[: s[0], : s[1], : s[2]]
    f = 2 ** (l - 2)
    p = np.pad(m, [(0, (-n) % f) for n in m.shape]).astype(np.float32)
    p = p.reshape(p.shape[0] // f, f, p.shape[1] // f, f, p.shape[2] // f, f).mean((1, 3, 5))
    return p[: s[0], : s[1], : s[2]] > 0.75


pairs = sorted({n[:-2] if n[-2:] in ("_L", "_R") else n for n in R})
for n in pairs:
    r = {}
    for side in ("_L", "_R") if n + "_L" in R else ("",):
        m = L == R[n + side]["value"]
        olive = "olive" in n
        c, g = core_and_ring(m, (200,) * 3, 0 if olive else 250, 1200, t2, exclude=(L > 0) & ~m)
        th = 2 * ndi.distance_transform_edt(m, (200,) * 3).max()
        r[side] = dict(mm3=float(m.sum() * 0.008), thickest_um=float(th), levels={})
        for l in V:
            a, b = V[l][at(c, l)], V[l][at(g, l)]
            r[side]["levels"][l] = dict(
                n=int(a.size), auc=auc(a[:200000], b[:200000]) if a.size > 3 else None, cnr=cnr(a, b) if a.size > 3 else None
            )
        r[side]["view"] = dict(inside=V[2][c], outside=V[2][g], tissue=V[2][t2 & (ndi.binary_dilation(m, iterations=25))])
    s = list(r)
    k, tab = choose_display([r[s[0]]["view"]])
    from anyzoom.structures.measure import window_grid

    v = r[s[-1]]["view"]
    w = window_grid(v["tissue"])
    sc = display_separation(v["inside"], v["outside"], w[k])
    base = display_separation(v["inside"], v["outside"], w[(0.5, 99.9, 1.0)])
    d = w[k]
    print(
        f"{n:28s} thick {[round(r[q]['thickest_um']) for q in s]}",
        {l: [None if r[q]["levels"][l]["auc"] is None else round(r[q]["levels"][l]["auc"], 2) for q in s] for l in V},
        "best",
        k,
        f"w {d.lo:.0f}-{d.hi:.0f}",
        "sep other side %.2f vs default %.2f" % (sc, base),
    )
    out[n] = {q: {a: b for a, b in r[q].items() if a != "view"} for q in s}
    out[n]["display"] = dict(
        percentiles=k[:2],
        gamma=k[2],
        window=[d.lo, d.hi],
        chosen_on=s[0] or "whole",
        reported_on=s[-1] or "whole",
        separation=sc,
        default=base,
    )
json.dump(out, open(W + "/mri/measure.json", "w"), indent=1)
