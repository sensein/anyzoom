"""Cortex and white matter of a slab from strokes in the same slab: random forest on intensities at several scales and the distance to the surface."""

import os
import sys, numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
from slab_strokes import S

W = os.environ["ANYZOOM_LABELS"] + "/"
from anyzoom.structures.view import *


def load(n, st):
    return np.load(f"{W}slabs/out/sub-MITU01_{n}_{st}_L5.npz")


def tissue(n, st):
    d = load(n, st)
    c = np.nan_to_num(d["c"])
    b = float(d["bg"])
    t = ndi.gaussian_filter(c, 0.7) > b + 0.45 * (np.median(c[d["tissue"]]) - b)
    t = ndi.binary_opening(t, iterations=1)
    l, k = ndi.label(t)
    z = np.bincount(l.ravel())
    z[0] = 0
    t = (z > 3000)[l]
    h, k = ndi.label(~t)
    z = np.bincount(h.ravel())
    return t | ((z < 60)[h] & ~t)


def feats(n, sts, T):
    F = []
    dy = load(n, sts[0])["sp"][1] / load(n, sts[0])["sp"][2]
    for st in sts:
        d = load(n, st)
        c = np.nan_to_num(d["c"])[: T.shape[0], : T.shape[1]].astype(np.float32)
        c = np.pad(c, [(0, p - q) for p, q in zip(T.shape, c.shape)])
        lo, hi = np.percentile(c[T], [1, 98])
        c = np.clip((c - lo) / (hi - lo), -0.2, 1.3)

        def g(s, a=c):
            w = ndi.gaussian_filter(T.astype(np.float32), (s / dy, s))
            return ndi.gaussian_filter(a * T, (s / dy, s)) / np.maximum(w, 1e-3)

        G = [g(s) for s in (1, 2, 4, 8, 16, 40)]
        F += (
            [G[0], G[1], G[2], G[3], G[4]]
            + [G[i] - G[5] for i in range(4)]
            + [G[1] - G[3], G[2] - G[4], G[0] - G[2]]
            + [np.sqrt(g(s, (c - G[2]) ** 2)) for s in (2, 5)]
            + [ndi.gaussian_gradient_magnitude(G[1], (2 / dy, 2))]
        )
    D = ndi.distance_transform_edt(np.pad(T, 1), sampling=(dy, 1))[1:-1, 1:-1]
    F += [np.minimum(D, 90), np.minimum(D, 30)]
    return np.stack(F, -1).astype(np.float32)


def strokes(n, shape, width=3):
    x0, sx, y0, sy = S[n]["map"]
    im = Image.new("L", shape[::-1])
    u = Image.new("L", shape[::-1])
    ImageDraw.Draw(im)
    P = lambda q: [((x - x0) / sx, (y - y0) / sy) for x, y in q]
    idx = np.zeros(shape, int)
    m = np.zeros(shape, np.uint8)
    k = 0
    for c, key in ((1, "w"), (2, "c")):
        for q in S[n][key]:
            k += 1
            t = Image.new("L", shape[::-1])
            ImageDraw.Draw(t).line(P(q), fill=1, width=width)
            t = np.asarray(t) > 0
            m[t] = c
            idx[t] = k
    for q in S[n]["u"]:
        ImageDraw.Draw(u).polygon(P(q), fill=1)
    return m, idx, np.asarray(u) > 0


def fit(n, sts, T, m, idx):
    X = feats(n, sts, T)
    a = (m > 0) & T
    w = 1 / np.bincount(idx[a])[idx[a]]
    rf = lambda: RandomForestClassifier(
        300, min_samples_leaf=8, max_features=0.3, class_weight="balanced", n_jobs=-1, random_state=0
    )
    # strokes left out in five groups: how often is a stroke the forest did not see predicted right?
    ids = np.unique(idx[a])
    rng = np.random.default_rng(0).permutation(ids)
    ok = {}
    for f in range(5):
        te = np.isin(idx, rng[f::5]) & a
        tr = a & ~te
        r = rf().fit(X[tr], m[tr])
        p = r.predict(X[te])
        for i in np.unique(idx[te]):
            ok[int(i)] = float((p[idx[te] == i] == m[te][idx[te] == i]).mean())
    r = rf().fit(X[a], m[a])
    p = np.zeros(T.shape, np.float32)
    p[T] = r.predict_proba(X[T])[:, 1]
    return p, ok


def clean(p, T, sm=1.0, lo=0.35, hi=0.65, small=400):
    p = ndi.gaussian_filter(p * T, sm) / np.maximum(ndi.gaussian_filter(T.astype(np.float32), sm), 1e-3)
    L = np.where(T, np.where(p > 0.5, 2, 1), 0)
    for c in (1, 2):
        l, _ = ndi.label(L == c)
        z = np.bincount(l.ravel())
        z[0] = 10**9
        L[(z < small)[l]] = 3 - c
    e = ndi.binary_dilation(L == 1, iterations=2) & ndi.binary_dilation(L == 2, iterations=2)
    u = (p > lo) & (p < hi) & ~e
    u = ndi.binary_opening(u, iterations=2)
    L[u | ~T] = 0
    return L, p


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        T = tissue(n, S[n]["use"][0])
        m, idx, u = strokes(n, T.shape)
        p, ok = fit(n, S[n]["use"], T, m, idx)
        L, q = clean(p, T)
        L[u] = 0
        sc = {k: np.mean([v for i, v in ok.items() if (i <= len(S[n]["w"])) == (k == "w")]) for k in "wc"}
        print(
            n,
            "strokes off tissue %.2f" % ((m > 0) & ~T).mean(),
            "left-out strokes right: white %.2f cortex %.2f" % (sc["w"], sc["c"]),
            "worst",
            sorted(ok.items(), key=lambda t: t[1])[:6],
            "unknown share of tissue %.3f" % ((L == 0) & T).sum().__truediv__(T.sum()),
            flush=True,
        )
        for st in S[n]["check"]:  # the other stain alone, same strokes: does the border move? Not an independent reader
            T2 = tissue(n, st)[: T.shape[0]]
            T2 = np.pad(T2, ((0, T.shape[0] - len(T2)), (0, 0))) & T
            p2, _ = fit(n, [st], T2, m, idx)
            L2, _ = clean(p2, T2)
            b = (L > 0) & (L2 > 0)
            sp = load(n, st)["sp"][1:] / 1000
            E = lambda A: (ndi.binary_dilation(A == 1) & (A == 2)) & ndi.binary_erosion(b, iterations=3)
            e1, e2 = E(L), E(L2)
            dd = ndi.distance_transform_edt(~(ndi.binary_dilation(L2 == 1) & (L2 == 2)), sampling=sp)[e1]
            print(
                n,
                st,
                "alone: Dice white %.3f cortex %.3f; border median %.2f mm, 90 %% within %.2f mm; share of tissue compared %.2f"
                % (
                    *[2 * ((L == k) & (L2 == k) & b).sum() / (((L == k) & b).sum() + ((L2 == k) & b).sum()) for k in (1, 2)],
                    np.median(dd),
                    np.percentile(dd, 90),
                    b.sum() / T.sum(),
                ),
                flush=True,
            )
        np.savez_compressed(f"{W}slabs/fit_{n}.npz", L=L.astype(np.uint8), p=q, T=T, m=m)
        d = load(n, S[n]["use"][-1] if n == 24 else S[n]["use"][0])
        c = np.nan_to_num(d["c"])
        s = tuple(slice(0, min(a, b)) for a, b in zip(c.shape, L.shape))
        D = Display(*np.percentile(c[d["tissue"]], [1, 99]).round())
        sheet(
            [
                panel(c[s], (d["sp"][1], d["sp"][2]), D, f"{n} strokes", m[s].astype(int), 1000),
                panel(c[s], (d["sp"][1], d["sp"][2]), D, f"{n} fit: 1 white 2 cortex", L[s].astype(int), 1000),
            ],
            1,
        ).save(f"{W}renders/slabs/f{n}.png")
