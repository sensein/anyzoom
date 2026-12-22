"""What does the sign follow? Agreement with blind readings, counts per group, pairs of slabs, and prediction with the slab left out."""

import json, re, itertools, collections, datetime as dt, numpy as np

R = json.load(open("contrast/all.json"))
K = json.load(open("contrast/blind_key.json"))
E = json.load(open("contrast/blind_read.json"))
out = {}
sign = lambda a: "B" if a > 0.6 else ("D" if a < 0.4 else "M")
for st in ("NN", "YO"):
    q = [(e, sign(k[2]), k) for e, k in zip(E, K) if k[1] == st]
    print(
        st,
        "blind reading: same",
        sum(e == s for e, s, _ in q),
        "of",
        len(q),
        "; opposite",
        sum({e, s} == {"B", "D"} for e, s, _ in q),
    )
    print("   differ:", [(e, s, k[0], round(k[2], 2)) for e, s, k in q if e != s])
P = [r for r in R if r["placed"] == "yes" and r["mri"]]
for r in P:
    r["a"] = r["mri"]["auc"]
    r["num"] = int(re.match(r"\d+", r["n"])[0])
    r["day"] = dt.date(int(r["ses"][:4]), int(r["ses"][4:6]), int(r["ses"][6:8])).toordinal()
    r["vox"] = "2.56" if r["voxel"] > 2.5 else ("2.44" if r["voxel"] > 2.4 else "2.29")
    r["offset"] = "about 10" if r["b"] > 6 else "about 2"
for st in ("NN", "YO"):
    X = [r for r in P if r["stain"] == st]
    a = np.array([r["a"] for r in X])
    n = np.array([r["num"] for r in X])
    d = np.array([r["day"] for r in X])
    print(
        "\n",
        st,
        len(X),
        "slabs",
        collections.Counter(sign(v) for v in a),
        "corrected against stored image: r %.3f, sign the same in %d"
        % (
            np.corrcoef(a, [r["mri_stored"]["auc"] for r in X])[0, 1],
            sum(sign(r["a"]) == sign(r["mri_stored"]["auc"]) for r in X),
        ),
        "ratio white/cortex %.2f to %.2f, median %.2f"
        % (min(r["mri"]["ratio"] for r in X), max(r["mri"]["ratio"] for r in X), np.median([r["mri"]["ratio"] for r in X])),
    )
    for key in ("vox", "offset"):
        for v in sorted({r[key] for r in X}):
            z = [r["a"] for r in X if r[key] == v]
            print("  ", key, v, len(z), dict(collections.Counter(sign(q) for q in z)), "median %.2f" % np.median(z))
    for lo, hi in ((10, 26), (28, 44), (53, 86), (90, 107), (109, 128), (147, 154), (158, 172)):
        k = (n >= lo) & (n <= hi)
        print(
            "   slabs %d to %d" % (lo, hi),
            k.sum(),
            dict(collections.Counter(sign(q) for q in a[k])),
            "median %.2f" % np.median(a[k]),
            "imaged",
            dt.date.fromordinal(int(d[k].min())),
            "to",
            dt.date.fromordinal(int(d[k].max())),
            "voxels",
            dict(collections.Counter(np.array([r["vox"] for r in X])[k].tolist())),
        )
    i, j = np.triu_indices(len(X), 1)
    dn, dd, da = abs(n[i] - n[j]), abs(d[i] - d[j]), abs(a[i] - a[j])
    vx = np.array([r["vox"] for r in X])
    same = vx[i] == vx[j]
    row = lambda k: "%.2f (%d pairs)" % (np.median(da[k]), k.sum())
    print(
        "   difference in AUC, median: near in place and near in time",
        row((dn <= 4) & (dd <= 14)),
        "| near in place, far in time",
        row((dn <= 4) & (dd > 30)),
        "| far in place, near in time",
        row((dn > 15) & (dd <= 14)),
        "| far in both",
        row((dn > 15) & (dd > 30)),
        "| near in place, other voxel size",
        row((dn <= 4) & ~same),
        "| far in place, same voxel size",
        row((dn > 15) & same),
    )

    # predict each slab from others. Neighbors in place must be more than 14 days away and neighbors in time more than 10 numbers away
    def pred(kind):
        o = np.full(len(X), np.nan)
        for q in range(len(X)):
            if kind == "place":
                k = (abs(n - n[q]) <= 5) & (n != n[q])
            if kind == "place, other weeks":
                k = (abs(n - n[q]) <= 5) & (n != n[q]) & (abs(d - d[q]) > 14)
            if kind == "time":
                k = (abs(d - d[q]) <= 10) & (n != n[q])
            if kind == "time, other places":
                k = (abs(d - d[q]) <= 10) & (abs(n - n[q]) > 10)
            if kind in ("vox", "offset"):
                v = np.array([r[kind] for r in X])
                k = (v == v[q]) & (np.arange(len(X)) != q)
            if k.sum() >= 1:
                o[q] = a[k].mean()
        g = ~np.isnan(o)
        return 1 - ((a[g] - o[g]) ** 2).sum() / ((a[g] - a[g].mean()) ** 2).sum(), g.sum(), np.mean((o[g] > 0.5) == (a[g] > 0.5))

    for kind in ("place", "place, other weeks", "time", "time, other places", "vox", "offset"):
        r2, m, hit = pred(kind)
        print("   predicted by %-20s R2 %.2f, side of 0.5 right %.0f %%, %d slabs" % (kind, r2, 100 * hit, m))
    s = np.array([r["signal"] for r in X])
    rk = lambda v: np.argsort(np.argsort(v))
    print("   rank correlation with brightness of the tissue %.2f" % np.corrcoef(rk(a), rk(s))[0, 1])
N = {r["num"]: r["a"] for r in P if r["stain"] == "NN"}
Y = {r["num"]: r["a"] for r in P if r["stain"] == "YO"}
c = sorted(set(N) & set(Y))
print(
    "\nsame slab in NN and YO: r %.2f," % np.corrcoef([N[k] for k in c], [Y[k] for k in c])[0, 1],
    len(c),
    "slabs, table",
    collections.Counter((sign(N[k]), sign(Y[k])) for k in c),
)
