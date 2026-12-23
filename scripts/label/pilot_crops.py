"""The crops of the pilot: read once and kept.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""

import numpy as np
from anyzoom.label import tools as T


def C(tag, n="", st="", mod="lightsheet"):
    d = np.load(f"agent/out/{tag}.npz", allow_pickle=True)
    return T.Crop(
        d["v"],
        tuple(float(x) for x in d["vox"]),
        mod,
        st,
        "000108:" + str(d["path"]) if "path" in d else "",
        int(d["level"]) if str(d["level"]).isdigit() else str(d["level"]),
        tuple(d["origin"]) if "origin" in d else (0, 0, 0),
        n,
    )


if __name__ == "__main__":
    import sys
    from lsm_open import *

    T = [
        ("p1", "128", "YO", 1, (25, 455, 432), (2.8, 4.8), 24),
        ("p2", "58", "YO", 4, (35, 535, 880), (14, 14), 17),
        ("p3", "165", "NN", 3, (29, 100, 385), (6.5, 6.5), 20),
        ("p4", "105", "YO", 5, (34, 95, 1010), (22, 25), 25),
        ("p4n", "105", "NN", 5, (34, 95, 1010), (22, 25), 25),
        ("p5", "128", "LEC", 3, (22, 245, 560), (9, 9), 28),
        ("p5f", "128", "LEC", 1, (22, 250, 565), (2.4, 2.4), 40),
        ("p6", "165", "NN", 0, (29, 85, 417), (0.75, 0.75), 40),
        ("p6m", "165", "NN", 2, (29, 85, 417), (5, 5), 12),
    ]
    S = [("s164" + q, "164", q, 4, (None, 33.5e3, 38e3), (9, 9), 17) for q in ("YO", "NN", "LEC")]
    for tag, n, st, l, c, f, nz in T + S:
        a = slab("MITU01", n, st)
        lv = a.pyramid.levels
        L5 = lv[5].voxel_um
        if c[0] is None:
            c = (a.shape(5)[0] // 2, c[1] / L5[1], c[2] / L5[2])  # file mm of the slab from its first voxel
        v = lv[l].voxel_um
        m = [(q + 0.5) * w for q, w in zip(c, L5)]
        s = a.shape(l)
        i = [int(q / w) for q, w in zip(m, v)]
        h = [nz // 2, int(f[0] * 500 / v[1]), int(f[1] * 500 / v[2])]
        lo = [max(p - q, 0) for p, q in zip(i, h)]
        hi = [min(p + q + (1 if k == 0 and nz % 2 else 0), t) for k, (p, q, t) in enumerate(zip(i, h, s))]
        b = a.read(l, lo, hi)
        np.savez(
            f"agent/out/{tag}.npz",
            v=b,
            vox=v,
            lo=lo,
            origin=[t + q * w for t, q, w in zip(lv[l].translation_um, lo, v)],
            level=l,
            path=a.asset.path,
            seams=np.array(a.group.seams(l, lo, hi)),
            strips=[q.object_id for q in a.asset.strips],
        )
        print(
            tag,
            b.shape,
            [round(q, 2) for q in v],
            lo,
            np.percentile(b, [0, 1, 50, 99, 100]),
            (b == 0).mean().round(3),
            flush=True,
        )
