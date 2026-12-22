"""Boundary distances against the hand-made labels, in plane. Labels come as filled regions (1 white, 2 infra, 3 supra) or as lines
(1 gray/white border, 2 infra/supra border, 3 pial surface); the script tells them apart by their thickness."""

import sys, json, numpy as np
from scipy import ndimage as ndi
from layers_reference import ref, W


def edge(a, b):
    return a & ndi.binary_dilation(b)


def run(s, q, every=None):
    r, j = ref(s)
    z = j["voxel_mm"][0]
    ks = np.where((r > 0).any((1, 2)))[0]
    ks = ks if every is None else ks[::10] if every else np.delete(ks, np.s_[::10])
    lines = float(np.mean([ndi.binary_erosion(r[k] > 0).sum() / max((r[k] > 0).sum(), 1) for k in ks[::10]])) < 0.2
    out = {}
    D = {"gray_white": [], "infra_supra": []}
    for k in ks:
        R, Q = r[k], q[k]
        if lines:
            gw, su = R == 1, R == 2
        else:
            gw, su = edge(R == 1, R == 2), edge(R == 2, R == 3)
        for n, line, inner, outer in (
            ("gray_white", gw, Q == 3, (Q == 1) | (Q == 2)),
            ("infra_supra", su, (Q == 1) | (Q == 3), Q == 2),
        ):
            m = edge(inner, outer)
            if not line.any() or not m.any():
                continue
            d = ndi.distance_transform_edt(~m) * z
            sg = np.where(outer, 1, -1)  # positive: the reference border lies on the outer (pial) side of mine
            D[n].append((d * sg)[line])
    for n, x in D.items():
        x = np.concatenate(x)
        out[n] = dict(
            median_abs_mm=float(np.median(abs(x))),
            p90_mm=float(np.percentile(abs(x), 90)),
            signed_median_mm=float(np.median(x)),
            n=len(x),
        )
    if not lines:
        L = r[ks] > 0
        a = q[ks]
        g = lambda A, B: 2 * (A & B).sum() / (A.sum() + B.sum())
        m = lambda v: np.isin(a, v) & L
        out["dice"] = dict(
            white=g(m([3]), r[ks] == 1), infra=g(m([1]), r[ks] == 2), supra=g(m([2]), r[ks] == 3), cortex=g(m([1, 2]), r[ks] >= 2)
        )
        c = r[ks] >= 2
        t = r[ks][c] - 1
        out["layer_accuracy"] = float((a[c] == t).mean())
        out["majority_share"] = float(max((t == 1).mean(), (t == 2).mean()))
    out["format"] = "lines" if lines else "filled"
    return out


if __name__ == "__main__":
    for s in sys.argv[2:]:
        q = np.load(f"{W}/calib26/{s}_{sys.argv[1]}.npy")
        print(s, json.dumps(run(s, q), default=lambda x: round(float(x), 3)))
