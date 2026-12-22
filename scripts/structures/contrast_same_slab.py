"""The same slab imaged twice: overlap of the outlines after a fit that sees outlines only, and the contrast in one common mask."""

import sys
from contrast_base import *
from scipy.optimize import minimize

S = json.load(open("contrast/side.json"))


def load(sub, n, ses, st="NN"):
    f = glob.glob(SA + f"sweep2/{sub}_{n}_{st}_{ses}*.npz")[0]
    d = np.load(f)
    sp = d["sp"]
    t0 = d["tissue"]
    sh = (int(t0.shape[0] * sp[1] / 1000 / PX), int(t0.shape[1] * sp[2] / 1000 / PX))
    t = ndi.binary_fill_holes(ndi.binary_opening(on_grid(t0, sp, sh) > 0.5, iterations=2))
    return on_grid(d["cor"], sp, sh), t, float(d["b"]), f


def fit(a, b):
    """affine from a to b by the outlines"""
    A = ndi.gaussian_filter(a.astype(float), 2)
    B = ndi.gaussian_filter(b.astype(float), 2)
    ca, cb = np.array(ndi.center_of_mass(a)), np.array(ndi.center_of_mass(b))
    y, x = np.nonzero(ndi.binary_dilation(a, iterations=6))
    y, x = y[::7], x[::7]
    q = np.stack([y, x], 1) - ca

    def pos(p, q):
        return q @ (np.eye(2) + p[:4].reshape(2, 2)).T + cb + p[4:] * 10

    va = A[y, x]
    cost = lambda p: ((ndi.map_coordinates(B, pos(p, q).T, order=1) - va) ** 2).mean()
    best = min(
        (
            minimize(
                cost,
                np.r_[(s * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) - np.eye(2)).ravel(), 0, 0],
                method="Powell",
                options=dict(maxiter=30, xtol=1e-3, ftol=1e-5),
            )
            for s in (0.97, 1.05)
            for t in (0, np.pi)
        ),
        key=lambda r: r.fun,
    ).x
    yy, xx = np.indices(a.shape)
    P = pos(best, np.stack([yy.ravel(), xx.ravel()], 1) - ca).T.reshape(2, *a.shape)
    return P, np.sqrt(abs(np.linalg.det(np.eye(2) + best[:4].reshape(2, 2))))


out = []
for sub, n, ref, others in (
    ("sub-MITU01h3", "20", "20211202", ("20211130", "20211215")),
    ("sub-MITU01", "97", "20211024", ("20210926",)),
):
    c, t, b, f = load(sub, n, ref)
    if sub == "sub-MITU01":
        d = np.load(f)
        m = mri_on_slab(n, d["cor"].shape, d["sp"])
        h, w = min(m.shape[0], t.shape[0]), min(m.shape[1], t.shape[1])
        c, t = c[:h, :w], t[:h, :w]
        o = classes(m[:h, :w], t)
        src = "MRI"
    else:  # no MRI link: cortex and white matter drawn from the session with the clear contrast, then used for the others
        g = ndi.gaussian_filter(c, 1.5)
        dd = ndi.distance_transform_edt(t) * PX
        k = np.where(t, g, 0)
        w = ndi.gaussian_filter(t.astype(float), 20) + 1e-3
        z = k / (ndi.gaussian_filter(k, 20) / w)
        C = t & (z > 1.03) & (dd > 0.7) & (dd < 5)
        W = t & (z < 0.97) & (dd > 2)
        dc, dw = (ndi.distance_transform_edt(~q) * PX for q in (C, W))
        g0 = t & (z > 1)
        o = np.where(
            C & (ndi.distance_transform_edt(g0) * PX > 1),
            2,
            np.where(W & (ndi.distance_transform_edt(~g0) * PX > 1) & (ndi.distance_transform_edt(~g0) * PX < 5), 1, 0),
        ).astype(np.uint8)
        src = "session of " + ref
    np.savez_compressed(f"contrast/same_{n}_{ref}.npz", o=o, t=t)
    r = measure(c, b, o)
    out.append(dict(sub=sub, slab=n, ses=ref, mask=src, overlap=1.0, **r))
    print(sub, n, ref, "mask from", src, {k: round(r[k], 2) for k in ("auc", "local", "ratio", "white", "cortex")}, flush=True)
    for s in others:
        c2, t2, b2, _ = load(sub, n, s)
        P, sc = fit(t, t2)
        u = ndi.map_coordinates(c2, P, order=1)
        tu = ndi.map_coordinates(t2.astype(float), P, order=1) > 0.5
        v = o * (tu)
        np.savez_compressed(f"contrast/same_{n}_{s}.npz", P=P)
        r = measure(u, b2, v)
        di = 2 * (t & tu).sum() / (t.sum() + tu.sum())
        out.append(dict(sub=sub, slab=n, ses=s, mask=src, overlap=float(di), scale=float(sc), **r))
        print(
            "   ",
            s,
            "outline overlap %.3f, size %.3f" % (di, sc),
            {k: round(r[k], 2) for k in ("auc", "local", "ratio", "white", "cortex")},
            flush=True,
        )
json.dump(out, open("contrast/same.json", "w"))
for n in ("_sample-20_stain-NN", "_sample-97_stain-NN", "_sample-73_stain-NN"):
    for p, v in S.items():
        if n in p and ("h3" in p or "20_" not in n):
            print(
                p.split("/")[-1][:70],
                {
                    k: v.get(k)
                    for k in (
                        "PixelSize",
                        "SamplePrimaryAntibody",
                        "SampleSecondaryAntibody",
                        "Magnification",
                        "Immersion",
                        "SampleStaining",
                    )
                },
            )
