"""New labels of cortex and white matter for slabs 24 and 127 on the grid of level 4: the border is the one of the MRI after the fit, only where
the slab has tissue. Places that are not cortex or could not be placed stay unknown."""

import os, sys
from border_check import *
from PIL import Image, ImageDraw
from border_by_eye import U

LEV = 0.5
ONLY = os.environ.get("SLABS", "24 127").split()


def build(n, save=True):
    t, T, r = field(n, "fit")
    st = {"24": "NN", "127": "YO", "164": "NN"}[n]
    d = np.load(f"slabs/out/sub-MITU01_{n}_{st}_L4.npz")
    sp = d["sp"][1:] / 1000
    H, W = d["c"].shape
    yy, xx = np.meshgrid((np.arange(H) + 0.5) * sp[0] / 0.12 - 0.5, (np.arange(W) + 0.5) * sp[1] / 0.12 - 0.5, indexing="ij")
    q = ndi.map_coordinates(ndi.gaussian_filter(t, 0.7), [yy, xx], order=1, mode="nearest")
    c = ndi.gaussian_filter(np.nan_to_num(d["c"]), 1.0)
    b = float(d["bg"])
    L5 = np.load(f"slabs/out/sub-MITU01_{n}_{st}_L5.npz")
    med = np.median(L5["c"][L5["tissue"]])
    S = c > b + 0.42 * (med - b)
    S = ndi.binary_opening(S, iterations=2)
    l, k = ndi.label(S)
    z = np.bincount(l.ravel())
    z[0] = 0
    S = (z > 5 / (sp[0] * sp[1]))[l]
    h, k = ndi.label(~S)
    z = np.bincount(h.ravel())
    S |= (z < 0.05 / (sp[0] * sp[1]))[h]
    Tm = ndi.map_coordinates(T.astype(np.float32), [yy, xx], order=1, mode="nearest") > 0.5
    near = ndi.distance_transform_edt(~Tm, sampling=sp)
    o = np.zeros((H, W), np.uint8)
    o[S & (q < LEV)] = 1
    o[S & (q >= LEV)] = 2
    o[S & (near > 0.8)] = 0  # slab tissue that the MRI does not have there
    for c_ in (1, 2):  # specks
        l, k = ndi.label(o == c_)
        z = np.bincount(l.ravel())
        z[0] = 10**9
        o[(z < 0.6 / (sp[0] * sp[1]))[l]] = 3 - c_
    im = Image.new("L", (W, H))
    [ImageDraw.Draw(im).polygon([(x / sp[1], y / sp[0]) for x, y in p], fill=1) for p in U[n]]
    o[np.asarray(im) > 0] = 0
    o[~S] = 0
    if save:
        np.savez_compressed(f"redo/new_{n}.npz", L=o, sp=d["sp"], origin=d["origin"], S=S)
    a = sp[0] * sp[1]
    print(
        n,
        o.shape,
        "white %.0f mm2 cortex %.0f mm2 unknown share of tissue %.3f"
        % ((o == 1).sum() * a, (o == 2).sum() * a, ((o == 0) & S).sum() / S.sum()),
    )
    return o, sp, S


def contour(o, sp):
    out = []
    near = ndi.binary_dilation(o == 1, iterations=1)
    for c in M.find_contours((o == 2).astype(float), 0.5):
        i = np.round(c).astype(int)
        k = near[np.clip(i[:, 0], 0, o.shape[0] - 1), np.clip(i[:, 1], 0, o.shape[1] - 1)]
        run = []
        for p, a in zip((c + 0.5) * sp, k):
            if a:
                run.append((p[1], p[0]))
            elif len(run) > 5:
                out.append(np.array(run))
                run = []
            else:
                run = []
        if len(run) > 5:
            out.append(np.array(run))
    return out


if __name__ == "__main__":
    for n in ONLY:
        o, sp, S = build(n)
        ls = contour(o, sp)
        tr = cKDTree(np.concatenate([dense(l) for l in ls]))
        print("  border %.0f mm" % sum(np.hypot(*np.diff(l, axis=0).T).sum() for l in ls))
        for (s, i), (a, q) in L.items():
            if s == n and q:
                e = tr.query(np.concatenate([dense(l) for l in q]))[0]
                print("  drawn line of %s-%d: median %.2f mm, 90%% %.2f" % (s, i, np.median(e), np.percentile(e, 90)))
