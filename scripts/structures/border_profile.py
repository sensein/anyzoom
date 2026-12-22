"""Where in the profile of each stain does a person put the border? Brightness and graininess along the normal of the drawn lines, cortex on the
left (negative mm), white matter on the right."""

import sys
from border_grain import *
import places as OLD
import json
from scipy.spatial import cKDTree


def inside(n):
    f = f"redo/new_{n}.npz"
    import os

    if os.path.exists(f) and n != "164":
        z = np.load(f)
        return z["L"], z["sp"][1:] / 1000
    z = np.load(f"slabs/final_{n}.npz")
    return z["L"], z["sp"][1:] / 1000


OFF = np.arange(-1.6, 1.61, 0.04)


def resample(l, h=0.1):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]
    t = np.arange(0, s[-1], h)
    return np.c_[np.interp(t, s, l[:, 0]), np.interp(t, s, l[:, 1])]


def frames(n):
    lab, sp = inside(n)
    out = []
    for (s, i), (a, ls) in L.items():
        if s != n:
            continue
        for l in ls:
            p = resample(l)
            if len(p) < 8:
                continue
            q = ndi.gaussian_filter1d(p, 3, axis=0, mode="nearest")
            t = np.gradient(q, axis=0)
            t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
            nrm = np.c_[-t[:, 1], t[:, 0]]

            def side(sg, d):
                r = np.round((p + sg * d * nrm)[:, ::-1] / sp - 0.5).astype(int)
                r = np.clip(r, 0, np.array(lab.shape) - 1)
                return (lab[r[:, 0], r[:, 1]] == 1).mean() - (lab[r[:, 0], r[:, 1]] == 2).mean()

            if sum(side(1, d) - side(-1, d) for d in (0.5, 0.8, 1.1, 1.4)) < 0:
                nrm = -nrm
            out.append((f"{n}-{i}", p, nrm))
    return out


if __name__ == "__main__":
    R = {}
    for n in ("24", "127", "164"):
        fr = frames(n)
        lab, sp = inside(n)
        print(n, len(fr), "lines", round(sum(len(p) for _, p, _ in fr) * 0.1, 1), "mm")
        for st in {"24": ("NN", "LEC"), "127": ("YO", "LEC"), "164": ("NN", "YO", "LEC")}[n]:
            g, T, s4, c = grain(n, st)
            b = ndi.gaussian_filter(c, 1.0)
            B = []
            Gr = []
            for name, p, nr in fr:
                x = p[:, None, :] + OFF[None, :, None] * nr[:, None, :]
                ij = [x[..., 1] / s4[0] - 0.5, x[..., 0] / s4[1] - 0.5]
                vb = ndi.map_coordinates(b, ij, order=1)
                vg = ndi.map_coordinates(g, ij, order=1)
                vb = vb / np.median(vb[:, (abs(OFF) < 1.5)], axis=1)[:, None]
                vg = vg - vg.mean(1)[:, None]
                B.append(vb)
                Gr.append(vg)
            B, Gr = np.concatenate(B), np.concatenate(Gr)
            mb, mg = np.median(B, 0), np.median(Gr, 0)
            R[f"{n} {st}"] = dict(bright=mb.round(4).tolist(), grain=mg.round(4).tolist())
            half = lambda m: (
                lambda a, z: float(np.interp(0.5, *(lambda q: (np.maximum.accumulate(q), OFF))((m - a) / (z - a))))
            )(np.median(m[OFF < -1.0]), np.median(m[OFF > 1.0]))
            sel = lambda m: " ".join(f"{v:.2f}" for v in m[::5])
            print("  ", st, "bright", sel(mb))
            print("  ", st, "grain ", sel(mg), "| half way of grain at %.2f mm" % half(mg))
    json.dump(dict(offset=OFF.round(2).tolist(), profiles=R), open("redo/profile.json", "w"))
