"""MITU01 slab 127, YO, level 4 mid-surface after illumination correction: the bright band in mid-cortex and the dark rim at the white
matter. I clicked points on the picture; a least-cost path joins them along the ridge (or valley) of the image."""

import os
import numpy as np, json
from scipy import ndimage as ndi
from skimage.graph import route_through_array
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/"
d = np.load(W + "lsm/corr_sub-MITU01_127_YO_L4.npz")
a = np.log1p(d["cm"]).astype(np.float32)
sy, sx = 58.0, 41.024
g = lambda um: ndi.gaussian_filter(a, (um / sy, um / sx))


def ridge(um):
    s = (um / sy, um / sx)
    H = [
        [ndi.gaussian_filter(a, s, order=o) * k for o, k in zip(((2, 0), (1, 1)), (s[0] ** 2, s[0] * s[1]))],
        [None, ndi.gaussian_filter(a, s, order=(0, 2)) * s[1] ** 2],
    ]
    p, q, r = H[0][0], H[1][1], H[0][1]
    t = np.sqrt(((p - q) / 2) ** 2 + r**2)
    return (p + q) / 2 - t, (p + q) / 2 + t  # most negative and most positive curvature


lo, hi = ridge(130.0)
R = np.maximum(-lo, 0)
lo2, hi2 = ridge(200.0)
Vv = np.maximum(hi2, 0)
P = lambda s: [(60 + (float(q.split(",")[1]) - 26) / 1.55, 800 + (float(q.split(",")[0]) - 711) / 1.096) for q in s.split()]
band = [
    P("722,105 760,100 810,112 840,150 848,200 832,255"),
    P(
        "870,295 905,265 925,215 950,190 985,185 1010,210 1015,250 1040,285 1075,270 1090,230 1125,210 1165,220 1200,245 1250,290 1300,330"
    ),
    P("765,450 800,490 870,540 950,570 1010,570 1040,545 1050,500 1075,460 1120,437 1180,430 1240,420 1270,405"),
    P("830,395 880,440 930,480 960,485 985,450 1000,405 1040,370 1100,345 1170,340 1230,360 1270,395"),
]
rim = [
    P(
        "780,500 850,550 940,585 1020,585 1060,555 1070,505 1095,470 1150,450 1230,440 1285,415 1283,390 1240,335 1170,318 1090,322 1030,345 990,385 965,440 940,465 905,440 870,395"
    )
]


def wire(pts, F, near=6):
    f = F / np.percentile(F[60:460, 800:1350], 98)
    c = 1 / (0.03 + np.clip(f, 0, 1))
    out = []
    snap = []
    for y, x in pts:
        y, x = int(round(y)), int(round(x))
        w = F[y - near // 2 : y + near // 2 + 1, x - near : x + near + 1]
        j = np.unravel_index(w.argmax(), w.shape)
        snap.append((y - near // 2 + j[0], x - near + j[1]))
    for p, q in zip(snap, snap[1:]):
        out += route_through_array(c, p, q, fully_connected=True, geometric=True)[0]
    return np.array(out), snap


lab = np.zeros(a.shape, np.uint8)
widths = []
rec = {}
for k, (n, L, F) in enumerate((("band", band, R), ("rim", rim, Vv)), 1):
    for pts in L:
        w, sn = wire(pts, F)
        lab[tuple(w.T)] = k
        off = [np.hypot((p[0] - s[0]) * sy, (p[1] - s[1]) * sx) for p, s in zip(pts, sn)]
        rec.setdefault(n, []).append(
            dict(points=np.round(pts, 1).tolist(), snapped=[[int(x) for x in s] for s in sn], moved_um=float(np.median(off)))
        )
        if n == "band":  # width of the bright band, across the path
            y, x = w[:, 0] * sy, w[:, 1] * sx
            ty, tx = ndi.gaussian_filter1d(np.gradient(y), 4), ndi.gaussian_filter1d(np.gradient(x), 4)
            m = np.hypot(ty, tx) + 1e-9
            ny, nx = -tx / m, ty / m
            t = np.arange(-700, 701, 20.0)
            prof = np.stack([ndi.map_coordinates(g(30), [(y + u * ny) / sy, (x + u * nx) / sx], order=1) for u in t])
            prof = ndi.uniform_filter1d(prof, 25, axis=1)
            for i in range(10, prof.shape[1] - 10, 10):
                p = prof[:, i]
                c = 25 + p[25:46].argmax()
                l, r = p[max(c - 20, 0) : c + 1].min(), p[c : c + 21].min()
                h = (p[c] + max(l, r)) / 2
                i0 = c
                while i0 > 0 and p[i0] > h:
                    i0 -= 1
                i1 = c
                while i1 < len(p) - 1 and p[i1] > h:
                    i1 += 1
                if p[c] - max(l, r) > 0.02:
                    widths.append((i1 - i0) * 20.0)
print(
    "band width um: median %.0f, 5-95 %% %.0f to %.0f, n %d" % (np.median(widths), *np.percentile(widths, [5, 95]), len(widths)),
    {k: [round(q["moved_um"]) for q in v] for k, v in rec.items()},
)
# distance band to rim (infragranular thickness) and band to the outer edge (supragranular)
T = ndi.binary_fill_holes(np.expm1(g(60)) > 150) & (np.expm1(g(60)) > 120)
gr = ndi.distance_transform_edt(lab != 2, (sy, sx))
ed = ndi.distance_transform_edt(np.expm1(g(60)) > 125, (sy, sx))
b = lab == 1
q = np.zeros_like(b)
q[250:460, 800:1350] = True
x = gr[b & q]
x = x[x < 3000]
e = ed[b]
e = e[(e < 3000) & (e > 200)]
print("band to rim um", np.percentile(x, [5, 50, 95]).round(), "band to pial edge um", np.percentile(e, [5, 50, 95]).round())
rec.update(
    band_width_um=dict(
        median=float(np.median(widths)), p5=float(np.percentile(widths, 5)), p95=float(np.percentile(widths, 95)), n=len(widths)
    ),
    band_to_rim_um=np.percentile(x, [5, 50, 95]).tolist(),
    band_to_pia_um=np.percentile(e, [5, 50, 95]).tolist(),
)
np.save(W + "lsm/slab/lines_127_YO_L4.npy", lab)
json.dump(rec, open(W + "lsm/slab/lines.json", "w"))
s = (slice(60, 460), slice(800, 1350))
im = d["cm"]
D = Display(150, 400)
sheet(
    [
        panel(im[s], (sy, sx), D, "127 YO L4 mid-surface " + D.text(), None, 620, origin=(60, 800)),
        panel(
            im[s],
            (sy, sx),
            D,
            "bright mid-cortex band (red), dark rim (green)",
            ndi.grey_dilation(lab, 3)[s],
            620,
            origin=(60, 800),
        ),
    ],
    2,
).save(W + "renders/lsm/lines.png")
