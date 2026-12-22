"""One HTML page for a person to judge the border of cortex and white matter. Images are inside the page; it asks for nothing outside."""

import os
import base64, io, json, sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from border_build import contour, M, ndi as _

W = os.environ["ANYZOOM_LABELS"] + "/"
R = json.load(open("review2/places.json"))
D = json.load(open("review2/doubts.json"))
F = 7.0
N = 220
STAINS = {"24": ("NN", "LEC"), "127": ("YO", "LEC")}


def border(n):
    f = np.load(f"redo/new_{n}.npz")
    L, S, sp = f["L"], f["S"], f["sp"][1:] / 1000
    u = S & (L == 0)
    near = ndi.binary_dilation(u)
    end = []
    for c in M.find_contours((L > 0).astype(float), 0.5):
        i = np.round(c).astype(int)
        k = near[np.clip(i[:, 0], 0, L.shape[0] - 1), np.clip(i[:, 1], 0, L.shape[1] - 1)]
        run = []
        for p, a in zip((c + 0.5) * sp, k):
            if a:
                run.append((p[1], p[0]))
            elif len(run) > 5:
                end.append(np.array(run))
                run = []
            else:
                run = []
        if len(run) > 5:
            end.append(np.array(run))
    return {"line": contour(L, sp), "end": end}, sp, L


def uri(a, q):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def simple(l):
    return [[round(float(a), 3), round(float(c), 3)] for a, c in l]


def tint(L, s, x, y):
    g = (np.arange(N) + 0.5) / N * F - F / 2
    r, c = np.floor((y + g) / s[0]).astype(int), np.floor((x + g) / s[1]).astype(int)
    ok = ((r >= 0) & (r < L.shape[0]))[:, None] & ((c >= 0) & (c < L.shape[1]))
    m = (L[np.clip(r, 0, L.shape[0] - 1)][:, np.clip(c, 0, L.shape[1] - 1)] == 2) & ok
    a = np.zeros((N, N, 4), np.uint8)
    a[m] = (70, 220, 140, 255)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


out = dict(slabs=[], crops=[], field=F)
for n, sts in STAINS.items():
    b, ls, L = border(int(n))
    I = {st: np.load(f"slabs/out/sub-MITU01_{n}_{st}_L4.npz") for st in sts}
    d = I[sts[0]]
    sp = d["sp"][1:] / 1000
    c = np.nan_to_num(d["c"])
    w, h = c.shape[1] * sp[1], c.shape[0] * sp[0]
    k = 1500
    v = np.asarray(Image.fromarray(c.astype(np.float32)).resize((k, int(k * h / w)), Image.BILINEAR))
    t = c[::4, ::4]
    t = t[t > np.percentile(t, 99) * 0.25]
    lo, hi = np.percentile(t, [1, 99])
    out["slabs"].append(
        dict(
            id=n,
            stains=sts,
            w=round(w, 2),
            h=round(h, 2),
            img=uri((np.clip((v - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), 80),
            line=[simple(l[::2]) for l in b["line"] if len(l) > 8],
        )
    )
    for i, (x, y) in enumerate(R[n] + D[n]):
        g = (np.arange(N) + 0.5) / N * F - F / 2
        ims = {}
        for st in sts:
            q = I[st]
            s = q["sp"][1:] / 1000
            yy, xx = np.meshgrid((y + g) / s[0] - 0.5, (x + g) / s[1] - 0.5, indexing="ij")
            a = ndi.map_coordinates(np.nan_to_num(q["c"]), [yy, xx], order=1)
            lo, hi = np.percentile(a, 0.1), np.percentile(a, 99.8)
            u = np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255)
            m = u[a > hi * 0.15]
            w0 = np.percentile(m, [2, 98.5]) if m.size else (0, 255)
            ims[st] = dict(src=uri(u.astype(np.uint8), 88), lo=int(w0[0]), hi=int(max(w0[1], w0[0] + 10)))
        cut = lambda ls: [
            simple(l[max(0, j[0] - 1) : j[-1] + 2] - [x - F / 2, y - F / 2])
            for l0 in ls
            for l in [l0]
            for r in [np.nonzero((abs(l[:, 0] - x) < F / 2 + 0.2) & (abs(l[:, 1] - y) < F / 2 + 0.2))[0]]
            if len(r) > 1
            for j in np.split(r, np.nonzero(np.diff(r) > 1)[0] + 1)
            if len(j) > 1
        ]
        out["crops"].append(
            dict(
                id=f"{n}-{i + 1}",
                slab=n,
                x=x,
                y=y,
                doubt=i >= len(R[n]),
                images=ims,
                lab=tint(L, ls, x, y),
                line=cut(b["line"]),
                end=cut(b["end"]),
            )
        )
page = open("review2/page.html").read().replace("/*DATA*/null", json.dumps(out, separators=(",", ":")))
open("review2/cortex-border-review-2.html", "w").write(page)
print(len(page) / 1e6, "MB", len(out["crops"]), "crops")
