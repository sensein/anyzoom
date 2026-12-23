"""Final version of slabs 24, 127 and 164: the tested second label, moved to the lines that a person drew (164: in round 3 only). Not tested again.
Along each line the border is moved to the line, and the move fades out within about 1 mm. Two places need more than a move (24-4, 127-6), and
one that the person could not decide (127-10) becomes unknown."""

import sys
from border_round2 import *
import review_compare as R1
from PIL import Image, ImageDraw

MARGIN = 0.3


def margin(L, sp, m=MARGIN):
    """0.3 mm on both sides of the border become unknown."""
    d = np.maximum(ndi.distance_transform_edt(L != 1, sampling=sp), ndi.distance_transform_edt(L != 2, sampling=sp))
    out = L.copy()
    out[(L > 0) & (d <= m)] = 0
    return out


def paint(L, sp, poly, c, only=None):
    im = Image.new("L", L.shape[::-1])
    ImageDraw.Draw(im).polygon([(x / sp[1], y / sp[0]) for x, y in poly], fill=1)
    k = np.asarray(im) > 0
    k = k if only is None else k & only
    L[k] = c
    return k


if __name__ == "__main__":
    A = {**answers("review2/answers2.txt"), **answers("review3/answers3.txt")}
    WHICH = sys.argv[1:] or ("24", "127", "164")
    for n in WHICH:
        z = np.load(f"redo/new_{n}.npz")
        L, S, sp = z["L"].copy(), z["S"], z["sp"][1:] / 1000
        f = lambda a, q: ndi.gaussian_filter(a.astype(np.float64), (q / sp[0], q / sp[1]))
        if n == "24":
            q = A["24", 4]["lines"][0]
            top = [tuple(p) for p in q if p[1] < 16.96]
            low = [tuple(p) for p in q if p[1] > 17.6]
            paint(L, sp, [(65.7, 15.0), (72.6, 15.0)] + top, 2, S)
            paint(L, sp, [tuple(p) for p in q], 1, S)
            paint(L, sp, low + [(69.4, 20.2), (67.6, 20.2)], 2, S)  # a torn rim of cortex above, and a false spur below
        elif n == "127":
            q = A["127", 6]["lines"][1]
            near = ndi.distance_transform_edt(
                ~paint(np.zeros_like(L), sp, [tuple(p) for p in q] + [(56.9, 16.2), (59.2, 15.6), (61.2, 17.4)], 1), sampling=sp
            )
            L[S & (L == 0) & (near == 0)] = 2
            L[
                S
                & (L == 0)
                & (near > 0)
                & (near < 0.8)
                & (np.arange(L.shape[0])[:, None] * sp[0] < 22.4)
                & (np.arange(L.shape[1])[None] * sp[1] < 60.4)
            ] = 1
        lines = [l for (s, i), (a, ls) in R1.L.items() if s == n and n != "164" for l in ls] + [
            l for (s, i), a in A.items() if s == n and (s, i) != ("127", 10) for l in a["lines"]
        ]
        w = np.zeros(L.shape)
        g = np.zeros(L.shape)
        s = np.where(
            L == 2,
            ndi.distance_transform_edt(L != 1, sampling=sp),
            np.where(L == 1, -ndi.distance_transform_edt(L != 2, sampling=sp), 0),
        )
        for l in lines:
            p = PF.resample(l, 0.04)
            v = signed(L, sp, p)
            k = abs(v) < 1.0
            iy, ix = (
                np.clip((p[k, 1] / sp[0]).astype(int), 0, L.shape[0] - 1),
                np.clip((p[k, 0] / sp[1]).astype(int), 0, L.shape[1] - 1),
            )
            np.add.at(w, (iy, ix), 1)
            np.add.at(g, (iy, ix), v[k])
        ws, gs = f(w, 0.35), f(g, 0.35)
        ref = f(np.where(w > 0, 1.0, 0), 0.35)
        m = gs / np.maximum(ws, 1e-9) * np.clip(ws / (np.percentile(ws[w > 0], 20) * 0.35), 0, 1)
        t = s - m
        new = np.where(L > 0, np.where(t > 0, 2, 1), 0).astype(np.uint8)
        for c in (1, 2):
            l_, _ = ndi.label(new == c)
            b = np.bincount(l_.ravel())
            b[0] = 10**9
            k = (b < 0.3 / (sp[0] * sp[1]))[l_]
            new[k] = 3 - c
        new[L == 0] = 0
        if n == "127":
            q = A["127", 10]["lines"][0]
            k = paint(np.zeros_like(L), sp, [tuple(p) for p in q], 1)
            k = ndi.distance_transform_edt(~k, sampling=sp) < 0.45
            new[
                k
                | (
                    ndi.distance_transform_edt(
                        ~(
                            (z["L"] == 1)
                            & (np.arange(L.shape[1])[None] * sp[1] < 9.6)
                            & (abs(np.arange(L.shape[0])[:, None] * sp[0] - 33.5) < 2.5)
                        ),
                        sampling=sp,
                    )
                    < 0.3
                )
            ] = 0
        v = np.concatenate([signed(new, sp, PF.resample(l)) for l in lines])
        v = v[abs(v) < 50]
        print(
            n,
            "final against the lines that made it: median |d| %.2f, 90%% %.2f mm; changed %.2f %% of the labeled area"
            % (np.median(abs(v)), np.percentile(abs(v), 90), 100 * np.mean((new != z["L"])[z["L"] > 0])),
        )
        np.savez_compressed(f"redo/final_{n}.npz", L=new, sp=z["sp"], origin=z["origin"], S=S)
        for tag, q_ in (("tested", z["L"]), ("final", new)):
            r = margin(q_, sp)
            print(
                "   ",
                tag,
                "with a margin of 0.3 mm: white %.0f mm2, cortex %.0f mm2"
                % ((r == 1).sum() * sp[0] * sp[1], (r == 2).sum() * sp[0] * sp[1]),
            )
    if "24" not in WHICH or "127" not in WHICH:
        sys.exit()
    from border_build import contour

    N = 520
    C2 = json.load(open("review2/places.json"))
    o = Image.new("RGB", (4 * N + 12, N))
    for k, (n, st, (x, y)) in enumerate(
        (("24", "NN", C2["24"][3]), ("127", "YO", (57, 18.5)), ("127", "YO", (7.5, 33.5)), ("24", "NN", C2["24"][2]))
    ):
        W = 9
        d = np.load(f"slabs/out/sub-MITU01_{n}_{st}_L4.npz")
        sp = d["sp"][1:] / 1000
        g = (np.arange(N) + 0.5) / N * W - W / 2
        yy, xx = np.meshgrid((y + g) / sp[0] - 0.5, (x + g) / sp[1] - 0.5, indexing="ij")
        c = ndi.map_coordinates(np.nan_to_num(d["c"]), [yy, xx], order=1)
        lo, hi = np.percentile(c[c > c.max() * 0.05], [2, 98.5])
        im = Image.fromarray((np.clip((c - lo) / (hi - lo), 0, 1) * 255).astype("uint8")).convert("RGB")
        q = ImageDraw.Draw(im)
        P = lambda l: [((a - x + W / 2) / W * N, (b - y + W / 2) / W * N) for a, b in l]
        [q.line(P(l), fill=(70, 210, 255), width=2) for (s, i), a in A.items() if s == n for l in a["lines"]]
        z = np.load(f"redo/final_{n}.npz")
        [q.line(P(l), fill=(255, 80, 60), width=2) for l in contour(z["L"], z["sp"][1:] / 1000)]
        o.paste(im, (k * (N + 4), 0))
    o.save("redo/fin.png")
