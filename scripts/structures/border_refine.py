"""Last step: move the border of the MRI to where the slab itself changes, by at most BAND mm. Slab 127 uses how grainy YO is (cells against fibers),
slab 24 the brightness of NN and LEC. Both are read against the local means of the two classes a little way from the border."""

import sys
from border_grain import *
from border_by_eye import KEEP_MRI, SET, NO_BRIGHTNESS

BAND = 1.2
KEEP = 0.45


def refine(n, o, S, sp):
    f = lambda a, q: ndi.gaussian_filter(a.astype(np.float32), (q / sp[0], q / sp[1]), truncate=3)
    dW, dC = [ndi.distance_transform_edt(o != k, sampling=sp) for k in (1, 2)]
    dist = np.where(o == 1, -dC, dW)  # + in cortex
    Fs = (
        [grain("127", "YO")[0]]
        if n == "127"
        else [
            f(np.log(np.clip(np.nan_to_num(np.load(f"slabs/out/sub-MITU01_{n}_{s}_L4.npz")["c"]), 50, None)), 0.1)
            for s in (("NN", "LEC") if n == "24" else ("NN",))
        ]
    )
    rim = ndi.distance_transform_edt(S, sampling=sp)
    P_ = np.zeros(o.shape, np.float32)
    Wt = P_.copy()
    mri = 1 / (1 + np.exp(-dist / 0.35))
    for j, F in enumerate(Fs):
        ok = S & (rim > (0.5 if n == "127" else (0.4 if j == 0 else 1.4)))
        lo, hi = np.percentile(F[ok], [0.5, 99.5])
        F = np.clip(F, lo, hi)
        st = []
        for k, (a, b) in ((1, (-3.5, -KEEP)), (2, (KEEP, 2.5))):
            q = ok & (dist > a) & (dist < b) & (o == k)
            w = f(q, 1.8)
            m = f(np.where(q, F, 0), 1.8) / np.maximum(w, 1e-4)
            v = f(np.where(q, (F - m) ** 2, 0), 1.8) / np.maximum(w, 1e-4)
            st.append((w, m, v))
        gap = st[1][1] - st[0][1]
        sd = np.sqrt((st[0][2] + st[1][2]) / 2) + 1e-3
        d = np.abs(gap) / sd
        good = ok & (st[0][0] > 0.02) & (st[1][0] > 0.02)
        s = np.clip((d - 1.0) / 1.5, 0, 1) * good
        p = np.clip((F - st[0][1]) / np.where(np.abs(gap) < 1e-4, 1e-4, gap), -0.5, 1.5)
        P_ += s * np.nan_to_num(p)
        Wt += s
    p = np.where(Wt > 0, P_ / np.maximum(Wt, 1e-3), mri)
    w = np.clip(Wt, 0, 1) * 0.85
    q = w * p + (1 - w) * mri
    q = np.where(np.abs(dist) > BAND, mri, q)
    g = f(np.where(o > 0, q, 0), 0.13) / np.maximum(f(o > 0, 0.13), 0.05)
    r = np.where(o > 0, np.where(g > 0.5, 2, 1), 0).astype(np.uint8)
    for k in (1, 2):
        l, _ = ndi.label(r == k)
        z = np.bincount(l.ravel())
        z[0] = 10**9
        r[(z < 1.0 / (sp[0] * sp[1]))[l]] = 3 - k
    return r, Wt


def by_grain(o, S, sp):
    """Slab 127: grain decides everywhere, against local means of the two classes that start from the MRI. The MRI only rules out islands."""
    f = lambda a, q: ndi.gaussian_filter(a.astype(np.float32), (q / sp[0], q / sp[1]), truncate=3)
    F = grain("127", "YO")[0]
    rim = ndi.distance_transform_edt(S, sampling=sp)
    ok = S & (rim > 0.4)
    lo, hi = np.percentile(F[ok], [0.5, 99.5])
    F = np.clip(F, lo, hi)
    r = o.copy()
    a = sp[0] * sp[1]
    for k in range(6):
        st = []
        for c in (1, 2):
            q = ok & (r == c) & (ndi.distance_transform_edt(r == c, sampling=sp) > 0.3)
            w = f(q, 5.0)
            far = f(q, 15.0)
            m = f(np.where(q, F, 0), 5.0) / np.maximum(w, 1e-4)
            mf = f(np.where(q, F, 0), 15.0) / np.maximum(far, 1e-4)
            g = np.clip(w / 0.05, 0, 1)
            st.append(g * m + (1 - g) * mf)
        p = (F - st[0]) / np.maximum(st[1] - st[0], 0.25)
        p = np.where(rim <= 0.4, 1.0, np.clip(p, -0.5, 1.5))
        g = f(np.where(S, p, 0), 0.16) / np.maximum(f(S, 0.16), 0.05)
        r = np.where(S, np.where(g > 0.5, 2, 1), 0).astype(np.uint8)
        l, _ = ndi.label(r == 2)
        z = np.bincount(l.ravel())
        keep = z > 5 / a
        keep[0] = False
        r[(r == 2) & ~keep[l]] = 1
        l, _ = ndi.label(r == 1)
        z = np.bincount(l.ravel())
        keep = z > 2.5 / a
        keep[0] = False
        r[(r == 1) & ~keep[l]] = 2
        l, _ = ndi.label(r == 2)
        inside = np.bincount(l.ravel(), weights=((o == 2) & S).ravel()) / np.maximum(np.bincount(l.ravel()), 1)
        bad = inside < 0.05
        bad[0] = False
        r[bad[l]] = 1  # grainy islands where the MRI has only white matter: vessels
    r[o == 0] = 0
    return r


def by_brightness(o, S, sp):
    """Slab 164: the brightness and the graininess of NN give the course everywhere, brightness alone the last 0.35 mm, against local means of the two classes that start from the MRI."""
    f = lambda a, q: ndi.gaussian_filter(a.astype(np.float32), (q / sp[0], q / sp[1]), truncate=3)
    c = np.nan_to_num(np.load("slabs/out/sub-MITU01_164_NN_L4.npz")["c"]).astype(np.float32)
    c = np.minimum(c, ndi.median_filter(c, size=(9, 13)) * 1.15)  # vessels and dust
    Fs = [(f(np.log(np.clip(c, 50, None)), 0.06), 1.0), (grain("164", "NN", 0.14)[0], 0.35)]
    rim = ndi.distance_transform_edt(S, sampling=sp)
    ok = S & (rim > 0.6)
    a = sp[0] * sp[1]
    r = np.where(rim < 1.2, np.where(S, 2, 0), o).astype(np.uint8)
    for k in range(10):
        last = k >= 8
        both = r.copy() if k == 8 else None if k < 8 else both
        use = Fs[:1] if last else Fs
        before = r.copy()
        P = 0
        W = 0
        near = (
            ndi.distance_transform_edt(r != 1, sampling=sp),
            ndi.distance_transform_edt(r != 2, sampling=sp),
        )  # means are taken 0.4 to 1.8 mm from the border, so that only inner cortex counts
        for F, wt in use:
            st = []
            for cl, dd in ((1, near[1]), (2, near[0])):
                q = ok & (r == cl) & (dd > 0.4) & (dd < 1.8)
                w = f(q, 2.5)
                far = f(q, 10.0)
                m = f(np.where(q, F, 0), 2.5) / np.maximum(w, 1e-4)
                mf = f(np.where(q, F, 0), 10.0) / np.maximum(far, 1e-4)
                g = np.clip(w / 0.05, 0, 1)
                st.append(g * m + (1 - g) * mf)
            P = P + wt * np.clip((F - st[0]) / np.maximum(st[1] - st[0], 0.04 if wt == 1.0 else 0.2), -0.5, 1.5)
            W += wt
        p = np.where(rim <= 0.8, 1.0, P / W)
        g = f(np.where(S, p, 0), 0.1) / np.maximum(f(S, 0.1), 0.05)
        r = np.where(S, np.where(g > 0.5, 2, 1), 0).astype(np.uint8)
        l, _ = ndi.label(r == 2)
        z = np.bincount(l.ravel())
        keep = z > 5 / a
        keep[0] = False
        r[(r == 2) & ~keep[l]] = 1
        l, _ = ndi.label(r == 1)
        z = np.bincount(l.ravel())
        keep = z > 3 / a
        keep[0] = False
        r[(r == 1) & ~keep[l]] = 2
        if last:
            r = np.where(np.maximum(near[0], near[1]) > 0.35, before, r).astype(np.uint8)
    im = Image.new("L", o.shape[::-1])
    [ImageDraw.Draw(im).polygon([(x / sp[1], y / sp[0]) for x, y in p], fill=1) for p in NO_BRIGHTNESS]
    r = np.where(np.asarray(im) > 0, both, r).astype(np.uint8)  # white matter as bright as cortex
    m = f(r == 2, 0.15) / np.maximum(f(S, 0.15), 0.05)
    r = np.where(S, np.where(m > 0.5, 2, 1), 0).astype(np.uint8)  # takes off small hooks
    r[o == 0] = 0
    return r


if __name__ == "__main__":
    for n in ONLY:
        o, sp, S = build(n)
        if n == "127":
            r2 = by_grain(o, S, sp)
            Wt = np.ones(o.shape)
        elif n == "164":
            r2 = by_brightness(o, S, sp)
            Wt = np.ones(o.shape)
        else:
            r2 = o
            for k in range(2):
                r2, Wt = refine(n, r2, S, sp)
            far = np.where(
                o == 1, ndi.distance_transform_edt(o != 2, sampling=sp), ndi.distance_transform_edt(o != 1, sampling=sp)
            )
            r2 = np.where((far > 0.9) & (o > 0), o, r2)  # never more than 0.9 mm from the border of the MRI
        im = Image.new("L", o.shape[::-1])
        [ImageDraw.Draw(im).polygon([(x / sp[1], y / sp[0]) for x, y in p], fill=1) for p in KEEP_MRI[n]]
        r2 = np.where(np.asarray(im) > 0, o, r2).astype(np.uint8)
        for cl, polys in SET.get(n, {}).items():
            im = Image.new("L", o.shape[::-1])
            [ImageDraw.Draw(im).polygon([(x / sp[1], y / sp[0]) for x, y in p], fill=1) for p in polys]
            r2 = np.where((np.asarray(im) > 0) & (r2 > 0), cl, r2).astype(np.uint8)
        f0 = np.load(f"redo/new_{n}.npz")
        np.savez_compressed(f"redo/new_{n}.npz", L=r2, sp=f0["sp"], origin=f0["origin"], S=S, mri=o)
        b = ndi.binary_dilation(r2 == 1) & (r2 == 2)
        print(
            "  share of the border decided by the slab itself: %.2f" % (Wt[b] > 0.3).mean(),
            "moved from the MRI border: median %.2f mm, 90%% %.2f"
            % tuple(
                np.percentile(ndi.distance_transform_edt(~(ndi.binary_dilation(o == 1) & (o == 2)), sampling=sp)[b], [50, 90])
            ),
        )
        for tag, q in (("MRI", o), ("final", r2)):
            tr = cKDTree(np.concatenate([dense(l) for l in contour(q, sp)]))
            for (s, i), (a, ls) in L.items():
                if s == n and ls:
                    e = tr.query(np.concatenate([dense(l) for l in ls]))[0]
                    print(
                        "  ", tag, "drawn line of %s-%d: median %.2f mm, 90%% %.2f" % (s, i, np.median(e), np.percentile(e, 90))
                    )
