"""Hippocampus, arm A: my outlines on sagittal views (pixels of the rendered panels), interpolated and fitted to intensity."""

import os
import json, sys, numpy as np, nibabel as nib
from skimage.draw import polygon
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"]
# per case: px per voxel, panel x offsets, panel y offsets, slices, split (first voxel of the head along A), polygons
C = json.load(open(W + "/calib/outlines.json"))


def outline(c, shape):
    d = C[c]
    nx, ny, nz = shape
    sl = {}
    for i, polys in d["poly"].items():
        k = d["slices"].index(int(i))
        ox, oy = d["x"][k % 4], d["y"][k // 4]
        m = np.zeros((ny * 4, nz * 4), bool)
        for p in polys:
            p = np.array(p, float)
            a = (p[:, 0] - ox) / d["s"]
            r = (p[:, 1] - oy) / d["s"]
            s = nz - r
            rr, cc = polygon(a * 4, s * 4, m.shape)
            m[rr, cc] = True
        sl[int(i)] = m.reshape(ny, 4, nz, 4).mean((1, 3))
    sd = {i: (lambda b: ndi.distance_transform_edt(b) - ndi.distance_transform_edt(~b))(f >= 0.5) for i, f in sl.items()}
    out = np.full(shape, -9.0, np.float32)
    ks = sorted(sd)
    for x in range(nx):
        lo = [k for k in ks if k <= x]
        hi = [k for k in ks if k >= x]
        if lo and hi:
            a, b = lo[-1], hi[0]
            t = 0 if a == b else (x - a) / (b - a)
            out[x] = (1 - t) * sd[a] + t * sd[b]
        elif lo and x - lo[-1] == 1:
            out[x] = sd[lo[-1]] - 1.5
        elif hi and hi[0] - x == 1:
            out[x] = sd[hi[0]] - 1.5
    return out


def fit(v, sd, w=0.35, reach=1.6):
    """Move the boundary by up to `reach` voxels to where the intensity leaves the hippocampus's own range."""
    core = sd > 1
    g = ndi.gaussian_filter(v, 0.5)
    m = np.median(g[core])
    s = 1.4826 * np.median(abs(g[core] - m)) + 1e-6
    near = ndi.binary_dilation(sd > 0, iterations=5)
    wm = np.percentile(v[near], 92)
    csf = np.percentile(v[near], 2)
    hi = m + 0.45 * (wm - m)
    lo = m - 0.5 * (m - csf)
    like = np.minimum((hi - g) / (hi - m), (g - lo) / (m - lo)).clip(-1, 1)
    p = ndi.gaussian_filter(np.clip(sd / reach, -1, 1) + like * (1 - w) * np.exp(-((sd / 2) ** 2)) * 1.2, 0.6)
    q = (p > 0) & (sd > -reach)
    l, n = ndi.label(q)
    if n > 1:
        z = ndi.sum(q, l, range(1, n + 1))
        q = np.isin(l, [i + 1 for i in range(n) if z[i] >= 25])
    return ndi.binary_fill_holes(q), dict(gm=float(m), lo=float(lo), hi=float(hi))


if __name__ == "__main__":
    tag = sys.argv[1]
    for c in sys.argv[2:]:
        im = nib.load(f"{W}/calib/img/hippocampus_{c}.nii.gz")
        v = np.asarray(im.dataobj).astype(np.float32)
        sd = outline(c, v.shape)
        q, info = fit(v, sd)
        lab = np.zeros(v.shape, np.uint8)
        sp = C[c]["split"]
        lab[q] = 2
        lab[:, sp:][q[:, sp:]] = 1
        nib.save(nib.Nifti1Image(lab, im.affine), f"{W}/calib/cand/{c}_{tag}.nii.gz")
        o = (sd > 0).astype(np.uint8)
        nib.save(nib.Nifti1Image(o, im.affine), f"{W}/calib/cand/{c}_outline_{tag}.nii.gz")
        print(c, "outline mm3", int(o.sum()), "fitted", int(q.sum()), "head", int((lab == 1).sum()), info)
        from hippocampus_views import show

        show(c, "sag", C[c]["slices"], f"{W}/renders/calib/{c}_sag_{tag}.png", lab)
        show(c, "cor", np.linspace(6, v.shape[1] - 6, 12).astype(int), f"{W}/renders/calib/{c}_cor_{tag}.png", lab)
