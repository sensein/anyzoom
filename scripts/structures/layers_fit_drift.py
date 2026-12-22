"""Three-way reading of a cortex block: white matter (3), infragranular (1), supragranular (2). Values are mine, not the reference's."""

import sys, json, numpy as np, nibabel as nib
from scipy import ndimage as ndi
from layers_views import load, show, W

G = lambda x, um, z: ndi.gaussian_filter(x.astype(np.float32), um / z)


def local(v, m, um, z):
    w = G(m, um, z)
    return G(np.where(m, v, 0), um, z) / np.maximum(w, 1e-4), w


def seg(s, air, wm0, gm0, split=0.62, gw=0.33, sm=150, rim=350, it=4, mult=False):
    """air: tissue threshold. wm0, gm0: white-matter and outer-gray intensities I read off the picture; they start a local fit."""
    v, j, z = load(s)
    g = G(v, sm, z)
    T = G(v, 80, z) > air
    l, n = ndi.label(T)
    c = np.bincount(l.ravel())
    c[0] = 0
    T = np.isin(l, np.where(c > 2e4)[0])
    da = ndi.distance_transform_edt(T) * z
    wmf = np.full(v.shape, wm0, np.float32)
    gmf = np.full(v.shape, gm0, np.float32)
    far = da > 500
    if mult:
        a, wa = local(g, T & far & (g < wm0 * 1.1), 4000, z)
        wmf = np.where(wa > 0.02, a, wmf)
        gmf = wmf * gm0 / wm0
    for _ in range(it):
        r = (g - wmf) / (gmf - wmf)
        w = T & far & (r < 0.2)
        o = T & (da > 200) & (r > 0.75) & (r < 1.6)
        a, wa = local(g, w, 5000, z)
        b, wb = local(g, o, 5000, z)
        wmf = np.where(wa > 0.005, a, wmf)
        gmf = np.where(wb > 0.005, b, wmf * gm0 / wm0 if mult else gmf)
        gmf = np.maximum(gmf, wmf * 1.12)
    r = (g - wmf) / (gmf - wmf)
    r = np.where(T, r, 0)
    lab = np.zeros(v.shape, np.uint8)
    lab[T] = 3
    lab[T & (r > gw)] = 1
    lab[T & (r > split)] = 2
    # rim: partial volume with air lowers the value of the outermost voxels
    near = T & (da < rim)
    idx = ndi.distance_transform_edt(~(T & (da >= rim) & (lab > 0)), return_distances=False, return_indices=True)
    lab[near] = np.maximum(lab[tuple(idx)], 2)[near]
    lab[near & (lab == 3)] = 2
    # smooth decision: majority of a Gaussian vote
    p = np.stack([G(lab == k, 200, z) for k in (1, 2, 3)])
    q = p.argmax(0) + 1
    q[~T] = 0
    for k, mm3 in ((3, 20), (2, 5), (1, 5)):  # islands go to what surrounds them
        l, n = ndi.label(q == k)
        c = np.bincount(l.ravel()) * (z / 1000) ** 3
        bad = np.isin(l, np.where(c < mm3)[0]) & (l > 0)
        if bad.any():
            i = ndi.distance_transform_edt(bad | (q == 0), return_distances=False, return_indices=True)
            q[bad] = q[tuple(i)][bad]
    return q.astype(np.uint8), r


if __name__ == "__main__":
    P = json.load(open(W + "/calib26/params.json"))
    tag = sys.argv[1]
    for s in sys.argv[2:]:
        q, r = seg(s, **P[s])
        np.save(f"{W}/calib26/{s}_{tag}.npy", q)
        show(s, [5, 25, 45, 65, 85, 95], f"{W}/renders/c26/{s}_{tag}.png", q)
        print(s, [int((q == k).sum()) for k in range(4)])
