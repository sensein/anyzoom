import sys, json, itertools, numpy as np, nibabel as nib
from scipy import ndimage as ndi
from hippocampus_fit import *
from hippocampus_views import show

for c in ["008", "188", "242", "331", "368"]:
    im = nib.load(f"{W}/calib/img/hippocampus_{c}.nii.gz")
    v = np.asarray(im.dataobj).astype(np.float32)
    sd = ndi.gaussian_filter(outline(c, v.shape), (1.3, 0.8, 0.8))
    g = ndi.gaussian_filter(v, 0.5)
    core = sd > 1.5
    m = np.median(g[core])
    near = ndi.binary_dilation(sd > 0, iterations=5)
    wm = np.percentile(v[near], 92)
    csf = np.percentile(v[near], 2)
    like = np.where(g > m, 1 - (g - m) / (0.5 * (wm - m)), 1 - (m - g) / (0.6 * (m - csf))).clip(-1, 1)
    best = max(
        ((like * (ndi.shift(sd, s, order=1, mode="nearest") > 0)).sum(), s)
        for s in itertools.product((0,), (-1.5, -1, -0.5, 0, 0.5, 1, 1.5), (-1.5, -1, -0.5, 0, 0.5, 1, 1.5))
    )
    s = best[1]
    sd2 = ndi.shift(sd, s, order=1, mode="nearest")
    q, info = fit(v, sd2, w=0.1, reach=1.6)
    lab = np.zeros(v.shape, np.uint8)
    sp = C[c]["split"]
    lab[q] = 2
    lab[:, sp:][q[:, sp:]] = 1
    nib.save(nib.Nifti1Image(lab, im.affine), f"{W}/calib/cand/{c}_r3.nii.gz")
    print(c, "shift", s, "score", (like * (sd > 0)).sum(), "->", best[0], int(q.sum()), "head", int((lab == 1).sum()))
    show(c, "sag", C[c]["slices"][1:9], f"{W}/renders/calib/{c}_sag_r3.png", lab)
    show(c, "cor", np.linspace(6, v.shape[1] - 6, 12).astype(int), f"{W}/renders/calib/{c}_cor_r3.png", lab)
