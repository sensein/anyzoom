import os
import sys, glob, numpy as np, nibabel as nib
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"]


def show(case, plane, idx, out, mask=None, cols=4, h=330, p=(1, 99.5), g=1.0):
    im = nib.load(f"{W}/calib/img/hippocampus_{case}.nii.gz")
    v = np.asarray(im.dataobj).astype(np.float32)
    s = [1000 * z for z in im.header.get_zooms()[:3]]
    d = percentile_display(v, p, g)
    m = mask
    ax = {"sag": 0, "cor": 1, "axi": 2}[plane]
    o = [a for a in range(3) if a != ax]
    ps = []
    for i in idx:
        f = lambda q: np.take(q, i, ax).T[::-1]
        pl = f(v)
        ps.append(panel(pl, (s[o[1]], s[o[0]]), d, f"{case} {plane} {i}", f(m) if m is not None else None, h, origin=(0, 0)))
    sheet(ps, cols).save(out)


if __name__ == "__main__":
    for f in sorted(glob.glob(f"{W}/calib/img/*")):
        i = nib.load(f)
        v = np.asarray(i.dataobj)
        print(f[-10:-7], v.shape, i.header.get_zooms(), nib.aff2axcodes(i.affine), v.min(), v.max(), v.dtype)
        c = f[-10:-7]
        show(c, "sag", np.linspace(6, v.shape[0] - 7, 12).astype(int), f"{W}/renders/calib/{c}_sag.png")
        show(c, "cor", np.linspace(6, v.shape[1] - 6, 12).astype(int), f"{W}/renders/calib/{c}_cor.png")
