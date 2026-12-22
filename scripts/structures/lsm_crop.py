import os
import sys, numpy as np

from lsm_open import *


def crop(sub, n, st, tag, c5, run=0, levels=((3, 12000, 1), (2, 6000, 4), (1, 2600, 8), (0, 1000, 24))):
    """c5: centre (z,y,x) in level-5 voxels of the slab; one crop per level: (level, field of view um, planes)."""
    im = slab(sub, n, st, run)
    lv = im.pyramid.levels
    c = [(a + 0.5) * b for a, b in zip(c5, lv[5].voxel_um)]
    for l, fov, nz in levels:
        v = lv[l].voxel_um
        s = im.shape(l)
        i = [int(a / b) for a, b in zip(c, v)]
        h = [int(fov / 2 / v[1]), int(fov / 2 / v[2])]
        lo = [max(i[0] - nz // 2, 0), max(i[1] - h[0], 0), max(i[2] - h[1], 0)]
        hi = [min(lo[0] + nz, s[0]), min(i[1] + h[0], s[1]), min(i[2] + h[1], s[2])]
        a = im.read(l, lo, hi)
        seams = im.group.seams(l, lo, hi)
        np.savez(f"{W}lsm/{tag}_{st}_L{l}.npz", v=a, vox=v, lo=lo, path=im.asset.path, seams=np.array(seams))
        print(tag, st, l, a.shape, "lo", lo, "seams y", seams, np.percentile(a, [0, 1, 50, 99, 100]), flush=True)


if __name__ == "__main__":
    for st in ("YO", "NN", "LEC"):
        crop("MITU01", "127", st, "m127a", (32, 232, 95))
