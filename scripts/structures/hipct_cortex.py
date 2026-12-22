"""HiP-CT: tissue, gray matter (2) and white matter (1) from intensities I read off the images."""

import os
import numpy as np
from scipy import ndimage as ndi
from anyzoom.structures.classes import *

W = os.environ["ANYZOOM_LABELS"] + "/"


def run(n, z, med, gm, wm, smooth, ring=None):
    v = np.load(f"{W}data/hip_{n}.npy").astype(np.float32)
    T = (ndi.gaussian_filter(np.minimum(v, 2 * wm - gm), 1) > (med + gm) / 2) & (v > 0)
    if ring is not None:
        T &= ring(v.shape)
    T = largest_parts(ndi.binary_opening(T))
    q, t = two_classes(v, T, wm, gm, z, smooth, drift_um=6000, rounds=5)
    return q


def tube(s):
    zz, yy = np.ogrid[: s[0], : s[1]]
    return np.broadcast_to((((zz - 272) ** 2 + (yy - 228) ** 2) < 258**2)[..., None], s)


q = run("hemi_4", 251.7, 27500, 28500, 29300, 300, ring=tube)
np.save(W + "hiplab/hemi_4.npy", q)
print("hemi", np.bincount(q.ravel()) * 0.2517**3 / 1000, "mL", flush=True)
q = run("slab_3", 188.9, 22450, 23750, 24450, 350)
np.save(W + "hiplab/slab_3.npy", q)
print("slab", np.bincount(q.ravel()) * 0.1889**3 / 1000, "mL")
