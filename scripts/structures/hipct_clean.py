"""Clean the HiP-CT hemisphere labels: fluid, thin shells on cut or callosal surfaces, cerebellum, brainstem and deep nuclei are unknown."""

import os
import numpy as np
from scipy import ndimage as ndi
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/"
v = np.load(W + "data/hip_hemi_4.npy").astype(np.float32)
q = np.load(W + "hiplab/hemi_4.npy")
z = 0.2517
E = ndi.distance_transform_edt
grow = lambda m, r: E(~m) <= r
shrink = lambda m, r: E(m) > r
opened = lambda m, r: grow(shrink(m, r), r)
g = ndi.gaussian_filter(v, 1)
F = opened((g > 27950) & (g < 28290) & (q == 2), 4)
l, n = ndi.label(F)
c = np.bincount(l.ravel())
c[0] = 0
S = np.isin(l, np.flatnonzero(c > 1500))
low = (g < 28340) & (q > 0)
vent = grow(S, 9) & low
k, _ = ndi.label(vent)
vent = np.isin(k, np.unique(k[S])[1:] if (k[S] == 0).any() else np.unique(k[S]))
vent = ~grow(~grow(vent, 6), 6)
vent = np.stack([ndi.binary_fill_holes(a) for a in vent])
vent = grow(vent, 3)
print("ventricle and fluid mL", (vent & (q > 0)).sum() * z**3 / 1000)
zz, yy, xx = np.ogrid[: q.shape[0], : q.shape[1], : q.shape[2]]
deep = (((zz - 285) / 80) ** 2 + ((yy - 170) / 82) ** 2 + ((xx - 300) / 118) ** 2 < 1) | (
    ((zz - 235) / 34) ** 2 + ((yy - 255) / 50) ** 2 + ((xx - 300) / 55) ** 2 < 1
)
stem = (zz < 250) & (yy < 235) & (xx > 225) & (xx < 405)  # brainstem, peduncle and uncus seen in planes 216 to 250
r = np.where(np.broadcast_to(deep | stem | (zz < 215), q.shape) | vent, 0, q)
# the back of the atrium: fluid as bright as the outer cortex, beside the hippocampal tail and the calcar avis
atr = (zz >= 235) & (zz <= 325) & (yy >= 110) & (yy <= 250) & (xx >= 385) & (xx <= 505)
r[np.broadcast_to(atr, r.shape) & (r == 2)] = 0
# cortex is at least 1.8 mm thick, so a thinner layer of 'cortex' is partial volume on a cut face, the callosum or a ventricle wall
thick = grow(shrink(q == 2, 2.9), 4.9)
thin = (r == 2) & ~thick
r[thin] = 0
print("thin shells removed mL", thin.sum() * z**3 / 1000)
for k in (1, 2):
    p, _ = ndi.label(r == k)
    m = np.bincount(p.ravel())
    r[(p > 0) & (m[p] < 3000)] = 0
np.save(W + "hiplab/hemi_4_clean.npy", r)
print({k: round((r == k).sum() * z**3 / 1000, 1) for k in (1, 2)})
P = {0: range(218, 470, 18), 1: range(40, 400, 26), 2: range(60, 640, 40)}
for ax, ii in P.items():
    O = []
    for i in ii:
        a, b = np.take(v, i, ax), np.take(r, i, ax)
        if (b > 0).sum() < 800:
            continue
        t = np.argwhere(a > 28000)
        O.append(panel(a, (252, 252), Display(27800, 29700), f"axis {ax} plane {i}", b, 330, ticks=False))
    sheet(O, 4).save(W + f"renders/hip/chk{ax}.png")
