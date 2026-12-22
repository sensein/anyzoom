"""Whole ex vivo brain at 500 um: cortex and white matter from a local two-class fit; deep nuclei and ventricles from SynthSeg."""

import os
import numpy as np
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"] + "/"
v = np.load(W + "exv/v500.npy")
s = np.load(W + "exv/synthseg_g.npy")
z = 500.0
G = lambda x, um: ndi.gaussian_filter(x.astype(np.float32), um / z)
g = G(v, 250)
T = G(v, 350) > 9.5
l, n = ndi.label(T)
c = np.bincount(l.ravel())
c[0] = 0
T = l == c.argmax()
cer = np.isin(s, [1, 2]) & T
# start from SynthSeg's own classes well inside, then alternate
da = ndi.distance_transform_edt(T) * z
wm = (s == 1) & (ndi.distance_transform_edt(s == 1) * z > 1500)
gm = (s == 2) & (da > 800) & (da < 2000)


def loc(m, um):
    w = G(m, um)
    return G(np.where(m, g, 0), um) / np.maximum(w, 1e-4), w


for i in range(6):
    a, wa = loc(wm, 7000)
    b, wb = loc(gm, 7000)
    r = (g - a) / np.maximum(b - a, 1.5)
    ok = cer & (da > 600)
    wm = ok & (r < 0.3)
    gm = ok & (r > 0.6) & (r < 1.8)
out = np.zeros(v.shape, np.uint8)
out[T] = 0
out[cer] = 2
out[cer & (r < 0.5) & (da > 900)] = 1
p = np.stack([G(out == k, 400) for k in (1, 2)])
q = np.where(cer, p.argmax(0) + 1, 0).astype(np.uint8)
l, n = ndi.label(q == 1)
c = np.bincount(l.ravel())
q[(l > 0) & (c[l] < 200)] = 2
l, n = ndi.label(q == 2)
c = np.bincount(l.ravel())
q[(l > 0) & (c[l] < 5000)] = 1
dp = np.isin(s, range(3, 13)) & (T | (s == 3))
q[dp] = s[dp]
np.save(W + "exv/armA.npy", q)
d = lambda k: 2 * ((q == k) & (s == k)).sum() / ((q == k).sum() + (s == k).sum())
print(
    "agreement with SynthSeg (Dice) wm %.3f cortex %.3f" % (d(1), d(2)),
    "mL",
    (q == 1).sum() * 0.125e-3,
    (q == 2).sum() * 0.125e-3,
)
