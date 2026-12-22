"""EXC022 lies in a gray medium. Find the pial surface by watershed first, then the same three-way reading."""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from layers_views import *
import layers_fit_drift as S

v, j, z = load("EXC022")
G = lambda x, um: ndi.gaussian_filter(x.astype(np.float32), um / z)
g = G(v, 120)
air = G(v, 250) < 17.5
l, n = ndi.label(air)
c = np.bincount(l.ravel())
c[0] = 0
air = l == c.argmax()
grad = ndi.gaussian_gradient_magnitude(G(v, 60), 180 / z)
da = ndi.distance_transform_edt(~air) * z
mk = np.zeros(v.shape, np.int32)
med = (~air) & (da < 900) & (da > 250) & (abs(g - 22.5) < 2.5)
mk[med] = 1
mk[air] = 1
br = (g > 27) & (da > 3500)
wm = (g < 20.5) & (da > 6500) & (ndi.uniform_filter((g < 20.5).astype(np.float32), int(1500 / z)) > 0.95)
mk[br] = 2
mk[wm] = 2
bub = G(v, 80) < 16.5
w = watershed(grad, mk, mask=np.ones(v.shape, bool))
T = (w == 2) & ~bub
T = ndi.binary_opening(T, iterations=2)
T = np.stack([ndi.binary_fill_holes(t) for t in T])
np.save(W + "/calib26/EXC022_T.npy", T)
u = np.where(T, np.maximum(v, 14), 5.0)  # everything outside the brain becomes 'air' for the common routine
import json

o = S.load
S.load = lambda s: (u, j, z)
q, r = S.seg("EXC022", air=10, rim=700, wm0=19, gm0=28, split=0.8, mult=True)
S.load = o
np.save(W + "/calib26/EXC022_r4.npy", q)
show("EXC022", [5, 25, 45, 65, 85, 95], W + "/renders/c26/EXC022_r4.png", q)
