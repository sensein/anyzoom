"""Gray and white matter in the MRI of MITU01 by the program that was scored against people's borders in other brains (brain_fit.py).
The image only: the labels that exist for this brain (KC001) are not opened."""

import sys
import numpy as np, json
from scipy import ndimage as ndi
from brain_fit import fit
from contrast_base import VOL, AFF, INV

K = 2
v = np.asarray(VOL, np.float32)
s = [n // K * K for n in v.shape]
v = v[: s[0], : s[1], : s[2]].reshape(s[0] // K, K, s[1] // K, K, s[2] // K, K).mean((1, 3, 5))
z = 120.0 * K
print(v.shape, np.percentile(v, [1, 25, 50, 75, 90, 99]).round(1), flush=True)
b = np.percentile(v[v > 5], 20)
T = v > b + 4
inn = ndi.distance_transform_edt(T) * z > 4000
w0 = np.median(v[inn])
rim = T & (ndi.distance_transform_edt(T) * z > 500) & (ndi.distance_transform_edt(T) * z < 1500)
g0 = np.median(v[rim])
print("floor", b, "inside", w0, "rim", g0, flush=True)
x = np.maximum(v - b + 2, 0.5)
q, t, T, d = fit(x, z, 5.5, 8.0, 16.0, smooth=200.0, drift=(10000.0, 5000.0))
print(np.bincount(q.ravel()) * (z / 1000) ** 3 / 1000, "mL", flush=True)
np.savez("redo/mri_gw.npz", q=q.astype(np.uint8), t=np.clip(t, -3, 4).astype(np.float16), T=T, K=K, b=b)
from anyzoom.structures.view import *

ps = []
for i in (100, 220, 340, 460, 580, 700):
    if i < v.shape[0]:
        ps.append(
            panel(
                x[i],
                (1, 1),
                Display(*np.percentile(x[i][T[i]], [1, 99])) if T[i].any() else Display(0, 30),
                f"MRI {i}",
                q[i].astype(int),
                620,
            )
        )
sheet(ps, 3).save("redo/mri_gw.png")
