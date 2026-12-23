"""The MRI of sub-MITU01 (image only) made ready for SynthSeg: coil gradient taken out, 0.48 mm, joined with its mirror image, because
SynthSeg expects a whole brain. Then: mri_synthseg --i mirrored.nii.gz --o mirrored_seg.nii.gz --parc --robust.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""

import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from contrast_base import VOL, AFF
from anyzoom.structures.classes import slow_mean

K = 4
v = np.asarray(VOL, np.float32)
s = [n // K * K for n in v.shape]
v = v[: s[0], : s[1], : s[2]].reshape(s[0] // K, K, s[1] // K, K, s[2] // K, K).mean((1, 3, 5))
A = AFF.copy()
A[:3, :3] *= K
A[:3, 3] += AFF[:3, :3] @ np.full(3, (K - 1) / 2)
x = np.maximum(v - 15.7, 0)
T = ndi.binary_opening(x > 3.0, iterations=1)
l, _ = ndi.label(T)
c = np.bincount(l.ravel())
c[0] = 0
T = l == c.argmax()
T = ndi.binary_closing(T, iterations=2)
g = slow_mean(x, T, 12 / 0.48, float(np.median(x[T])))
y = np.where(T, np.clip(x / np.maximum(g, 1), 0, 3) * 80, 0).astype(np.float32)
im = nib.as_closest_canonical(nib.Nifti1Image(y, A))
y = np.asarray(im.dataobj)
A = im.affine
print(y.shape, A.round(2).tolist())
nib.save(im, "agent/fs/single.nii.gz")
# the medial side is the one with the ventricle and callosum: the wall where most columns start at the same x
occ = y > 5
lo = np.array([np.argmax(occ, axis=0)[occ.any(0)]]).ravel()
hi = y.shape[0] - 1 - np.array([np.argmax(occ[::-1], axis=0)[occ.any(0)]]).ravel()
print("spread of the low side", np.percentile(lo, [2, 10, 25, 50]), "high side", np.percentile(hi, [50, 75, 90, 98]))
m = int(np.percentile(lo, 3))
h = y[m:]
w = np.concatenate([h[::-1], h], 0)
B = A.copy()
B[:3, 3] = A[:3, 3] + A[:3, :3] @ np.array([m - len(h), 0, 0])
nib.save(nib.Nifti1Image(w, B), "agent/fs/mirrored.nii.gz")
print("medial index", m, w.shape)
np.save("agent/fs/medial.npy", m)
