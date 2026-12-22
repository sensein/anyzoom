import os
import sys, json, numpy as np, nibabel as nib

sys.path.insert(0, "calib26")
from layers_reference import ref

W = os.environ["ANYZOOM_LABELS"] + "/"


def save(a, mm, f):
    a = a.astype(np.int16) if a.dtype.kind == "i" else a
    nib.save(nib.Nifti1Image(a, np.diag([*mm, 1])), W + "tools/in/" + f)


for s in ("I64", "EXC022", "I55", "I63"):
    v = np.asarray(nib.load(W + f"calib26/img/{s}.nii.gz").dataobj).astype(np.float32)
    j = json.load(open(W + f"calib26/{s}.json"))
    lo = np.array(j["box_lo"]) - j["crop_lo"]
    hi = np.array(j["box_hi"]) - j["crop_lo"]
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    mm = j["voxel_mm"]
    save(v[sl], mm, f"c26_{s}_i.nii.gz")
    if s in ("I64", "EXC022"):
        r, _ = ref(s)
        r = r[sl].astype(np.int16)
        t = v[sl]
        air = t < (15.5 if s == "I64" else 17.5)
        r = np.where(r > 0, r, np.where(air, 0, -1))
        save(r, mm, f"c26_{s}_l.nii.gz")
h = np.load(W + "data/hip_hemi_5.npy").astype(np.float32)
q = np.load(W + "hiplab/hemi_4.npy")
n = [x // 2 * 2 for x in q.shape]
q = q[: n[0] : 2, : n[1] : 2, : n[2] : 2]
h = h[: q.shape[0], : q.shape[1], : q.shape[2]]
b = (slice(100, 250), slice(8, 190), slice(15, 330))
u = q.astype(np.int16)[b]
hh = np.clip(h[b], 27300, 30200)
save(hh, (0.503,) * 3, "hip_ctx_i.nii.gz")
zz, yy, xx = np.ogrid[100:250, 8:190, 15:330]
deep = ((zz - 142) / 40) ** 2 + ((yy - 85) / 41) ** 2 + ((xx - 150) / 59) ** 2 < 1
u = np.where(np.broadcast_to(deep, u.shape), -1, u).astype(np.int16)
u[:8] = np.where(u[:8] > 0, -1, u[:8])
save(u, (0.503,) * 3, "hip_ctx_l.nii.gz")
s = np.load(W + "data/hip_slab_3.npy").astype(np.float32)
s = s[::2, ::2, ::2]
save(np.clip(s, 22300, 25200), (0.3777,) * 3, "hip_slab_i.nii.gz")
save(np.load(W + "hiplab/slab_3.npy")[::2, ::2, ::2].astype(np.int16), (0.3777,) * 3, "hip_slab_l.nii.gz")
# MRI brain as context for HiP-CT: same class values (1 white, 2 cortex), one hemisphere
v = np.load(W + "exv/v500.npy")
a = np.load(W + "exv/armA.npy").astype(np.int16)
a = np.where(a > 2, -1, a)
m = v.shape[2] // 2
save(v[:, :, :m].copy(), (0.5,) * 3, "mri_ctx_i.nii.gz")
save(a[:, :, :m].copy(), (0.5,) * 3, "mri_ctx_l.nii.gz")
