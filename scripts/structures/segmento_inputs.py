import os
import numpy as np, nibabel as nib, json, sys

sys.path.insert(0, "data")
from hipct_read import level, vox

W = os.environ["ANYZOOM_LABELS"] + "/"


def save(a, mm, f, flip=False):
    nib.save(nib.Nifti1Image(a, np.diag([*mm, 1])), W + "tools/in/" + f)


import os

os.makedirs(W + "tools/in", exist_ok=True)
# VesSynth: dark vessels
a = level("zoom1", 3)[340:640, 300:700, 300:700].astype(np.float32)
save(a, (0.019,) * 3, "ves_zoom1_L3.nii.gz")
a = level("stn", 2)[700:1000, 500:900, 650:1050].astype(np.float32)
save(a, (0.0315,) * 3, "ves_stn_L2.nii.gz")
a = np.load(W + "data/S01_L1.npy", mmap_mode="r")[60:260, 80:480, 280 : 380 + 100].astype(np.float32)
save(a, (0.1,) * 3, "ves_S01_L1.nii.gz")
# Segmento on the brainstem: left half with my labels as context, right half mirrored as target
v = np.load(W + "data/S01_L2.npy").astype(np.float32)
L = np.load(W + "mri/cand_b.npy")
R = json.load(open(W + "mri/rec_b.json"))
mid = 142
pairs = [n[:-2] for n in R if n.endswith("_L")]
A = v[:, mid - 128 : mid, :]
B = v[:, mid : mid + 128, :][:, ::-1, :]
la = np.zeros(A.shape, np.int16)
lb = la.copy()
for k, n in enumerate(pairs, 1):
    la[L[:, mid - 128 : mid, :] == R[n + "_L"]["value"]] = k
    lb[L[:, mid : mid + 128, :][:, ::-1, :] == R[n + "_R"]["value"]] = k
for nm, sl in (("mid", slice(100, 228)), ("med", slice(300, 428))):
    for t, x in (("ctxi", A), ("tgti", B), ("ctxl", la), ("tgtl", lb)):
        save(x[20:180, :, sl].copy(), (0.2,) * 3, f"bs_{nm}_{t}.nii.gz")
json.dump(pairs, open(W + "tools/in/bs_names.json", "w"))
