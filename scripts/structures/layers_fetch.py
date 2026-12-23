"""Crop a source volume to the box of its hand-made labels. The labels go to sealed/ unopened: only their box is used and printed.

layers_fetch.py SPECIMEN SOURCE [--development]: with the option, one of the four development donors of configs/heldout.yaml, and no other."""

import os, sys, gzip, pickle, requests, numpy as np, nibabel as nib, json, hashlib

s, src = sys.argv[1:3]
development = sys.argv[3:] == ["--development"]
W = os.environ["ANYZOOM_LABELS"]
A = pickle.load(open(W + "/data/assets26.pkl", "rb"))
base = "derivatives/"

from anyzoom.heldout import HeldOut

HELDOUT = HeldOut.load()
if development:
    for part in ("Labels", "EPIC"):
        HELDOUT.for_development("000026", f"{base}{part}/sub-{s}/x")
elif (entry := HELDOUT.find("000026", f"{base}Labels/sub-{s}/x")) or (entry := HELDOUT.find("000026", f"{base}EPIC/sub-{s}/x")):
    raise SystemExit(f"{s} is held out ({entry.id}: {entry.reason})")
if s == "KC001":
    raise SystemExit("KC001 is kept for the light-sheet alignment")
from concurrent.futures import ThreadPoolExecutor


def get(p, out):
    u, n, _ = A[p]
    C = 1 << 25
    f = open(out, "wb")
    f.truncate(n)
    f.close()
    import os

    if os.path.exists(out) and os.path.getsize(out) == n and out.startswith("/tmp"):
        return "kept"

    def one(o):
        for t in range(6):
            try:
                r = requests.get(u, headers={"Range": f"bytes={o}-{min(o + C, n) - 1}"}, timeout=(20, 240))
                r.raise_for_status()
                break
            except Exception as e:
                if t == 5:
                    raise
        fd = os.open(out, os.O_WRONLY)
        os.pwrite(fd, r.content, o)
        os.close(fd)

    with ThreadPoolExecutor(32) as ex:
        list(ex.map(one, range(0, n, C)))
    h = hashlib.sha256()
    with open(out, "rb") as g:
        while c := g.read(1 << 24):
            h.update(c)
    return h.hexdigest()


lp = f"{base}Labels/sub-{s}/ses-MRI/anat/sub-{s}_ses-MRI_space-EPIC_label-infrasupra_dseg.nii.gz"
lt = f"{W}/calib26/sealed/{s}_full.nii.gz"
sp = f"{base}EPIC/sub-{s}/ses-MRI/anat/{src}"
st = f"{W}/src26/{s}.nii.gz"
for path in (lp, sp):  # the very files, before either is fetched
    if development:
        HELDOUT.for_development("000026", path)
    elif entry := HELDOUT.find("000026", path):
        raise SystemExit(f"{s} is held out ({entry.id}: {entry.reason})")
meta = {"subject": s, "label": lp, "label_sha256": get(lp, lt), "source": sp}
L = nib.load(lt)
a = np.asarray(L.dataobj).squeeze()
nz = np.array(np.nonzero(a))
lo, hi = nz.min(1), nz.max(1) + 1
meta["source_sha256"] = hashlib.sha256(open(st, "rb").read()).hexdigest()
S = nib.load(st)
z = S.header.get_zooms()[:3]
print(
    s,
    "label shape",
    a.shape,
    "source",
    S.shape,
    z,
    "box",
    lo,
    hi,
    "affine equal",
    np.allclose(L.affine, S.affine, atol=1e-3),
    nib.aff2axcodes(S.affine),
    S.get_data_dtype(),
    flush=True,
)
v = np.asanyarray(S.dataobj)
v = v.reshape(v.shape[:3])
if a.shape != v.shape or not np.allclose(L.affine, S.affine, atol=1e-3):
    M = np.linalg.inv(S.affine) @ L.affine
    off = M[:3, 3]
    print("M", np.round(M, 3).tolist(), flush=True)
    assert np.allclose(M[:3, :3], np.eye(3), atol=2e-2), "label grid is rotated against the source"
    o = np.round(off).astype(int)
    meta["label_offset_residual"] = (off - o).tolist()
    full = np.zeros(v.shape, np.int16)
    full[tuple(slice(i, i + n) for i, n in zip(o, a.shape))] = a
    a = full
    lo, hi = lo + o, hi + o
m = [int(round(4 / x)) for x in z]
l = np.maximum(lo - m, 0)
h = np.minimum(hi + m, v.shape)
sl = tuple(slice(i, j) for i, j in zip(l, h))
T = S.affine.copy()
T[:3, 3] = (S.affine @ np.r_[l, 1])[:3]
nib.save(nib.Nifti1Image(v[sl].astype(np.float32), T), f"{W}/calib26/img/{s}.nii.gz")
nib.save(nib.Nifti1Image(a[sl].astype(np.int16), T), f"{W}/calib26/sealed/{s}.nii.gz")
k = [n // 4 * 4 for n in v.shape]
c = v[: k[0], : k[1], : k[2]].astype(np.float32).reshape(k[0] // 4, 4, k[1] // 4, 4, k[2] // 4, 4).mean((1, 3, 5))
nib.save(nib.Nifti1Image(c, S.affine @ np.diag([4, 4, 4, 1])), f"{W}/calib26/img/{s}_whole4.nii.gz")
meta.update(crop_lo=l.tolist(), crop_hi=h.tolist(), box_lo=lo.tolist(), box_hi=hi.tolist(), voxel_mm=[float(x) for x in z])
json.dump(meta, open(f"{W}/calib26/{s}.json", "w"), indent=1)
print("done")
