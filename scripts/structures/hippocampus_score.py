import tarfile, numpy as np, nibabel as nib, io, gzip
from scipy import ndimage as ndi

t = tarfile.open("t4.tar")
rows = {}


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def surf(a, b):
    e = lambda m: m & ~ndi.binary_erosion(m)
    da = ndi.distance_transform_edt(~e(b))[e(a)]
    db = ndi.distance_transform_edt(~e(a))[e(b)]
    return np.r_[da, db].mean()


for c in ("008", "188", "242", "331", "368"):
    g = (
        nib.Nifti1Image.from_bytes(gzip.decompress(t.extractfile(f"Task04_Hippocampus/labelsTr/hippocampus_{c}.nii.gz").read()))
        .get_fdata()
        .astype(int)
    )
    for tag in ("outline_r1", "r1", "r2", "r3", "final"):
        f = f"final/{c}.nii.gz" if tag == "final" else f"cand/{c}_{tag}.nii.gz"
        try:
            p = nib.load(f).get_fdata().astype(int)
        except FileNotFoundError:
            continue
        r = (dice(p > 0, g > 0), dice(p == 1, g == 1), dice(p == 2, g == 2), surf(p > 0, g > 0), (p > 0).sum() / (g > 0).sum())
        rows.setdefault(tag, []).append(r)
        if tag == "final":
            y = lambda m: (np.where(m.any((0, 2)))[0].min(), np.where(m.any((0, 2)))[0].max())
            print(c, np.round(r, 3), "head y mine", y(p == 1), "ref", y(g == 1), "post ref", y(g == 2))
for k, v in rows.items():
    m = np.array(v)
    print(
        k,
        "whole %.3f ant %.3f post %.3f mean-sub %.3f assd %.2f vol %.2f"
        % (*m[:, :3].mean(0), m[:, 1:3].mean(), m[:, 3].mean(), m[:, 4].mean()),
    )
