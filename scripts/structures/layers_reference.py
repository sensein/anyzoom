"""Score frozen masks. Reference values are read from the label file's own content: which value is infra and which supra is decided by depth."""

import os
import sys, json, numpy as np, nibabel as nib
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"]


def ref(s):
    r = np.asarray(nib.load(f"{W}/calib26/sealed/{s}.nii.gz").dataobj).astype(int)
    j = json.load(open(f"{W}/calib26/{s}.json"))
    return r, j


def score(s, q, verbose=True):
    r, j = ref(s)
    z = j["voxel_mm"][0]
    vals = [int(x) for x in np.unique(r) if x]
    vol = {k: round(float((r == k).sum() * z**3)) for k in vals}
    # what do I call the reference values? cross table inside the labelled voxels
    tab = {k: [round(float(((r == k) & (q == c)).sum() / (r == k).sum()), 3) for c in range(4)] for k in vals}
    return r, j, z, vals, vol, tab


def metrics(q, r, a, b, z, sl=None):
    """a, b: reference values of infra- and supragranular cortex. Region: within 1.5 mm of the labelled cortex, in slices with labels."""
    R = np.where(r == a, 1, np.where(r == b, 2, 0))
    c = R > 0
    has = c.any((1, 2))
    i = np.where(has)[0]
    lo, hi = i.min(), i.max() + 1
    d = np.stack([ndi.distance_transform_edt(~c[k]) * z for k in range(lo, hi)])
    Q, R, c = q[lo:hi], R[lo:hi], c[lo:hi]
    near = d <= 1.5
    if sl is not None:
        k = np.arange(hi - lo) % 10 == sl
        Q, R, c, near = Q[k], R[k], c[k], near[k]
    D = lambda x, y: 2 * (x & y).sum() / max(x.sum() + y.sum(), 1)
    out = dict(
        infra=D((Q == 1) & near, R == 1),
        supra=D((Q == 2) & near, R == 2),
        cortex=D(np.isin(Q, (1, 2)) & near, c),
        acc_in_ref_cortex=float((Q[c] == R[c]).mean()),
        majority=float(max((R[c] == 1).mean(), (R[c] == 2).mean())),
    )

    # boundary distances (mm, in plane): white-matter side of infra, and infra/supra border, from the reference border to mine
    def dist(A, B, C, Dd):
        t = []
        for k in range(len(Q)):
            e = lambda x, y: x & ndi.binary_dilation(y)
            br = e(R[k] == A, B(k, "r"))
            bq = e(np.isin(Q[k], [C]), Dd(k))
            if br.any() and bq.any():
                t.append(ndi.distance_transform_edt(~bq)[br] * z)
        return float(np.median(np.concatenate(t))) if t else None

    out["infra_supra_mm"] = dist(1, lambda k, _: R[k] == 2, 1, lambda k: Q[k] == 2)
    wm = lambda k, _: (R[k] == 0) & (Q[k] != 0) & (~ndi.binary_dilation(R[k] == 2, iterations=2))
    out["white_mm"] = dist(1, wm, 1, lambda k: Q[k] == 3)
    return {k: (None if v is None else round(float(v), 3)) for k, v in out.items()}


if __name__ == "__main__":
    for s in sys.argv[2:]:
        q = np.load(f"{W}/calib26/{s}_{sys.argv[1]}.npy")
        r, j, z, vals, vol, tab = score(s, q)
        print(s, "values", vals, "mm3", vol, "my class shares [air,infra,supra,wm]", tab)
