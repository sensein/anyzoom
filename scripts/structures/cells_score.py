"""Cells: Cellpose-SAM against human labels (CellSeg3D), beside the blob detector, scored the same way; then its views on YO and NN."""

import io, os, sys, zipfile, json, numpy as np, tifffile
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"] + "/"
z = zipfile.ZipFile(W + "cs3d/gt.zip")


def centers(m):
    i = np.unique(m[m > 0])
    return np.array(ndi.center_of_mass(m > 0, m, i)).reshape(-1, 3), i


def score(L, m, c=None):
    """Centroid match as before (a found center within one voxel of a nucleus, each nucleus once) and match of whole objects at overlap 0.5."""
    c = centers(m)[0] if c is None else c
    q = np.round(c).astype(int)
    d, ix = ndi.distance_transform_edt(L == 0, sampling=(1 / 3, 1, 1), return_indices=True)
    hit = np.where(d[tuple(q.T)] <= 1, L[tuple(ix[(slice(None), *q.T)])], 0) if len(q) else np.zeros(0, int)
    n = len(np.unique(L)) - 1
    tp = len(set(hit[hit > 0]))
    lu, li = np.unique(L, return_inverse=True)
    mu, mi = np.unique(m, return_inverse=True)
    C = np.bincount(li.ravel() * len(mu) + mi.ravel(), minlength=len(lu) * len(mu)).reshape(len(lu), len(mu))
    I = C[1:, 1:]
    U = C.sum(1)[1:, None] + C.sum(0)[None, 1:] - I
    k = (I / U > 0.5).sum() if I.size else 0
    return dict(
        tp=tp,
        found=len(c),
        true=n,
        tp50=int(k),
        objects=len(mu) - 1,
        dice=2 * ((L > 0) & (m > 0)).sum() / ((L > 0).sum() + (m > 0).sum()),
    )


R = {}
for name in ("blobs", "blobs, masks revised", "cellpose planes", "cellpose volume", "cellpose plain"):
    r = []
    for c in range(1, 6):
        L = tifffile.imread(io.BytesIO(z.read(f"DATASET_WITH_GT/labels/c{c}labels_new_label.tif")))
        k = name.split()[-1]
        f = W + f"cells/cs3d_c{c}_{k}.npz"
        if name.startswith("blobs"):
            p = np.load(W + f"cs3d/{'p' if name == 'blobs' else 'r2_'}{c}.npz")
            r.append(score(L, p["m"], p["a"]))
        elif os.path.exists(f):
            r.append(score(L, np.load(f)["m"]))
    if r:
        t = {k: sum(x[k] for x in r) for k in ("tp", "found", "true", "tp50", "objects")}
        R[name] = dict(
            volumes=r,
            precision=t["tp"] / max(t["found"], 1),
            recall=t["tp"] / t["true"],
            f1=2 * t["tp"] / (t["found"] + t["true"]),
            f1_iou50=2 * t["tp50"] / (t["objects"] + t["true"]),
            dice=np.mean([x["dice"] for x in r]),
        )
        print(
            name,
            len(r),
            "volumes",
            {k: round(float(v), 3) for k, v in R[name].items() if k != "volumes"},
            "per volume F1",
            [round(2 * x["tp"] / (x["found"] + x["true"]), 3) for x in r],
            "dice",
            [round(float(x["dice"]), 2) for x in r],
        )
json.dump(R, open(W + "cells/score.json", "w"), indent=1, default=float)
