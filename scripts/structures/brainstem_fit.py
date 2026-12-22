"""DANDI:000243 S01, level 2 (200 um): structures from outlines on a few axial planes (data/brainstem_outlines.json, voxels of (z, y))."""

import os
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from anyzoom.structures.outline import fit_boundary, interpolate

W = os.environ["ANYZOOM_LABELS"] + "/"
S = (200.0,) * 3
v = np.load(W + "data/S01_L2.npy").astype(np.float32)
O = json.loads((Path(__file__).parent / "data" / "brainstem_outlines.json").read_text())
O = {n: {int(k): p for k, p in o.items()} for n, o in O.items()}
lab = np.zeros(v.shape, np.uint8)
cnr = np.full(v.shape, 0.0)
tissue = ndi.binary_fill_holes(ndi.gaussian_filter(v, 0.7) > 3500) & (v > 2500)
rec = {}
for k, (n, o) in enumerate(O.items(), 1):
    thin = any(t in n for t in ("lemniscus", "peduncle"))
    reach = 400 if thin else 600
    D = interpolate(o, v.shape, 2, S, cap_planes=2)
    w = 0.6
    if "olive" in n:
        D = ndi.gaussian_filter(D, 0.8)
    f = fit_boundary(v, D, S, reach_um=reach, smooth_um=0 if "olive" in n else 150, weight=w, valid=tissue)
    q = f.mask
    if "olive" in n:  # the ribbon itself: bright voxels inside the envelope
        env = D > -400
        t = (np.percentile(v[env & tissue], 85) + np.percentile(v[env & tissue], 15)) / 2
        q = env & (v > t) & tissue
        l, c = ndi.label(q)
        z = ndi.sum(q, l, range(1, c + 1))
        q = np.isin(l, 1 + np.where(z > 40)[0])
    else:
        for x in range(q.shape[2]):
            if q[:, :, x].any():
                q[:, :, x] = ndi.binary_opening(ndi.binary_fill_holes(q[:, :, x]), iterations=1) & (tissue[:, :, x])
    lab[q & (lab == 0)] = k
    rec[n] = dict(
        value=k, mm3=float(q.sum() * 0.008), inside=f.inside, outside=f.outside, cnr=f.contrast_to_noise, moved=f.moved_share
    )
    print(
        f"{n:34s} {q.sum() * 0.008:7.1f} mm3  in {f.inside:6.0f} out {f.outside:6.0f} cnr {f.contrast_to_noise:.2f} moved {f.moved_share:.2f}"
    )
np.save(W + "/mri/cand_b.npy", lab)
json.dump(rec, open(W + "/mri/rec_b.json", "w"), indent=1)
