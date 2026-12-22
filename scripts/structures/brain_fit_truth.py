"""The 500 um method on the hemispheres with human labels: volumes averaged over 4 x 4 x 4 voxels (480 or 600 um), scored on the labels
at the same size. White and gray start values are read off each picture; everything else is as for the whole ex vivo brain."""

import sys, json, numpy as np, nibabel as nib
from brain_fit import *
from layers_reference import ref, W

P = {"I64": (15.5, 19, 28), "I57": (16.5, 20, 28.5), "I55": (16, 22, 29), "I63": (1.9, 2.9, 4.5), "EXC022": (17.5, 19, 28)}
D = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
out = {}
for s in sys.argv[2:]:
    im = nib.load(f"{W}/calib26/img/{s}_whole4.nii.gz")
    v = np.asarray(im.dataobj).astype(np.float32)
    z = float(im.header.get_zooms()[0]) * 1000
    air, w, g = P[s]
    q, t, T, d = fit(v, z, air, w, g)
    np.save(f"{W}/calib26/{s}_coarse.npy", q)
    if sys.argv[1] == "fit":
        print(s, v.shape, z, np.bincount(q.ravel()), flush=True)
        continue
    r, j = ref(s)
    full = np.zeros([n * 4 for n in v.shape], np.int8)
    lo = np.array(j["crop_lo"])
    sl = tuple(slice(a, min(a + n, m)) for a, n, m in zip(lo, r.shape, full.shape))
    full[sl] = r[tuple(slice(0, x.stop - x.start) for x in sl)]
    B = lambda m: m.reshape(v.shape[0], 4, v.shape[1], 4, v.shape[2], 4).mean((1, 3, 5))
    f = np.stack([B(full == k) for k in (1, 2, 3)])
    lab = f.sum(0) > 0.99
    hw, hc = (f[0] > 0.5) & lab, (f[1] + f[2] > 0.5) & lab
    k = np.where(lab.any((1, 2)))[0]
    m = np.zeros(v.shape, bool)
    m[k[0] : k[-1] + 1] = True
    near = m & (ndi.distance_transform_edt(~lab, sampling=(1e3, 1, 1)) * z <= 1500)
    e = hc & ndi.binary_dilation(hw)
    mine = (q == 2) & ndi.binary_dilation(q == 1)
    dist = (ndi.distance_transform_edt(~mine) * z / 1000)[e]
    out[s] = dict(
        voxel_um=z,
        inside=dict(cortex=D((q == 2) & lab, hc), white=D((q == 1) & lab, hw)),
        with_margin=dict(cortex=D((q == 2) & near, hc), white=D((q == 1) & near, hw)),
        all_cortex=D(lab, hc),
        border_median_mm=float(np.median(dist)),
        border_p90_mm=float(np.percentile(dist, 90)),
        n=int(lab.sum()),
    )
    print(s, json.dumps(out[s], default=lambda x: round(float(x), 3)), flush=True)
if out:
    json.dump(out, open(f"{W}/calib26/coarse_{'_'.join(sys.argv[2:])}.json", "w"), indent=1, default=float)
