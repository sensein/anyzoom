import json, numpy as np
from scipy import ndimage as ndi
from layers_reference import ref, W

D = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())
o = {}
for s in ("I55", "I63"):
    r, j = ref(s)
    z = j["voxel_mm"][0]
    q = np.load(f"{W}/calib26/{s}_r5.npy")
    k = np.where((r > 0).any((1, 2)))[0]
    r, q = r[k[0] : k[-1] + 1], q[k[0] : k[-1] + 1]
    L = r > 0
    h = r >= 2
    near = ndi.distance_transform_edt(~L, sampling=(1e3, 1, 1)) * z <= 1.5
    c = np.isin(q, (1, 2))
    o[s] = dict(
        inside=D(c & L, h),
        margin=D(c & near, h),
        all_cortex=D(L, h),
        white_inside=D((q == 3) & L, r == 1),
        white_margin=D((q == 3) & near, r == 1),
    )
    print(s, {k: round(float(v), 3) for k, v in o[s].items()})
json.dump(o, open(W + "/calib26/margin.json", "w"), default=float)
