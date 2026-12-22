"""After scoring: every 10th slice on its own, and the thickness of the two layer groups in the human labels (3-D distances)."""

import json, numpy as np
from scipy import ndimage as ndi
from layers_score import run
from layers_reference import ref, W

o = {}
for s, t in (("I55", "r5"), ("I63", "r5"), ("I55", "r3"), ("I63", "r3")):
    q = np.load(f"{W}/calib26/{s}_{t}.npy")
    a, b = run(s, q, True), run(s, q, False)
    print(
        s,
        t,
        "every 10th slice",
        {k: round(a["dice"][k], 3) for k in a["dice"]},
        round(a["infra_supra"]["median_abs_mm"], 3),
        "others",
        {k: round(b["dice"][k], 3) for k in b["dice"]},
        round(b["infra_supra"]["median_abs_mm"], 3),
    )
    o[f"{s}_{t}"] = dict(tenth=a, others=b, all=run(s, q))
for s in ("I64", "EXC022", "I55", "I63"):
    r, j = ref(s)
    z = j["voxel_mm"][0]
    m = np.zeros(r.shape, bool)
    f = (r == 2) & ndi.binary_dilation(r == 3)
    w, p = r == 1, r == 0
    k = np.where((r > 0).any((1, 2)))[0]
    sl = slice(k[0] + 5, k[-1] - 4)
    lab = slice(k[0], k[-1] + 1)
    f, w, sup, R = f[lab], w[lab], (r == 3)[lab], r[lab]
    dw = ndi.distance_transform_edt(~w) * z
    out = ~(R > 0)
    # pial side: background that touches supragranular cortex
    pia = out & ndi.binary_dilation(sup, iterations=2)
    dp = ndi.distance_transform_edt(~pia) * z
    a, b = dw[f], dp[f]
    ok = (a < 6) & (b < 6)
    a, b = a[ok], b[ok]
    o[s + "_thickness_mm"] = dict(
        infra=np.percentile(a, [5, 25, 50, 75, 95]).tolist(),
        supra=np.percentile(b, [5, 25, 50, 75, 95]).tolist(),
        cortex=np.percentile(a + b, [5, 25, 50, 75, 95]).tolist(),
    )
    print(s, {k: np.round(v, 2).tolist() for k, v in o[s + "_thickness_mm"].items()}, flush=True)
json.dump(o, open(W + "/calib26/result.json", "w"), indent=1, default=float)
