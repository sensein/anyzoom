"""The slab that flipped, at 5 um: light between the cells (haze) and bright cells, at the same random places of cortex and white matter."""

import sys
from contrast_base import *
import lsm_open as SL
from anyzoom.structures.view import *

REF = "20211202"
Q = np.load(f"contrast/same_20_{REF}.npz")["o"]
rng = np.random.default_rng(92)
PT = []
for k in (2, 1):
    y, x = np.nonzero(ndi.binary_erosion(Q == k, iterations=1))
    PT += [(k, int(y[i]), int(x[i])) for i in rng.choice(len(y), 8, replace=False)]
runs = sorted({re.search(r"ses-(\w+)/", a.path)[1] for a in SL.find("MITU01h3", "20", "NN")})
out = []
ps = {}
for ses in ("20211130", "20211202", "20211215"):
    im = SL.slab("MITU01h3", "20", "NN", [i for i, r in enumerate(runs) if r.startswith(ses)][0])
    assert ses in im.asset.path
    P = None if ses == REF else np.load(f"contrast/same_20_{ses}.npz")["P"]
    lv = im.pyramid.levels
    v5, v1 = lv[5].voxel_um, lv[1].voxel_um
    f = glob.glob(SA + f"sweep2/sub-MITU01h3_20_NN_{ses}*.npz")[0]
    b = float(np.load(f)["b"])
    for j, (k, y, x) in enumerate(PT):
        q = (y, x) if P is None else P[:, y, x]
        um = (np.array(q) + 0.5) * PX * 1000
        i5 = (um / np.array(v5[1:])).astype(int)
        s5 = im.shape(5)
        col = im.read(5, (0, max(i5[0] - 1, 0), max(i5[1] - 1, 0)), (s5[0], i5[0] + 2, i5[1] + 2)).astype(float).mean((1, 2))
        th = b + 0.4 * (np.percentile(col, 96) - b)
        z = np.nonzero(col > th)[0]
        if not len(z) or col.max() < b + 60:
            print("not covered", ses, j, um.round(), col.max())
            continue
        zc = (z[0] + z[-1] + 1) / 2 * v5[0]
        h = np.array([20.0, 250.0, 250.0])
        c = np.array([zc, *um])
        lo = np.maximum(((c - h) / v1).astype(int), 0)
        hi = np.minimum(((c + h) / v1).astype(int), im.shape(1))
        a = im.read(1, lo, hi).astype(np.float32)
        a = np.where(a > 0, a, np.nan) - b
        p20, p50, p99 = np.nanpercentile(a, [20, 50, 99])
        out.append(
            dict(
                ses=ses,
                cls="cortex" if k == 2 else "white",
                place=j,
                haze=float(p20),
                median=float(p50),
                bright=float(p99 - p20),
                b=b,
            )
        )
        ps[ses, j] = (np.nan_to_num(a[a.shape[0] // 2]), v1)
full = [j for j in range(16) if sum(r["place"] == j for r in out) == 3]
out = [r for r in out if r["place"] in full]
print("places in all sessions", len(full), "cortex", sum(j < 8 for j in full))
json.dump(out, open("contrast/haze.json", "w"))
for ses in ("20211130", "20211202", "20211215"):
    g = lambda c, key: np.array([r[key] for r in out if r["ses"] == ses and r["cls"] == c])
    print(
        ses,
        "haze: cortex %.0f white %.0f, ratio white/cortex %.2f"
        % (
            np.median(g("cortex", "haze")),
            np.median(g("white", "haze")),
            np.median(g("white", "haze")) / np.median(g("cortex", "haze")),
        ),
        "| bright spots above the haze: cortex %.0f white %.0f"
        % (np.median(g("cortex", "bright")), np.median(g("white", "bright"))),
        "| median: ratio %.2f" % (np.median(g("white", "median")) / np.median(g("cortex", "median"))),
        "| spots/haze in cortex %.2f" % (np.median(g("cortex", "bright") / g("cortex", "haze"))),
    )
al = []
for ses in ("20211130", "20211202", "20211215"):
    D0 = Display(*np.percentile(np.concatenate([ps[ses, j][0].ravel() for j in full]), [1, 99.7]))
    al += [
        panel(ps[ses, j][0], ps[ses, j][1][1:], D0, f"{ses} {'cortex' if j < 8 else 'white'} {j}", None, 330)
        for j in [q for q in full if q < 8][:3] + [q for q in full if q > 7][:3]
    ]
sheet(al, 6).save("contrast/haze.png")
