import os
import sys, json, numpy as np, nibabel as nib
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"]


def load(s):
    im = nib.load(f"{W}/calib26/img/{s}.nii.gz")
    return (
        np.asarray(im.dataobj).astype(np.float32),
        json.load(open(f"{W}/calib26/{s}.json")),
        float(im.header.get_zooms()[0]) * 1000,
    )


def show(s, idx, out, lab=None, h=520, p=(2, 99.8), g=1.0, cols=3, m=20):
    v, j, z = load(s)
    b0 = np.array(j["box_lo"]) - j["crop_lo"]
    b1 = np.array(j["box_hi"]) - j["crop_lo"]
    ps = []
    y = slice(max(b0[1] - m, 0), b1[1] + m)
    x = slice(max(b0[2] - m, 0), b1[2] + m)
    d = percentile_display(v[b0[0] : b1[0], y, x], p, g)
    for i in idx:
        k = b0[0] + i
        ps.append(
            panel(
                v[k, y, x],
                (z, z),
                d,
                f"{s} slice {i} of 101 {d.text()}",
                None if lab is None else lab[k, y, x],
                h,
                origin=(y.start, x.start),
            )
        )
    sheet(ps, cols).save(out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        v, j, z = load(s)
        print(s, v.shape, z, np.percentile(v, [0, 1, 10, 50, 90, 99, 100]).round(), j["box_lo"], j["crop_lo"])
        show(s, [5, 25, 45, 65, 85, 95], f"{W}/renders/c26/{s}.png")
        w = np.asarray(nib.load(f"{W}/calib26/img/{s}_whole4.nii.gz").dataobj)
        c = [(a + b) // 8 for a, b in zip(j["box_lo"], j["box_hi"])]
        d = percentile_display(w, (60, 99.8))
        q = z * 4
        box = np.zeros(w.shape, np.uint8)
        box[tuple(slice(a // 4, b // 4) for a, b in zip(j["box_lo"], j["box_hi"]))] = 1
        sheet(
            [
                panel(w[c[0]], (q, q), d, f"{s} whole, axis0={c[0]}", box[c[0]], 420),
                panel(w[:, c[1]], (q, q), d, f"axis1={c[1]}", box[:, c[1]], 420),
                panel(w[:, :, c[2]], (q, q), d, f"axis2={c[2]}", box[:, :, c[2]], 420),
            ],
            3,
        ).save(f"{W}/renders/c26/{s}_whole.png")
