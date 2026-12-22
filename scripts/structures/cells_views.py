"""Cellpose-SAM beside the blob detector and synth-det3d on single planes of YO and NN."""

import sys, os, numpy as np
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/"


def cp(n, k):
    f = f"{W}cells/{n}_{k}.npz"
    return np.load(f)["m"] if os.path.exists(f) else None


for tag in sys.argv[1:]:
    ps = []
    for st in ("YO", "NN"):
        for l in (0, 1):
            f = f"{W}lsm/{tag}_{st}_L{l}.npz"
            if not os.path.exists(f):
                continue
            d = np.load(f)
            v = d["v"].astype(np.float32)
            x = d["vox"]
            z = len(v) // 2
            h = [int(300 / x[1]), int(300 / x[2])]
            c = [v.shape[1] // 2, v.shape[2] // 2]
            s = tuple(slice(max(a - b, 0), a + b) for a, b in zip(c, h))
            q = percentile_display(v[z][s], (2, 99.7))
            P = lambda t, m: panel(
                v[z][s],
                (x[1], x[2]),
                q,
                t,
                None if m is None else (m[z][s] % 7 + (m[z][s] > 0)).astype(int) * 0 + (m[z][s] > 0) * (m[z][s] % 7 + 1),
                460,
            )
            row = [P(f"{tag} {st} {x[2]:.1f} um " + q.text(), None)]
            if tag == "m127a" and l == 0:
                b = np.load(W + f"lsm/lab0_{st}.npz")
                row += [P(f"blobs {len(b['a'])}", b["m"]), P(f"synth-det3d {len(b['c'])}", b["w"])]
            else:
                row += [P("", None)] * 2
            for k in ("planes", "volume", "plain"):
                m = cp(f"{tag}_{st}_L{l}", k)
                row.append(P(f"Cellpose {k}: " + ("not run" if m is None else str(len(np.unique(m)) - 1)), m))
            ps += row
    im = sheet(ps, 6)
    im.save(f"{W}renders/slabs/cells_{tag}.png")
    print(im.size)
