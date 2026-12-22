"""Figure: the same stains in slabs of different regions, and the labels."""

import os, numpy as np
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/"
ps = []
for n, st in ((24, "NN"), (24, "YO"), (24, "LEC"), (164, "NN"), (164, "YO"), (164, "LEC")):
    d = np.load(f"{W}slabs/out/sub-MITU01_{n}_{st}_L5.npz")
    c = np.nan_to_num(d["c"])
    s = (slice(10, 480), slice(20, 1060)) if n == 24 else (slice(10, 440), slice(20, 720))
    q = Display(*np.percentile(c[d["tissue"]], [1, 99]).round())
    ps.append(
        panel(c[s], (d["sp"][1], d["sp"][2]), q, f"slab {n}, {st}: " + q.text(), None, 640, origin=(s[0].start, s[1].start))
    )
for n, st in ((24, "LEC"), (164, "NN"), (127, "YO")):
    d = np.load(f"{W}slabs/out/sub-MITU01_{n}_{st}_L5.npz")
    c = np.nan_to_num(d["c"])
    L = np.load(f"{W}slabs/final_{n}.npz")["L"].astype(int)
    s = {24: (slice(10, 480), slice(20, 1060)), 164: (slice(10, 440), slice(20, 720)), 127: (slice(10, 560), slice(20, 1300))}[n]
    q = Display(*np.percentile(c[d["tissue"]], [1, 99]).round())
    ps.append(
        panel(
            c[s],
            (d["sp"][1], d["sp"][2]),
            q,
            f"slab {n}, labels on {st}: red white matter, green cortex",
            L[s],
            640,
            origin=(s[0].start, s[1].start),
        )
    )
im = sheet(ps, 3).convert("RGB")
im = im.resize((1900, int(im.height * 1900 / im.width)))
im.save(W + "repo/docs/figures/structures-slabs.jpg", quality=78, optimize=True)
print(im.size, os.path.getsize(W + "repo/docs/figures/structures-slabs.jpg") // 1024)
