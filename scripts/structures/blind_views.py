"""Views with hidden plane, level and setting. python make.py seed out"""

import os
import sys, json, numpy as np
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/"
seed = int(sys.argv[1])
rng = np.random.default_rng(56)
V = {l: np.load(f"{W}data/S01_L{l}.npy", mmap_mode="r") for l in (1, 2, 3, 4)}
key = []
for i in range(16):
    key.append(
        dict(
            x=int(rng.integers(100, 420)),
            l=int(rng.choice([1, 2, 3, 4])),
            lo=float(rng.uniform(1000, 12000)),
            w=float(rng.uniform(8000, 24000)),
            g=float(rng.choice([0.5, 1, 2])),
        )
    )
r2 = np.random.default_rng(seed)
order = r2.permutation(16)
ps = []
for n, i in enumerate(order):
    k = key[i]
    f = 2.0 ** (2 - k["l"])
    v = V[k["l"]]
    pl = np.array(v[:, :, min(int((k["x"] + 0.5) * f), v.shape[2] - 1)]).astype(np.float32)
    s = 50 * 2 ** k["l"]
    if r2.random() < 0.5:
        pl = pl[:, ::-1]
    ps.append(panel(pl, (s, s), Display(k["lo"], k["lo"] + k["w"], k["g"]), f"view {n + 1}", None, 300, ticks=False))
sheet(ps, 4).save(W + f"renders/blind_{sys.argv[2]}.png")
json.dump(dict(key=key, order=order.tolist()), open(W + f"blind/{sys.argv[2]}.json", "w"))
