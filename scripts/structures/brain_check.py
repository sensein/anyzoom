import os
import numpy as np
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/"
v = np.load(W + "exv/v500.npy")
L = np.load(W + "exv/fit2.npy")
L = np.where(L > 2, 3, L)
import sys

for ax, n in ((1, "cor"), (0, "axi"), (2, "sag")):
    idx = [i for i in range(5, v.shape[ax], 10) if (np.take(L, i, ax) > 0).sum() > 1500]
    P = []
    for i in idx:
        p, l = np.take(v, i, ax), np.take(L, i, ax)
        d = Display(9, 30)
        r = np.argwhere(l > 0)
        a, b = np.maximum(r.min(0) - 4, 0), r.max(0) + 5
        s = tuple(slice(x, y) for x, y in zip(a, b))
        P.append(panel(p[s], (500, 500), d, f"{n} {i}", l[s], 430, ticks=False))
    for k in range(0, len(P), 12):
        sheet(P[k : k + 12], 4).save(W + f"renders/exv/chk_{n}_{k // 12}.png")
    print(n, idx)
