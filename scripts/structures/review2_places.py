"""New random places on the new border of slabs 24 and 127. The places that a person has judged guided the new border, so none within 3 mm of them."""

import sys
from border_build import *

rng = np.random.default_rng(2212)
R = {}
for n in ("24", "127"):
    f = np.load(f"redo/new_{n}.npz")
    P = np.concatenate([dense(l)[::2] for l in contour(f["L"], f["sp"][1:] / 1000) if np.hypot(*np.diff(l, axis=0).T).sum() > 2])
    old = np.array(C[n] + X[n])
    ok = np.array([np.hypot(*(old - p).T).min() > 3 for p in P])
    print(n, "border %.0f mm, open to draw %.0f %%" % (len(P) * 0.1, 100 * ok.mean()))
    P = P[ok]
    k = []
    for i in rng.permutation(len(P)):
        if all(np.hypot(*(P[i] - q)) > 7 for q in k):
            k.append(P[i])
        if len(k) == 9:
            break
    R[n] = [[round(float(a), 2), round(float(b), 2)] for a, b in k]
json.dump(R, open("review2/places.json", "w"))
print(R)
