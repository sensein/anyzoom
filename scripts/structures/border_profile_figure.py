"""Figure: brightness and graininess across the lines that a person drew."""

import json, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("redo/profile.json"))
x = np.array(d["offset"])
C = {"164 NN": "#2a6fbb", "164 YO": "#d9822b", "127 YO": "#a8473a", "24 NN": "#3a8f6b"}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
for a, key, t in (
    (ax[0], "bright", "Brightness, share of its local median"),
    (ax[1], "grain", "Graininess (log), local mean = 0"),
):
    for k, c in C.items():
        y = np.array(d["profiles"][k][key])
        a.plot(x, y, color=c, lw=2)
    ends = sorted(((float(np.array(d["profiles"][k][key])[-1]), k, c) for k, c in C.items()))
    lo, hi = a.get_ylim()
    last = -9
    for v, k, c in ends:
        v = max(v, last + (hi - lo) * 0.065)
        a.text(1.66, v, "slab " + k.replace(" ", ", "), color=c, va="center", fontsize=9)
        last = v
    a.axvline(0, color="#444", lw=1, ls=(0, (4, 3)))
    a.set_xlim(-1.6, 1.6)
    a.set_title(t, fontsize=10, loc="left")
    a.set_xlabel("mm from the drawn line")
    a.spines[["top", "right"]].set_visible(False)
    a.text(-1.55, lo + (hi - lo) * 0.02, "cortex", fontsize=9, color="#555")
    a.text(1.55, hi - (hi - lo) * 0.05, "white matter", fontsize=9, color="#555", ha="right")
fig.tight_layout(w_pad=5)
fig.savefig("repo/docs/figures/structures-border-profile.png", facecolor="white")
