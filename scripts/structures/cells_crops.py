import sys, json, numpy as np
from lsm_crop import crop

# one place in the cortex of each new slab, chosen on the corrected slab view before looking at single cells
for n, (y, x), sts in (("24", (130, 428), ("NN",)), ("72", (235, 1452), ("NN",))):
    for st in sts:
        f = json.load(open(f"slabs/out/sub-MITU01_{n}_{st}_field.json"))
        z = (np.array(f["top_um"])[y, x] + np.array(f["bottom_um"])[y, x]) / 2 / f["spacing_um"][0]
        crop("MITU01", n, st, "m" + n, (float(z), y, x), levels=((1, 1000, 12), (0, 1000, 24)))
