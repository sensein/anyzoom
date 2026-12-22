"""Set the places that were seen to be wrong to unknown, and put the labels back into the coordinates of the slab: three planes of
level 5 around the surface halfway between the two faces."""

import os
import json, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

W = os.environ["ANYZOOM_LABELS"] + "/"
BAD = {
    164: [[(66, 356), (114, 356), (114, 404), (66, 404)], [(316, 120), (352, 120), (352, 146), (316, 146)]],
    24: [[(452, 305), (492, 305), (492, 356), (452, 356)]],
    127: [[(695, 100), (800, 100), (800, 188), (695, 188)], [(990, 135), (1042, 135), (1042, 185), (990, 185)]],
}
STAIN = {164: "NN", 24: "NN", 127: "YO"}
for n, polys in BAD.items():
    L = np.load(f"{W}slabs/fit_{n}.npz")["L"].copy()
    f = json.load(open(f"{W}slabs/out/sub-MITU01_{n}_{STAIN[n]}_field.json"))
    d = np.load(f"{W}slabs/out/sub-MITU01_{n}_{STAIN[n]}_L5.npz")
    im = Image.new("L", L.shape[::-1])
    [ImageDraw.Draw(im).polygon(q, fill=1) for q in polys]
    L[np.asarray(im) > 0] = 0
    sp = d["sp"]
    k = np.round((np.array(f["top_um"]) + np.array(f["bottom_um"])) / 2 / sp[0] - 0.5).astype(int)
    nz = int(k[L > 0].max()) + 3
    V = np.zeros((nz, *L.shape), np.uint8)
    y, x = np.nonzero(L)
    for o in (-1, 0, 1):
        V[np.clip(k[y, x] + o, 0, nz - 1), y, x] = L[y, x]
    lab = [ndi.distance_transform_edt(L != c, sampling=sp[1:] / 1000) for c in (1, 2)]
    b = ndi.binary_dilation(L == 1) & (L == 2)
    np.savez_compressed(f"{W}slabs/final_{n}.npz", L=L, V=V, sp=sp, origin=d["origin"])
    a = sp[1] * sp[2] / 1e6
    print(
        n,
        V.shape,
        "origin",
        d["origin"],
        "white %.0f mm2 cortex %.0f mm2" % ((L == 1).sum() * a, (L == 2).sum() * a),
        "border %.0f mm" % (b.sum() * np.sqrt(a)),
        "mean cortex width (area/border) %.1f mm" % ((L == 2).sum() * a / (b.sum() * np.sqrt(a))),
    )
