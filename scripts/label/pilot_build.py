"""The labels of the 8 pilot crops: outlines by hand and by eye, tools, and how they compare.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""

import sys
import sys
import json, numpy as np
from pilot_crops import C
from anyzoom.label import tools as T
from anyzoom.label.place import Places
from scipy import ndimage as ndi
from skimage.draw import polygon2mask

P = Places("agent/slabs.json", "agent/fs/mirrored_seg.nii.gz", -29.106)
OUT = {}
CMP = {}


def hand(tag):
    return json.load(open(f"agent/out/hand_{tag}.json"))


def item(tag, name, mask, conf, why, tool, term=None, alt=False, color=None):
    OUT.setdefault(tag, []).append(
        dict(name=name, mask=np.asarray(mask, bool), conf=conf, why=why, tool=tool, term=term, alt=alt)
    )
    print(tag, name, "%.4f" % np.mean(mask), flush=True)


def cmp(tag, what, a, b):
    v = round(T.dice(a, b), 3)
    CMP.setdefault(tag, []).append([what, v])
    print("  Dice", tag, what, v, flush=True)


def poly(shape, px):
    return polygon2mask(shape, np.array([(y, x) for x, y in px]))


def planes(c, z, m, n=1):
    o = np.zeros(c.image.shape, bool)
    o[max(z - n, 0) : z + n + 1] = m
    return o


def line(c, pts, w):
    return T.near_line(np.array(pts), c.image.shape[1:], np.array(c.voxel_um[1:]), w / 2)


def mask(c, q):
    return (
        line(c, q["points_um"], q["width_um"])
        if q["width_um"]
        else polygon2mask(c.image.shape[1:], np.array(q["points_um"]) / np.array(c.voxel_um[1:]) - 0.5)
    )


# --- 1 column, YO, 5 um
def p1():
    c = C("p1", "128", "YO")
    t = T.tissue_mask(c, 0.35, 30)
    t = ndi.binary_opening(t, np.ones((1, 9, 9)))
    d = np.stack(
        [
            ndi.distance_transform_edt(np.pad(q, ((60, 60), (0, 60)), mode="edge"), sampling=c.voxel_um[1:])[60:-60, :-60]
            for q in t
        ]
    )
    r = T.cells(c, 10, 4.5, valid=t)
    for n, a, b, term, w, k in (
        ("layer I", 0, 200, "UBERON:0005390", 0.6, "few nuclei below the surface"),
        (
            "layers II and III",
            200,
            1300,
            "UBERON:0005391",
            0.5,
            "a dense rim (II) and then a steady density (III); no edge between them",
        ),
        ("layer IV", 1300, 1950, "UBERON:0005393", 0.6, "density up by a quarter over 0.6 mm, the brightest band at 40 um too"),
        (
            "layers V and VI",
            1950,
            9e9,
            "UBERON:0005394",
            0.5,
            "density falls back and stays; no edge between V and VI, and none to white matter inside this crop",
        ),
    ):
        item(
            "p1",
            n,
            t & (d >= a) & (d < b),
            w,
            k,
            "profile of cell density over the distance from the surface, cuts read from it",
            term,
        )
    item(
        "p1",
        "nuclei",
        r.labels > 0,
        0.7,
        f"bright round spots of 8 to 12 um, 2 voxels across; {r.provenance['count']} found, 44 to 58 thousand per mm3",
        "cells (blob detector)",
        "CL:0000000",
    )
    y, x = np.mgrid[: c.image.shape[1], : c.image.shape[2]]
    m = (y > 325) & (y < 352) & (x > 150) & (x < 300) & (c.image[10:15].mean(0) < 110)
    item(
        "p1",
        "crack or tear",
        planes(c, 12, ndi.binary_opening(m, iterations=2), 2),
        0.5,
        "dark slit without nuclei that starts at the surface; a sulcal vessel could look the same",
        "grow, inside a box by eye",
    )
    np.save("agent/out/cells_p1.npy", r.labels)


def p2():
    c = C("p2", "58", "YO")
    H = hand("p2")
    M = [mask(c, q) for q in H]
    z = 8
    t = T.tissue_mask(c)
    g = T.gray_white_grain(c)
    s = None
    item(
        "p2",
        "cerebral cortex",
        planes(c, z, M[0] & t[z]),
        0.85,
        "grainy band of 3 mm along the free surface, pale outer and dark inner part",
        "outline by hand in allineate",
        "UBERON:0000956",
    )
    item(
        "p2",
        "white matter",
        planes(
            c,
            z,
            t[z]
            & ~M[0]
            & ~M[1]
            & (np.arange(c.image.shape[2])[None] < np.where(np.arange(c.image.shape[1])[:, None] * 51.7 < 8000, 382, 318)),
        ),
        0.75,
        "smooth, brighter, long slits run through it",
        "what is left between the outlines",
        "UBERON:0002316",
    )
    item(
        "p2",
        "gray matter of a neighboring fold",
        planes(c, z, M[1] & t[z]),
        0.5,
        "dark and grainy like the inner cortex, with a soft edge: cortex cut nearly along its layers. The place gives cortex of the inferior frontal gyrus. Claustrum and putamen are not expected within 3 mm",
        "outline by hand in allineate",
        "UBERON:0002020",
    )
    v = c.image.astype("f4")
    b = ndi.gaussian_filter(v, (0, 8, 8))
    w = np.zeros(v.shape, bool)
    w[:] = t & ~M[0] & ~M[1]
    dark = (ndi.gaussian_filter(v, (0, 0.7, 0.7)) < 0.72 * b) & w
    l, _ = ndi.label(dark, np.ones((3, 3, 3)))
    n = np.bincount(l.ravel())
    n[0] = 0
    sl = (n > 60)[l]
    y = np.arange(v.shape[1]) * 51.7 / 1000
    sl[:, y > 9.5] = 0
    item(
        "p2",
        "spaces around vessels",
        sl,
        0.6,
        "dark straight slits in white matter, some with a bright line inside",
        "grow: darker than 0.72 of the surroundings",
        "UBERON:0014930",
    )
    item(
        "p2",
        "artifact: darker field of one strip",
        planes(c, z, M[2] & t[z]),
        0.8,
        "the brightness jumps along a straight horizontal line at y 5.5 mm and nothing else changes",
        "outline by hand in allineate",
    )
    item(
        "p2",
        "cortex by the tool",
        g.labels == 2,
        0.6,
        "graininess, one threshold",
        "gray_white_grain",
        "UBERON:0000956",
        alt=True,
    )
    R = t[z] & (np.arange(c.image.shape[2])[None] < 280)
    cmp("p2", "cortex, outline by hand against graininess (left of x 10 mm)", M[0] & R, (g.labels[z] == 2) & R)


def p3():
    c = C("p3", "165", "NN")
    H = hand("p3")
    z = 10
    v = c.voxel_um[1:]
    h, w = c.image.shape[1:]
    L = [np.array(q["points_um"]) / np.array(v) - 0.5 for q in H]
    big = 3 * h

    def inside(q, extra):
        return polygon2mask((h, w), np.concatenate([q, extra]))

    top = lambda q: np.array([[-9, q[-1][1]], [-9, q[0][1]]])
    pia, l1, gw = [inside(q, top(q)) for q in L[:3]]
    tl = inside(L[3], np.array([[L[3][-1][0], -9], [-9, -9], [-9, L[3][0][1]]]))
    bl = inside(L[4], np.array([[h + 9, L[4][-1][1]], [h + 9, -9], [L[4][0][0], -9]]))
    ctx = gw & ~pia
    im = c.image[z - 1 : z + 2].mean(0)
    inner = ~gw
    dd = T.depth(l1[None], inner[None], (gw & ~l1)[None], c.voxel_um)[0]
    hh = ndi.gaussian_filter(im, 0.6) - ndi.gaussian_filter(im, 4)
    e = np.sqrt(ndi.gaussian_filter(hh**2, 1.5))
    a, b = T.profile(im, dd, gw & ~l1, 20)
    a2, _ = T.profile(e, dd, gw & ~l1, 20)
    print("p3 depth profile, brightness", a.round(2), "grain", a2.round(2))
    np.savez("agent/out/p3_prof.npz", im=im, dd=dd, ctx=ctx)
    item(
        "p3",
        "layer I",
        planes(c, z, l1 & ~pia),
        0.8,
        "no somata between the surface and a sharp first row; thicker at the bottom of the sulcus, as it should be",
        "outline by hand in allineate",
        "UBERON:0005390",
    )
    cuts = json.load(open("agent/p3cuts.json")) if len(sys.argv) > 9 else [0.40, 0.62]
    for n, k, term, cf, why in (
        ("layers II and III", (0, 0.42), "UBERON:0005391", 0.5, "somata in vertical rows; outer part finer"),
        (
            "layer IV and upper V",
            (0.42, 0.7),
            "UBERON:0005393",
            0.35,
            "a paler strip and a brighter line; which of the two is IV cannot be told without another stain",
        ),
        ("lower V and VI", (0.7, 1.01), "UBERON:0005395", 0.45, "larger bright somata, then thinning toward white matter"),
    ):
        item(
            "p3",
            n,
            planes(c, z, gw & ~l1 & (dd >= k[0]) & (dd < k[1])),
            cf,
            why,
            "layers: shares of the depth between the lines drawn by hand",
            term,
        )
    t = T.tissue_mask(c, 0.2)
    item(
        "p3",
        "cortex of the two next gyri",
        planes(c, z, (tl | bl) & t[z]),
        0.8,
        "the same grain",
        "outline by hand in allineate",
        "UBERON:0000956",
    )
    wm = t[z] & ~gw & ~tl & ~bl
    item("p3", "white matter", planes(c, z, wm), 0.85, "almost no somata", "what is left between the outlines", "UBERON:0002316")
    hi = ndi.gaussian_filter(c.image.astype("f4"), 0.7)
    s = T.grow(c, "vessel", np.repeat(ndi.binary_erosion(pia, iterations=1)[None], len(c.image), 0), above=900, smooth_um=20)
    item(
        "p3",
        "vessels in the sulcus",
        s.labels > 0,
        0.6,
        "round and long bright bodies between the two surfaces, up to 0.15 mm: blood vessels of the pia, bright in NN from blood or autofluorescence",
        "grow: brighter than 900 inside the sulcus",
        "UBERON:0001981",
    )
    b = ndi.median_filter(hi, (1, 25, 25))
    o = np.repeat((~pia)[None], len(c.image), 0) & (hi > 1.45 * b)
    l, _ = ndi.label(o, np.ones((3, 3, 3)))
    f = ndi.find_objects(l)
    keep = [i + 1 for i, q in enumerate(f) if max((q[1].stop - q[1].start) * 29, (q[2].stop - q[2].start) * 20.5) > 160]
    item(
        "p3",
        "vessels in the tissue",
        np.isin(l, keep),
        0.45,
        "bright streaks longer than any soma",
        "grow: brighter than 1.45 of the surroundings, longer than 0.16 mm",
        "UBERON:0001981",
    )
    best = None
    for q in np.arange(-3.2, -1.8, 0.05):
        g = T.gray_white_grain(c, split=float(q), over_um=90.0)
        m = T.dice((g.labels[z] == 2) & t[z], (gw & ~pia | tl | bl) & t[z])
        best = max(best or (0, 0), (m, q))
    d0 = T.gray_white_grain(c)
    cmp("p3", "cortex, by hand against graininess, threshold by itself", (gw & ~pia | tl | bl) & t[z], (d0.labels[z] == 2))
    print("best split", best)
    CMP["p3"].append(
        ["the same with the best threshold and a finer window (fitted to the outline, so no test)", round(best[0], 3)]
    )
    g = T.gray_white_grain(c, split=float(best[1]), over_um=90.0)
    item("p3", "cortex by the tool", g.labels == 2, 0.6, "graininess", "gray_white_grain", "UBERON:0000956", alt=True)


def p4():
    c = C("p4", "105", "YO")
    H = hand("p4")
    z = 12
    M = [mask(c, q) for q in H]
    t = T.tissue_mask(c, 0.3)
    N = {
        "hippocampal formation": (0.9, "a curled sheet around a bright toothed line, next to the ventricle"),
        "dentate gyrus granule cell layer": (
            0.95,
            "thin, by far the brightest and densest line, toothed as the human dentate gyrus is",
        ),
        "dentate gyrus polymorphic layer": (0.75, "inside the bend of the granule layer, scattered large cells"),
        "hippocampus pyramidal layer": (0.7, "band of CA3 and CA2 that enters the bend and widens toward CA1"),
        "CA1 field and subiculum": (
            0.5,
            "broad loose cell band; the border between CA1, subiculum and presubiculum cannot be told here",
        ),
        "hippocampus stratum lacunosum moleculare": (
            0.5,
            "dark band with few nuclei inside CA1, beside the vessels of the hippocampal sulcus; could hold stratum radiatum too",
        ),
        "hippocampus fimbria": (0.6, "smooth fiber sheet at the ventricle; alveus and fimbria not separated"),
    }
    for n in N:
        m = np.any([a for a, q in zip(M, H) if q["name"] == n], axis=0)
        term = [q["term"] for q in H if q["name"] == n][0]
        item("p4", n, planes(c, z, m & t[z]), *N[n], "outline by hand in allineate", term)
    im = c.image.astype("f4")
    hip = np.repeat(ndi.binary_dilation(M[0], iterations=1)[None], len(im), 0)
    wmz = t[z] & ~M[0]
    cut = float(np.percentile(ndi.gaussian_filter(im, (0, 0.5, 0.5))[z][M[0]], 96.5))
    print("cut", cut, "hand line median", np.median(im[z][M[1] | M[2]]))
    g = T.grow(c, "g", hip, above=cut, smooth_um=60, min_voxels=25)
    item(
        "p4",
        "granule layer by the tool",
        g.labels > 0,
        0.7,
        "the brightest 3.5 % inside the hippocampus; follows the layer through all planes, and adds the fold at x 7, y 14 mm",
        "grow",
        "UBERON:0005381",
        alt=True,
    )
    near = ndi.binary_dilation(M[1] | M[2], iterations=1)
    cmp("p4", "granule cell layer, by hand against the threshold", M[1] | M[2], g.labels[z] > 0)
    print(
        "share of tool voxels within one voxel of the hand line",
        (g.labels[z] > 0)[near].sum() / max((g.labels[z] > 0).sum(), 1),
        "share of hand covered",
        ndi.binary_dilation(g.labels[z] > 0)[M[1] | M[2]].mean(),
    )
    y, x = np.mgrid[: im.shape[1], : im.shape[2]]
    Y, X = y * c.voxel_um[1] / 1000, x * c.voxel_um[2] / 1000
    v = (ndi.gaussian_filter(im[z], 0.6) < 300) & (x > 88) & (x < 243) & (y > 118)
    item(
        "p4",
        "inferior horn of the lateral ventricle",
        planes(c, z, v),
        0.7,
        "empty space that follows the hippocampus on its ventricular side",
        "below the tissue threshold, inside a box by eye",
        "UBERON:0006091",
    )
    r = T.regions(c, P)
    k = [i for i, n in r.names.items() if n == "hippocampus"][0]
    item(
        "p4",
        "hippocampus carried over from the MRI",
        r.labels == k,
        0.4,
        "SynthSeg through the matrix of the slab, 1.5 mm error stated",
        "regions",
        "UBERON:0002421",
        alt=True,
    )
    cmp("p4", "hippocampal formation, by hand against the MRI region", M[0], r.labels[z] == k)
    a, b = [np.array(ndi.center_of_mass(q)) * np.array(c.voxel_um[1:]) / 1000 for q in (M[0], r.labels[z] == k)]
    print("centres apart mm", (b - a).round(2))
    CMP["p4"].append(["distance of the two centres in mm", round(float(np.linalg.norm(b - a)), 2)])
    g = T.gray_white_grain(c, over_um=250.0)
    s = g.labels == 2
    s[:, M[0]] = 0
    item(
        "p4",
        "cortex by the tool",
        s & t,
        0.2,
        "graininess fails at 80 um: single cells are gone, and white matter comes out as cortex",
        "gray_white_grain",
        "UBERON:0000956",
        alt=True,
    )
    q = polygon2mask(
        im.shape[1:],
        np.array(
            [
                (y, x)
                for x, y in [
                    (178, 45),
                    (172, 60),
                    (172, 89),
                    (182, 109),
                    (202, 117),
                    (227, 121),
                    (252, 114),
                    (303, 108),
                    (303, 80),
                    (260, 92),
                    (225, 112),
                    (211, 98),
                    (216, 82),
                    (235, 68),
                    (272, 58),
                    (292, 52),
                    (240, 30),
                    (200, 18),
                    (180, 30),
                ]
            ]
        ),
    )
    item(
        "p4",
        "cortex around the collateral sulcus",
        planes(c, z, q & t[z]),
        0.5,
        "a thin dark line runs along the inner edge of the cell-rich band; above, the border to white matter fades",
        "outline by eye",
        "UBERON:0000956",
    )


def p5():
    c = C("p5", "128", "LEC")
    r = T.vessels(c, radii_um=(12.0, 22.0), glow_um=120.0, high=9.0, low=4.0, min_length_um=100.0)
    f = C("p5f", "128", "LEC")
    q = T.vessels(f, high=9.0, low=4.0, min_length_um=60.0)

    def big(m, vox, um):
        return ndi.binary_dilation(ndi.distance_transform_edt(m, sampling=vox) > um, iterations=3) & m

    b = big(
        ndi.binary_closing(r.labels > 0, iterations=1) | (ndi.gaussian_filter(c.image.astype("f4"), 1) > 4200), c.voxel_um, 38
    )
    item(
        "p5",
        "larger vessels",
        b,
        0.75,
        "long bright bodies of 0.1 to 0.4 mm, most run from the ventricle outward: medullary veins or arteries, which of the two cannot be told from lectin alone",
        "vessels, then by thickness",
        "UBERON:0001981",
    )
    item(
        "p5",
        "small vessels",
        (r.labels > 0) & ~b,
        0.55,
        "short curved lines at the limit of this voxel size (1 to 2 voxels wide)",
        "vessels (ridges)",
        "UBERON:0001982",
    )
    item(
        "p5",
        "white matter",
        np.ones(c.image.shape, bool),
        0.8,
        "the place says so (99 % of the crop), and there is no cortex edge in the crop. Lectin itself does not show it",
        "regions",
        "UBERON:0002316",
    )
    fs = ndi.gaussian_filter(f.image.astype("f4"), (1, 2, 2))
    wall = ndi.binary_closing(q.labels > 0, np.ones((1, 3, 3)), iterations=2)
    full = np.stack([ndi.binary_fill_holes(m) for m in wall])
    ring = ndi.binary_dilation(ndi.binary_opening(full & ~wall, np.ones((1, 3, 3))), np.ones((1, 5, 5)), iterations=2) & full
    hot = fs > 3000
    l, _ = ndi.label(hot)
    n = np.bincount(l.ravel())
    n[0] = 0
    bf = ndi.binary_opening(((n > 4000)[l] & hot) | ring, np.ones((1, 3, 3)))
    print("p5f thresholds", np.percentile(fs, [50, 90, 98, 99.5]))
    item(
        "p5f",
        "larger vessels",
        bf,
        0.75,
        "bright wall around a darker middle in two of them",
        "vessels, then by thickness",
        "UBERON:0001981",
    )
    item(
        "p5f",
        "capillaries",
        (q.labels > 0) & ~bf,
        0.65,
        "lines of 5 to 10 um, 1 to 2 voxels wide, broken into pieces along the depth",
        "vessels (ridges)",
        "UBERON:0001982",
    )
    # the fine crop as a check of the coarse one, on the coarse grid
    F = (q.labels > 0) | bf
    o = np.array(f.origin_um) - np.array(c.origin_um)
    i = [np.floor((o[a] + (np.arange(n) + 0.5) * f.voxel_um[a]) / c.voxel_um[a]).astype(int) for a, n in enumerate(F.shape)]
    G = np.zeros(c.image.shape)
    W = np.zeros(c.image.shape)
    ix = np.ix_(*i)
    np.add.at(G, ix, F)
    np.add.at(W, ix, 1)
    box = W > 0
    fine = G > 0
    A = (r.labels > 0) | b
    n1 = (A & ndi.binary_dilation(fine, iterations=1) & box).sum() / max((A & box).sum(), 1)
    strong = G / np.maximum(W, 1) > 0.12
    n2 = (strong & ndi.binary_dilation(A, iterations=1) & box).sum() / max((strong & box).sum(), 1)
    chance = ndi.binary_dilation(fine, iterations=1)[box].mean()
    CMP["p5"] = [
        ["voxels found at 20 um that lie on a vessel found at 5 um", round(float(n1), 2)],
        ["the same for voxels drawn by chance", round(float(chance), 2)],
        ["vessels of 5 um that 20 um also shows", round(float(n2), 2)],
    ]
    print(CMP["p5"])


def p6():
    c = C("p6", "165", "NN")
    r = T.cells(c, 13, 4.0)
    np.save("agent/out/cells_p6.npy", r.labels)
    item(
        "p6",
        "somata of neurons",
        r.labels > 0,
        0.65,
        f"bright round bodies of 10 to 20 um, 4 to 6 voxels across; {r.provenance['count']} in the crop, 44 thousand per mm3",
        "cells (blob detector)",
        "CL:0000540",
    )
    import os

    f = "cells/pilot6_NN_x_plain.npz"
    if os.path.exists(f):
        m = np.load(f)["m"]
        item(
            "p6",
            "somata by Cellpose-SAM",
            m > 0,
            0.55,
            f"{len(np.unique(m)) - 1} found",
            "Cellpose-SAM (BSD-3-Clause; its training data include non-commercial sets)",
            "CL:0000540",
            alt=True,
        )
        from scipy.spatial import cKDTree

        k = np.array(c.voxel_um)
        A, B = [np.array(ndi.center_of_mass(q > 0, q, np.unique(q)[1:])) * k for q in (r.labels, m)]
        d, _ = cKDTree(B).query(A)
        e, _ = cKDTree(A).query(B)
        CMP["p6"] = [
            ["cells of the blob detector with a Cellpose-SAM cell within 8 um", round(float((d < 8).mean()), 2)],
            ["cells of Cellpose-SAM with a blob within 8 um", round(float((e < 8).mean()), 2)],
            ["counts, blobs and Cellpose-SAM", f"{len(A)} and {len(B)}"],
        ]
        print(CMP["p6"])


def p7():
    c = C("p7o", mod="xray")
    c.source = "dandi:001278/sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-leftHemi+STNblock_acq-overview_XPCT.ome.zarr"
    z = 25
    S = c.image.shape
    Q = lambda px: [((x - 55) / 2.4, (y - 27) / 2.4) for x, y in px]
    pol = lambda px: poly(S[1:], Q(px))
    im = ndi.gaussian_filter(c.image.astype("f4"), (0.7, 0.7, 0.7))
    block = pol(
        [
            (415, 250),
            (450, 240),
            (470, 145),
            (530, 175),
            (680, 210),
            (715, 210),
            (768, 250),
            (762, 400),
            (752, 580),
            (735, 885),
            (690, 903),
            (580, 908),
            (490, 890),
            (420, 850),
            (380, 815),
            (385, 680),
            (400, 480),
        ]
    )

    def lohi(m):
        return np.percentile(im[z][m], [10, 50, 90])

    cx = pol(
        [
            (415, 250),
            (450, 240),
            (470, 145),
            (530, 175),
            (600, 185),
            (680, 210),
            (715, 210),
            (768, 250),
            (760, 372),
            (725, 372),
            (690, 385),
            (650, 392),
            (610, 378),
            (570, 350),
            (530, 335),
            (480, 330),
            (416, 332),
        ]
    )
    cl = line(
        c,
        [
            (((y - 27) / 2.4 + 0.5) * c.voxel_um[1], ((x - 55) / 2.4 + 0.5) * c.voxel_um[2])
            for x, y in [
                (418, 355),
                (470, 353),
                (530, 352),
                (565, 363),
                (600, 384),
                (640, 402),
                (690, 398),
                (725, 387),
                (758, 380),
            ]
        ],
        650,
    )
    ex = (
        pol(
            [
                (416, 332),
                (480, 330),
                (530, 335),
                (570, 350),
                (610, 378),
                (650, 392),
                (690, 385),
                (725, 372),
                (760, 372),
                (758, 380),
                (725, 390),
                (690, 401),
                (640, 405),
                (600, 388),
                (560, 365),
                (520, 355),
                (418, 357),
            ]
        )
        & ~cl
    )
    ec = (
        pol(
            [
                (416, 357),
                (520, 357),
                (560, 368),
                (600, 390),
                (640, 406),
                (690, 402),
                (725, 392),
                (757, 384),
                (755, 440),
                (690, 430),
                (640, 440),
                (530, 404),
                (470, 388),
                (415, 386),
            ]
        )
        & ~cl
    )
    pu = pol(
        [
            (414, 386),
            (470, 389),
            (530, 405),
            (590, 428),
            (625, 442),
            (618, 465),
            (590, 490),
            (560, 500),
            (520, 503),
            (470, 515),
            (440, 515),
            (402, 518),
        ]
    )
    ic = pol(
        [
            (398, 515),
            (440, 512),
            (520, 500),
            (590, 488),
            (618, 462),
            (640, 440),
            (690, 430),
            (755, 440),
            (752, 578),
            (690, 578),
            (610, 590),
            (540, 610),
            (470, 642),
            (388, 675),
        ]
    )
    th = pol(
        [
            (388, 680),
            (470, 645),
            (540, 614),
            (610, 593),
            (690, 582),
            (751, 585),
            (735, 885),
            (690, 903),
            (580, 908),
            (490, 890),
            (420, 850),
            (380, 815),
        ]
    )
    an = pol([(388, 742), (440, 752), (492, 782), (470, 815), (430, 842), (385, 818)])
    for n, m in (("cx", cx), ("cl", cl), ("pu", pu), ("ic", ic), ("th", th)):
        print(n, lohi(m).round())
    g0, w0 = np.median(im[z][pu]), np.median(im[z][ic])
    mid = 0.5 * (np.median(im[z][cx]) + np.median(im[z][ex | ec]))
    A = cx & (im[z] < mid)
    B = cx & ~(im[z] < mid) & ndi.binary_erosion(block, iterations=3)
    mp = 0.5 * (g0 + w0)
    sul = im[z] < 0.6 * np.median(im[z][cx])
    item(
        "p7",
        "insular cortex (the small piece on top may be operculum)",
        planes(c, z, A & ~sul, 2),
        0.85,
        "folded gray band at the free surface of the block, over a thin gray line and a gray body: the order cortex, extreme capsule, claustrum, external capsule, putamen is found only at the insula",
        "outline by eye, then grow: darker than white matter",
        "UBERON:0034891",
    )
    item(
        "p7",
        "white matter of the insular gyri and extreme capsule",
        planes(c, z, ex | B, 2),
        0.8,
        "bright (denser in fibers), between cortex and the thin line",
        "outline by eye, then grow",
        "UBERON:0014528",
    )
    item(
        "p7",
        "claustrum",
        planes(c, z, cl, 1),
        0.85,
        "gray line 0.4 to 0.7 mm thick, parallel to the insula",
        "line by eye",
        "UBERON:0002023",
    )
    item(
        "p7",
        "external capsule",
        planes(c, z, ec, 2),
        0.8,
        "bright, between claustrum and putamen",
        "outline by eye",
        "UBERON:0004545",
    )
    pg = ndi.binary_opening(ndi.binary_dilation(pu, iterations=6) & ~ec & ~ex & ~cx & (im[z] < mp) & ~th)
    item(
        "p7",
        "putamen",
        planes(c, z, pg, 2),
        0.8,
        "homogeneous gray body whose inner edge is broken up by gray bridges toward the capsule",
        "outline by eye, then grow",
        "UBERON:0001874",
    )
    item(
        "p7",
        "internal capsule",
        planes(c, z, ic & ~pg, 2),
        0.85,
        "the brightest part, striped, with gray bridges in it",
        "outline by eye",
        "UBERON:0001887",
    )
    item(
        "p7",
        "thalamus",
        planes(c, z, th, 2),
        0.75,
        "gray body inside the capsule with fibers that fan out into it from the capsule. In the caudate nucleus, the other candidate, they would not fan out",
        "outline by eye",
        "UBERON:0010225",
    )
    item(
        "p7",
        "something else: round nucleus in the thalamus",
        planes(c, z, an, 2),
        0.4,
        "round, brighter, with its own edge, 10 mm across at most; could be the anterior or the mediodorsal nucleus. The plane of the block is not known well enough to tell",
        "outline by eye",
    )
    item(
        "p7",
        "bright points: vessels",
        (im > 1.12 * ndi.median_filter(im, (1, 15, 15)))
        & np.repeat(ndi.binary_erosion(block, iterations=3)[None], S[0], 0)
        & ~np.repeat(ic[None], S[0], 0),
        0.35,
        "small bright dots and short lines; vessels are dark elsewhere in this block (empty) and bright here if filled, so some may be mineral deposits",
        "grow",
        "UBERON:0001981",
    )
    t = block
    gw = T.gray_white_gain(c, white=float(w0), gray=float(g0), tissue=np.repeat(t[None], S[0], 0), smooth_um=200.0)
    gray = gw.labels == 2
    item(
        "p7",
        "gray matter by the tool",
        gray,
        0.6,
        "two brightness values under one gain",
        "gray_white_gain",
        "UBERON:0002020",
        alt=True,
    )
    H = A | cl | pg | th
    cmp("p7", "gray matter: my outlines against two brightness values", H & t, gray[z] & t)
    cmp("p7", "the same without the thalamus", (A | cl | pg) & t & ~th, gray[z] & t & ~th)


def p8():
    d = np.load("agent/out/p8.npz")
    c = T.Crop(
        d["v"],
        (240.0,) * 3,
        "mri",
        "",
        "dandi:000108/derivatives/EPIC/sub-MITU01/ses-MRI/anat/sub-MITU01_ses-MRI_flip-2_VFA",
        "0.24 mm",
        (0, 0, 0),
    )
    from contrast_base import AFF
    import nibabel as nib

    S = c.image.shape
    z = 15
    lo = d["lo"]
    i = np.indices(S).reshape(3, -1).T * 2 + 0.5
    ax = d["ax"]
    o = np.zeros_like(i)
    o[:, ax[1]] = i[:, 0] + lo[ax[1]]
    o[:, ax[2]] = i[:, 1] + lo[ax[2]]
    o[:, ax[0]] = i[:, 2] + lo[ax[0]]
    ras = o @ np.asarray(AFF)[:3, :3].T + np.asarray(AFF)[:3, 3]
    names = np.array(P.at(ras)).reshape(S)
    im = ndi.gaussian_filter(c.image, 0.5)
    pol = lambda px: poly(S[1:], [((x - 55) / 5.435, (y - 27) / 5.435) for x, y in px])
    u, n = np.unique(names[z], return_counts=True)
    print("SynthSeg at p8", dict(zip(u, n)))
    A = dict(
        th=pol(
            [
                (280, 250),
                (310, 225),
                (400, 200),
                (500, 165),
                (560, 158),
                (600, 215),
                (630, 260),
                (641, 330),
                (638, 430),
                (600, 510),
                (540, 580),
                (470, 600),
                (400, 592),
                (330, 582),
                (305, 578),
                (285, 480),
                (262, 390),
                (268, 310),
            ]
        ),
        sn=pol(
            [
                (258, 800),
                (330, 715),
                (390, 660),
                (450, 642),
                (497, 658),
                (497, 710),
                (440, 772),
                (380, 812),
                (320, 852),
                (287, 848),
            ]
        ),
        cr=pol(
            [
                (300, 862),
                (380, 820),
                (450, 775),
                (520, 740),
                (590, 722),
                (645, 738),
                (580, 778),
                (490, 812),
                (420, 850),
                (350, 888),
                (285, 882),
            ]
        ),
        pu=pol([(797, 557), (835, 600), (845, 680), (860, 850), (847, 895), (800, 862), (775, 780), (753, 640)]),
        gp=pol([(680, 700), (752, 692), (772, 780), (795, 880), (760, 845), (705, 765), (672, 738)]),
        ah=pol(
            [
                (365, 920),
                (440, 850),
                (570, 808),
                (690, 768),
                (740, 850),
                (790, 950),
                (760, 1022),
                (385, 1022),
                (388, 975),
                (362, 950),
            ]
        ),
        ca=pol([(590, 150), (625, 115), (655, 145), (645, 185), (610, 203)]),
        fx=pol([(215, 28), (290, 40), (320, 110), (358, 150), (330, 167), (290, 140), (290, 70), (240, 45)]),
        lv=pol([(300, 28), (620, 28), (634, 95), (588, 148), (545, 148), (390, 200), (365, 165), (330, 105), (305, 45)]),
        ic=pol(
            [
                (642, 260),
                (700, 240),
                (760, 440),
                (765, 560),
                (735, 640),
                (690, 692),
                (560, 718),
                (500, 650),
                (600, 530),
                (645, 440),
            ]
        ),
    )
    reg = pol(
        [
            (912, 118),
            (858, 165),
            (832, 230),
            (818, 340),
            (842, 470),
            (882, 620),
            (916, 760),
            (936, 870),
            (980, 932),
            (1015, 938),
            (1054, 900),
            (1054, 150),
            (975, 124),
        ]
    )
    w, g = np.median(im[z][A["ic"]]), np.percentile(im[z][reg], 70)
    cx = reg & (im[z] > 0.5 * (w + g))
    print("white", w, "gray", g)
    N = [
        (
            "th",
            "thalamus",
            "UBERON:0010225",
            0.9,
            "large gray body at the third ventricle, dark lateral rim (external medullary lamina and reticular nucleus)",
        ),
        (
            "sn",
            "substantia nigra",
            "UBERON:0002038",
            0.65,
            "very dark, oblique, 10 by 4 mm, under the thalamus and above the crus; dark from iron. In front it seems to continue into the subthalamic nucleus, and behind a second dark body beside it is probably the red nucleus",
        ),
        ("cr", "cerebral crus", "UBERON:0002631", 0.6, "fiber band below the dark body, continuous with the internal capsule"),
        (
            "ic",
            "internal capsule",
            "UBERON:0001887",
            0.7,
            "fibers between thalamus and lentiform nucleus; its outer border runs into the white matter without an edge",
        ),
        ("pu", "putamen", "UBERON:0001874", 0.75, "bright body crossed by dark strands; it grows toward the front"),
        ("gp", "globus pallidus", "UBERON:0001875", 0.5, "dark wedge medial to the putamen (iron); only its rear tip"),
        (
            "ah",
            "hippocampus and amygdala",
            None,
            0.7,
            "bright gray at the bottom; the planes behind show the folds of the hippocampal head, the planes in front do not: the amygdala begins here, border not seen",
        ),
        (
            "ca",
            "caudate nucleus",
            "UBERON:0001873",
            0.75,
            "small gray body in the corner between ventricle and capsule, next to the thalamostriate vein",
        ),
        (
            "fx",
            "fornix",
            "UBERON:0000052",
            0.5,
            "thin band that hangs into the ventricle; torn, choroid plexus may be part of it",
        ),
        (
            "lv",
            "lateral ventricle",
            "UBERON:0002285",
            0.8,
            "empty space above the thalamus, open because the hemisphere was cut in the middle",
        ),
    ]
    ti = im[z] > 17.3
    print("floor", np.percentile(im[z], [1, 5, 10]))
    for k, n, t, cf, why in N:
        item("p8", n, planes(c, z, A[k] & (ti if k != "lv" else im[z] < 17.8), 1), cf, why, "outline by eye", t)
    item(
        "p8",
        "cortex of insula and operculum",
        planes(c, z, cx, 1),
        0.85,
        "bright band of 3 mm on both sides of the lateral sulcus",
        "region by eye, then grow: brighter than halfway to white matter",
        "UBERON:0000956",
    )
    Y = [
        ("thalamus", A["th"], "thalamus"),
        ("putamen", A["pu"], "putamen"),
        ("globus pallidus", A["gp"], "globus pallidus"),
        ("caudate nucleus", A["ca"], "caudate nucleus"),
        ("hippocampus and amygdala", A["ah"], None),
        ("cortex", cx, "c"),
    ]
    for n, m, k in Y:
        b = (
            np.isin(names[z], ["hippocampus", "amygdala"])
            if k is None
            else (np.char.endswith(names[z].astype(str), "cortex") & reg)
            if k == "c"
            else names[z] == k
        )
        cmp("p8", f"{n}, by eye against SynthSeg", m & ti, b)
    for n, k in (
        ("thalamus", ["thalamus"]),
        ("putamen", ["putamen"]),
        ("globus pallidus", ["globus pallidus"]),
        ("hippocampus and amygdala", ["hippocampus", "amygdala"]),
        ("ventral diencephalon (holds substantia nigra)", ["ventral diencephalon"]),
    ):
        item(
            "p8",
            n + " by SynthSeg",
            np.isin(names, k),
            0.6,
            "model for whole brains at 1 mm, run on this hemisphere and its mirror image",
            "SynthSeg (Apache-2.0, trained on synthetic images)",
            alt=True,
        )


for k in sys.argv[1:] or ["p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"]:
    globals()[k]()
import pickle

for t, v in OUT.items():
    pickle.dump(v, open(f"agent/out/items_{t}.pkl", "wb"))
f = "agent/out/compare.json"
import os

q = json.load(open(f)) if os.path.exists(f) else {}
q.update(CMP)
json.dump(q, open(f, "w"), indent=1)
