"""White matter of a slab from the MRI of the same brain, carried over by the transforms of allineate#234, so that it does not depend on
the brightness of the slab."""

import json, re, glob, os, importlib.util, sys, numpy as np
from scipy import ndimage as ndi

SA = os.environ["SLAB_ALIGN"] + "/"
sp_ = importlib.util.spec_from_file_location("sectr", SA + "wt-align/src/hwseg/section_transform.py")
ST = importlib.util.module_from_spec(sp_)
sys.modules["sectr"] = ST
sp_.loader.exec_module(ST)
REC = json.load(open(SA + "data/transforms_all.json"))
D = REC["sections"]
AFF = np.array(
    json.load(open(SA + "dandi108/000108/derivatives/EPIC/sub-MITU01/ses-MRI/anat/sub-MITU01_ses-MRI_flip-2_VFA.json"))["Affine"][
        "nifti_voxel_to_scanner_RAS_mm"
    ]
)
INV = np.linalg.inv(AFF)
VOL = np.load(SA + "data/mri/flip2_012.npy", mmap_mode="r")
PX = 0.24
MARGIN = float(os.environ.get("MARGIN", 1.0))  # mm that both masks stay away from the border


def link(q, key):
    return ST.Link(np.array(q[key]["matrix"], float))


def mri_on_slab(s, shape, sp):
    """MRI at the pixels (PX mm) of the slab frame."""
    q = D[s]
    H, W = int(shape[0] * sp[1] / 1000 / PX), int(shape[1] * sp[2] / 1000 / PX)
    x, y = np.meshgrid((np.arange(W) + 0.5) * PX, (np.arange(H) + 0.5) * PX)
    ph = link(q, "slab").inverse(np.stack([x, y], -1))
    r = link(q, "mri").forward(ph)
    i = r @ INV[:3, :3].T + INV[:3, 3]
    lo = np.maximum(np.floor(i.reshape(-1, 3).min(0)).astype(int) - 3, 0)
    hi = np.minimum(np.ceil(i.reshape(-1, 3).max(0)).astype(int) + 4, VOL.shape)
    v = np.asarray(VOL[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], np.float32)
    return ndi.map_coordinates(ndi.gaussian_filter(v, 0.7), np.moveaxis(i - lo, -1, 0), order=1, cval=0.0)


def on_grid(a, sp, shape):
    H, W = shape
    yy, xx = np.meshgrid(
        (np.arange(H) + 0.5) * PX * 1000 / sp[1] - 0.5, (np.arange(W) + 0.5) * PX * 1000 / sp[2] - 0.5, indexing="ij"
    )
    return ndi.map_coordinates(a.astype(np.float32), [yy, xx], order=1)


def classes(m, slab_tissue):
    """1 white matter, 2 cortex near their common border, from the MRI alone: cortex is the brighter one there. Rims and everything far from
    the border (deep nuclei, fused places) stay 0. slab_tissue only limits where the slab has tissue."""
    f = lambda a, s: ndi.gaussian_filter(a.astype(np.float32), s / PX)
    T = ndi.binary_opening(m > 19.5, iterations=1)
    l, n = ndi.label(T)
    k = np.bincount(l.ravel(), minlength=n + 1)
    k[0] = 0
    T = (k > 25 / PX**2)[l]
    hole, _ = ndi.label(~T)
    k = np.bincount(hole.ravel())
    T |= (k < 1 / PX**2)[hole] & ~T
    g = np.where(T, np.log(np.maximum(m, 1)), 0)
    d = ndi.distance_transform_edt(T) * PX
    w = np.maximum(f(T, 4), 0.02)
    mu = f(g, 4) / w
    sd = np.sqrt(np.maximum(f(np.where(T, (g - mu) ** 2, 0), 4) / w, 1e-6))
    z = np.where(T, (f(g, 0.25) - mu) / np.maximum(sd, 0.04), 0)
    C = (z > 0.3) & (d > 0.7)
    W = (z < -0.3) & (d > 1.8)
    W = ndi.binary_opening(W, iterations=1)
    C = ndi.binary_opening(C, iterations=1)
    gray = ndi.binary_opening(T & (z > 0), iterations=1)
    pale = ndi.binary_opening(T & (z <= 0) & (d > 1.2), iterations=1)
    inside = ndi.distance_transform_edt(~pale) * PX
    beyond = ndi.distance_transform_edt(~gray) * PX
    o = np.zeros(m.shape, np.uint8)
    st = ndi.distance_transform_edt(slab_tissue) * PX > 0.7
    ring = ndi.distance_transform_edt(~(W & (beyond > MARGIN))) * PX
    o[C & (inside > MARGIN) & (ring < 5) & st] = 2
    o[W & (beyond > MARGIN) & (beyond < 5) & st] = 1
    return o


def auc(w, c):
    r = np.concatenate([w, c]).argsort(kind="stable").argsort(kind="stable")
    return float((r[: len(w)].mean() - (len(w) - 1) / 2) / len(c))


def geometry(t):
    """Fallback without any image: far from the surface against near it."""
    t = ndi.binary_fill_holes(t)
    l, n = ndi.label(t)
    k = np.bincount(l.ravel())
    k[0] = 0
    t = t & (k > 25 / PX**2)[l]
    d = ndi.distance_transform_edt(t) * PX
    return np.where((d > 0.7) & (d < 2.2), 2, np.where((d > 4.5) & (d < 9), 1, 0)).astype(np.uint8)


def measure(c, b, o):
    """Chance that white matter is brighter than cortex, the ratio of the medians above background, and in how many 10 mm tiles white is brighter."""
    w, g = c[o == 1], c[o == 2]
    if len(w) < 300 or len(g) < 300:
        return None
    n = int(10 / PX)
    t = []
    for i in range(0, c.shape[0], n):
        for j in range(0, c.shape[1], n):
            q, v = o[i : i + n, j : j + n], c[i : i + n, j : j + n]
            if (q == 1).sum() > 60 and (q == 2).sum() > 60:
                t.append(auc(v[q == 1], v[q == 2]))
    return dict(
        auc=auc(w, g),
        local=float(np.median(t)) if t else None,
        tiles=len(t),
        tiles_white_brighter=float(np.mean(np.array(t) > 0.5)) if t else None,
        ratio=float((np.median(w) - b) / max(np.median(g) - b, 0.5)),
        white=float(np.median(w)),
        cortex=float(np.median(g)),
        n=[len(w), len(g)],
    )
