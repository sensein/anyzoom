import os
import sys, json, numpy as np

sys.path[:0] = ["data", "calib26"]
from anyzoom.structures.view import *
from hipct_read import level, vox

W = os.environ["ANYZOOM_LABELS"] + "/"
F = W + "repo/docs/figures/"


def save(im, n, w=1500):
    im = im.convert("RGB")
    im = im.resize((w, int(im.height * w / im.width))) if im.width > w else im
    im.save(F + n, quality=80, optimize=True)
    import os

    print(n, im.size, os.path.getsize(F + n) // 1024, "KB")


v = np.load(W + "data/S01_L2.npy").astype(np.float32)
L = np.load(W + "mri/cand_b.npy")
s = (200, 200)
a, b = (slice(40, 130), slice(45, 235)), (slice(50, 142), slice(85, 197))
full = percentile_display(v, (1, 99.9))
P = lambda x, r, d, l, t: panel(
    v[:, :, x][r], s, d, t + " " + d.text(), None if not l else L[:, :, x][r], 330, origin=(r[0].start, r[1].start)
)
save(
    sheet(
        [
            P(148, a, full, 0, "midbrain, full range:"),
            P(148, a, Display(6500, 19000), 0, "tissue window:"),
            P(148, a, Display(6500, 19000), 1, "labels:"),
            P(344, b, full, 0, "medulla, full range:"),
            P(344, b, Display(7000, 23000), 0, "tissue window:"),
            P(344, b, Display(7000, 23000), 1, "labels:"),
        ],
        3,
    ),
    "structures-mri-brainstem.jpg",
    1700,
)
h = level("hemi", 4)[360].astype(np.float32)
q = np.load(W + "hiplab/hemi_4.npy")[360]
z = np.load(W + "data/hip_zoom1_5.npy").astype(np.float32)
zl = np.load(W + "hiplab/zoom1_5.npy")
hs = (251.7,) * 2
k = percentile_display(np.load(W + "data/hip_hemi_5.npy"), (1, 99.5))
zs = (75.9,) * 2
zz = z[188]
zd = Display(*np.percentile(zz[zz > 0], [45, 99.3]), 0.8)
save(
    sheet(
        [
            panel(h, hs, k, "HiP-CT hemisphere, 252 um, full range: " + k.text(), None, 330),
            panel(h, hs, Display(28000, 30000), "tissue window: 28000 to 30000", None, 330),
            panel(h, hs, Display(28000, 30000), "cortex and white matter labels", q, 330),
            panel(zz, zs, percentile_display(z, (1, 99.5)), "midbrain scan, 76 um, full range", None, 330),
            panel(zz, zs, zd, "tissue window, gamma 0.8", None, 330),
            panel(zz, zs, zd, "red nucleus, peduncle, mammillary body", zl[188], 330),
        ],
        3,
    ),
    "structures-hipct.jpg",
    1700,
)
from layers_views import load
from layers_reference import ref

S = "I63"
vv, j, mm = load(S)
r, _ = ref(S)
m = np.load(W + f"calib26/{S}_r5.npy")
k0 = j["box_lo"][0] - j["crop_lo"][0] + 75
d = Display(1.33, 4.83)
sl = (slice(20, 360), slice(40, 300))
rr = r[k0]
mine = np.where(m[k0] == 3, 1, np.where(m[k0] == 1, 2, np.where(m[k0] == 2, 3, 0)))
save(
    sheet(
        [
            panel(vv[k0][sl], (mm, mm), d, "ex vivo MRI, 120 um", None, 480),
            panel(vv[k0][sl], (mm, mm), d, "human labels: white matter, infra, supra", rr[sl], 480),
            panel(vv[k0][sl], (mm, mm), d, "this method (specimen not used to choose it)", mine[sl], 480),
        ],
        3,
    ),
    "structures-mri-layers.jpg",
)
R = np.load(W + "lsm/corr_sub-MITU01_127_YO_L5.npz")
ll = np.load(W + "lsm/slab/lines_127_YO_L4.npy")
c = np.load(W + "lsm/corr_sub-MITU01_127_YO_L4.npz")["cm"]
from scipy import ndimage as ndi

D = Display(150, 400)
y = (slice(30, 230), slice(400, 675))
u = (slice(60, 460), slice(800, 1350))
e = np.load(W + "lsm/m127a_LEC_L1.npz")
ev = np.load(W + "lsm/lab_LEC.npz")["m"]
yo = np.load(W + "lsm/m127a_YO_L0.npz")
w0 = np.load(W + "lsm/lab0_YO.npz")
g = (slice(30, 190), slice(60, 290))
ex = e["v"].max(0).astype(np.float32)[60:240, 120:370]
yp = yo["v"][12][g].astype(np.float32)
save(
    sheet(
        [
            panel(R["raw"][y], (110.6 if 0 else 116.0, 82.0), D, "YO slab, 82 um, before correction", None, 330),
            panel(c[u], (58.0, 41.0), D, "corrected, 41 um", None, 330),
            panel(c[u], (58.0, 41.0), D, "mid-cortical band and dark rim", ndi.grey_dilation(ll, 3)[u], 330),
            panel(
                ex,
                (7.25, 5.13),
                percentile_display(ex, (2, 99.7)),
                "LEC, 5 um, maximum of 41 um + vessels",
                ev.any(0).astype(int)[60:240, 120:370],
                330,
            ),
            panel(yp, (3.63, 2.56), percentile_display(yp, (2, 99.7)), "YO, 2.6 um + bright blobs", w0["m"][12][g], 330),
            panel(yp, (3.63, 2.56), percentile_display(yp, (2, 99.7)), "YO, 2.6 um + synth-det3d v2", w0["w"][12][g], 330),
        ],
        3,
    ),
    "structures-lightsheet.jpg",
    1700,
)
b = np.load(W + "exv/v500.npy")
t = np.load(W + "exv/synthseg_g.npy")
o = np.load(W + "exv/armA.npy")
dd = Display(8, 44)
save(
    sheet(
        [
            panel(b[:, 185], (500, 500), dd, "ex vivo brain MRI, 500 um", None, 380),
            panel(b[:, 185], (500, 500), dd, "SynthSeg 2.0 robust", t[:, 185], 380),
            panel(b[:, 185], (500, 500), dd, "cortex and white matter refitted", o[:, 185], 380),
        ],
        3,
    ),
    "structures-mri-brain.jpg",
    1500,
)
