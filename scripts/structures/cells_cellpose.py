"""Cellpose-SAM on nuclei with human labels (CellSeg3D) and on YO and NN crops of DANDI:000108. Settings were fixed before scoring.

Nuclei are 3 to 6 voxels wide here, below the 7.5 pixels the model was trained on, so `volume` and `planes` enlarge the image first."""

import os, sys, io, glob, time, zipfile, numpy as np, tifffile, torch
from scipy import ndimage as ndi
from cellpose import models

W = os.environ["ANYZOOM_LABELS"] + "/"
net = models.CellposeModel(gpu=True, pretrained_model=W + "tools/cellpose/cpsam_v2")


def run(v, um, d_um, mode):
    """v (z,y,x), voxel size, diameter of a nucleus in um -> instance labels on the grid of v.
    volume: cubic voxels with 15 per nucleus, flows from planes in three directions. planes: 30 pixels per nucleus in each plane, objects
    joined between planes. plain: the voxels as they are, in three directions, with no size given."""
    p = min(um[1:])
    x = v.astype(np.float32)
    if mode == "volume":
        k = [u * 15 / d_um for u in um]
    elif mode == "planes":
        k = [1.0] + [u * 30 / d_um for u in um[1:]]
    else:
        k = [1.0, um[1] / p, um[2] / p]
    x = ndi.zoom(x, k, order=1)
    if mode == "planes":
        m = net.eval(x, do_3D=False, z_axis=0, stitch_threshold=0.25, batch_size=64)[0]
    else:
        m = net.eval(x, do_3D=True, z_axis=0, anisotropy=1.0 if mode == "volume" else um[0] / p, batch_size=64)[0]
    m = np.asarray(m)
    if m.shape != v.shape:
        i = [np.minimum(((np.arange(n) + 0.5) * s / n).astype(int), s - 1) for n, s in zip(v.shape, m.shape)]
        m = m[np.ix_(*i)]
    return m.astype(np.int32)


jobs = []
z = zipfile.ZipFile(W + "cs3d/gt.zip")
if "cs" in sys.argv:
    jobs += [
        (f"cs3d_c{c}", tifffile.imread(io.BytesIO(z.read(f"DATASET_WITH_GT/c{c}image.tif"))), (5.0, 1.7, 1.7), 9.0)
        for c in range(1, 6)
    ]
for a in sys.argv[1:]:
    if a.endswith(".npz"):
        q = np.load(a)
        st = "NN" if "_NN_" in a else "YO"
        jobs.append((a.split("/")[-1][:-4], q["v"], tuple(map(float, q["vox"])), 15.0 if st == "NN" else 14.0))
for k in ("planes", "plain", "volume"):
    for n, v, um, d in jobs:
        f = W + f"cells/{n}_{k}.npz"
        if os.path.exists(f):
            continue
        t = time.time()
        m = run(v, um, d, k)
        np.savez_compressed(f, m=m)
        print(n, k, v.shape, "found", len(np.unique(m)) - 1, "%.0f s" % (time.time() - t), flush=True)
