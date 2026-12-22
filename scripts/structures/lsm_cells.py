"""YO at level 0: arm A (blobs) and the project's synth-det3d on the same 24 planes. Counts per mm3, agreement, and views."""

import os, numpy as np, onnxruntime as ort
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import watershed
from anyzoom.structures.blobs import *
from anyzoom.structures.view import *

W = os.environ["ANYZOOM_LABELS"] + "/lsm/"
ps = []


def net(v, tz=16):
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    s = ort.InferenceSession(W + "../tools/sd/synth-det3d.onnx", so, providers=["CPUExecutionProvider"])
    x = np.log1p(v.astype(np.float32))
    a, b = np.percentile(x, [1, 99])
    x = ((x - a) / max(b - a, 0.5)).astype(np.float32)
    n = [-(-q // m) * m for q, m in zip(v.shape, (4, 8, 8))]
    X = np.pad(x, [(0, p - q) for p, q in zip(n, v.shape)], mode="reflect")
    P = np.zeros(X.shape, np.float32)
    D = P.copy()
    C = P.copy()
    g = [sorted({*range(0, max(q - t, 0) + 1, h), max(q - t, 0)}) for q, t, h in zip(X.shape, (16, 128, 128), (8, 64, 64))]
    for i in g[0]:
        for j in g[1]:
            for k in g[2]:
                sl = (slice(i, i + 16), slice(j, j + 128), slice(k, k + 128))
                p, d = s.run(None, {"x": X[sl][None, None]})
                P[sl] += p[0, 0]
                D[sl] += d[0, 0]
                C[sl] += 1
    q = tuple(slice(0, t) for t in v.shape)
    return (P / C)[q], (D / C)[q]


for st in ("YO", "NN", "LEC"):
    d = np.load(W + f"m127a_{st}_L0.npz")
    v = d["v"].astype(np.float32)
    x = d["vox"]
    S = [4.6 / q for q in x]
    vol = np.prod(v.shape) * np.prod(x) / 1e9
    a, s = detect_blobs(v, S, 3.0)
    m = blob_masks(v, a, S, reach=2.2, height=0.4)
    P, D = net(v)
    fg = P > 0.6
    l, n = ndi.label((D > 0.4) & fg)
    w = watershed(-D, l, mask=fg)
    sz = np.bincount(w.ravel())
    w[sz[w] * np.prod(x) < 50] = 0
    ids = np.unique(w[w > 0])
    c = np.array(ndi.center_of_mass(w > 0, w, ids)) if len(ids) else np.zeros((0, 3))
    t = cKDTree(a * x)
    dd, _ = t.query(c * x) if len(c) else (np.array([]), 0)
    print(
        st,
        "arm A %d (%.0f/mm3)" % (len(a), len(a) / vol),
        "net %d (%.0f/mm3)" % (len(c), len(c) / vol),
        "net with an arm A centre within 10 um %.2f" % (dd < 10).mean() if len(c) else "",
        flush=True,
    )
    np.savez_compressed(W + f"lab0_{st}.npz", m=m, a=a, s=s, w=w, c=c)
    b = (slice(30, 190), slice(60, 290))
    z = 12
    q = percentile_display(v[z][b], (2, 99.7))
    ps += [
        panel(v[z][b], (x[1], x[2]), q, f"{st} L0 " + q.text(), None, 470),
        panel(v[z][b], (x[1], x[2]), q, "arm A", m[z][b], 470),
        panel(v[z][b], (x[1], x[2]), q, "synth-det3d v2", w[z][b], 470),
    ]
sheet(ps, 3).save(W + "../renders/lsm/cells2.png")
