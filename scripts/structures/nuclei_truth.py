import os
import zipfile, io, sys, numpy as np, tifffile, json, onnxruntime as ort
from scipy import ndimage as ndi
from anyzoom.structures.blobs import *
from anyzoom.structures.view import *

z = zipfile.ZipFile("cs3d/gt.zip")
img = lambda c: tifffile.imread(io.BytesIO(z.read(f"DATASET_WITH_GT/c{c}image.tif")))
S = (5.0, 1.7, 1.7)
K = 9.0


def net(v):
    import os

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    s = ort.InferenceSession("tools/sd/synth-det3d.onnx", so, providers=["CPUExecutionProvider"])
    x = np.log1p(v.astype(np.float32))
    a, b = np.percentile(x, [1, 99])
    x = ((x - a) / max(b - a, 0.5)).astype(np.float32)
    P = np.zeros(v.shape, np.float32)
    D = P.copy()
    W = P.copy()
    T = (16, 64, 64)
    st = (8, 32, 32)
    pad = [(0, max(0, t - n)) for t, n in zip(T, v.shape)]
    X = np.pad(x, pad, mode="reflect")
    g = [sorted({*range(0, max(n - t, 0) + 1, q), max(n - t, 0)}) for n, t, q in zip(X.shape, T, st)]
    for i in g[0]:
        for j in g[1]:
            for k in g[2]:
                p, d = s.run(None, {"x": X[None, None, i : i + 16, j : j + 64, k : k + 64]})
                sl = (slice(i, i + 16), slice(j, j + 64), slice(k, k + 64))
                P[sl] += p[0, 0]
                D[sl] += d[0, 0]
                W[sl] += 1
    P /= W
    D /= W
    m = P > 0.5
    pk = (D == ndi.maximum_filter(D, 3)) & m & (D > 0.2)
    l, n = ndi.label(pk)
    c = np.array(ndi.center_of_mass(pk, l, range(1, n + 1))).round().astype(int).reshape(-1, 3)
    return c, m


if sys.argv[1] == "pred":
    R = {}
    for c in range(1, 6):
        v = img(c)
        a, s = detect_blobs(v, S, K)
        m = blob_masks(v, a, S)
        n, nm = net(v)
        np.savez_compressed(f"cs3d/p{c}.npz", a=a, s=s, m=m, n=n, nm=nm)
        print(c, len(a), len(n), flush=True)
    ps = []
    for c in (1, 3):
        v = img(c).astype(np.float32)
        p = np.load(f"cs3d/p{c}.npz")
        k = v.shape[0] // 2
        d = percentile_display(v[k], (1, 99.8), 0.8)
        ps += [
            panel(v[k], (1, 1), d, f"c{c} arm A", (p["m"][k] > 0).astype(int), 480),
            panel(v[k], (1, 1), d, f"c{c} synth-det3d", p["nm"][k].astype(int), 480),
        ]
    sheet(ps, 2).save("renders/cs/pred.png")
else:
    for w, F in (("a", "p"), ("a", "r2_")):
        t = np.zeros(3)
        f = []
        for c in range(1, 6):
            L = tifffile.imread(io.BytesIO(z.read(f"DATASET_WITH_GT/labels/c{c}labels_new_label.tif")))
            p = np.load(f"cs3d/{F}{c}.npz")
            q = p[w]
            near = ndi.distance_transform_edt(L == 0, sampling=(1 / 3, 1, 1), return_distances=True, return_indices=True)
            hit = np.where(near[0][tuple(q.T)] <= 1, L[tuple(near[1][(slice(None), *q.T)])], 0)
            n = len(np.unique(L)) - 1
            tp = len(set(hit[hit > 0]))
            m = (p["m"] > 0) if w == "a" else p["nm"]
            di = 2 * (m & (L > 0)).sum() / (m.sum() + (L > 0).sum())
            f.append([tp / len(q), tp / n, 2 * tp / (len(q) + n), di, n])
            t += [tp, len(q), n]
        print(
            F,
            np.round(f, 3).tolist(),
            "pooled P %.3f R %.3f F1 %.3f" % (t[0] / t[1], t[0] / t[2], 2 * t[0] / (t[1] + t[2])),
            "mask Dice mean %.3f" % np.mean([x[3] for x in f]),
        )
