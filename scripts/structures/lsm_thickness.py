# slab thickness from single strips at level 5 (no stitching), along z and along the local surface normal
import pickle, re, os, numpy as np, zarr
from scipy import ndimage as ndi
from anyzoom.heldout import HeldOut

H = HeldOut.load()
Z = os.environ["DANDI_000108_COPY"] + "/"
A = pickle.load(open(os.environ["ANYZOOM_LABELS"] + "/data/a108.pkl", "rb"))
G = {}
import requests


def zv(a):
    j = requests.get(a.url + ".zattrs", timeout=60).json()["multiscales"][0]["datasets"][5]["coordinateTransformations"]
    return [t["scale"] for t in j if t["type"] == "scale"][0][-3:]


for a in A:
    m = re.match(r"(sub-[^/]+)/.*sample-([^_]+)_stain-YO_", a.path)
    if m and m[1] in ("sub-mEhm", "sub-U01hm15x", "sub-MITU01", "sub-MITU01h3") and not H.find("000108", a.path):
        G.setdefault((m[1], m[2]), []).append(a)
ks = (
    [k for k in G if "MITU" not in k[0]]
    + [k for k in G if k[0] == "sub-MITU01"][::15]
    + [k for k in G if k[0] == "sub-MITU01h3"][::5]
)
for k in sorted(ks):
    tz = []
    tn = []
    tl = []
    cut = []
    n = 0
    for a in G[k]:
        if not os.path.isdir(Z + a.object_id + "/5"):
            continue
        try:
            try:
                v = zarr.open_array(Z + a.object_id + "/5", mode="r")[:]
            except Exception:
                continue
            v = np.squeeze(v).astype(np.float32)
            vx = np.array(zv(a))
            n += 1
            g = ndi.gaussian_filter(v, 1)
            p = g.max(0)
            bg = np.percentile(g[g > 0], 2)
            if np.percentile(p, 90) < bg * 1.8:
                continue
            T = p > bg + 0.35 * (np.percentile(p, 95) - bg)
            T = ndi.binary_erosion(ndi.binary_opening(T, iterations=2), iterations=6)
            if T.sum() < 200:
                continue
            m = g > bg + 0.4 * (p - bg)[None]
            top = m.argmax(0)
            bot = m.shape[0] - 1 - m[::-1].argmax(0)
            run = (bot - top + 1) * vx[0]
            mid = ndi.gaussian_filter((top + bot) / 2 * vx[0], 3)
            gy, gx = np.gradient(mid, vx[1], vx[2])
            c = 1 / np.sqrt(1 + gy**2 + gx**2)
            tz.append(run[T])
            tn.append((run * c)[T])
            tl.append(np.degrees(np.arccos(c))[T])
            cut.append(((top <= 1) | (bot >= m.shape[0] - 2))[T])
        except Exception as e:
            print(k, repr(e)[:100])
    if tz:
        tz, tn, tl, cut = map(np.concatenate, (tz, tn, tl, cut))
        print(
            k,
            "strips",
            n,
            "| along z um p10/50/90",
            np.percentile(tz, [10, 50, 90]).round(),
            "| along normal",
            np.percentile(tn, [10, 50, 90]).round(),
            "| tilt deg median/p90",
            np.percentile(tl, [50, 90]).round(1),
            "| touches volume end",
            round(float(cut.mean()), 2),
            "| box z",
            round(v.shape[0] * vx[0]),
            flush=True,
        )
    else:
        print(k, "strips local", n, "no measurable tissue", flush=True)
