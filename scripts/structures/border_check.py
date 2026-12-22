import sys
from review_compare import *
from skimage import measure as M
from border_mri_plane import position


def field(n, key, P=0.12):
    r = np.load(f"redo/reg_{n}.npz")
    m = r["m_" + key]
    T = ndi.binary_opening(m > np.log(3.0 + 2.4), iterations=2)
    l, k = ndi.label(T)
    c = np.bincount(l.ravel())
    c[0] = 0
    T = (c > 25 / P**2)[l]
    h, k = ndi.label(~T)
    c = np.bincount(h.ravel())
    T |= (c < 1.5 / P**2)[h]
    t, gap = position(m, T)
    d = ndi.distance_transform_edt(T) * P
    return np.where((d < 0.9), np.maximum(t, 1.0), t), T, r


def lines(n, key, lev=0.5, P=0.12):
    t, T, r = field(n, key)
    return [(c[:, ::-1] + 0.5) * P for c in M.find_contours(ndi.gaussian_filter(t, 1), lev) if len(c) > 25]


if __name__ == "__main__":
    for n in ("24", "127"):
        for key in ("affine", "fit"):
            for lev in (0.35, 0.5, 0.65):
                tr = cKDTree(np.concatenate([dense(l) for l in lines(n, key, lev)]))
                o = []
                for (s, i), (a, ls) in L.items():
                    if s == n and ls:
                        q = np.concatenate([dense(l) for l in ls])
                        o.append(f"{n}-{i} {np.median(tr.query(q)[0]):.2f}/{np.percentile(tr.query(q)[0], 90):.2f}")
                print(n, key, lev, "drawn line to border, median/90%:", o)
