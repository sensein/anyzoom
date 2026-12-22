import sys
from border_build import *


def grain(n, st, s=0.18):
    """How grainy the image is: spread of the finest detail against the local brightness. Cells make cortex grainy; fibers are smooth."""
    d = np.load(f"slabs/out/sub-MITU01_{n}_{st}_L4.npz")
    sp = d["sp"][1:] / 1000
    c = np.nan_to_num(d["c"]).astype(np.float32) - float(d["bg"])
    f = lambda a, q: ndi.gaussian_filter(a, (q / sp[0], q / sp[1]))
    med = np.median(c[c > 0.3 * np.percentile(c, 99)])
    T = f(c, 0.08) > 0.3 * med
    h = c - ndi.gaussian_filter1d(ndi.gaussian_filter1d(c, 0.05 / sp[1], axis=1), 0.05 / sp[0], axis=0)
    h = h - ndi.uniform_filter1d(h, 81, axis=1)  # the last step takes out lines along the strips
    v = np.minimum(h**2, np.percentile(h[T] ** 2, 97))
    w = f(T.astype(np.float32), s) + 1e-3
    m = f(c * T, s) / w
    return np.log(np.maximum(f(v * T, s) / w, 1e-3)) * 0.5 - np.log(np.maximum(m, 1)), T, sp, c


if __name__ == "__main__":
    from anyzoom.structures.view import *

    ps = []
    for n, st in (("127", "YO"), ("24", "NN")):
        g, T, sp, c = grain(n, st)
        b = T & (ndi.distance_transform_edt(T, sampling=sp) > 0.3)
        print(n, np.percentile(g[b], [1, 25, 50, 75, 99]).round(2))
        ps.append(
            panel(
                np.where(b, g, g[b].min()),
                (sp[0] * 1000, sp[1] * 1000),
                Display(*np.percentile(g[b], [3, 97])),
                f"{n} {st} grain",
                None,
                1500,
            )
        )
    sheet(ps, 1).save("redo/grain.png")
