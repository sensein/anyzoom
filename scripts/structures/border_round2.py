"""Round 2: the lines of the person against the second labels, and the dark band of YO across these lines."""

import sys
import json, re
from border_grain import *
import border_profile as PF


def answers(f):
    out = {}
    for l in open(f).read().splitlines():
        m = re.match(r"(\d+)-(\d+)(\*?) (right|off a little|wrong|can't tell|no answer)(.*)", l)
        if m:
            q = re.search(r"line (.+)$", m[5])
            c = [x.strip() for x in m[5].split("|") if x.strip() and not x.strip().startswith("line")]
            out[m[1], int(m[2])] = dict(
                answer=m[4],
                doubt=bool(m[3]),
                comment=c[0] if c else "",
                lines=[np.array([[float(v) for v in p.split(",")] for p in s.split()]) for s in q[1].split(" ; ")] if q else [],
            )
    return out


def signed(lab, sp, p):
    dC = ndi.distance_transform_edt(lab != 2, sampling=sp)
    dW = ndi.distance_transform_edt(lab != 1, sampling=sp)
    s = np.where(lab == 2, dW, np.where(lab == 1, -dC, 99))
    v = ndi.map_coordinates(s, [p[:, 1] / sp[0] - 0.5, p[:, 0] / sp[1] - 0.5], order=1)
    return v


if __name__ == "__main__":
    A = answers("review2/answers2.txt")
    PF.L = {k: (a["answer"], a["lines"]) for k, a in A.items()}
    for n in ("24", "127"):
        z = np.load(f"redo/new_{n}.npz")
        lab, sp = z["L"], z["sp"][1:] / 1000
        R = []
        D_ = []
        for (s, i), a in A.items():
            if s != n:
                continue
            for j, l in enumerate(a["lines"]):
                v = signed(lab, sp, PF.resample(l))
                v = v[abs(v) < 50]
                (D_ if a["doubt"] else R).append(v)
                print(
                    f"{n}-{i}{'*' if a['doubt'] else ''} line {j + 1} {len(v) * 0.1:.1f} mm: signed median {np.median(v):+.2f}, |d| median {np.median(abs(v)):.2f}, 90% {np.percentile(abs(v), 90):.2f}"
                )
        for t, q in (("random", R), ("doubtful", D_)):
            v = np.concatenate(q)
            print(
                n,
                t,
                "%.0f mm: signed median %+.2f, |d| median %.2f 90%% %.2f within 0.2 mm %.0f %% within 0.3 %.0f %%"
                % (
                    len(v) * 0.1,
                    np.median(v),
                    np.median(abs(v)),
                    np.percentile(abs(v), 90),
                    100 * np.mean(abs(v) <= 0.2),
                    100 * np.mean(abs(v) <= 0.3),
                ),
            )
    g, T, s4, c = grain("127", "YO")
    b = ndi.gaussian_filter(c, 1.0)
    B = []
    Gr = []
    for name, p, nr in PF.frames("127"):
        if "-10" in name:
            continue
        x = p[:, None, :] + PF.OFF[None, :, None] * nr[:, None, :]
        ij = [x[..., 1] / s4[0] - 0.5, x[..., 0] / s4[1] - 0.5]
        vb = ndi.map_coordinates(b, ij, order=1)
        B.append(vb / np.median(vb, axis=1)[:, None])
        Gr.append(ndi.map_coordinates(g, ij, order=1))
        m = np.median(B[-1], 0)
        k = (PF.OFF > -0.9) & (PF.OFF < 0.9)
        print("  127 YO", name, "darkest within 0.9 mm at %+.2f mm" % PF.OFF[k][m[k].argmin()])
    m = np.median(np.concatenate(B), 0)
    print("YO brightness -1.2..1.2 step .2:", m[10:-9:5].round(3))
    m = np.median(np.concatenate(Gr), 0)
    print("graininess:", (m - m.mean())[10:-9:5].round(2))
