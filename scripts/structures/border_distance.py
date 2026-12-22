"""Signed distance from the lines a person drew to a label border: + means that the label puts the border deeper, into white matter (cortex too thick)."""

import sys
from border_profile import *


def signed(lab, sp, p, cap=1.5):
    dC = ndi.distance_transform_edt(lab != 2, sampling=sp)
    dW = ndi.distance_transform_edt(lab != 1, sampling=sp)
    s = np.where(lab == 2, dW, np.where(lab == 1, -dC, np.nan))
    v = ndi.map_coordinates(np.nan_to_num(s, nan=99), [p[:, 1] / sp[0] - 0.5, p[:, 0] / sp[1] - 0.5], order=1)
    v = v[abs(v) < 90]
    return v


def table(tag, get):
    for n in ("24", "127", "164"):
        lab, sp = get(n)
        if lab is None:
            continue
        A = []
        for name, p, nr in frames(n):
            v = signed(lab, sp, p)
            A.append(v)
            print(
                "   ",
                tag,
                name,
                "%.1f mm: signed median %+.2f, |d| median %.2f 90%% %.2f"
                % (len(p) * 0.1, np.median(v), np.median(abs(v)), np.percentile(abs(v), 90)),
            )
        v = np.concatenate(A)
        print(
            tag,
            n,
            "all %.0f mm: signed median %+.2f mm, |d| median %.2f, 90%% %.2f, in labeled cortex %.0f %%"
            % (len(v) * 0.1, np.median(v), np.median(abs(v)), np.percentile(abs(v), 90), 100 * (v > 0).mean()),
            flush=True,
        )


def first(n):
    z = np.load(f"slabs/final_{n}.npz")
    return z["L"], z["sp"][1:] / 1000


def second(n):
    import os

    f = f"redo/new_{n}.npz"
    if not os.path.exists(f):
        return None, None
    z = np.load(f)
    return z["L"], z["sp"][1:] / 1000


if __name__ == "__main__":
    table("first", first)
    table("second", second)
