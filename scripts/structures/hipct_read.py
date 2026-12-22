import os
import zarr, numpy as np, sys, json

W = os.environ["ANYZOOM_LABELS"]


def level(n, l):
    return zarr.open_array(f"{W}/hip/{n}/{l}", mode="r")


def vox(n, l):
    a = json.load(open(f"{W}/hip/{n}/zarr.json"))["attributes"]
    ms = a["ome"]["multiscales"][0]
    f = {"millimeter": 1000, "micrometer": 1}[ms["axes"][-1]["unit"]] if "axes" in ms else 1
    return [f * x for x in ms["datasets"][l]["coordinateTransformations"][0]["scale"]][-3:]


if __name__ == "__main__":
    for n, l in (("hemi", 5), ("hemi", 4), ("stn", 4), ("slab", 3), ("zoom1", 5), ("zoom2", 5), ("stn_z3", 4), ("stn_z1low", 4)):
        try:
            a = level(n, l)[:]
            np.save(f"{W}/data/hip_{n}_{l}.npy", a)
            print(
                n,
                l,
                a.shape,
                vox(n, l),
                np.percentile(a[::2, ::2, ::2], [0, 1, 5, 25, 50, 75, 95, 99, 100]),
                (a == 0).mean().round(3),
                flush=True,
            )
        except Exception as e:
            print(n, l, repr(e)[:200])
