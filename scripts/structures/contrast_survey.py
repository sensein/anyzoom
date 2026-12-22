import sys
from contrast_base import *
from concurrent.futures import ProcessPoolExecutor
from anyzoom.heldout import HeldOut

H = HeldOut.load()
AS = json.load(open(SA + "data/assets108.json"))
V = json.load(open(SA + "stack/verdict.json"))
GEO = {}


def one(f):
    sub, n, st, ses = re.search(r"(sub-MITU01(?:h3)?)_([^_]+)_([A-Z]+)_([^.]+)\.npz", f).groups()
    p = [a["path"] for a in AS if f"{sub}_ses-{ses}_sample-{n}_stain-{st}_" in a["path"] and a["path"].endswith("_SPIM.ome.zarr")]
    assert not p or not any(H.find("000108", q) for q in p), f
    assert not re.match(r"15[567]", n) or sub != "sub-MITU01", f
    d = np.load(f)
    sp = d["sp"]
    b = float(d["b"])
    t0 = d["tissue"]
    r = dict(
        sub=sub,
        n=n,
        stain=st,
        ses=ses,
        voxel=float(sp[2] / 32),
        b=b,
        tissue_mm2=float(t0.sum() * sp[1] * sp[2] / 1e6),
        signal=float(np.median(d["cor"][t0]) - b) if t0.any() else None,
    )
    q = D.get(n) if sub == "sub-MITU01" else None
    shape = (int(t0.shape[0] * sp[1] / 1000 / PX), int(t0.shape[1] * sp[2] / 1000 / PX))
    same = bool(q and q["slab"]["session"] == ses)
    r["placed"] = "yes" if same and n in V["passed"] else ("checks failed" if same else "no")
    if same:
        m = mri_on_slab(n, t0.shape, sp)
        shape = m.shape
    t = on_grid(t0, sp, shape) > 0.5
    c = on_grid(d["cor"], sp, shape)
    w = on_grid(d["raw"], sp, shape)
    r["geometry"] = measure(c, b, geometry(t))
    if same:
        o = classes(m, t)
        r["mri"] = measure(c, b, o)
        r["mri_stored"] = measure(w, b, o)
        np.savez_compressed(f"contrast/m_{n}_{st}.npz", c=c.astype(np.float32), o=o, t=t)
    return r


if __name__ == "__main__":
    F = sorted(f for f in glob.glob(SA + "sweep2/sub-MITU01*") if "_NN_" in f or "_YO_" in f)
    print(len(F))
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(one, F))
    json.dump(R, open("contrast/all.json", "w"), indent=0)
    print(len(R), {k: sum(r["placed"] == k for r in R) for k in ("yes", "checks failed", "no")})
