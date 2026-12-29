"""Slabs with the strip and illumination correction of sensein/allineate (issue 233): volume and mid-surface at levels 5 and 4."""

import sys, os, json, numpy as np

A = os.environ["ALLINEATE_ILLUM"]
sys.path[:0] = [A + "/scripts", A + "/src"]
os.environ["DANDI_ZARR"] = os.environ["DANDI_000108_COPY"]
# A record of a finished run: it needs allineate from before December 29, 2026, for example dffe7fe7, where the package is `hwseg`.
import illumination_eval as E
from hwseg import illumination as IL
from anyzoom.heldout import HeldOut

W = os.environ["ANYZOOM_LABELS"] + "/"
H = HeldOut.load()
miss = open(os.environ["DANDI_000108_MISSING"]).read()
for t in sys.argv[1:] if __name__ == "__main__" else []:
    sub, n, st = t.split(":")
    path = f"{sub}/ses-x/micr/{sub}_ses-x_sample-{n}_stain-{st}_run-1_SPIM.ome.zarr"
    assert H.find("000108", path) is None, path
    print(t, "rows in the missing-file list:", sum((f"\t{n}\t{st}\t" in r) and (f"\t{sub}\t" in r) for r in miss.splitlines()))
    S = E.load(W + "lsm/cache", sub, n, st, 5)
    sp = S[0]["scale"]
    f = IL.estimate(E.strips_of(S), sp)
    v = E.with_model(f, S)
    m = IL.stitch(v, [s["tr"] for s in S], sp)
    raw = IL.stitch([s["vol"] for s in S], [s["tr"] for s in S], sp)
    c = {d: IL.sheet(m, f, sp, d) for d in (0.35, 0.5, 0.65)}
    np.savez_compressed(
        f"{W}lsm/corr_{sub}_{n}_{st}_L5.npz",
        m=m.astype(np.float32),
        raw=IL.sheet(raw, f, sp, 0.5),
        c=c[0.5],
        c1=c[0.35],
        c2=c[0.65],
        tissue=f.tissue,
        bg=f.background,
        sp=sp,
        origin=np.min([s["tr"] for s in S], 0),
        assets=[s["asset"] for s in S],
        note=S[0]["note"],
    )
    print(t, m.shape, sp, S[0]["note"], np.percentile(c[0.5][f.tissue], [1, 50, 99]), flush=True)
