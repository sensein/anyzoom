"""Slabs of DANDI:000108 with the illumination correction of sensein/allineate, on the surface halfway through the slab.

    python slab_correct.py sub-MITU01:24:YO [...]

Estimates at level 5, applies at levels 5 and 4. Every refusal and warning goes to slabs/out/<slab>.json; a refused slab is not
forced. Needs a checkout of allineate (ALLINEATE), a copy of levels 4 and 5 (DANDI_ZARR) and the list of missing files."""

import sys, os, json, subprocess, traceback, numpy as np

A = os.environ["ALLINEATE"]
sys.path[:0] = [A + "/scripts", A + "/src"]
# A record of a finished run: it needs allineate at dffe7fe7 (46095360 before its history was rewritten), where the package is `hwseg`.
import illumination_eval as E
from hwseg import illumination as IL
from anyzoom.heldout import HeldOut

W = os.environ["ANYZOOM_LABELS"] + "/"
O = W + "slabs/out/"
H = HeldOut.load()
C = W + "slabs/cache"
MISS = [r.split("\t") for r in open(os.environ["DANDI_000108_MISSING"]).read().splitlines()[1:]]
commit = subprocess.run(["git", "-C", A, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
for t in sys.argv[1:]:
    sub, n, st = t.split(":")[:3]
    ses = (t.split(":") + [None])[3]
    rows = [
        r for r in E.asset_list(C, sub) if f"_sample-{n}_stain-{st}_run-1_" in r["path"] and r["path"].endswith("_SPIM.ome.zarr")
    ]
    assert rows and not any(H.find("000108", r["path"]) for r in rows), t
    rec = dict(
        slab=t,
        correction="sensein/allineate " + commit,
        missing_files=[dict(strip=m[6], levels=m[7], category=m[0]) for m in MISS if m[1] == sub and m[3] == n and m[4] == st],
    )
    tag = O + f"{sub}_{n}_{st}"
    try:
        S = E.load(C, sub, n, st, 5, session=ses)
        S4 = E.load(C, sub, n, st, 4, session=ses)
        both = {q["asset"] for q in S} & {q["asset"] for q in S4}
        rec["strips_without_both_levels"] = sorted(q["chunk"] for q in S + S4 if q["asset"] not in both)
        S, S4 = ([q for q in Z if q["asset"] in both] for Z in (S, S4))
        rec.update(
            positions=S[0]["note"],
            session=S[0]["session"],
            strips=len(S),
            strips_listed=len(rows),
            assets=[s["asset"] for s in S],
        )
        f = IL.estimate(E.strips_of(S), S[0]["scale"])
        rec.update(refused=None, warnings=f.record["warnings"], record={k: v for k, v in f.record.items() if k != "warnings"})
        open(tag + "_field.json", "w").write(f.to_json())
        for lev in (5, 4):
            Q = S if lev == 5 else S4
            sp = Q[0]["scale"]
            m = IL.stitch(E.with_model(f, Q), [s["tr"] for s in Q], sp)
            d = {str(k): IL.sheet(m, f, sp, k).astype(np.float32) for k in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)}
            x = (
                {}
                if lev == 4
                else dict(
                    raw=IL.sheet(IL.stitch([s["vol"] for s in Q], [s["tr"] for s in Q], sp), f, sp, 0.5).astype(np.float32),
                    tissue=f.tissue,
                )
            )
            np.savez_compressed(
                f"{tag}_L{lev}.npz",
                c=d["0.5"],
                mean=np.mean([d[k] for k in ("0.4", "0.45", "0.5", "0.55", "0.6")], 0),
                c35=d["0.35"],
                c65=d["0.65"],
                sp=sp,
                origin=np.min([s["tr"] for s in Q], 0),
                bg=f.background,
                **x,
            )
            rec[f"L{lev}"] = dict(shape=d["0.5"].shape, voxel_um=[float(q) for q in sp])
    except (ValueError, SystemExit) as e:
        rec["refused"] = str(e)
    except Exception:
        rec["refused"] = "error in this program, not a refusal: " + traceback.format_exc()[-600:]
    json.dump(rec, open(tag + ".json", "w"), indent=1, default=lambda q: q.tolist() if hasattr(q, "tolist") else str(q))
    print(
        t,
        "REFUSED " + rec["refused"] if rec["refused"] else ("ok", rec["warnings"], rec["positions"], len(rec["missing_files"])),
        flush=True,
    )
