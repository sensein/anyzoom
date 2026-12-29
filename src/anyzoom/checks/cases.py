"""Modeling use cases by data geometry (issue #155) and their benchmark manifests.

Data brought into annotation comes in four geometries. Each case is derived from snapshot-bank v1 views
(16 x 128 x 128, z y x) by keeping planes and blanking voxels; nothing is resampled in-plane, so a case row is a
recipe (which planes are kept, which box is missing) applied to a bank view when it is loaded:

- ``vol3d``: 3-D volume, no gaps. The view as stored. Views with chunks missing in DANDI are left out (they are
  ``vol3d_gaps`` rows).
- ``vol3d_gaps``: 3-D volume, small gaps. One simulated gap per view, either 1-2 missing planes (not adjacent) or
  one missing chunk-like box (4-8 planes x 32-64 x 32-64 voxels), plus the bank's views with real missing chunks
  (``gap_kind=real``, where the missing voxels are the zeros in the data).
- ``stack2d_gaps``: 2-D stack with gaps. Every ``s``-th plane along z (variants s2, s4, s8, with a random offset), so
  the plane spacing is 2-8 times the z voxel size and 50-88 % of the planes are missing. The bank's 16-plane depth
  caps the spacing at 8 planes; sparser section series need taller boxes streamed from DANDI.
- ``plane2d``: single 2-D plane. The middle plane (index 8 of 16, as in the public sample).

Missing voxels are zeros, the bank's "no data" value, so a masked view looks to a model the way a DANDI view with
missing chunks does. Splits come from ``splits.json`` through ``snapshot.split_of``: the held-out donor and slab stay
held out, and the case manifest's ``split`` column is checked against them when the manifest is joined to the bank.

``python -m anyzoom.checks.cases build --out snapshot-bank/v1/cases`` writes one ``<case>.csv.gz`` per case and
``summary.json``. The build is deterministic (seed ``SEED`` and the view id); a test checks the committed files
against a rebuild."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
from collections import Counter

import numpy as np

from . import snapshot as S

SEED = 20261220
NZ = 16  # planes per bank view
CASES = ("vol3d", "vol3d_gaps", "stack2d_gaps", "plane2d")
CASE_INFO = {
    "vol3d": "3-D volume, no gaps",
    "vol3d_gaps": "3-D volume, small gaps (1-2 missing planes or one missing chunk-like box; real missing chunks)",
    "stack2d_gaps": "2-D stack with gaps (every s-th plane, s = 2, 4, 8)",
    "plane2d": "single 2-D plane (the middle plane)",
}
STRIDES = (2, 4, 8)
LAYOUTS = ("masked", "compact")  # compact: only the kept planes (uniform plane sets)
FIELDS = [
    "view_id",
    "case",
    "variant",
    "split",
    "donor",
    "stain",
    "level",
    "tissue",
    "voxel_z_um",
    "voxel_y_um",
    "voxel_x_um",
    "plane_spacing_um",
    "n_planes",
    "kept_planes",
    "gap_kind",
    "gap_box",
    "gap_fraction",
    "fov_z_um",
    "fov_y_um",
    "fov_x_um",
    "seed",
]
SPLITS = ("train", "heldout_subject", "heldout_slab")
BENCH_SPLITS = ("heldout_subject", "heldout_slab")
DEFAULT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "snapshot-bank",
    S.BANK_VERSION,
    "cases",
)


def _planes(s):
    return [int(v) for v in str(s).split(";") if v != ""]


def _box(s):
    """'z0:z1;y0:y1;x0:x1' -> tuple of slices, or None."""
    if not s:
        return None
    return tuple(slice(*map(int, p.split(":"))) for p in str(s).split(";"))


def _fmt(x):
    return f"{float(x):.6g}"


def _base(r, case, variant, split, seed):
    dz, dy, dx = (float(r[f"voxel_{a}_um"]) for a in "zyx")
    ny, nx = (int(v) for v in str(r.get("shape", "16x128x128")).split("x")[1:])
    return dict(
        view_id=r["view_id"],
        case=case,
        variant=variant,
        split=split,
        donor=r["donor"],
        stain=r["stain"],
        level=int(r["level"]),
        tissue=r["tissue"],
        voxel_z_um=_fmt(dz),
        voxel_y_um=_fmt(dy),
        voxel_x_um=_fmt(dx),
        fov_y_um=_fmt(ny * dy),
        fov_x_um=_fmt(nx * dx),
        seed=seed,
    )


def _with_planes(d, kept, dz, gap_kind, gap_box="", gap_fraction=None):
    kept = sorted(int(k) for k in kept)
    steps = np.diff(kept)
    spacing = float(steps.min()) * dz if steps.size else float("nan")
    frac = 1.0 - len(kept) / NZ if gap_fraction is None else gap_fraction
    d.update(
        plane_spacing_um=_fmt(spacing) if steps.size else "",
        n_planes=len(kept),
        kept_planes=";".join(map(str, kept)),
        gap_kind=gap_kind,
        gap_box=gap_box,
        gap_fraction=f"{frac:.4f}",
        fov_z_um=_fmt((kept[-1] - kept[0] + 1) * dz),
    )
    return d


def case_rows(bank_rows, split, case, seed=SEED) -> list[dict]:
    """Case manifest rows for every bank row whose split (from splits.json) is train or held out."""
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}, not {case!r}")
    out = []
    for r in bank_rows:
        sp = S.split_of(r, split)
        if sp not in SPLITS:  # excluded_adjacent / unknown never enter a case
            continue
        dz = float(r["voxel_z_um"])
        real_gap = int(r.get("chunks_missing") or 0) > 0
        s = S.stable_seed(seed, r["view_id"], case)
        rng = np.random.default_rng(s)
        if case == "vol3d":
            if not real_gap:
                out.append(_with_planes(_base(r, case, "full", sp, s), range(NZ), dz, "none"))
        elif case == "vol3d_gaps":
            if real_gap:
                frac = int(r["chunks_missing"]) / max(int(r.get("chunks") or 1), 1)
                out.append(_with_planes(_base(r, case, "real", sp, s), range(NZ), dz, "real", gap_fraction=frac))
                continue
            if rng.random() < 0.5:  # 1-2 missing planes (not adjacent to each other)
                k = int(rng.integers(1, 3))
                miss = rng.choice(np.arange(1, NZ - 1), size=k, replace=False)
                while k == 2 and abs(int(miss[0]) - int(miss[1])) == 1:  # redraw adjacent pairs
                    miss = rng.choice(np.arange(1, NZ - 1), size=k, replace=False)
                miss = set(miss.tolist())
                kept = [i for i in range(NZ) if i not in miss]
                out.append(_with_planes(_base(r, case, "planes", sp, s), kept, dz, "planes"))
            else:  # one missing chunk-like box
                bz = int(rng.integers(4, 9))
                by, bx = (int(rng.integers(32, 65)) for _ in range(2))
                z0, y0, x0 = (
                    int(rng.integers(0, NZ - bz + 1)),
                    int(rng.integers(0, 128 - by + 1)),
                    int(rng.integers(0, 128 - bx + 1)),
                )
                box = f"{z0}:{z0 + bz};{y0}:{y0 + by};{x0}:{x0 + bx}"
                frac = bz * by * bx / (NZ * 128 * 128)
                out.append(_with_planes(_base(r, case, "chunk", sp, s), range(NZ), dz, "chunk", box, frac))
        elif case == "stack2d_gaps":
            for st in STRIDES:
                off = int(rng.integers(0, st))
                out.append(_with_planes(_base(r, case, f"s{st}", sp, s), range(off, NZ, st), dz, "stride"))
        else:  # plane2d
            out.append(_with_planes(_base(r, case, "mid", sp, s), [NZ // 2], dz, "single"))
    return out


# ------------------------------------------------------------------------------------------- applying a case row


def observed_mask(case_row, shape=(NZ, 128, 128), volume=None) -> np.ndarray:
    """Boolean (z, y, x) mask of the voxels a case keeps. ``gap_kind=real`` keeps the voxels with data (needs
    ``volume``)."""
    m = np.zeros(shape, bool)
    kept = [k for k in _planes(case_row["kept_planes"]) if k < shape[0]]
    m[kept] = True
    box = _box(case_row.get("gap_box"))
    if box is not None:
        m[box] = False
    if case_row.get("gap_kind") == "real":
        if volume is None:
            raise ValueError("gap_kind=real needs the volume (missing voxels are its zeros)")
        m &= np.asarray(volume) > 0
    return m


def compact_ok(case_row) -> bool:
    """A compact layout (only the kept planes, stacked) is defined for uniform plane sets without a missing box."""
    kept = _planes(case_row["kept_planes"])
    return (
        not case_row.get("gap_box")
        and case_row.get("gap_kind") != "real"
        and (len(kept) == 1 or len(set(np.diff(kept).tolist())) == 1)
    )


def apply_case(volume, case_row, layout="masked"):
    """(volume', observed, planes) for one bank view. ``masked``: same shape, missing voxels set to 0 (no data);
    ``compact``: only the kept planes (z spacing = plane spacing). ``observed`` is the mask of kept voxels in the
    returned shape; ``planes`` are the source z indices of the returned planes."""
    v = np.asarray(volume)
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
    obs = observed_mask(case_row, v.shape, v)
    if layout == "compact":
        if not compact_ok(case_row):
            raise ValueError(
                f"{case_row['view_id']} ({case_row['case']}/{case_row['variant']}): compact layout needs "
                "a uniform plane set without a missing box; use layout=masked"
            )
        planes = np.asarray(_planes(case_row["kept_planes"]))
        return v[planes], obs[planes], planes
    return np.where(obs, v, 0).astype(v.dtype, copy=False), obs, np.arange(v.shape[0])


def case_spacing(case_row, layout="masked") -> np.ndarray:
    """(dz, dy, dx) in um of the volume ``apply_case`` returns: compact stacks use the plane spacing along z."""
    dz, dy, dx = (float(case_row[f"voxel_{a}_um"]) for a in "zyx")
    if layout == "compact" and case_row.get("plane_spacing_um"):
        dz = float(case_row["plane_spacing_um"])
    return np.array([dz, dy, dx], np.float32)


# -------------------------------------------------------------------------------------------------- files


def write_csv_gz(rows, path):
    s = io.StringIO()
    w = csv.DictWriter(s, FIELDS, extrasaction="raise", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    with open(path, "wb") as f:  # mtime=0: byte-identical for identical rows
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
            g.write(s.getvalue().encode())


def read_case_manifest(case, case_dir=None) -> list[dict]:
    path = os.path.join(case_dir or DEFAULT_DIR, f"{case}.csv.gz")
    with gzip.open(path, "rt") as f:
        return list(csv.DictReader(f))


def join(bank_rows, case_list, split, which=None, variants=()) -> list[dict]:
    """Bank rows with their case recipe under ``row["case"]`` (one row per case row, so a view appears once per
    variant). The case manifest's split must equal ``split_of`` of the bank row: a mismatch is an error, so a stale
    or edited manifest cannot move a held-out view into training."""
    by_id = {r["view_id"]: r for r in bank_rows}
    out = []
    for c in case_list:
        if variants and c["variant"] not in set(variants):
            continue
        r = by_id.get(c["view_id"])
        if r is None:
            raise ValueError(f"case row {c['view_id']}: not in the bank manifest")
        sp = S.split_of(r, split)
        if sp != c["split"]:
            raise ValueError(f"case row {c['view_id']}: manifest split {c['split']!r} != splits.json {sp!r}")
        if which is not None and sp != which:
            continue
        out.append(dict(r, case=dict(c)))
    return out


def summarize(rows_by_case) -> dict:
    """Per case: rows per split and variant, views, and the parameter ranges (benchmark = held-out splits)."""
    out = {}
    for case, rows in rows_by_case.items():

        def rng_of(key, sel):
            v = [float(r[key]) for r in sel if r[key] != ""]
            return [min(v), max(v)] if v else None

        bench = [r for r in rows if r["split"] in BENCH_SPLITS]
        out[case] = dict(
            description=CASE_INFO[case],
            rows=len(rows),
            views=len({r["view_id"] for r in rows}),
            rows_by_split=dict(sorted(Counter(r["split"] for r in rows).items())),
            rows_by_variant=dict(sorted(Counter(r["variant"] for r in rows).items())),
            benchmark_rows_by_split_variant={
                f"{k[0]}/{k[1]}": n for k, n in sorted(Counter((r["split"], r["variant"]) for r in bench).items())
            },
            benchmark_donors=sorted({r["donor"] for r in bench}),
            voxel_inplane_um=rng_of("voxel_x_um", rows),
            voxel_y_um=rng_of("voxel_y_um", rows),
            plane_spacing_um=rng_of("plane_spacing_um", rows),
            gap_fraction=rng_of("gap_fraction", rows),
            fov_y_um=rng_of("fov_y_um", rows),
            fov_x_um=rng_of("fov_x_um", rows),
            fov_z_um=rng_of("fov_z_um", rows),
            planes=sorted({int(r["n_planes"]) for r in rows}),
        )
    return out


def build(out_dir, manifest=None, splits_path=None, seed=SEED, cases=CASES) -> dict:
    bank = S.read_manifest_csv_gz(manifest or os.path.join(os.path.dirname(DEFAULT_DIR), "manifest.csv.gz"))
    split = S.load_split(splits_path)
    os.makedirs(out_dir, exist_ok=True)
    by = {}
    for case in cases:
        by[case] = case_rows(bank, split, case, seed)
        write_csv_gz(by[case], os.path.join(out_dir, f"{case}.csv.gz"))
    summ = dict(bank_version=S.BANK_VERSION, seed=seed, cases=summarize(by))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, sort_keys=True)
        f.write("\n")
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m anyzoom.checks.cases", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the case manifests and summary.json")
    b.add_argument("--out", default=DEFAULT_DIR)
    b.add_argument("--manifest")
    b.add_argument("--splits")
    b.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    summ = build(a.out, a.manifest, a.splits, a.seed)
    for case, s in summ["cases"].items():
        print(f"{case}: {s['rows']} rows ({s['views']} views); benchmark {s['benchmark_rows_by_split_variant']}")


if __name__ == "__main__":
    main()
