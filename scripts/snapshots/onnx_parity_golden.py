"""PyTorch reference outputs for the browser parity test of the 'onnx' backend (issue #15).

    PYTHONPATH=src python scripts/snapshots/onnx_parity_golden.py RUN_DIR OUT_DIR \
        [--bank DIR (default $ANYZOOM_WORK/snapshot-bank/v1)] [--manifest F] [--splits F] [--views YO:0,NN:1,LEC:2,YO:4]

Fixed patches: one held-out snapshot-bank view (16 x 128 x 128, log(I+1)) per stain:level pair, normalized by its
acquisition's reference (anyzoom.checks.targets.acquisition_stats over the split's views of that acquisition, as the U-Net's
evaluation does). For each patch, OUT_DIR gets the raw input (float32, z y x) and the PyTorch outputs of three runs:

- ``patch``: the network on the whole patch (one tile): the fixed-patch parity of the ONNX export in the browser;
- ``tiled``: cores of 40 voxels, halos of 12, planes 1-14 (so tiles are edge-padded in z, y and x), feather-blended
  exactly as the runtime does (packages/runtime/src/tiler.ts: featherWeights, box-aligned tiles, edge padding at the high
  end): the tiling and blending parity;
- ``entry``: the registry entries' tiling (cores 96, halos 16, all planes), plus the labels the runtime decodes from it:
  tissue = tissue_prob > 0.5, nuclei = anyzoom.checks.targets.decode_instances per core.

``index.json`` lists the files, shapes, voxel sizes, normalization, tilings and the model's files and hashes. The browser
test is onnx_parity_test.mjs in sensein/allineate. Runs on CPU in a few seconds per patch (needs torch, numpy, scipy, the run's
checkpoint and the bank's shards)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("tissue_prob", "nuclei_prob", "nuclei_dist")


def plan_tiles(box, core, halo, bounds):
    """(core, read) boxes [y0, y1, x0, x1] in row-major grid order: tiler.ts planTiles with align 'box', before sorting."""
    y0, y1, x0, x1 = box
    out = []
    for ty in range(y0, y1, core):
        for tx in range(x0, x1, core):
            c = (ty, min(ty + core, y1), tx, min(tx + core, x1))
            r = (max(c[0] - halo, 0), min(c[1] + halo, bounds[0]), max(c[2] - halo, 0), min(c[3] + halo, bounds[1]))
            out.append((c, r))
    return out


def ramp(n, lo, hi, halo):
    """tiler.ts featherWeights along one axis."""
    span = 2 * max(1, halo)
    i = np.arange(n, dtype=np.float64)
    a = np.minimum(1, (i + 0.5) / span) if lo else np.ones(n)
    b = np.minimum(1, (n - i - 0.5) / span) if hi else np.ones(n)
    return np.minimum(a, b).astype(np.float32)


def probabilities(net):
    """The network's outputs as the exported file gives them: probabilities, in the order of NAMES, then the view's class."""
    import torch

    def run(x):
        out = net(x)
        nuc = torch.sigmoid(out["nuclei"])
        return torch.softmax(out["tissue"], 1)[:, 1:2], nuc[:, 0:1], nuc[:, 1:2], torch.softmax(out["cls"], 1)

    return run


def run_net(w, x, multiple):
    """The network's three voxel outputs on x (z, y, x), edge-padded at the high end to the multiples and cropped back."""
    import torch

    dims = x.shape
    pd = [max(m, -(-d // m) * m) for d, m in zip(dims, multiple)]
    xp = np.pad(x, [(0, p - d) for p, d in zip(pd, dims)], mode="edge")
    with torch.no_grad():
        out = w(torch.from_numpy(np.ascontiguousarray(xp))[None, None])
    return np.stack([o[0, 0].numpy()[: dims[0], : dims[1], : dims[2]] for o in out[:3]]).astype(np.float32)


def tiled(w, xn, z0, z1, core, halo, multiple):
    """Feather-blended outputs (3, z1 - z0, Y, X) over the whole patch, and the tiles."""
    _, Y, X = xn.shape
    box = (0, Y, 0, X)
    tiles = plan_tiles(box, core, halo, (Y, X))
    acc = np.zeros((3, z1 - z0, Y, X), np.float64)
    ws = np.zeros((z1 - z0, Y, X), np.float64)
    for c, r in tiles:
        o = run_net(w, xn[z0:z1, r[0] : r[1], r[2] : r[3]], multiple)
        wy = ramp(r[1] - r[0], halo > 0 and c[0] > box[0], halo > 0 and c[1] < box[1], halo)
        wx = ramp(r[3] - r[2], halo > 0 and c[2] > box[2], halo > 0 and c[3] < box[3], halo)
        wt = (wy[:, None] * wx[None, :]).astype(np.float64)
        acc[:, :, r[0] : r[1], r[2] : r[3]] += wt * o
        ws[:, r[0] : r[1], r[2] : r[3]] += wt
    return (acc / ws).astype(np.float32), tiles


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("out")
    work = os.environ.get("ANYZOOM_WORK")
    ap.add_argument(
        "--bank", default=f"{work}/snapshot-bank/v1" if work else None, help="default: $ANYZOOM_WORK/snapshot-bank/v1"
    )
    ap.add_argument("--manifest", default=str(ROOT / "snapshot-bank/v1/manifest.csv.gz"))
    ap.add_argument("--splits", default=str(ROOT / "snapshot-bank/v1/splits.json"))
    ap.add_argument("--split", default="heldout_subject")
    ap.add_argument("--views", default="YO:0,NN:1,LEC:2,YO:4")
    a = ap.parse_args(argv)
    if not a.bank:
        ap.error("--bank is required when ANYZOOM_WORK is not set")

    import torch

    from anyzoom.checks import snapshot as S
    from anyzoom.checks import targets as T
    from anyzoom.checks.bank import ShardCache, select_rows, spacing_of
    from anyzoom.checks.unet import load_run

    torch.set_num_threads(4)
    net, _cfg, ck, _st = load_run(a.run_dir, len(S.TISSUES))
    w = probabilities(net)
    multiple = [int(m) for m in net.multiple]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = S.read_manifest_csv_gz(a.manifest)
    split = S.load_split(a.splits)
    srows = select_rows(rows, split, a.split)
    cache = ShardCache(a.bank)
    picks = []
    for sv in a.views.split(","):
        stain, level = sv.split(":")
        cand = sorted(
            (r for r in srows if r["stain"] == stain and int(r["level"]) == int(level) and r["tissue"] != "empty"),
            key=lambda r: r["view_id"],
        )
        if not cand:
            sys.exit(f"no {stain} level {level} view in {a.split}")
        picks.append(cand[0])
    keys = {T.acq_key(r) for r in picks}
    stat_rows = [r for r in srows if T.acq_key(r) in keys]
    stats = T.acquisition_stats(stat_rows, lambda j: cache.get(stat_rows[j]["shard"], stat_rows[j]["array_key"]))
    onnx_json = Path(a.run_dir) / "onnx" / "unet3d.onnx.json"
    files = json.loads(onnx_json.read_text())["files"] if onnx_json.exists() else {}
    index = {
        "about": __doc__.split("\n\n")[0],
        "run": str(a.run_dir),
        "checkpoint": ck.name,
        "torch": torch.__version__,
        "multiple": multiple,
        "outputs": list(NAMES),
        "files": {k: {"sha256": v["sha256"], "bytes": v["bytes"]} for k, v in files.items()},
        "runs": {
            "patch": {"core": 128, "halo": 16, "z": "all"},
            "tiled": {"core": 40, "halo": 12, "z": [1, 15]},
            "entry": {"core": 96, "halo": 16, "z": "all"},
        },
        "patches": [],
    }
    for r in picks:
        x = cache.get(r["shard"], r["array_key"]).astype(np.float32)
        st = stats[T.acq_key(r)]
        xn = T.normalize_acquisition(x, st)
        Z, Y, X = x.shape
        name = f"{r['stain']}-L{r['level']}-{r['view_id']}".replace("/", "_")
        sp = [float(v) for v in spacing_of(r)]
        rec = {
            "name": name,
            "view_id": r["view_id"],
            "stain": r["stain"],
            "level": int(r["level"]),
            "tissue": r["tissue"],
            "shape": [Z, Y, X],
            "sp": sp,
            "norm": {"center": st["center"], "scale": st["scale"]},
            "input": f"{name}.input.f32",
            "runs": {},
        }
        x.astype("<f4").tofile(out / rec["input"])
        runs = {"patch": (run_net(w, xn, multiple), 0, Z), "tiled": (tiled(w, xn, 1, 15, 40, 12, multiple)[0], 1, 15)}
        ent, tiles = tiled(w, xn, 0, Z, 96, 16, multiple)
        runs["entry"] = (ent, 0, Z)
        for k, (o, z0, z1) in runs.items():
            rec["runs"][k] = {"z": [z0, z1], **{n: f"{name}.{k}.{n}.f32" for n in NAMES}}
            for c, n in enumerate(NAMES):
                o[c].astype("<f4").tofile(out / rec["runs"][k][n])
        # labels the runtime decodes from the entry tiling: tissue threshold, nuclei instances per core
        tis = (ent[0] > 0.5).astype(np.uint8)
        nuc = np.zeros((Z, Y, X), np.uint32)
        n_inst = 0
        for c, _ in tiles:
            sl = (slice(None), slice(c[0], c[1]), slice(c[2], c[3]))
            lab = T.decode_instances(ent[1][sl], ent[2][sl], sp).astype(np.uint32)
            nuc[sl] = np.where(lab > 0, lab + n_inst, 0)
            n_inst += int(lab.max())
        tis.tofile(out / f"{name}.entry.tissue_labels.u8")
        nuc.astype("<u4").tofile(out / f"{name}.entry.nuclei_labels.u32")
        rec["labels"] = {
            "tissue": f"{name}.entry.tissue_labels.u8",
            "nuclei": f"{name}.entry.nuclei_labels.u32",
            "tissue_fraction": float(tis.mean()),
            "nuclei_instances": n_inst,
        }
        index["patches"].append(rec)
        print(name, rec["norm"], "tissue", round(float(tis.mean()), 3), "nuclei", n_inst)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
