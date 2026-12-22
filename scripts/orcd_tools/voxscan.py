"""Voxel sizes in a pinned list. Counts blocks that stay in the list per dataset and per
(level, voxel size), flags voxel sizes with a component of exactly 1.0 um (the default that stood in for missing metadata). Also counts blocks of held-out specimens left in the list (it should be 0)
and blocks of the sub-MITU01 specimens whose voxel size is far below the nominal size of their level.

usage:  python scripts/orcd_tools/voxscan.py PIN.json [POOL_ROOT]     (POOL_ROOT defaults to the folder above the pin's folder)
needs:  anyzoom importable; reads every shard of the pin, so run it in a Slurm job (a few minutes)."""
import collections, json, sys
from pathlib import Path
import re, yaml
from fnmatch import fnmatchcase
HELD=[(str(e['dandiset']), p, e['id']) for e in yaml.safe_load(open(Path(__file__).resolve().parents[2] / 'configs' / 'heldout.yaml'))['heldout'] for p in e['patterns']]
held_hits=collections.Counter()
from anyzoom.pool.pins import _scan_shard
pin = json.load(open(sys.argv[1])); root = Path(sys.argv[2] if len(sys.argv) > 2 else Path(sys.argv[1]).parent.parent)
left = {p: set(v) for p, v in pin.get("left_out", {}).items()}
sizes = collections.defaultdict(collections.Counter); flagged = collections.Counter(); kept = 0; mitu = collections.Counter(); small = collections.Counter()
for s in pin["shards"]:
    for path, off, n, meta in _scan_shard(root, s["path"]):
        if off in left.get(path, ()): continue
        kept += 1
        v = tuple(round(x, 4) for x in meta.get("voxel_um", ()))
        ds = meta.get("dataset", meta.get("asset", "?").split("/")[0])
        sizes[(ds, meta.get("level"))][v] += 1
        if any(abs(x - 1.0) < 1e-6 for x in v):
            flagged[(meta.get("asset"), meta.get("level"), v)] += 1
        a = meta.get("asset", "")
        m_ = re.match(r"^dandi:(\d{6})/(.*)$", a)
        if m_:
            for ds_, pat, hid in HELD:
                if m_.group(1) == ds_ and fnmatchcase(m_.group(2), pat): held_hits[hid] += 1
        if "sub-MITU01" in a and meta.get("level") is not None:
            mitu["blocks"] += 1
            if min(v) < 2.2 * 2 ** meta["level"] * 0.9:
                mitu["small"] += 1; small[(a, meta["level"], v)] += 1
print("blocks kept:", kept)
for (ds, lv), c in sorted(sizes.items(), key=lambda t: (str(t[0][0]), t[0][1] if t[0][1] is not None else -1)):
    print(ds, "level", lv, dict(c.most_common(6)), "distinct", len(c))
print("flagged blocks with a 1.0 um component:", sum(flagged.values()))
for (a, lv, v), n in flagged.most_common(40): print("  ", n, a, "level", lv, v)

print("sub-MITU01 and sub-MITU01h3 blocks kept:", mitu["blocks"], "; with a voxel size under 2.2 um x 2^level (x0.9):", mitu["small"])
for (a, lv, v), n in small.most_common(40): print("  ", n, a, "level", lv, v)

print("blocks of held-out specimens left in the list:", dict(held_hits) or 0)
