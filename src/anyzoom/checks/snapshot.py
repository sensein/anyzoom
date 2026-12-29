"""Snapshot bank (issue #8): a fixed, versioned, stratified set of multi-zoom views streamed from DANDI 000108.

Pipeline (driven by ``scripts/snapshots/snapshot_bank.py``):

1. ``plan``: pure bookkeeping over ``snapshot-bank/v1/assets.json.gz`` (no network). Groups zarr strips into acquisitions keyed by
   subject + stain + sample + session (slab numbers repeat across subjects), reserves a held-out subject and a held-out slab
   (subject + sample, all stains) from the start, and picks acquisitions per stain with fixed seeds.
2. ``sample``: one shard per acquisition. Opens the strips as a ``StreamedSlab`` (translations, re-acquired strip dedupe,
   seam equalisation), labels tissue types on a coarse pyramid level with simple, documented heuristics, draws view centres
   per tissue type and crops the same physical centre at every pyramid level (a zoom stack). Writes one ``.npz`` shard,
   one JSON part (manifest rows + provenance) and one small PNG thumbnail per view. Restart safe: finished shards are skipped.
3. ``assemble``: merges parts into the manifest, counts per stratum (stain x level x tissue), writes the HTML contact sheet,
   a small public sample and checksums.

The tissue labels are heuristics on a ~100 um grid (intensity, distance and morphology), not annotations: they exist to
spread the bank over the real variation, and the contact sheet is how people check them.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict

import numpy as np

from .slurm import slurm_vars

BANK_VERSION = "v1"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TISSUES = ("cortex", "white_matter", "edge", "sulci", "vessels", "empty", "seam")
STAIN_ALIASES = {"calretinin": "CR", "npy": "NPY"}

DEFAULT_CONFIG = {
    "version": BANK_VERSION,
    "seed": 20261215,
    "heldout_subject": "SChmi53",  # held out with every DANDI subject of the same donor
    "heldout_slab": ["MITU01", "156"],  # pinned (was the seeded pick of the first v1 run); [subject, sample]
    "heldout_slab_subject": "MITU01",  # only used when heldout_slab is None
    "heldout_slab_adjacent": 1,  # slabs of the same donor within +-N of the held-out slab number leave train
    # DANDI subject ids are not donors: MITU01h3 shares MITU01's slab coordinates; U01hm15x re-images mEhm samples.
    # Coarser grouping is the safe direction for leakage.
    "donors": {"MITU01h3": "MITU01", "U01hm15x": "mEhm"},
    "main_stains": ["YO", "NN", "LEC"],
    "levels": [0, 1, 2, 3, 4, 5, 6],
    "view_shape": [16, 128, 128],  # z, y, x voxels at every level
    "label_level": 5,  # pyramid level used for tissue labelling (clipped to the coarsest available)
    "acqs_per_main_stain": 6,
    "acqs_per_other_stain": 1,
    "centers_per_tissue_main": 2,
    "centers_per_tissue_other": 2,
    "heldout_acqs_per_stain": 1,
    "centers_per_tissue_heldout": 1,
    "sulci_radius_um": 1000.0,
    "edge_um": 300.0,
    "empty_um": 500.0,
    "gm_wm_smooth_um": 300.0,
    "vessel_tophat_um": 400.0,
    "vessel_percentile": 90.0,
    "seam_margin_um": 250.0,
    "min_sep_um": 600.0,
}


def load_assets(path=None):
    """The list of images that the bank was planned from (default: the one in this repo, plain or .gz)."""
    path = path or os.path.join(ROOT, "snapshot-bank", BANK_VERSION, "assets.json.gz")
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as f:
        return json.load(f)


def load_config(path=None, **over):
    cfg = dict(DEFAULT_CONFIG)
    if path:
        with open(path) as f:
            cfg.update(json.load(f))
    cfg.update({k: v for k, v in over.items() if v is not None})
    return cfg


def config_hash(cfg, assets=None):
    """Hash of the config and (when given) the assets list, so a changed asset index never reuses old shards."""
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    if assets is not None:
        h.update(assets_sha256(assets).encode())
    return h.hexdigest()[:12]


def assets_sha256(assets):
    return hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest()


def donor_of(sub, cfg):
    return cfg.get("donors", {}).get(sub, sub)


def slab_number(sample):
    """Leading integer of a sample id ('150R2' -> 150), None when there is none ('mEhm11206x15R2_YO')."""
    import re

    m = re.match(r"(\d+)", str(sample))
    return int(m.group(1)) if m else None


def stable_seed(base, *parts):
    return (int(base) + zlib.crc32("|".join(map(str, parts)).encode())) % (2**31 - 1)


def normalize_stain(s):
    return STAIN_ALIASES.get(s, s)


# ----------------------------------------------------------------------------------------------- acquisitions + splits


def acquisitions(assets):
    """{key: acquisition} with key 'sub|stain|sample|session'; strips ordered by chunk number."""
    acq = {}
    for a in assets:
        st = normalize_stain(a["stain"])
        key = f"{a['sub']}|{st}|{a['sample']}|{a['session']}"
        d = acq.setdefault(
            key, dict(key=key, sub=a["sub"], stain=st, stain_raw=a["stain"], sample=a["sample"], session=a["session"], strips=[])
        )
        d["strips"].append((int(a["chunk"]), a["zarr"]))
    for d in acq.values():
        d["strips"].sort()
        d["chunks"] = [c for c, _ in d["strips"]]
        d["zarrs"] = [z for _, z in d["strips"]]
        del d["strips"]
    return acq


def primary_sessions(acq):
    """One acquisition per (subject, stain, sample): the session with the most strips (earliest on ties)."""
    best = {}
    for d in sorted(acq.values(), key=lambda d: d["session"]):
        k = (d["sub"], d["stain"], d["sample"])
        if k not in best or len(d["zarrs"]) > len(best[k]["zarrs"]):
            best[k] = d
    return best


def make_splits(assets, cfg):
    """Assign every acquisition to train / heldout_subject / heldout_slab / excluded_adjacent.

    heldout_subject     every DANDI subject of the held-out subject's donor
    heldout_slab        every stain and session of the held-out slab, matched by donor + slab number (so a re-imaging
                        under another DANDI subject id of the same donor is held out too)
    excluded_adjacent   slabs of that donor within +-heldout_slab_adjacent of the held-out slab number (physically
                        adjacent tissue); neither train nor evaluation
    """
    acq = acquisitions(assets)
    hs = cfg["heldout_subject"]
    hd = donor_of(hs, cfg)
    if cfg.get("heldout_slab"):
        slab = tuple(cfg["heldout_slab"])
    else:
        # seeded pick among slabs of the given subject that carry every main stain with >= 2 strips (so seams exist)
        by = defaultdict(dict)
        for d in acq.values():
            if d["sub"] == cfg["heldout_slab_subject"] and d["stain"] in cfg["main_stains"]:
                by[d["sample"]][d["stain"]] = max(by[d["sample"]].get(d["stain"], 0), len(d["zarrs"]))
        cands = sorted(s for s, m in by.items() if all(m.get(st, 0) >= 2 for st in cfg["main_stains"]))
        if not cands:
            cands = sorted(by)
        slab = (cfg["heldout_slab_subject"], cands[np.random.default_rng(cfg["seed"]).integers(len(cands))])
    sd, sn = donor_of(slab[0], cfg), slab_number(slab[1])
    adj = int(cfg.get("heldout_slab_adjacent", 0))
    assign = {}
    for k, d in sorted(acq.items()):
        don, num = donor_of(d["sub"], cfg), slab_number(d["sample"])
        same_donor = don == sd
        if don == hd:
            assign[k] = "heldout_subject"
        elif same_donor and (d["sample"] == slab[1] or (sn is not None and num == sn)):
            assign[k] = "heldout_slab"
        elif same_donor and sn is not None and num is not None and abs(num - sn) <= adj:
            assign[k] = "excluded_adjacent"
        else:
            assign[k] = "train"
    return dict(
        version=cfg["version"],
        seed=cfg["seed"],
        heldout_subject=hs,
        heldout_donor=hd,
        heldout_slab=list(slab),
        heldout_slab_donor=sd,
        heldout_slab_adjacent=adj,
        donors=dict(cfg.get("donors", {})),
        assets_sha256=assets_sha256(assets),
        assign=assign,
        counts=dict(Counter(assign.values())),
    )


def load_split(path=None):
    """Load a committed splits.json (default: snapshot-bank/v1/splits.json in this repo)."""
    if path is None:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
            "snapshot-bank",
            BANK_VERSION,
            "splits.json",
        )
    with open(path) as f:
        sp = json.load(f)
    for k in ("assign", "heldout_subject", "heldout_slab"):
        if k not in sp:
            raise ValueError(f"{path}: not a splits file (missing {k!r})")
    return sp


def split_of(row, split):
    """Split of a manifest row or acquisition (needs subject, stain, sample, acquisition/session). Rows whose
    acquisition is not in the split file are classified by donor and slab number, never defaulted to train."""
    sub, sample = row.get("subject", row.get("sub")), row["sample"]
    stain = normalize_stain(row["stain"])
    key = f"{sub}|{stain}|{sample}|{row.get('acquisition', row.get('session'))}"
    if key in split["assign"]:
        return split["assign"][key]
    cfg = dict(donors=split.get("donors", {}))
    don = donor_of(sub, cfg)
    if don == split.get("heldout_donor", split["heldout_subject"]):
        return "heldout_subject"
    sd = split.get("heldout_slab_donor", donor_of(split["heldout_slab"][0], cfg))
    sn, num = slab_number(split["heldout_slab"][1]), slab_number(sample)
    if don == sd and (sample == split["heldout_slab"][1] or (sn is not None and num == sn)):
        return "heldout_slab"
    if don == sd and sn is not None and num is not None and abs(num - sn) <= split.get("heldout_slab_adjacent", 0):
        return "excluded_adjacent"
    return "unknown"


def assert_train_only(rows, split=None):
    """Raise if any row is not in the train split (held out, adjacent to the held-out slab, or unknown).
    Training code (#11, #16) should call this on whatever rows it is about to train on."""
    split = split or load_split()
    bad = [(r.get("view_id", ""), s) for r in rows if (s := split_of(r, split)) != "train"]
    if bad:
        raise ValueError(f"{len(bad)} rows are not train (first: {bad[:3]})")
    return True


def make_plan(assets, cfg):
    """List of shard tasks (one per acquisition). Deterministic for a given assets list + config."""
    acq = acquisitions(assets)
    splits = make_splits(assets, cfg)
    prim = primary_sessions(acq)
    pool = defaultdict(list)  # (split, stain) -> [acq]
    for d in prim.values():
        pool[(splits["assign"][d["key"]], d["stain"])].append(d)
    tasks = []

    def add(d, split, k):
        tasks.append(
            dict(
                task=len(tasks),
                key=d["key"],
                sub=d["sub"],
                donor=donor_of(d["sub"], cfg),
                stain=d["stain"],
                stain_raw=d["stain_raw"],
                sample=d["sample"],
                session=d["session"],
                zarrs=d["zarrs"],
                chunks=d["chunks"],
                split=split,
                centers_per_tissue=k,
                seed=stable_seed(cfg["seed"], d["key"]),
            )
        )

    for stain in sorted({s for _, s in pool}):
        main = stain in cfg["main_stains"]
        cands = pool.get(("train", stain), [])
        if not cands:
            continue
        rng = np.random.default_rng(stable_seed(cfg["seed"], "train", stain))
        by_sub = defaultdict(list)
        for d in sorted(cands, key=lambda d: d["key"]):
            by_sub[d["sub"]].append(d)
        for s in by_sub:  # prefer multi-strip acquisitions (seams), shuffled
            lst = by_sub[s]
            perm = rng.permutation(len(lst))
            by_sub[s] = sorted([lst[i] for i in perm], key=lambda d: len(d["zarrs"]) < 2)
        order, subs = [], sorted(by_sub)  # round-robin across subjects for subject diversity
        while any(by_sub[s] for s in subs):
            for s in subs:
                if by_sub[s]:
                    order.append(by_sub[s].pop(0))
        n = cfg["acqs_per_main_stain"] if main else cfg["acqs_per_other_stain"]
        for d in order[:n]:
            add(d, "train", cfg["centers_per_tissue_main"] if main else cfg["centers_per_tissue_other"])
    for (split, stain), cands in sorted(pool.items()):
        if split == "heldout_subject":
            rng = np.random.default_rng(stable_seed(cfg["seed"], split, stain))
            cands = sorted(cands, key=lambda d: d["key"])
            cands = sorted([cands[i] for i in rng.permutation(len(cands))], key=lambda d: len(d["zarrs"]) < 2)
            for d in cands[: cfg["heldout_acqs_per_stain"]]:
                add(d, split, cfg["centers_per_tissue_heldout"])
        elif split == "heldout_slab":
            for d in sorted(cands, key=lambda d: d["key"]):
                add(d, split, cfg["centers_per_tissue_heldout"])
    return dict(
        version=cfg["version"],
        config=cfg,
        config_hash=config_hash(cfg, assets),
        assets_sha256=splits["assets_sha256"],
        tasks=tasks,
        heldout_subject=splits["heldout_subject"],
        heldout_slab=splits["heldout_slab"],
    ), splits


# ------------------------------------------------------------------------------------------------------- tissue labels


def otsu(x, bins=256):
    x = np.asarray(x, np.float64).ravel()
    if x.size == 0 or x.max() <= x.min():
        return float(x.mean()) if x.size else 0.0
    h, e = np.histogram(x, bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def _norm_smooth(v, m, sigma):
    from scipy.ndimage import gaussian_filter

    m = m.astype(np.float32)
    return gaussian_filter(v * m, sigma) / np.maximum(gaussian_filter(m, sigma), 1e-6)


def tissue_masks(v, spacing_um, cfg=DEFAULT_CONFIG, seam_band=None):
    """Heuristic tissue-type masks on a coarse log-intensity volume ``v`` (0 = no data). Returns {tissue: bool array}.

    tissue        Otsu on smoothed log intensity over voxels with data, opened, small components dropped
    sulci         background enclosed by tissue: morphological closing (radius sulci_radius_um) minus tissue
    edge          tissue within edge_um of exterior background
    empty         exterior background farther than empty_um from tissue
    cortex / wm   interior tissue split by Otsu on normalised-smoothed intensity (brighter = cell/vessel dense = cortex)
    vessels       tissue whose local white top-hat energy is in the top (100 - vessel_percentile) % of this volume
    seam          tissue within seam_margin_um of a strip end inside the overlap of neighbouring strips (``seam_band``)
    """
    from scipy.ndimage import binary_opening, distance_transform_edt, gaussian_filter, grey_opening, label

    sp = np.asarray(spacing_um, float)
    v = np.asarray(v, np.float32)
    present = v > 0
    out = {t: np.zeros(v.shape, bool) for t in TISSUES}
    if present.sum() < 8:
        return out
    s = gaussian_filter(v, 1.0)
    tissue = present & (s > otsu(s[present]))
    tissue = binary_opening(tissue, iterations=1) if tissue.sum() > 64 else tissue
    lab, n = label(tissue)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        tissue = sizes[lab] >= max(8, 0.005 * sizes.sum())
    if not tissue.any():
        out["empty"] = present
        return out
    ext = float((np.asarray(v.shape) * sp).max())  # small slabs (e.g. 15x data): scale radii down
    R = min(cfg["sulci_radius_um"], 0.15 * ext)
    d_to_tissue = distance_transform_edt(~tissue, sampling=sp)
    dil = d_to_tissue <= R
    closed = (distance_transform_edt(dil, sampling=sp) > R) | tissue if (~dil).any() else dil
    sulci = closed & ~tissue & present
    exterior = present & ~tissue & ~sulci
    if exterior.any():
        edge = tissue & (distance_transform_edt(~exterior, sampling=sp) <= min(cfg["edge_um"], 0.05 * ext))
    else:
        edge = np.zeros_like(tissue)
    empty = exterior & (d_to_tissue > min(cfg["empty_um"], 0.1 * ext))
    interior = tissue & ~edge
    if interior.sum() < 4:
        interior = tissue
    g = _norm_smooth(v, tissue, np.maximum(cfg["gm_wm_smooth_um"] / sp, 0.5))
    t2 = otsu(g[interior])
    cortex = interior & (g > t2)
    wm = interior & (g <= t2)
    size = tuple(int(max(3, 2 * round(cfg["vessel_tophat_um"] / (2 * x)) + 1)) for x in sp)
    th = v - grey_opening(v, size=size)
    score = _norm_smooth(th, tissue, 1.0)
    vessels = tissue & (score >= np.percentile(score[tissue], cfg["vessel_percentile"]))
    seam = tissue & seam_band if seam_band is not None else np.zeros_like(tissue)
    out.update(cortex=cortex, white_matter=wm, edge=edge, sulci=sulci, vessels=vessels, empty=empty, seam=seam)
    return out


def pick_centers(mask, k, rng, spacing_um, min_sep_um, max_tries=4000):
    """Up to k random voxels of ``mask`` at least ``min_sep_um`` apart (greedy over a seeded random order)."""
    idx = np.flatnonzero(mask)
    if idx.size == 0 or k <= 0:
        return []
    cand = rng.choice(idx, size=min(idx.size, max_tries), replace=False)
    sp = np.asarray(spacing_um, float)
    got = []
    for f in cand:
        c = np.array(np.unravel_index(f, mask.shape))
        if all(np.linalg.norm((c - g) * sp) >= min_sep_um for g in got):
            got.append(c)
            if len(got) == k:
                break
    return [tuple(int(x) for x in c) for c in got]


# ------------------------------------------------------------------------------------------------------- slab geometry


def seam_band(slab, level, margin_um):
    """Boolean mask (at ``level`` of a StreamedSlab) inside each neighbouring-strip y-overlap, within margin of either
    strip end (where blending starts and stops). Abutting or gapped strips: +- margin around the boundary."""
    L = slab.levels[level]
    band = np.zeros(L.shape, bool)
    m = int(round(margin_um / L.spacing_um[1]))
    for i in range(1, len(slab.members)):
        oa, ob = L.offs[i - 1], L.offs[i]
        sa, sb = slab.members[i - 1].levels[level].shape[-3:], slab.members[i].levels[level].shape[-3:]
        x0, x1 = max(oa[2], ob[2]), min(oa[2] + sa[2], ob[2] + sb[2])
        z0, z1 = max(oa[0], ob[0]), min(oa[0] + sa[0], ob[0] + sb[0])
        lo, hi = ob[1], oa[1] + sa[1]
        if hi > lo:
            for y in (lo, hi):
                band[max(z0, 0) : z1, max(lo, y - m) : min(hi, y + m + 1), max(x0, 0) : x1] = True
        else:
            band[max(z0, 0) : z1, max(0, lo - m) : lo + m + 1, max(x0, 0) : x1] = True
    return band


def misplaced_strips(slab):
    """Strips whose z or x translation is further from the median than their own extent on that axis (bad metadata:
    stitching them would blow the slab up to hundreds of mm). Strips are stacked along y, so y is not checked."""
    L = slab.members[0].levels
    top = len(L) - 1
    tr = np.array([m.levels[top].tr for m in slab.members], float)
    ext = np.array([np.asarray(m.levels[top].shape[-3:]) * np.asarray(m.levels[top].spacing_um) for m in slab.members])
    med = np.median(tr, 0)
    return [i for i in range(len(tr)) if any(abs(tr[i, a] - med[a]) > ext[i, a] for a in (0, 2))]


def _member_box(slab, i, level, box):
    o, sh = slab.levels[level].offs[i], slab.members[i].levels[level].shape[-3:]
    b = [(max(0, box[a][0] - o[a]), min(sh[a], box[a][1] - o[a])) for a in range(3)]
    return None if any(b1 <= b0 for b0, b1 in b) else b


def chunk_presence(slab, level, box, cache=None):
    """(chunks intersecting ``box`` over all strips, how many of them are absent from the store). Absent chunks read as
    zeros (fill value), which would otherwise pass for real data: some DANDI 000108 levels have a .zarray but no chunks."""
    cache = {} if cache is None else cache
    total = missing = 0
    for i, m in enumerate(slab.members):
        b = _member_box(slab, i, level, box)
        if b is None:
            continue
        cz, cy, cx = m.arrays[level].chunks[-3:]
        for iz in range(b[0][0] // cz, (b[0][1] - 1) // cz + 1):
            for iy in range(b[1][0] // cy, (b[1][1] - 1) // cy + 1):
                for ix in range(b[2][0] // cx, (b[2][1] - 1) // cx + 1):
                    k = (i, level, iz, iy, ix)
                    if k not in cache:
                        cache[k] = m.has_chunk(level, (iz, iy, ix))
                    total += 1
                    missing += not cache[k]
    return total, missing


def level_presence(slab, levels, chunk_of, probes=3):
    """{strip chunk number: [levels where none of ``probes`` chunks along the strip's mid z/y line exist]}."""
    out = {}
    for i, m in enumerate(slab.members):
        miss = []
        for lv in levels:
            if lv >= len(m.levels):
                miss.append(lv)
                continue
            sh, ch = m.arrays[lv].shape[-3:], m.arrays[lv].chunks[-3:]
            nx = (sh[2] - 1) // ch[2] + 1
            keys = {
                ((sh[0] // 2) // ch[0], (sh[1] // 2) // ch[1], int(ix)) for ix in np.linspace(0, nx - 1, min(probes, nx)).round()
            }
            if not any(m.has_chunk(lv, k) for k in keys):
                miss.append(lv)
        out[str(chunk_of.get(slab.ids[i]))] = miss
    return out


def strips_at(slab, level, c):
    """Indices of kept strips whose footprint contains voxel c (z, y, x) of ``level``."""
    L = slab.levels[level]
    hits = []
    for i, mem in enumerate(slab.members):
        o, sh = L.offs[i], mem.levels[level].shape[-3:]
        if all(o[a] <= c[a] < o[a] + sh[a] for a in range(3)):
            hits.append(i)
    return hits


def view_box(slab, label_level, c, level, shape):
    """Box (per axis start, stop) at ``level`` centred on label-level voxel c, shifted to stay inside the slab."""
    Lc, L = slab.levels[label_level], slab.levels[level]
    phys = np.asarray(Lc.tr) + (np.asarray(c) + 0.5) * np.asarray(Lc.spacing_um)
    cl = (phys - np.asarray(L.tr)) / np.asarray(L.spacing_um) - 0.5
    box = []
    for a in range(3):
        n, w = L.shape[a], shape[a]
        if n <= w:
            box.append((0, n))
        else:
            s0 = int(np.clip(round(cl[a] - w / 2), 0, n - w))
            box.append((s0, s0 + w))
    return box


def intensity_stats(v):
    v = np.asarray(v, np.float32)
    m = v > 0
    cov = float(m.mean()) if v.size else 0.0
    if not m.any():
        return dict(coverage=cov, mean=0.0, std=0.0, p01=0.0, p50=0.0, p99=0.0)
    x = v[m]
    p = np.percentile(x, [1, 50, 99])
    return dict(
        coverage=round(cov, 4),
        mean=round(float(x.mean()), 4),
        std=round(float(x.std()), 4),
        p01=round(float(p[0]), 4),
        p50=round(float(p[1]), 4),
        p99=round(float(p[2]), 4),
    )


# ----------------------------------------------------------------------------------------------------------- thumbnails


def png_bytes(img):
    """Encode a 2-D uint8 array as a grayscale PNG (no imaging dependency)."""
    img = np.ascontiguousarray(img, np.uint8)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def to_uint8(sl):
    sl = np.asarray(sl, np.float32)
    m = sl > 0
    if not m.any():
        return np.zeros(sl.shape, np.uint8), 0.0, 0.0
    lo, hi = np.percentile(sl[m], [1, 99.5])
    hi = max(hi, lo + 1e-3)
    return (np.clip((sl - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), float(lo), float(hi)


def thumbnail(v):
    """Middle z plane, contrast stretched over voxels with data."""
    return to_uint8(v[v.shape[0] // 2])[0]


# ----------------------------------------------------------------------------------------------------------- provenance


SLURM_PROVENANCE = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION")


def provenance(argv=None, repo=None):
    repo = repo or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    def git(*a):
        try:
            return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""

    import numpy

    try:
        import zarr

        zv = zarr.__version__
    except Exception:
        zv = None
    # no host or node name (issue #78): parts and summaries can be committed, and the Slurm job
    # id is enough to find a run in the scheduler's accounting; a PI's partition is recorded as pi_* (#100, anyzoom.checks.slurm)
    return dict(
        git_commit=git("rev-parse", "HEAD"),
        git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
        command=" ".join(argv if argv is not None else sys.argv),
        time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        python=sys.version.split()[0],
        numpy=numpy.__version__,
        zarr=zv,
        slurm=slurm_vars(SLURM_PROVENANCE),
    )


# --------------------------------------------------------------------------------------------------------------- sample


def _atomic_write(path, data: bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def shard_paths(out, task):
    return (
        os.path.join(out, "shards", f"shard-{task:04d}.npz"),
        os.path.join(out, "parts", f"part-{task:04d}.json"),
        os.path.join(out, "thumbs", f"shard-{task:04d}"),
    )


def sample_task(
    t, cfg, out, base="https://dandiarchive.s3.amazonaws.com/zarr/", argv=None, force=False, log=print, plan_hash=None
):
    """Build one shard. Returns the part dict (also written to parts/part-XXXX.json, last, as the done marker).
    An existing part is reused only if it was built for the same acquisition key and the same plan hash."""
    from .stream import StreamedSlab

    plan_hash = plan_hash or config_hash(cfg)
    npz_p, part_p, th_dir = shard_paths(out, t["task"])
    if os.path.exists(part_p) and not force:
        with open(part_p) as f:
            old = json.load(f)
        if old.get("key") == t["key"] and old.get("config_hash") == plan_hash:
            log(f"task {t['task']}: done already, skipping")
            return old
        log(f"task {t['task']}: existing part is for {old.get('key')} / {old.get('config_hash')}; rebuilding")
    for d in (os.path.dirname(npz_p), os.path.dirname(part_p), th_dir):
        os.makedirs(d, exist_ok=True)
    t0 = time.time()
    prov = provenance(argv)
    part = dict(
        task=t["task"],
        key=t["key"],
        split=t["split"],
        bank_version=cfg["version"],
        config_hash=plan_hash,
        provenance=prov,
        rows=[],
        missing=[],
        dropped_views=[],
        error=None,
    )
    try:
        slab = StreamedSlab(t["zarrs"], equalize=True, base=base)
    except Exception as e:  # record and finish, so assemble reports it honestly
        part["error"] = f"{type(e).__name__}: {e}"
        _atomic_write(part_p, json.dumps(part, indent=1).encode())
        log(f"task {t['task']}: open failed: {part['error']}")
        return part
    chunk_of = dict(zip(t["zarrs"], t["chunks"]))
    dropped = [chunk_of.get(i) for i in slab.dropped]
    bad = misplaced_strips(slab)
    part["strips_misplaced"] = [chunk_of.get(slab.ids[i]) for i in bad]
    if bad:  # e.g. one strip with a z translation ~200 mm off
        keep = [z for i, z in enumerate(slab.ids) if i not in bad]
        if not keep:
            part["error"] = "every strip is misplaced"
            _atomic_write(part_p, json.dumps(part, indent=1).encode())
            return part
        slab = StreamedSlab(keep, equalize=True, base=base)
        dropped += [chunk_of.get(i) for i in slab.dropped]
    ll = min(cfg["label_level"], slab.top)
    if int(np.prod(slab.levels[ll].shape)) > cfg.get("max_label_voxels", 150_000_000):
        part["error"] = f"label-level volume too large: {slab.levels[ll].shape}"
        _atomic_write(part_p, json.dumps(part, indent=1).encode())
        log(f"task {t['task']}: {part['error']}")
        return part
    Lc = slab.levels[ll]
    v = slab.crop(ll, (0, Lc.shape[0]), (0, Lc.shape[1]), (0, Lc.shape[2]))
    masks = tissue_masks(v, Lc.spacing_um, cfg, seam_band(slab, ll, cfg["seam_margin_um"]))
    part["label_level"] = ll
    part["label_spacing_um"] = list(Lc.spacing_um)
    part["mask_voxels"] = {k: int(m.sum()) for k, m in masks.items()}
    part["present_voxels"] = int((v > 0).sum())  # label-level voxels with data (prevalence denominator)
    part["strips_kept"] = [chunk_of.get(i) for i in slab.ids]
    part["strips_dropped"] = dropped  # re-acquired strips (dedupe), from both opens
    part["levels_missing_per_strip"] = level_presence(slab, cfg["levels"], chunk_of)
    present_cache = {}
    rng = np.random.default_rng(t["seed"])
    extent_um = np.asarray(Lc.shape) * np.asarray(Lc.spacing_um)
    min_sep = min(cfg["min_sep_um"], 0.1 * float(extent_um.max()))
    levels = [l for l in cfg["levels"] if l < len(slab.levels)]
    part["levels_missing"] = [l for l in cfg["levels"] if l >= len(slab.levels)]
    arrays = {}
    for tissue in TISSUES:
        cs = pick_centers(masks[tissue], t["centers_per_tissue"], rng, Lc.spacing_um, min_sep)
        if len(cs) < t["centers_per_tissue"]:
            part["missing"].append(dict(tissue=tissue, wanted=t["centers_per_tissue"], got=len(cs)))
        for ci, c in enumerate(cs):
            flags = [k for k in TISSUES if masks[k][c]]
            hit = strips_at(slab, ll, c)
            center_um = [float(Lc.tr[a] + (c[a] + 0.5) * Lc.spacing_um[a]) for a in range(3)]
            for lv in levels:
                L = slab.levels[lv]
                box = view_box(slab, ll, c, lv, cfg["view_shape"])
                vid = f"{t['task']:04d}-{tissue}-{ci}-L{lv}"
                n_ch, n_miss = chunk_presence(slab, lv, box, present_cache)
                a = slab.crop(lv, *box)
                st = intensity_stats(a)
                if n_ch == 0 or n_miss == n_ch or st["coverage"] < 0.01:  # no real data behind this view: drop it
                    part["dropped_views"].append(
                        dict(view_id=vid, tissue=tissue, level=lv, chunks=n_ch, chunks_missing=n_miss, coverage=st["coverage"])
                    )
                    continue
                arrays[vid] = a.astype(np.float16)
                thumb_rel = os.path.join("thumbs", f"shard-{t['task']:04d}", vid + ".png")
                _atomic_write(os.path.join(out, thumb_rel), png_bytes(thumbnail(a)))
                part["rows"].append(
                    dict(
                        view_id=vid,
                        bank_version=cfg["version"],
                        split=t["split"],
                        subject=t["sub"],
                        donor=t.get("donor", donor_of(t["sub"], cfg)),
                        stain=t["stain"],
                        stain_raw=t["stain_raw"],
                        sample=t["sample"],
                        acquisition=t["session"],
                        strip="|".join(str(chunk_of.get(slab.ids[i])) for i in hit),
                        strip_zarr="|".join(slab.ids[i] for i in hit),
                        n_strips=len(slab.ids),
                        level=lv,
                        voxel_z_um=round(L.spacing_um[0], 5),
                        voxel_y_um=round(L.spacing_um[1], 5),
                        voxel_x_um=round(L.spacing_um[2], 5),
                        origin_z_um=round(L.tr[0] + box[0][0] * L.spacing_um[0], 3),
                        origin_y_um=round(L.tr[1] + box[1][0] * L.spacing_um[1], 3),
                        origin_x_um=round(L.tr[2] + box[2][0] * L.spacing_um[2], 3),
                        box=";".join(f"{b0}:{b1}" for b0, b1 in box),
                        shape="x".join(map(str, a.shape)),
                        tissue=tissue,
                        tissue_flags="|".join(flags),
                        center_index=ci,
                        center_z_um=round(center_um[0], 3),
                        center_y_um=round(center_um[1], 3),
                        center_x_um=round(center_um[2], 3),
                        **st,
                        chunks=n_ch,
                        chunks_missing=n_miss,
                        thumbnail=thumb_rel,
                        shard=os.path.relpath(npz_p, out),
                        array_key=vid,
                    )
                )
        log(f"task {t['task']}: {tissue}: {len(cs)} centres")
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    _atomic_write(npz_p, buf.getvalue())
    part["shard_sha256"] = hashlib.sha256(buf.getvalue()).hexdigest()
    part["seconds"] = round(time.time() - t0, 1)
    _atomic_write(part_p, json.dumps(part, indent=1).encode())
    log(f"task {t['task']}: {len(part['rows'])} views in {part['seconds']} s")
    return part


# ------------------------------------------------------------------------------------------------------------- assemble

FIELDS = [
    "view_id",
    "bank_version",
    "split",
    "subject",
    "donor",
    "stain",
    "stain_raw",
    "sample",
    "acquisition",
    "strip",
    "strip_zarr",
    "n_strips",
    "level",
    "voxel_z_um",
    "voxel_y_um",
    "voxel_x_um",
    "origin_z_um",
    "origin_y_um",
    "origin_x_um",
    "box",
    "shape",
    "tissue",
    "tissue_flags",
    "center_index",
    "center_z_um",
    "center_y_um",
    "center_x_um",
    "coverage",
    "mean",
    "std",
    "p01",
    "p50",
    "p99",
    "chunks",
    "chunks_missing",
    "thumbnail",
    "shard",
    "array_key",
]


def load_parts(out):
    d = os.path.join(out, "parts")
    parts = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            with open(os.path.join(d, f)) as fh:
                parts.append(json.load(fh))
    return parts


def write_manifest_csv_gz(rows, path):
    s = io.StringIO()
    w = csv.DictWriter(s, FIELDS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    with open(path, "wb") as f:  # mtime=0: byte-identical output for identical rows
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
            g.write(s.getvalue().encode())


def read_manifest_csv_gz(path):
    with gzip.open(path, "rt") as f:
        return list(csv.DictReader(f))


def stratum_counts(rows, plan):
    """Counts per (stain, level, tissue) over all splits and over train; every planned stain x level x tissue appears."""
    stains = sorted({t["stain"] for t in plan["tasks"]})
    levels = plan["config"]["levels"]
    allc = Counter((r["stain"], int(r["level"]), r["tissue"]) for r in rows)
    trc = Counter((r["stain"], int(r["level"]), r["tissue"]) for r in rows if r["split"] == "train")
    return [
        dict(stain=s, level=l, tissue=t, views=allc[(s, l, t)], train_views=trc[(s, l, t)])
        for s in stains
        for l in levels
        for t in TISSUES
    ]


def public_sample(rows, out, path, stains=("YO", "NN", "LEC"), split="train", max_bytes=4_000_000):
    """One view per main stain x tissue x level (first in manifest order): middle z plane as uint8 + its lo/hi in log units."""
    pick = {}
    for r in rows:
        k = (r["stain"], r["tissue"], int(r["level"]))
        if r["stain"] in stains and r["split"] == split and k not in pick:
            pick[k] = r
    arrays, meta, cache = {}, [], {}
    for k in sorted(pick):
        r = pick[k]
        sp = os.path.join(out, r["shard"])
        if sp not in cache:
            cache.clear()
            cache[sp] = np.load(sp)
        a = cache[sp][r["array_key"]].astype(np.float32)
        img, lo, hi = to_uint8(a[a.shape[0] // 2])
        arrays[r["view_id"]] = img
        meta.append({**{f: r[f] for f in FIELDS if f in r}, "plane_lo": lo, "plane_hi": hi})
    arrays["__manifest__"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    if buf.tell() > max_bytes:
        raise ValueError(f"public sample too large: {buf.tell()} bytes")
    _atomic_write(path, buf.getvalue())
    return meta


def contact_sheet(rows, counts, path, title, thumb_src=None):
    """HTML contact sheet: per stain and tissue, one row per view centre showing its zoom stack (levels left to right).
    ``thumb_src(row)`` returns the <img> src (a relative path, or a data: URI for a self-contained sheet)."""
    import html as H

    thumb_src = thumb_src or (lambda r: r["thumbnail"])
    stacks = defaultdict(list)
    for r in rows:
        stacks[(r["stain"], r["tissue"], r["split"], r["subject"], r["sample"], r["acquisition"], r["center_index"])].append(r)
    levels = sorted({int(r["level"]) for r in rows})
    o = [
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{H.escape(title)}</title><style>"
        "body{font:13px system-ui,sans-serif;margin:16px;color:#222}h2{margin-top:28px}"
        "table.c{border-collapse:collapse}table.c td,table.c th{border:1px solid #ccc;padding:2px 5px;text-align:right}"
        "td.z{background:#fdd}.row{display:flex;gap:3px;align-items:flex-start;margin:4px 0}"
        ".row img{width:112px;height:112px;image-rendering:pixelated;background:#000}"
        ".lab{width:220px;font-size:11px;color:#555}.lv{font-size:10px;color:#888;text-align:center}"
        "nav a{margin-right:8px}</style></head><body>",
        f"<h1>{H.escape(title)}</h1><p>{len(rows)} views. Each row is one view centre; columns are pyramid levels "
        f"{levels[0]}..{levels[-1]} (finest left), same physical centre, fixed voxel window, middle z plane, "
        "contrast stretched per view. Tissue labels are heuristic (see src/anyzoom/checks/snapshot.py): check them here.</p>",
    ]
    stains = sorted({r["stain"] for r in rows})
    o.append("<nav>" + "".join(f"<a href='#{H.escape(s)}'>{H.escape(s)}</a>" for s in stains) + "</nav>")
    o.append(
        "<h2>Views per stratum (all splits; red = none)</h2><table class='c'><tr><th>stain</th><th>tissue</th>"
        + "".join(f"<th>L{l}</th>" for l in levels)
        + "</tr>"
    )
    cc = {(c["stain"], c["level"], c["tissue"]): c["views"] for c in counts}
    for s in sorted({c["stain"] for c in counts}):
        for t in TISSUES:
            o.append(
                f"<tr><td>{H.escape(s)}</td><td>{t}</td>"
                + "".join(f"<td class='{'z' if not cc.get((s, l, t)) else ''}'>{cc.get((s, l, t), 0)}</td>" for l in levels)
                + "</tr>"
            )
    o.append("</table>")
    for s in stains:
        o.append(f"<h2 id='{H.escape(s)}'>{H.escape(s)}</h2>")
        for t in TISSUES:
            ks = sorted(k for k in stacks if k[0] == s and k[1] == t)
            if not ks:
                continue
            o.append(f"<h3>{H.escape(s)} / {t} ({len(ks)} centres)</h3>")
            for k in ks:
                rs = {int(r["level"]): r for r in stacks[k]}
                r0 = next(iter(rs.values()))
                lab = (
                    f"{H.escape(r0['split'])}<br>sub {H.escape(r0['subject'])} sample {H.escape(r0['sample'])}<br>"
                    f"acq {H.escape(r0['acquisition'])} strip {H.escape(str(r0['strip']))}<br>"
                    f"flags {H.escape(r0['tissue_flags'])}"
                )
                cells = "".join(
                    f"<div><img loading='lazy' src='{H.escape(thumb_src(rs[l]))}' title='{H.escape(rs[l]['view_id'])}'>"
                    f"<div class='lv'>L{l} {float(rs[l]['voxel_y_um']):.1f}um</div></div>"
                    if l in rs
                    else "<div><div style='width:112px;height:112px;background:#eee'></div><div class='lv'>-</div></div>"
                    for l in levels
                )
                o.append(f"<div class='row'><div class='lab'>{lab}</div>{cells}</div>")
    o.append("</body></html>")
    with open(path, "w") as f:
        f.write("\n".join(o))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
