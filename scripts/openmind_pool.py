"""Pool blocks from the OpenMind sample, and a pinned list that holds them beside an older list.

    python scripts/openmind_pool.py blocks -c configs/pilot.yaml -c configs/runs/base.yaml --root POOL/om0 \
        --base pilot-v2 --sample DIR
    python scripts/openmind_pool.py pin    -c configs/pilot.yaml -c configs/runs/base.yaml --root POOL/om0 \
        --base pilot-v2 --name pilot-v2-om

Run it with the code that will train on the list (PYTHONPATH), because that code decides which blocks a run uses.

Blocks: from each image, cut to the box of its anatomy mask, with the voxels of the deface mask set to 0 (no data), at its own
voxel size (level 0) and, for a part of the slabs and cubes, at twice that (level 1). Position and thin axis follow from the name
of the image. The list: per geometry, OpenMind blocks become `--share` of the training blocks, and as many blocks of the base
list with voxels of `--coarse-um` or more are left out, at random, so the share of finer crops stays.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import shutil
import tarfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from anyzoom.config import load_config
from anyzoom.data.dataset import _Crops
from anyzoom.data.sampling import cell
from anyzoom.data.shapes import ORIENTATIONS
from anyzoom.heldout import HeldOut
from anyzoom.pool import pins
from anyzoom.pool.shards import ShardWriter, block_codec, encode_block

GEOMETRIES = ("slab", "cube", "plane")
COARSE_PART = 0.2  # of the slabs and cubes: at level 1


def usable_of(cfg):
    return _Crops(cfg.data, cfg.model.modalities, 0, cfg.sources.allowed_licenses, HeldOut.load()).usable


def training_counts(cfg, pool: Path, base: str) -> dict[str, int]:
    index = pins.read_index(pool, pool / "pins" / f"{base}.json", usable_of(cfg))
    return {g: len(index[g]) for g in GEOMETRIES}


def halved(x: np.ndarray) -> np.ndarray:
    """Means of 2 x 2 x 2 voxels over those with data."""
    n = [s // 2 * 2 for s in x.shape]
    v = x[:n[0], :n[1], :n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).astype(np.float32)
    count = (v > 0).sum((1, 3, 5))
    mean = v.sum((1, 3, 5)) / np.maximum(count, 1)
    return np.where(count > 0, np.maximum(np.rint(mean), 1), 0).astype(x.dtype)


def prepared(image, anat, deface) -> tuple[np.ndarray, np.ndarray, tuple]:
    """(voxels in 16 bits, anatomy, voxel sizes in um), z, y, x from inferior, posterior, left, cut to the box of the anatomy."""
    import nibabel as nib
    order = nib.orientations.io_orientation(image.affine)
    x, a, d = (nib.orientations.apply_orientation(np.asarray(i.dataobj), order) for i in (image, anat, deface))
    zooms = [float(z) for z in image.header.get_zooms()[:3]]
    voxel = [0.0] * 3
    for i, (ax, _) in enumerate(order):
        voxel[int(ax)] = zooms[i] * 1000
    x = np.nan_to_num(np.asarray(x, np.float32).T, posinf=0, neginf=0).clip(0)
    a, d = np.asarray(a).T > 0, np.asarray(d).T > 0
    x[d] = 0
    some = x[x > 0]
    if not some.size or not a.any():
        raise ValueError("no voxel with data or no anatomy")
    u = np.clip(np.rint(x * (30000 / max(float(np.percentile(some, 99.9)), 1e-6))), 0, 65535).astype(np.uint16)
    u[(x > 0) & (u == 0)] = 1
    box = tuple(slice(int(at.min()), int(at.max()) + 1) for at in np.nonzero(a))
    return u[box], (a & ~d)[box], tuple(voxel[::-1])


def one_block(x, a, template, least, thin: int, rng) -> tuple[np.ndarray, list[int], float]:
    """A block of at most `template` (thin axis first) at a place where half of it is anatomy, or the best of 8 places; padded
    with 0 to at least `least`. Returns the block, its first voxel in the image and its share of anatomy."""
    order = ORIENTATIONS["zyx"[thin]]
    size = [min(template[order.index(i)], x.shape[i]) for i in range(3)]
    best = None
    for _ in range(8):
        at = [int(rng.integers(0, n - s + 1)) for n, s in zip(x.shape, size)]
        share = float(a[tuple(slice(o, o + s) for o, s in zip(at, size))].mean())
        if best is None or share > best[1]:
            best = at, share
        if share >= 0.5:
            break
    at, share = best
    block = x[tuple(slice(o, o + s) for o, s in zip(at, size))]
    want = [least[order.index(i)] for i in range(3)]
    before = [max(w - s, 0) // 2 for w, s in zip(want, size)]
    block = np.pad(block, [(b, max(w - s, 0) - b) for b, w, s in zip(before, want, size)])
    return block, [o - b for o, b in zip(at, before)], share


def blocks_of(job) -> list[tuple]:
    """The encoded blocks of one image: (data, how, meta)."""
    import nibabel as nib
    number, row, files, per, templates, least, seed = job
    try:  # a few files of the source are broken: cut off, or with masks of another shape
        x, a, voxel = prepared(*(nib.Nifti1Image.from_bytes(gzip.decompress(b)) for b in files))
    except (ValueError, OSError, EOFError, IndexError, zlib.error, nib.spatialimages.HeaderDataError) as error:
        print(f"left out {row['image_path']}: {type(error).__name__}: {error}", flush=True)
        return []
    codec = block_codec("zstd", 5)
    rng = np.random.default_rng([seed, int(hashlib.sha256(row["image_path"].encode()).hexdigest()[:12], 16)])
    levels = [(x, a, voxel)]
    levels.append((halved(x), halved(a.astype(np.uint16) * 2) > 0, tuple(2 * v for v in voxel)))
    out, part = [], 0
    for g in GEOMETRIES:
        n = int(per[g]) + int(rng.random() < per[g] % 1)
        first = int(rng.integers(3))
        for k in range(n):
            level = int(g != "plane" and rng.random() < COARSE_PART)
            y, m, v = levels[level]
            thin = (first + k) % 3 if g != "cube" else 0
            block, origin, share = one_block(y, m, templates[g], least[g], thin, rng)
            if not block.any():
                continue
            data, how = encode_block(block, codec)
            meta = {"geometry": g, "thin_axis": "zyx"[thin] if g != "cube" else None, "dataset": "openmind", "modality": "mri",
                    "license": "spdx:CC-BY-4.0", "asset": "openmind:" + row["image_path"], "url": "", "level": level,
                    "voxel_um": list(v), "origin_vox": origin, "origin_um": [o * s for o, s in zip(origin, v)],
                    "target_um": float(np.mean(v)), "key": [9, seed, 0, number], "part": part, "read_id": f"om-{number}",
                    "tissue_draw": True, "tissue_fraction": round(share, 4), "data_fraction": round(float((block > 0).mean()), 4)}
            out.append((data, how, meta))
            part += 1
    return out


def jobs(sample: Path, per, templates, least, seed: int, limit: int):
    rows = list(csv.DictReader((sample / "manifest.csv").open()))
    number = 0
    for shard in sorted({r["shard"] for r in rows}):
        with tarfile.open(sample / shard) as tar:
            for row in (r for r in rows if r["shard"] == shard):
                files = [tar.extractfile(row[k]).read() for k in ("image_path", "anat_mask_path", "anon_mask_path")]
                yield number, row, files, per, templates, least, seed
                number += 1
                if limit and number >= limit:
                    return


def make_blocks(cfg, a) -> None:
    pool = a.root.parent
    counts = training_counts(cfg, pool, a.base)
    images = sum(1 for _ in csv.DictReader((a.sample / "manifest.csv").open()))
    need = {g: round(a.share * n) for g, n in counts.items()}
    per = {g: a.spare * need[g] / images for g in GEOMETRIES}
    by_name = {g.name: g for g in cfg.data.geometries}
    templates = {g: cfg.data.template(by_name[g]) for g in GEOMETRIES}
    least = {g: by_name[g].crop for g in GEOMETRIES}
    print(f"training blocks of {a.base}: {counts}; OpenMind wanted: {need}; {images} images; per image {per}", flush=True)
    if a.root.exists():
        shutil.rmtree(a.root)
    writer = ShardWriter(a.root, max_bytes=a.max_bytes, shard_bytes=512 * 2**20, codec=block_codec("zstd", 5))
    source = jobs(a.sample, per, templates, least, a.seed, a.limit)
    done = written = 0
    with ProcessPoolExecutor(a.workers) as pool_:
        while batch := [j for _, j in zip(range(4 * a.workers), source)]:
            for found in pool_.map(blocks_of, batch):
                done += 1
                if found:
                    writer.add_read(found)
                    written += len(found)
            if done % (40 * a.workers) == 0:
                print(f"{done} images, {written} blocks, {writer.sealed_bytes / 1e9:.1f} GB", flush=True)
    writer.close()
    print(f"{done} images, {written} blocks, {writer.sealed_bytes / 1e9:.1f} GB", flush=True)


def make_pin(cfg, a) -> None:
    pool = a.root.parent
    base, out = pool / "pins" / f"{a.base}.json", pool / "pins" / f"{a.name}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    pin = json.loads(base.read_text())
    usable = usable_of(cfg)
    old = pins.read_index(pool, base, usable)
    manifest = json.loads((a.root / "manifest.json").read_text())
    shards = [{**{k: v for k, v in s.items() if k != "name"}, "path": f"{a.root.name}/{s['name']}"} for s in manifest["shards"]]
    new = [b for s in shards for b in pins._scan_shard(pool, s["path"])]
    rng = np.random.default_rng(a.seed)
    left = {p: list(v) for p, v in pin.get("left_out", {}).items()}
    summary = {}
    for g in GEOMETRIES:
        mine = [b for b in new if b[3]["geometry"] == g and usable(b[3]["shape"], b[3])]
        coarse = [b for b in old[g] if 2.0 ** cell(b[3])[1] >= a.coarse_um]
        n = min(round(a.share * len(old[g])), len(mine), len(coarse))
        for i in rng.permutation(len(mine))[n:]:
            left.setdefault(mine[i][0], []).append(mine[i][1])
        for i in rng.permutation(len(coarse))[:n]:
            path, offset = coarse[i][0], coarse[i][1]
            left.setdefault(Path(path).relative_to(pool).as_posix(), []).append(offset)
        summary[g] = {"base": len(old[g]), "coarse": len(coarse), "openmind": n, "openmind_written_usable": len(mine),
                      "share": round(n / len(old[g]), 4)}
    print(summary, flush=True)
    pin["shards"] = pin["shards"] + shards
    pin["left_out"] = left
    pin["openmind"] = {"base": a.base, "base_sha256": pins.file_sha256(base), "share": a.share, "coarse_um": a.coarse_um,
                       "seed": a.seed, "geometries": summary}
    pins.atomic_write_json(out, pin)
    pins._keep_index(out, pins._blocks(pool, base) + new)
    check = pins.read_index(pool, out, usable)
    print({g: len(check[g]) for g in GEOMETRIES}, {g: sum(b[3]["dataset"] == "openmind" for b in check[g]) for g in GEOMETRIES})
    # the even-light file belongs to one list; its slabs are those of the base list, of which this list has a part
    light = pool / "pins" / f"{a.base}.even-light.npz"
    if light.exists():
        with np.load(light) as f:
            arrays = {k: f[k] for k in f.files}
        text = json.loads(arrays["slabs"].tobytes())
        if text["shard_list_sha256"] != pins.file_sha256(base):
            raise SystemExit(f"{light} is not of {base}")
        text["shard_list_sha256"] = pins.file_sha256(out)
        arrays["slabs"] = np.frombuffer(json.dumps(text).encode(), np.uint8)
        with open(pool / "pins" / f"{a.name}.even-light.npz", "wb") as f:
            np.savez(f, **arrays)
    buffer = io.StringIO()
    print(json.dumps(summary), file=buffer)
    (pool / "pins" / f"{a.name}.summary.json").write_text(buffer.getvalue())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["blocks", "pin"])
    p.add_argument("-c", "--config", action="append", required=True)
    p.add_argument("--sample", type=Path)
    p.add_argument("--root", required=True, type=Path, help="folder of the new shards, inside the pool")
    p.add_argument("--base", required=True)
    p.add_argument("--name")
    p.add_argument("--share", type=float, default=0.16)
    p.add_argument("--coarse-um", type=float, default=16.0)
    p.add_argument("--spare", type=float, default=1.1, help="blocks written over those wanted")
    p.add_argument("--max-bytes", type=int, default=250 * 10**9)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="only the first images, to try")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    (make_blocks if a.what == "blocks" else make_pin)(cfg, a)


if __name__ == "__main__":
    main()
