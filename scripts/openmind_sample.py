"""A sample of structural MRI from MIC-DKFZ/OpenMind (CC-BY-4.0), in tar shards.

    python openmind_sample.py --out DIR [--bytes 100e9] [--threads 16]

Chosen by rule, from the metadata table of the pinned commit:
  * not derived, a structural modality, not from an AOMIC or ex vivo dataset, no subject named like a donor of this project;
  * from the NIfTI header: one 3-D volume, voxels of at most 1.05 mm, largest / smallest voxel size at most 1.25,
    at least 64 voxels along each axis;
  * rounds over the source datasets: each round takes at most one more image of every dataset, until the size is reached.
    The order of datasets and of images is that of the SHA-256 of their names. A new subject comes before a second image of one.
Each image comes with its anatomy mask and its deface mask. Every file is checked against the SHA-256 that the server gives.
A second start keeps the finished shards. No account, token or personal detail is used.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import struct
import tarfile
import threading
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO, COMMIT = "MIC-DKFZ/OpenMind", "7a1d5ce1ff35de400b7f4c0dc957a69c5b581409"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{COMMIT}/"
MODALITIES = ["T1w", "T2w", "FLAIR", "UNIT1_denoised", "UNIT1", "T2starw", "PDw"]
AOMIC = {"ds003097", "ds002785", "ds002790"}
EXVIVO = {"ds003716", "ds004640"}  # ex vivo cases of the MGH series (EXC004, EXC007, EXC012)
DONOR = re.compile(r"^sub-(EXC|I\d\d($|[^0-9])|HCPA|MITU|SChmi|Ha\d|Hb\d|KC\d)", re.I)
SHARD = 2_000_000_000
local = threading.local()


def get(path, first=None):
    """(bytes, response); waits when the server asks for it."""
    if not hasattr(local, "s"):
        local.s = requests.Session()
        local.s.headers["User-Agent"] = "anyzoom-fetch"
    headers = {"Range": f"bytes=0-{first - 1}"} if first else {}
    for attempt in range(12):
        try:
            r = local.s.get(BASE + path, headers=headers, timeout=120)
        except requests.RequestException:
            time.sleep(min(2**attempt, 120))
            continue
        if r.status_code in (200, 206):
            return r.content, r
        if r.status_code == 404:
            return None, r
        wait = re.search(r"t=(\d+)", r.headers.get("ratelimit", ""))
        time.sleep(int(wait.group(1)) + random.random() * 5 if r.status_code == 429 and wait else min(2**attempt, 120))
    raise RuntimeError(f"no answer for {path}")


def header(path):
    """(shape, voxel sizes) of a .nii.gz from its first bytes; None if it cannot be read."""
    data, _ = get(path, 8192)
    if data is None:
        return None
    try:
        h = zlib.decompressobj(31).decompress(data, 540)
        for e in "<>":
            if struct.unpack(e + "i", h[:4])[0] == 348:
                dim = struct.unpack(e + "8h", h[40:56])
                pix = struct.unpack(e + "8f", h[76:108])
                break
            if struct.unpack(e + "i", h[:4])[0] == 540:
                dim = struct.unpack(e + "8q", h[16:80])
                pix = struct.unpack(e + "8d", h[104:168])
                break
        else:
            return None
    except (zlib.error, struct.error):
        return None
    if dim[0] < 3 or any(d != 1 for d in dim[4:dim[0] + 1]):
        return None
    return list(dim[1:4]), [abs(float(p)) for p in pix[1:4]]


def good(found):
    if found is None:
        return False
    shape, vox = found
    return min(vox) > 0 and max(vox) <= 1.05 and max(vox) / min(vox) <= 1.25 and min(shape) >= 64


def whole(path):
    data, r = get(path)
    if data is None:
        return None, None
    first = r.history[0] if r.history else r
    want = first.headers.get("X-Linked-ETag", "").strip('"')
    have = hashlib.sha256(data).hexdigest()
    if len(want) == 64 and want != have:
        raise RuntimeError(f"checksum of {path} differs")
    return data, have


def rank(*names):
    return hashlib.sha256("/".join(names).encode()).hexdigest()


def candidates(table):
    """{dataset: rows in the order in which they are tried}."""
    per = defaultdict(lambda: defaultdict(list))
    for r in table:
        ds, sub = r["image_path"].split("/")[:2]
        if r["derived_from"] or r["modality"] not in MODALITIES or ds in AOMIC | EXVIVO or DONOR.match(sub):
            continue
        per[ds][sub].append(r)
    out = {}
    for ds, subs in per.items():
        rows = []
        for i, sub in enumerate(sorted(subs, key=lambda s: rank(ds, s))):
            mine = sorted(subs[sub], key=lambda r: (MODALITIES.index(r["modality"]), rank(r["image_path"])))
            one = {}
            for r in mine:
                one.setdefault(r["modality"], r)
            # the first image of subjects takes the modalities in turn, so that not all are T1w
            have = list(one.values())
            have = have[i % len(have):] + have[:i % len(have)]
            rows += [(j, i, r) for j, r in enumerate(have)]
        out[ds] = [r for _, _, r in sorted(rows, key=lambda x: x[:2])]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bytes", type=float, default=100e9)
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = a.out / "openneuro_metadata.csv"
    if not meta.exists():
        data, sha = whole("openneuro_metadata.csv")
        meta.write_bytes(data)
    table = list(csv.DictReader(io.StringIO(meta.read_text())))
    queue = candidates(table)
    order = sorted(queue, key=rank)
    print(f"{len(table)} images in the table; {sum(map(len, queue.values()))} candidates in {len(order)} datasets", flush=True)

    manifest = a.out / "manifest.csv"
    fields = ["shard", "dataset", "subject", "modality", "image_path", "shape", "voxel_mm", "bytes", "sha256",
              "anat_mask_path", "anat_mask_sha256", "anon_mask_path", "anon_mask_sha256"]
    done, total = set(), 0
    if manifest.exists():
        for r in csv.DictReader(manifest.open()):
            done.add(r["image_path"])
            total += int(r["bytes"])
    else:
        manifest.write_text(",".join(fields) + "\n")
    for part in a.out.glob("*.tar.part"):
        part.unlink()
    number = len(list(a.out.glob("openmind-*.tar")))
    misses, dead = defaultdict(int), set()  # (dataset, modality) that three headers in a row turned away

    def take(ds):
        while queue[ds]:
            r = queue[ds].pop(0)
            key = (ds, r["modality"])
            if key in dead:
                continue
            if r["image_path"] in done:
                return None  # this round's image of the dataset is here already
            path = "OpenMind/" + r["image_path"]
            found = header(path)
            if not good(found):
                misses[key] += 1
                if misses[key] >= 3:
                    dead.add(key)
                continue
            misses[key] = 0
            files = [whole("OpenMind/" + r[k]) for k in ("image_path", "anat_mask_path", "anon_mask_path")]
            if any(f[0] is None for f in files):
                continue
            return r, found, files
        return None

    tar, rows, size, began = None, [], 0, time.time()

    def seal():
        nonlocal tar, rows, size, number
        if tar is None:
            return
        tar.close()
        final = a.out / f"openmind-{number:04d}.tar"
        final.with_suffix(".tar.part").rename(final)
        with manifest.open("a", newline="") as f:
            csv.DictWriter(f, fields).writerows(rows)
        print(f"{final.name}: {len(rows)} images; {total / 1e9:.1f} GB in {(time.time() - began) / 60:.0f} min", flush=True)
        tar, rows, size, number = None, [], 0, number + 1

    with ThreadPoolExecutor(a.threads) as pool:
        turn = 0
        while total < a.bytes and any(queue.values()):
            turn += 1
            left = [d for d in order if queue[d]]
            for at in range(0, len(left), 4 * a.threads):
                for got in pool.map(take, left[at:at + 4 * a.threads]):
                    if got is None or total >= a.bytes:
                        continue
                    r, (shape, vox), files = got
                    if tar is None:
                        tar = tarfile.open(a.out / f"openmind-{number:04d}.tar.part", "w")
                    for key, (data, _) in zip(("image_path", "anat_mask_path", "anon_mask_path"), files):
                        info = tarfile.TarInfo(r[key])
                        info.size, info.mode = len(data), 0o640
                        tar.addfile(info, io.BytesIO(data))
                    n = sum(len(f[0]) for f in files)
                    total, size = total + n, size + n
                    rows.append({"shard": f"openmind-{number:04d}.tar", "dataset": r["image_path"].split("/")[0],
                                 "subject": r["image_path"].split("/")[1], "modality": r["modality"],
                                 "image_path": r["image_path"], "shape": "x".join(map(str, shape)),
                                 "voxel_mm": "x".join(f"{v:.4g}" for v in vox), "bytes": n, "sha256": files[0][1],
                                 "anat_mask_path": r["anat_mask_path"], "anat_mask_sha256": files[1][1],
                                 "anon_mask_path": r["anon_mask_path"], "anon_mask_sha256": files[2][1]})
                    if size >= SHARD:
                        seal()
                if total >= a.bytes:
                    break
            print(f"round {turn} done: {total / 1e9:.1f} GB", flush=True)
        seal()
    got = list(csv.DictReader(manifest.open()))
    summary = {"images": len(got), "bytes": total, "datasets": len({r["dataset"] for r in got}),
               "subjects": len({(r["dataset"], r["subject"]) for r in got}), "rounds": turn,
               "modality": {m: sum(r["modality"] == m for r in got) for m in MODALITIES}}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (a.out / "SHA256SUMS").open("w") as f:
        for path in [*sorted(a.out.glob("openmind-*.tar")), manifest, meta]:
            h = hashlib.sha256()
            with path.open("rb") as g:
                for chunk in iter(lambda: g.read(1 << 24), b""):
                    h.update(chunk)
            f.write(f"{h.hexdigest()}  {path.name}\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
