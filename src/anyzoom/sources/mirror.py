"""Check whether the ORCD DANDI mirror holds a current copy of each asset.

The mirror's blob copies are refreshed nightly and verified by checksum, but its Zarr copies stopped in May 2026
(dandi-compute-core docs/backup.md). A Zarr asset is therefore used from the mirror only when this check finds its
metadata identical to the bucket's and a random sample of its objects present at the same size. Results go to a JSON
report that the data jobs read (`sources.use_mirror: auto`).

The check lists objects in the bucket (one request per 1,000 keys, from random start points) and stats the local
copies; it never walks a whole store. Run it on `mit_data_transfer`, not on a login node.
"""

from __future__ import annotations

import os
import random
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..cache import http
from ..cache.fsutil import atomic_write_json, read_json
from .dandi import S3_BASE, Asset, mirror_path

_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
METADATA_KEYS = ("zarr.json", ".zattrs", ".zgroup", ".zmetadata")


def list_keys(prefix: str, start_after: str = "", max_keys: int = 1000, s3_base: str = S3_BASE) -> list[tuple[str, int]]:
    params = {"list-type": "2", "prefix": prefix, "max-keys": str(max_keys)}
    if start_after:
        params["start-after"] = start_after
    r = http.session().get(s3_base + "/", params=params, timeout=60)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    return [(c.find("s3:Key", _NS).text, int(c.find("s3:Size", _NS).text)) for c in root.findall("s3:Contents", _NS)]


def _random_start(prefix: str, rng: random.Random) -> str:
    """A start-after key that lands somewhere inside a Zarr store's key space."""
    # Keys under a store look like <level>/c/<i>/<j>/<k> (v3) or <level>/<i>.<j>.<k> (v2); a random level digit and
    # a random leading index spread the samples over the store.
    return f"{prefix}{rng.randint(0, 6)}/c/{rng.randint(0, 40)}"


def check_zarr(asset: Asset, local: Path, sample: int = 200, seed: int = 0, s3_base: str = S3_BASE) -> dict:
    t0 = time.time()
    res = {"asset": asset.name, "kind": "zarr", "url": asset.url, "local": str(local), "status": "missing"}
    if not local.is_dir():
        return res
    prefix = f"zarr/{asset.object_id}/"
    meta_diff = []
    for key in METADATA_KEYS:
        remote = http.fetch(asset.url + key)
        path = local / key
        here = path.read_bytes() if path.is_file() else None
        if remote != here:
            meta_diff.append(key)
    rng = random.Random(f"{seed}:{asset.object_id}")
    keys: dict[str, int] = {}
    tries = 0
    while len(keys) < sample and tries < max(4, sample // 50):
        tries += 1
        for k, size in list_keys(prefix, _random_start(prefix, rng), max_keys=min(1000, sample), s3_base=s3_base):
            keys[k] = size
    if not keys:  # random start points missed every key: take the first page
        keys = dict(list_keys(prefix, "", max_keys=min(1000, sample), s3_base=s3_base))
    picked = rng.sample(sorted(keys), min(sample, len(keys)))
    missing, wrong = [], []
    for k in picked:
        p = local / k[len(prefix):]
        try:
            if p.stat().st_size != keys[k]:
                wrong.append(k[len(prefix):])
        except FileNotFoundError:
            missing.append(k[len(prefix):])
    ok = not meta_diff and not missing and not wrong and picked
    res.update(status="current" if ok else "stale", metadata_differs=meta_diff, sampled=len(picked),
               missing=len(missing), size_differs=len(wrong), examples=(missing + wrong)[:5],
               seconds=round(time.time() - t0, 1))
    return res


def check_blob(asset: Asset, local: Path) -> dict:
    res = {"asset": asset.name, "kind": "blob", "url": asset.url, "local": str(local)}
    try:
        size = local.stat().st_size
    except FileNotFoundError:
        return {**res, "status": "missing"}
    return {**res, "status": "current" if size == asset.size else "stale", "local_size": size, "size": asset.size}


def check_assets(assets: list[Asset], partitions: dict, mirror_root: str | None = None, sample: int = 200,
                 workers: int = 8, report: str | os.PathLike | None = None) -> list[dict]:
    def one(a: Asset) -> dict:
        local = mirror_path(a, partitions, mirror_root)
        try:
            return check_zarr(a, local, sample) if a.kind == "zarr" else check_blob(a, local)
        except Exception as exc:  # report and carry on; one bad store must not stop the survey
            return {"asset": a.name, "url": a.url, "status": "error", "error": repr(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, assets))
    if report:
        path = Path(report)
        path.parent.mkdir(parents=True, exist_ok=True)
        old = {r["url"]: r for r in (read_json(path, {}) or {}).get("assets", [])}
        old.update({r["url"]: {**r, "checked": time.time()} for r in results})
        atomic_write_json(path, {"updated": time.time(), "assets": sorted(old.values(), key=lambda r: r["asset"])})
    return results


def current_prefixes(report: str | os.PathLike, max_age_days: float = 14.0) -> dict[str, str]:
    """URL prefix -> local path for every asset the last check found current (and not too long ago)."""
    data = read_json(Path(report), {}) or {}
    now = time.time()
    out = {}
    for r in data.get("assets", []):
        if r.get("status") == "current" and now - r.get("checked", 0) < max_age_days * 86400:
            out[r["url"]] = r["local"]
    return out
