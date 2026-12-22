"""List DANDI assets from the public bucket and map them to the ORCD mirror.

Asset listings come from `s3://dandiarchive/dandisets/<id>/<version>/assets.jsonld`, read anonymously, so nothing
here needs the DANDI API or credentials.
"""

from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..cache import http

S3_BASE = "https://dandiarchive.s3.amazonaws.com"

# Copy of dandi-compute-core's src/dandi_compute_code/backup/partitions.json (commit ca09306, 18 December 2026).
# That file is the source of truth for the ORCD mirror; pass `partitions_file` to read the live one on the cluster.
DEFAULT_PARTITIONS = {
    "mirror_root": "/orcd/data/dandi",
    "blobs": {**{h: "001" for h in "0123456789"}, **{h: "002" for h in "abcdef"}},
    "zarr": {h: "002" for h in "0123456789abcdef"},
}
PARTITIONS_ON_ORCD = [
    "/orcd/data/dandi/001/dandi-compute/dandi-compute-core/src/dandi_compute_code/backup/partitions.json",
    "/orcd/data/dandi/001/backup/simple-s3-backup/src/simple_s3_backup/partitions.json",
]

_ZARR = re.compile(r"/zarr/([0-9a-f-]{36})/?$")
_BLOB = re.compile(r"/blobs/[0-9a-f]{3}/[0-9a-f]{3}/([0-9a-f-]{36})$")


@dataclass
class Asset:
    dandiset: str
    path: str
    url: str  # s3 https URL; for Zarr it ends with '/'
    kind: str  # zarr | blob
    object_id: str  # zarr id or blob id
    size: int

    @property
    def name(self) -> str:
        return f"dandi:{self.dandiset}/{self.path}" if self.dandiset else self.path


def list_assets(dandiset: str, version: str = "draft", s3_base: str = S3_BASE) -> list[Asset]:
    url = f"{s3_base}/dandisets/{dandiset}/{version}/assets.jsonld"
    data = http.fetch(url)
    if data is None:
        raise FileNotFoundError(f"no asset listing at {url}")
    out = []
    for a in json.loads(data):
        s3 = [u for u in a.get("contentUrl", []) if u.startswith(s3_base)]
        if not s3:
            continue
        u = s3[0]
        if (m := _ZARR.search(u)):
            out.append(Asset(dandiset, a["path"], u.rstrip("/") + "/", "zarr", m.group(1), int(a.get("contentSize", 0))))
        elif (m := _BLOB.search(u)):
            out.append(Asset(dandiset, a["path"], u, "blob", m.group(1), int(a.get("contentSize", 0))))
    return out


def dandiset_license(dandiset: str, version: str = "draft", s3_base: str = S3_BASE) -> list[str]:
    """Licenses the dandiset's own metadata declares, e.g. ['spdx:CC-BY-4.0']."""
    data = http.fetch(f"{s3_base}/dandisets/{dandiset}/{version}/dandiset.jsonld")
    if data is None:
        raise FileNotFoundError(f"no metadata for dandiset {dandiset}/{version}")
    lic = json.loads(data).get("license") or []
    return [lic] if isinstance(lic, str) else list(lic)


def select(assets: list[Asset], include: list[str], exclude: list[str], max_assets: int = 0) -> list[Asset]:
    """Keep assets whose path matches any include glob and no exclude glob (fnmatch, '*' crosses '/')."""
    keep = [a for a in assets
            if any(fnmatch.fnmatch(a.path, p) for p in include) and not any(fnmatch.fnmatch(a.path, p) for p in exclude)]
    keep.sort(key=lambda a: a.path)
    return keep[:max_assets] if max_assets else keep


def load_partitions(partitions_file: str | None = None) -> dict:
    for candidate in ([partitions_file] if partitions_file else []) + PARTITIONS_ON_ORCD:
        if candidate and Path(candidate).is_file():
            return json.loads(Path(candidate).read_text())
    return DEFAULT_PARTITIONS


def mirror_path(asset: Asset, partitions: dict | None = None, mirror_root: str | None = None) -> Path:
    """Where the ORCD mirror keeps an asset: blobs/{id[0:3]}/{id[3:6]}/{id} or zarr/{id}."""
    p = partitions or DEFAULT_PARTITIONS
    root = Path(mirror_root or p["mirror_root"])
    oid = asset.object_id
    if asset.kind == "blob":
        return root / p["blobs"][oid[0]] / "s3dandiarchive" / "blobs" / oid[0:3] / oid[3:6] / oid
    return root / p["zarr"][oid[0]] / "s3dandiarchive" / "zarr" / oid
