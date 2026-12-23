"""Voxel heights that differ from what the files state (`data.voxel_heights`).

A table gives, for the images of a subject, a period and a stain, the height of a voxel (y) at level 0 as the files state it and
as it is best known. The loader changes the voxel size and the position of a block with it when the block is used, along y and,
by the same factor, along z: both come from the pixels of a camera that looks at a sheet of light at 45 degrees. So the pool
keeps what the archive states and a better table needs no new pool. The stated size stays in the metadata as `voxel_um_stated`.
"""

from __future__ import annotations

import csv
import functools
import re
from collections import Counter
from pathlib import Path

from ..pool.pins import file_sha256

_REPO = Path(__file__).resolve().parents[3] / "configs" / "voxel_heights.tsv"
_WHEEL = Path(__file__).resolve().parents[1] / "voxel_heights.tsv"  # placed there when a wheel is built
_NAME = re.compile(r"dandi:(\d+)/(sub-[^/]+)/ses-(\d{8}).*_stain-([^_]+)_")
CLOSE = 0.003  # relative difference up to which a height counts as the stated one


def table(name: str) -> Path:
    """The file of a setting: `measured` is the table of this repository."""
    if name != "measured":
        return Path(name).expanduser()
    return _REPO if _REPO.is_file() else _WHEEL


class Heights:
    def __init__(self, name: str):
        self.path = table(name)
        with open(self.path, encoding="utf-8") as f:
            self.rows = list(csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t"))
        for r in self.rows:
            if not 0.5 < float(r["use_um"]) / float(r["stated_um"]) < 2:
                raise ValueError(f"{self.path}: impossible height in {r}")
        self._of = functools.lru_cache(maxsize=None)(self._find)

    def _find(self, asset: str) -> tuple[tuple[float, float, str], ...]:
        """(stated, used, basis) of every row for this image."""
        m = _NAME.match(asset)
        if not m:
            return ()
        dandiset, subject, day, stain = m.groups()
        return tuple((float(r["stated_um"]), float(r["use_um"]), r.get("basis") or "") for r in self.rows
                     if (r["dandiset"], r["subject"]) == (dandiset, subject)
                     and int(r["first_day"]) <= int(day) <= int(r["last_day"])
                     and ("*" in r["stains"] or stain.lower() in r["stains"].lower().split(",")))

    def _row(self, meta: dict) -> tuple[float, float, str] | None:
        """The row whose stated height is that of the file."""
        stated = meta.get("voxel_um_stated", meta["voxel_um"])[1] / 2 ** meta["level"]
        return next((r for r in self._of(str(meta.get("asset", ""))) if abs(stated / r[0] - 1) < CLOSE), None)

    def factor(self, meta: dict) -> float | None:
        """Used over stated height of a block's voxels. None: the table does not say."""
        row = self._row(meta)
        return row[1] / row[0] if row else None

    def apply(self, meta: dict) -> dict:
        """The metadata with the height of the table, and the depth (z) changed by the same factor. Metadata that were
        changed before stay as they are."""
        if "voxel_um_stated" in meta:
            return meta
        f = self.factor(meta)
        if f is None or f == 1:
            return meta

        def scaled(m: dict) -> dict:
            return {**m, **{k: [m[k][0] * f, m[k][1] * f, m[k][2]] for k in ("voxel_um", "origin_um") if k in m}}
        out = {**scaled(meta), "voxel_um_stated": meta["voxel_um"]}
        return {**out, "context": scaled(meta["context"])} if meta.get("context") else out

    def record(self, metas) -> dict:
        """For run.json: which table was used, and how many blocks it changes, confirms, or does not name, by dataset. Inferred
        heights are counted apart from measured ones."""
        n: dict[str, Counter] = {}
        for m in metas:
            row = self._row(m)
            how = "not in the table"
            if row:
                f = row[1] / row[0]
                how = ("as stated" if abs(f - 1) < 1e-9 else f"times {f:.3f}") + ", inferred" * row[2].startswith("inferred")
            n.setdefault(m.get("dataset", ""), Counter())[how] += 1
        return {"table": self.path.name, "sha256": file_sha256(self.path), "blocks": {k: dict(v) for k, v in sorted(n.items())}}
