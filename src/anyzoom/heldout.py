"""The list of held-out tissue (`configs/heldout.yaml`) and the checks against it.

There is no config option to change or disable the list, so no experiment can bring held-out tissue back by accident.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2] / "configs" / "heldout.yaml"
_WHEEL = Path(__file__).resolve().parent / "heldout.yaml"  # placed there when a wheel is built
_WIDE = {"MITU01"}  # a training donor of which only some slabs are held out
DEVELOPMENT = "000026-development"  # the entry of the donors on which settings may be compared (docs/pilot-analysis.md)
_NAME = re.compile(r"^dandi:(\d{6})/(.*)$")


@dataclass(frozen=True)
class Entry:
    id: str
    dandiset: str
    donor: str
    unit: str
    patterns: tuple[str, ...]
    reason: str
    used_by: str
    subjects: tuple[str, ...] = ()

    def matches(self, dandiset: str, path: str) -> bool:
        return dandiset == self.dandiset and any(fnmatchcase(path, p) for p in self.patterns)


class HeldOut:
    def __init__(self, entries: list[Entry], sha256: str = ""):
        self.entries = entries
        self.sha256 = sha256

    @classmethod
    def load(cls, path: str | Path | None = None) -> HeldOut:
        p = Path(path) if path else (_REPO if _REPO.is_file() else _WHEEL)
        data = p.read_bytes()
        entries = [Entry(**{k: tuple(v) if isinstance(v, list) else v for k, v in e.items()})
                   for e in yaml.safe_load(data)["heldout"]]
        if len({e.id for e in entries}) != len(entries) or not all(e.patterns for e in entries):
            raise ValueError(f"{p}: every entry needs a unique id and at least one pattern")
        return cls(entries, hashlib.sha256(data).hexdigest())

    def find(self, dandiset: str, path: str) -> Entry | None:
        return next((e for e in self.entries if e.matches(dandiset, path)), None)

    def for_development(self, dandiset: str, path: str) -> Entry:
        """For code that tunes a method on labels: the entry of a development donor. All other tissue is refused, held out or
        not, so that no such code can open an evaluation donor by a wrong name. `find` still holds these donors out."""
        e = self.find(dandiset, path)
        if e is None or e.id != DEVELOPMENT:
            raise PermissionError(f"not a development donor: {dandiset}/{path}" + (f", held out as {e.id}" if e else ""))
        return e

    def find_name(self, name: str) -> Entry | None:
        """The entry that holds out an asset named `dandi:<dandiset>/<path>`, or by its URL, as pool blocks record it."""
        m = _NAME.match(name or "")
        return self.find(m.group(1), m.group(2)) if m else self.find_url(name) if "://" in (name or "") else None

    def find_url(self, url: str) -> Entry | None:
        """The entry whose specimen is a directory in a URL outside DANDI, such as `.../I58/brain-hemi/...`."""
        parts = {p.removeprefix("sub-") for p in url.split("/")}
        return next((e for e in self.entries if parts & {s.removeprefix("sub-") for s in e.subjects} - _WIDE), None)

    def split(self, assets: list) -> tuple[list, dict[str, int]]:
        """Assets that may be used, and the number removed per entry (entries of the assets' dandisets only)."""
        used = {a.dandiset for a in assets}
        removed = {e.id: 0 for e in self.entries if e.dandiset in used}
        keep = []
        for a in assets:
            e = self.find(a.dandiset, a.path)
            if e is None:
                keep.append(a)
            else:
                removed[e.id] += 1
        return keep, removed
