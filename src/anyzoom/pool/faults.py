"""Faults of the source data that a block shows, and the blocks that they make unusable.

* Chunks that are missing in the archive read as zeros, without an error. The tissue mask comes from a coarse level, which often
  exists nevertheless, so a block can count as tissue and hold nothing. `lacks_data` compares the two.
* Strips at wrong positions (`configs/faults.yaml`): blocks written before `Slab` corrected them are left out.
"""

from __future__ import annotations

import functools
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .shards import decode_block

_REPO = Path(__file__).resolve().parents[3] / "configs" / "faults.yaml"
_WHEEL = Path(__file__).resolve().parents[1] / "faults.yaml"  # placed there when a wheel is built
LEAST = 0.1  # share of voxels with data below which a block is of no use


def data_share(block: np.ndarray) -> float:
    return float(np.count_nonzero(block) / block.size)


def lacks_data(share: float, meta: dict) -> bool:
    """Whether the voxels with data (their share of the block) are too few for the tissue that the mask puts there."""
    return share < max(LEAST, 0.8 * (meta.get("tissue_fraction") or 0.0))


@functools.cache
def _listed(kind: str) -> frozenset[str]:
    return frozenset(yaml.safe_load((_REPO if _REPO.is_file() else _WHEEL).read_text())[kind])


def misplaced_strips() -> frozenset[str]:
    """Acquisitions whose strips were joined at positions in the wrong unit."""
    return _listed("strips_in_voxels")


def strips_apart() -> frozenset[str]:
    """Acquisitions whose strips cannot be joined, because their order is not known."""
    return _listed("strips_apart")


def misplaced(meta: dict) -> bool:
    """A block of a slab whose strips were joined at positions in the wrong unit."""
    return "positions" not in meta and str(meta.get("asset", "")).partition("/")[2] in misplaced_strips()


def _check(root: str, path: str, blocks: list[tuple[int, int, dict]]) -> list[tuple[int, float]]:
    """The offsets and the share of voxels with data of the blocks of a shard that lack data."""
    out = []
    with open(Path(root) / path, "rb") as f:
        for offset, size, meta in blocks:
            share = data_share(decode_block(os.pread(f.fileno(), size, offset), meta))
            if lacks_data(share, meta):
                out.append((offset, round(share, 4)))
    return out


def find_blank(root: Path, index: list[list], workers: int = 0, log=print) -> tuple[dict[str, list[int]], dict]:
    """Read every block of an index (`pins._scan`). Returns the offsets of those that lack data, by shard, and a summary."""
    shards: dict[str, list] = {}
    for path, offset, size, meta in index:
        shards.setdefault(path, []).append((offset, size, meta))
    blank: dict[str, list[int]] = {}
    names = {(p, o): m for p, o, _, m in index}
    seen, assets, shares = Counter(m["dataset"] for *_, m in index), Counter(), []
    with ProcessPoolExecutor(workers or len(os.sched_getaffinity(0))) as pool:
        jobs = [pool.submit(_check, str(root), p, b) for p, b in shards.items()]
        for i, (path, job) in enumerate(zip(shards, jobs)):
            found = job.result()
            if found:
                blank[path] = [o for o, _ in found]
                assets.update(names[path, o]["asset"] for o, _ in found)
                shares += [s for _, s in found]
            if (i + 1) % 100 == 0:
                log(f"{i + 1} of {len(shards)} shards read, {len(shares)} blocks without the expected data", flush=True)
    lost = Counter(names[p, o]["dataset"] for p, v in blank.items() for o in v)
    by_level = Counter(str(names[p, o]["level"]) for p, v in blank.items() for o in v)
    moved = Counter(m["dataset"] for *_, m in index if misplaced(m))
    return blank, {"blocks": dict(seen), "without_data": dict(lost), "without_data_by_level": dict(sorted(by_level.items())),
                   "completely_blank": sum(s == 0 for s in shares), "assets_without_data": len(assets),
                   "most_affected": dict(assets.most_common(20)), "misplaced_strips": dict(moved)}

