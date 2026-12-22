"""Layout of the anyzoom root on BCS group flash scratch, and the 2 TB budget that covers it.

    <root>/cache/     raw range responses (PackStore), cap storage.cache_bytes
    <root>/queue/     fetch requests from compute jobs to the transfer-node job
    <root>/pool/      sampled blocks for training, cap storage.pool_bytes, split among fillers
    <root>/mirror/    mirror-check reports
    <root>/converted/ NIfTI sources as OME-Zarr (anyzoom convert), counted with runs and logs
    <root>/masks/     tissue masks of the source assets, counted with runs and logs
    <root>/runs/      checkpoints and logs, checked against storage.runs_reserve_bytes
    <root>/logs/      Slurm output

The caps are fixed shares, checked when the config loads (cache + pool + runs reserve <= max_bytes), so each
writer enforces its own cap without coordinating with the others, and the total stays under max_bytes.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .cache.packstore import cache_stats
from .config import FREE_CHECK_ABOVE, Config, resolve_path
from .pool.shards import pool_stats


@dataclass
class Layout:
    root: Path

    @classmethod
    def from_config(cls, cfg: Config) -> Layout:
        return cls(resolve_path(cfg.storage.root))

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def queue(self) -> Path:
        return self.root / "queue"

    @property
    def pool(self) -> Path:
        return self.root / "pool"

    @property
    def mirror(self) -> Path:
        return self.root / "mirror"

    @property
    def masks(self) -> Path:
        return self.root / "masks"

    @property
    def converted(self) -> Path:
        return self.root / "converted"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def make(self) -> None:
        old = os.umask(0o027)
        try:
            for p in (self.root, self.cache, self.queue, self.pool, self.mirror, self.masks, self.runs, self.logs):
                p.mkdir(parents=True, exist_ok=True)
        finally:
            os.umask(old)


class FileSystemFullError(OSError):
    pass


def check_free(cfg: Config) -> None:
    """FileSystemFullError if `max_bytes` allows more than 2 TB while the file system has less than `min_free_bytes` free."""
    sizes, root = cfg.storage.sizes(), Layout.from_config(cfg).root
    if sizes["max_bytes"] <= FREE_CHECK_ABOVE:
        return
    free = shutil.disk_usage(root).free
    if free < sizes["min_free_bytes"]:
        raise FileSystemFullError(f"{free / 1e12:.1f} TB are free on the file system of {root}, less than "
                                  f"{sizes['min_free_bytes'] / 1e12:.0f} TB. Lower storage.max_bytes to 2TB or less")


def dir_bytes(path: Path) -> int:
    """Bytes in a small tree (runs and logs). Not for the cache or pool, whose manifests carry their size."""
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_blocks * 512
            except FileNotFoundError:
                pass
    return total


def reserve_bytes(lay: Layout) -> int:
    """Everything charged to `runs_reserve_bytes`: checkpoints, logs, tissue masks and converted sources."""
    return sum(dir_bytes(p) for p in (lay.runs, lay.logs, lay.masks, lay.converted) if p.exists())


def usage(cfg: Config) -> dict:
    lay = Layout.from_config(cfg)
    sizes = cfg.storage.sizes()
    c = cache_stats(lay.cache)
    p = pool_stats(lay.pool)
    reserved = reserve_bytes(lay)
    total = (c["bytes"] or 0) + p["bytes"] + reserved
    return {
        "root": str(lay.root), "total_bytes": total, "max_bytes": sizes["max_bytes"],
        "cache": {"bytes": c["bytes"] or 0, "cap": sizes["cache_bytes"], "packs": c["packs"]},
        "pool": {"bytes": p["bytes"], "cap": sizes["pool_bytes"], "shards": p["shards"], "blocks": p["blocks"],
                 "blocks_per_dataset": p["blocks_per_dataset"]},
        "runs_logs": {"bytes": reserved,
                      "converted_bytes": dir_bytes(lay.converted) if lay.converted.exists() else 0,
                      "reserve": sizes["runs_reserve_bytes"]},
        "over_budget": total > sizes["max_bytes"] or reserved > sizes["runs_reserve_bytes"],
    }
