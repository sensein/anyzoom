"""Compare blocks of the pool with their source (`anyzoom verify`)."""

from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import Config
from .faults import misplaced
from .fill import Sampler, resolve_sources
from .shards import list_shards, read_shard


def verify_blocks(cfg: Config, fetcher, pool_root, blocks: int = 200, filler: int | None = None,
                  last_shard: int | None = None, seed: int = 0, log=print) -> dict:
    """Read `blocks` random blocks and their contexts again and count the ones that differ, per filler.

    `fetcher` should read from the source and not from the cache that filled the pool. A block that differs is logged with
    the share of its voxels and how many of them are zero in the pool only, the mark of a chunk that was taken for missing.
    `rounding` counts blocks of a slab that differ by 1 at most: overlaps of strips are blended in floating point, and processors
    with and without AVX-512 round some voxels differently. `moved` counts blocks of a slab whose strips this version joins at
    other places, so the voxels at the stated position are others; they are not compared.
    """
    sampler = Sampler(cfg, resolve_sources(cfg, log=lambda _: None), fetcher, mask_root=pool_root.parent / "masks")
    assets = {a.name: a for s in sampler.sets for a in s.assets}
    rng = np.random.default_rng(seed)
    shards = [p for p in list_shards(pool_root) if (filler is None or p.parent.name == f"w{filler:02d}")
              and (last_shard is None or int(p.stem.split("-")[-1]) <= last_shard)]
    per_shard = max(4, -(-blocks // max(len(shards), 1)))
    result: dict = {"checked": 0, "different": 0, "rounding": 0, "moved": 0, "unreadable": 0,
                    "shards": len(shards), "fillers": collections.Counter(), "examples": []}

    def check(where: str, x: np.ndarray, m: dict) -> str:
        if misplaced(m):  # its place in the slab was corrected since
            return ""
        if "strips" in m and m["asset"] in assets:
            try:
                slab = sampler.pyramid(assets[m["asset"]])[0]
            except Exception as exc:
                return f"unreadable: {where}: {m['asset']}: {exc!r}"
            if slab.positions != m.get("positions", "as stated"):
                return "moved"
        parts = [("block", x, m["level"], m["origin_vox"])]
        if m.get("context"):
            c = m["context"]
            parts.append(("context", c["voxels"], c["level"], c["origin_vox"]))
        for name, have, level, a in parts:
            try:
                asset = assets.get(m["asset"])
                if asset is None:
                    return f"unreadable: {where}: {m['asset']} is not in the sources of this config"
                want = sampler.read(asset, level, a, [o + n for o, n in zip(a, have.shape)])
            except Exception as exc:
                return f"unreadable: {where}: {m['asset']}: {exc!r}"
            if have.dtype.newbyteorder("=") != want.dtype.newbyteorder("=") or not np.array_equal(have, want, equal_nan=True):
                off, lost = have != want, (have == 0) & (want != 0)
                if m.get("seams_y") is not None and have.dtype == want.dtype and not lost.any() and \
                        np.abs(have.astype(np.float64) - want.astype(np.float64)).max() <= 1:
                    return "rounding"
                return (f"different: {where}: {name} of {m['asset']}, level {level}, voxels from {list(a)}: {off.mean():.2%} of "
                        f"the voxels differ, {lost.mean():.2%} are zero in the pool only")
        return ""

    order = rng.permutation(len(shards))
    with ThreadPoolExecutor(8) as pool:
        for k in order:
            left = blocks - result["checked"]
            if left <= 0:
                break
            found = read_shard(shards[k], context=True)
            pick = rng.permutation(len(found))[:min(per_shard, left)]
            where = f"{shards[k].parent.name}/{shards[k].name}"
            for problem in pool.map(lambda i, f=found, w=where: check(w, *f[i]), pick):
                result["checked"] += 1
                if problem:
                    kind = problem.split(":")[0]
                    result[kind] += 1
                    result["fillers"][f"{shards[k].parent.name} {kind}"] += 1
                    if kind in ("different", "unreadable"):
                        result["examples"].append(problem)
                        log(problem)
                else:
                    result["fillers"][f"{shards[k].parent.name} equal"] += 1
    return {**result, "fillers": dict(result["fillers"]), "examples": result["examples"][:20]}
