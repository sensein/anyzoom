"""How often each block of a pinned list is used (`data.sampling`).

`blocks` uses every block equally often. The blocks of coarse levels overlap: in the MRI scan at 200 um one place lies in hundreds
of blocks. Equal use of blocks is then very unequal use of tissue. `tissue` gives weights instead:

1. A cell is a dataset and an octave of the voxel size of its blocks. The distinct blocks of a cell are the tissue that its blocks
   cover, counted once, in blocks: the sum over the blocks of the mean of 1 / (blocks of this store and level that show a place).
2. The datasets keep their shares of the crops, or get those of `data.shares`. Within a dataset the share of a cell is in
   proportion to the square root of its distinct blocks.
3. No cell gets more than `data.max_views` times the mean number of crops per distinct block, or more than it has with `blocks` if
   that is higher. What is cut goes to the other cells of the dataset, and then to the other datasets.
4. Within a cell and a geometry, a block is used in proportion to its own distinct part, so places in many blocks are not shown
   more often than others. The shares of the geometries stay as in the config.
"""

from __future__ import annotations

import math

import numpy as np

POINTS = 8  # per axis: overlap is measured at 512 places of every block


def distinct(metas: list[dict], rules) -> np.ndarray:
    """The distinct part of every block, from 0 to 1. Voxels that `rules` blanks count as absent."""
    out = np.zeros(len(metas))
    groups: dict[tuple, list[int]] = {}
    for i, m in enumerate(metas):
        groups.setdefault((m.get("asset"), m["level"]), []).append(i)
    for ids in groups.values():
        low = np.array([metas[i]["origin_um"] for i in ids], float)
        high = low + np.array([np.array(metas[i]["shape"][-3:]) * metas[i]["voxel_um"] for i in ids])
        for j, i in enumerate(ids):
            near = ((low < high[j]) & (high > low[j])).all(1)
            at = low[j] + (np.arange(POINTS)[:, None] + 0.5) / POINTS * (high[j] - low[j])  # (points, axis)
            z, y, x = ((at[:, k, None] > low[near, k]) & (at[:, k, None] < high[near, k]) for k in range(3))
            yx = (y[:, None] & x[None]).reshape(POINTS**2, -1).astype(np.float32)
            part = 1 / np.maximum(z.astype(np.float32) @ yx.T, 1)
            if rules.kept(metas[i]) < 1:  # the blocks of a store and level have the same places blanked
                part[rules.blanked_at(metas[i], POINTS).reshape(POINTS, -1)] = 0
            out[i] = part.mean()
    return out


def cell(meta: dict) -> tuple[str, int]:
    return meta.get("dataset", ""), math.floor(sum(math.log2(v) for v in meta["voxel_um"]) / 3 + 1e-9)


def _capped(want: np.ndarray, cap: np.ndarray, total: float) -> np.ndarray:
    """Shares in proportion to `want` with the sum `total` and at most `cap`; the sum is lower where the caps do not allow it."""
    out, open_ = np.zeros(len(want)), want > 0
    while open_.any() and total - out.sum() > 1e-12:
        more = want * open_ / (want * open_).sum() * (total - out.sum())
        full = open_ & (out + more >= cap)
        out = np.minimum(out + more, cap)
        if not full.any():
            break
        open_ &= ~full
    return out


class Weights:
    """The shares of the cells and of the blocks for one list. `index`: geometry -> blocks, as in `PinnedBatches`."""

    def __init__(self, index: dict, data, rules):
        names = [g.name for g in data.geometries if g.weight > 0]
        total = sum(g.weight for g in data.geometries)
        self.geometries = {g.name: g.weight / total for g in data.geometries if g.weight > 0}
        metas = [[b[3] for b in index[n]] for n in names]
        flat = [m for ms in metas for m in ms]
        self.part = distinct(flat, rules)
        of = [cell(m) for m in flat]
        self.cells = sorted(set(of))
        number = {c: i for i, c in enumerate(self.cells)}
        k = np.array([number[c] for c in of])
        g = np.repeat(np.arange(len(names)), [len(ms) for ms in metas])
        size = len(names), len(self.cells)
        flat_id = g * size[1] + k
        self.blocks = np.bincount(flat_id, minlength=size[0] * size[1]).reshape(size)
        w = np.array(list(self.geometries.values()))
        now = w[:, None] * self.blocks / self.blocks.sum(1, keepdims=True)  # shares of the crops with `blocks`
        self.now, self.distinct = now.sum(0), np.bincount(k, self.part, len(self.cells))
        self.share = self._shares(data)
        table = now.copy()
        for _ in range(500):  # until both margins agree: the shares of the cells and those of the geometries
            table *= self.share / np.maximum(table.sum(0), 1e-300)
            table *= (w / table.sum(1))[:, None]
        self.reached = table.sum(0)
        within = np.bincount(flat_id, self.part, size[0] * size[1])
        weight = table.reshape(-1)[flat_id] * self.part / np.maximum(within[flat_id], 1e-300)
        self.of_block = {n: weight[g == i] / weight[g == i].sum() for i, n in enumerate(names)}

    def _shares(self, data) -> np.ndarray:
        sets = np.array([c[0] for c in self.cells])
        cap = np.maximum(data.max_views * self.distinct / self.distinct.sum(), self.now)
        given = {str(s): float(self.now[sets == s].sum()) for s in np.unique(sets)}
        if data.shares:
            if set(data.shares) != set(given):
                raise ValueError(f"data.shares names {sorted(data.shares)}, the list holds {sorted(given)}")
            given = {s: v / sum(data.shares.values()) for s, v in data.shares.items()}
        root, share = np.sqrt(self.distinct), np.zeros(len(self.cells))
        for s, total in given.items():
            share += _capped(root * (sets == s), cap, total)
        for _ in range(20):  # what a dataset cannot take goes to the others, in proportion to what they have
            if (left := 1 - share.sum()) < 1e-9:
                break
            share = np.minimum(cap, share + _capped(share * (share < cap), cap - share, left))
        return share

    def order(self, name: str, seed) -> np.ndarray:
        """As many draws as the geometry has blocks, in random order. A block comes as often as its share of them, rounded up or
        down by chance."""
        rng = np.random.default_rng(seed)
        w = self.of_block[name]
        edges = np.cumsum(w) * len(w)
        edges[-1] = len(w)
        return rng.permutation(np.searchsorted(edges, np.arange(len(w)) + rng.random(), side="right"))


def table(samples: int, options: dict[str, Weights | None], base: Weights) -> str:
    """Shares of the crops and views of distinct tissue by dataset and octave, for `samples` crops, as Markdown. An option that is
    None stands for `blocks`."""
    shares = [base.now if w is None else w.reached for w in options.values()]
    head = ["Dataset", "Voxel, um", "Blocks", "Distinct", *(f"{n}: crops, %" for n in options), *(f"{n}: views" for n in options)]
    rows = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]

    def row(first: str, second: str, at) -> None:
        d = base.distinct[at].sum()
        cells = [first, second, f"{base.blocks[:, at].sum():,}", f"{d:,.0f}", *(f"{100 * x[at].sum():.2f}" for x in shares),
                 *(f"{samples * x[at].sum() / d:,.0f}" for x in shares)]
        rows.append("| " + " | ".join(cells) + " |")
    for i, (s, n) in enumerate(base.cells):
        row(s, f"{2.0**n:g} to {2.0**(n + 1):g}", [i])
    for s in dict.fromkeys(c[0] for c in base.cells):
        row(f"**{s}**", "all", [i for i, c in enumerate(base.cells) if c[0] == s])
    return "\n".join(rows)
