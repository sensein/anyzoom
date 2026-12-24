"""Distortions of the tissue: turns, mirroring, squeeze, shear, bends, shifted strip joints, tears, cracks and torn edges.

A `Field` says for every point of a crop which point of the tissue it shows. It is defined in micrometers around the centre of
the crop, so the same bend of a slab turns a fine crop and bends a coarse one. From the crop to the tissue:

    crop --(turn, mirror)--> image as it was scanned --(joint, crack or tears)--> --(bends, shear, stretch)--> tissue

At a joint, a crack or a tear the tissue is broken, so there are two branches, A before the break and B after it. Tears open and
close again: the tissue beside them is pushed aside, and both sides fit together. Beyond a crack the whole piece has moved.
Bends are a chain of shears along waves, each of which can be undone exactly, so nothing folds over at any strength.

`draw` makes the field of a crop from a block of the pool. Blocks are about twice as large as crops, and a field is made to fit
its block, so turned corners hold tissue: with a zoom near 2 only turns by about multiples of 90 degrees fit.

Zoom and distortion are one interpolation. The field is evaluated on a lattice of every `STEP`-th voxel and is linear between:
that lattice, in voxels of the block, is all that the samplers get. `fast.warp` (compiled, for the loader) and `warp` (torch, on
any device, also for labels) therefore show the same.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
import torch

STEP = 8  # voxels of the crop between two points of the lattice
LEAST = 64  # voxels of the crop in the shortest wave of a bend, so that lines between points of the lattice follow it
WAVES = 3
NONE, JOINT, GAP = range(3)
KEYS = {"rotate_prob", "tilt_deg", "mirror_prob", "stretch_prob", "stretch", "squeeze_prob", "squeeze", "wrong_size_prob",
        "shear_prob", "shear", "depth_shear_prob", "depth_shear", "bend_prob", "bend_strength", "bend_um", "bend_per_um",
        "bend_wave_um", "joint_prob", "joint_um", "joint_spread", "joint_fade_um", "joint_step", "opening_prob", "opening_most",
        "opening_um", "opening_width_um", "opening_reach", "crack_prob", "crack_um", "crack_turn_deg", "tear_prob"}


def check(cfg: dict) -> None:
    """`cfg` is `data.distort`; empty: no distortions. All values are given in the config, so that its hash covers them."""
    if cfg and set(cfg) != KEYS:
        raise ValueError(f"data.distort: missing {sorted(KEYS - set(cfg))}, unknown {sorted(set(cfg) - KEYS)}; "
                         "configs/distort.yaml has all of them")
    for k, v in cfg.items():
        if k.endswith("_prob") and not 0 <= v <= 1:
            raise ValueError(f"data.distort.{k} must be between 0 and 1, not {v}")


def sided(names) -> bool:
    """Whether a label of these names has a side, so that its mirror image would have another label."""
    return any(re.search(r"(^|[^a-z])(left|right|lh|rh)([^a-z]|$)", str(n).lower()) for n in names)


@dataclass
class Edge:
    """A wavy plane: the signed distance of a point from it, in um, along `normal`."""

    normal: np.ndarray
    at: float
    waves: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))  # height, wave vector (3, across it), phase

    def __call__(self, r: np.ndarray) -> np.ndarray:
        s = r @ self.normal - self.at
        for h, *k, phase in self.waves:
            s = s + h * np.sin(r @ np.array(k) + phase)
        return s


@dataclass
class Opening:
    """A tear that closes at both ends: widest at `centre`, with tissue pushed aside on both sides of `edge`."""

    edge: Edge
    centre: np.ndarray
    along: np.ndarray  # its direction, at right angles to the normal of the edge
    length: float  # um
    half: float  # half of the widest opening, um
    reach: float  # how far from the opening tissue is displaced, um

    def width(self, r: np.ndarray) -> np.ndarray:
        x = (r - self.centre) @ self.along / (self.length / 2)
        return self.half * np.clip(1 - x * x, 0, None) ** 1.5

    def pushed(self, away: np.ndarray) -> np.ndarray:
        """The share of the displacement at a distance from the opening."""
        t = np.clip(away / self.reach, 0, 1)
        return 1 - t * t * (3 - 2 * t)

    def far(self, r: np.ndarray) -> np.ndarray:
        """The distance from the disc in which tissue is displaced."""
        d = r - self.centre
        return np.hypot(d @ self.along, d @ self.edge.normal) - self.radius

    @property
    def radius(self) -> float:
        return max(self.length / 2, self.half + self.reach) + sum(abs(w[0]) for w in self.edge.waves)


@dataclass
class Field:
    """All vectors have the thin axis of the crop first."""

    voxel: np.ndarray  # um, of the block
    spacing: np.ndarray  # um, of the crop before stretch and bends
    crop: tuple[int, int, int]
    centre: np.ndarray  # of the crop, in um from the first corner of the block
    turn: np.ndarray = field(default_factory=lambda: np.eye(3))
    matrix: np.ndarray = field(default_factory=lambda: np.eye(3))
    wrong: np.ndarray = field(default_factory=lambda: np.ones(3))  # squeeze of which the model is not told
    bends: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))  # displacement (3), wave vector (3, across it), phase
    kind: int = NONE
    edge: Edge | None = None  # of a joint or a crack
    width: float = 1.0  # um, of the crossfade at a joint, or the gap of a crack
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))  # branch B shows r + shift
    piece: np.ndarray = field(default_factory=lambda: np.eye(3))  # and is turned around the middle of the edge
    openings: tuple[Opening, ...] = ()
    tear: Edge | None = None  # no tissue where it is below 0
    step: float = 0.0  # the largest step in brightness at a joint
    zoom: float = 1.0
    at_nodes: tuple | None = field(default=None, init=False, repr=False)  # `branches` at the lattice, which `_fitted` needs too

    def _tissue(self, r: np.ndarray) -> np.ndarray:
        for *d, kz, ky, kx, phase in self.bends:
            r = r + np.multiply.outer(np.sin(r @ np.array([kz, ky, kx]) + phase) - math.sin(phase), d)
        return r @ self.matrix.T * self.wrong

    def _b(self, r: np.ndarray) -> np.ndarray:
        about = self.edge.normal * self.edge.at
        return (r - about) @ self.piece.T + about + self.shift

    def _nearest(self, r: np.ndarray) -> list[tuple[Opening, np.ndarray]]:
        """The openings, each with the points that are nearest to it. The discs of openings do not touch."""
        which = np.argmin([o.far(r) for o in self.openings], 0)
        return [(o, which == i) for i, o in enumerate(self.openings)]

    def branches(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """For points of the crop (um from its centre): the tissue of branch A and of branch B (um from the same centre), and two
        numbers for `shares`. At a joint: the distance from it as a share of its width, and the distance from the torn edge (below
        0: no tissue). Else: below 0 where there is tissue of A, and 0 or more where there is tissue of B, in um."""
        r = q @ self.turn.T
        torn = self.tear(r) if self.tear else np.full(r.shape[:-1], 1e9)
        if self.kind == JOINT:
            return self._tissue(r), self._tissue(self._b(r)), self.edge(r) / self.width, torn
        if self.edge:
            b = self._b(r)
            return self._tissue(r), self._tissue(b), np.maximum(self.edge(r), -torn), np.minimum(self.edge(b), torn)
        if self.openings:
            a, b, sa, sb = r.copy(), r.copy(), np.empty(r.shape[:-1]), np.empty(r.shape[:-1])
            for o, of in self._nearest(r):
                p = r[of]
                s, h = o.edge(p), o.width(p)
                a[of] = p + np.multiply.outer(h * o.pushed(-s - h), o.edge.normal)
                b[of] = p - np.multiply.outer(h * o.pushed(s - h), o.edge.normal)
                sa[of], sb[of] = s + h, s - h
            return self._tissue(a), self._tissue(b), np.maximum(sa, -torn), np.minimum(sb, torn)
        a = self._tissue(r)
        return a, a, -torn, np.full(torn.shape, -1.0)

    def shares(self, s, t):
        """How much of branch A and of branch B a point shows, from the two numbers of `branches`. Both 0: no data."""
        if self.kind == JOINT:
            u = np.clip(s + 0.5, 0, 1)
            b = u * u * (3 - 2 * u)
            return (1 - b) * (t >= 0), b * (t >= 0)
        a = s < 0
        return a * 1.0, (~a & (t >= 0)) * 1.0

    def points(self, at) -> np.ndarray:
        """Voxels of the crop (index, can be a fraction) in um from its centre."""
        return (np.asarray(at, float) - (np.array(self.crop) - 1) / 2) * self.spacing

    def voxels(self, p: np.ndarray) -> np.ndarray:
        """Tissue in um from the centre as voxels of the block."""
        return (p + self.centre) / self.voxel - 0.5

    def nodes(self) -> np.ndarray:
        axes = [np.arange(-(-(c - 1) // STEP) + 1) * STEP for c in self.crop]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1)

    def lattice(self) -> np.ndarray:
        """(channels, nodes z, y, x): the voxel of the block for branch A; and, if anything is broken, that for branch B and the
        two numbers for `shares`."""
        a, b, s, t = self.at_nodes or self.branches(self.points(self.nodes()))
        out = [*np.moveaxis(self.voxels(a), -1, 0)]
        if self.kind != NONE:
            out += [*np.moveaxis(self.voxels(b), -1, 0), s, t]
        return np.stack(out).astype(np.float32)

    def _steps(self) -> np.ndarray:
        """At 5 x 5 x 5 places of the crop: how far one voxel along each axis of the crop goes in the tissue, in um (n, 3, 3)."""
        axes = [np.linspace(0, c - 1, 5 if c > 1 else 1) for c in self.crop]
        at = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 1, 3)
        half = np.eye(3) / 2
        a, b, s, t = self.branches(self.points(np.concatenate([at + half, at - half, at], 1)))
        more = np.subtract(*self.shares(s[:, 6], t[:, 6]))[:, None, None] < 0
        return np.where(more, b[:, :3] - b[:, 3:6], a[:, :3] - a[:, 3:6])

    def local(self) -> tuple[np.ndarray, np.ndarray]:
        """At 5 x 5 x 5 places of the crop: the true size of a voxel along the axes of the crop in um (n, 3), and the cosine of
        the angle between each two axes (n, 3), which is 0 without shear."""
        j = self._steps()
        size = np.linalg.norm(j, axis=-1)
        u = j / size[..., None]
        return size, np.stack([(u[:, a] * u[:, b]).sum(-1) for a, b in ((0, 1), (0, 2), (1, 2))], -1)

    def voxel_um(self) -> np.ndarray:
        """What the model is told: the mean voxel size of the distorted crop along its axes, without `wrong`."""
        return np.linalg.norm(self._steps() / self.wrong, axis=-1).mean(0)

    def inverse(self, voxel: np.ndarray) -> np.ndarray:
        """Where the crop shows the voxels (n, 3) of the block, in voxels of the crop; nan where it does not. Tissue that is shown
        twice, at a joint, is given at the place that shows more of it."""
        p = ((np.asarray(voxel, float) + 0.5) * self.voxel - self.centre) / self.wrong
        r = np.linalg.solve(self.matrix, p.T).T
        for *d, kz, ky, kx, phase in self.bends[::-1]:
            r = r - np.multiply.outer(np.sin(r @ np.array([kz, ky, kx]) + phase) - math.sin(phase), d)
        sides = [r, r]
        if self.edge:
            about = self.edge.normal * self.edge.at
            sides[1] = (r - self.shift - about) @ self.piece + about
        elif self.openings:
            sides = [r.copy(), r.copy()]
            for o, of in self._nearest(r):
                s, h = o.edge(r[of]), o.width(r[of])
                for side, sign in zip(sides, (-1, 1)):
                    lo, hi = np.zeros_like(h), h.copy()  # how far the point was pushed: h * pushed(s + that - h)
                    for _ in range(40):
                        mid = (lo + hi) / 2
                        less = h * o.pushed(sign * s + mid - h) > mid
                        lo, hi = np.where(less, mid, lo), np.where(less, hi, mid)
                    side[of] += np.multiply.outer(sign * lo, o.edge.normal)
        found, best = np.full(r.shape, np.nan), np.zeros(len(r))
        for branch, at in enumerate(sides):
            _, _, s, t = self.branches(at @ self.turn)
            share = self.shares(s, t)[branch]
            i = at @ self.turn / self.spacing + (np.array(self.crop) - 1) / 2
            better = ((i > -0.5) & (i < np.array(self.crop) - 0.5)).all(-1) & (share > best)
            found[better], best[better] = i[better], share[better]
        return found

    def seam(self) -> tuple[float, ...] | None:
        """The joint for `augment.draw`: its direction (3), place and width, with positions as shares of the crop, and the largest
        step in brightness."""
        if self.kind != JOINT:
            return None
        n = self.turn.T @ self.edge.normal * self.spacing * np.array(self.crop)
        return *n.tolist(), float(self.edge.at + n.sum() / 2), self.width / 6, self.step


def rotation(axis, angle) -> np.ndarray:
    """The matrix that turns by `angle`; a stack of them for several angles."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.multiply.outer(np.sin(angle), k) + np.multiply.outer(1 - np.cos(angle), k @ k)


def _spacing(turns: np.ndarray, voxel: np.ndarray) -> np.ndarray:
    """The voxel size of turned crops (..., 3). Turned by 90 degrees, the sizes change places; between, they are mixed, so that a
    crop is neither finer nor coarser than its block."""
    return np.sqrt(((turns * voxel[:, None]) ** 2).sum(-2))


def _room(turns: np.ndarray, shape, voxel, crop, zoom: float) -> np.ndarray:
    """The largest share of the block that turned crops (..., 3, 3) need along any axis."""
    reach = _spacing(turns, voxel) * zoom * (np.array(crop) - 1)
    return ((np.abs(turns) * reach[..., None, :]).sum(-1) / voxel / (np.array(shape) - 0.5)).max(-1)


def _turn(shape, voxel, crop, zoom: float, tilt_deg: float, most: float, rng: np.random.Generator) -> np.ndarray:
    """A random turn that fits the block: in the plane, with a small tilt, for a plane or slab; any for a cube, if it fits."""
    cube = crop[0] == crop[1] == crop[2]
    if cube:
        q = rng.normal(size=4)
        w, x, y, z = q / np.linalg.norm(q)
        full = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        if _room(full, shape, voxel, crop, zoom) <= most:
            return full
    axis = np.eye(3)[int(rng.integers(3)) if cube else 0]
    angles = np.concatenate([np.deg2rad(np.arange(0, 360, 2) + rng.uniform(-1, 1)), np.deg2rad([0, 90, 180, 270])])
    turns = rotation(axis, angles)
    fits = np.flatnonzero(_room(turns, shape, voxel, crop, zoom) <= most)
    if not len(fits):
        return np.eye(3)
    turn = turns[int(rng.choice(fits))]
    if cube or not tilt_deg:
        return turn
    way = rng.uniform(0, 2 * math.pi)
    tilts = rotation([0, math.cos(way), math.sin(way)], np.deg2rad(np.linspace(0, tilt_deg, 31))) @ turn
    fits = _room(tilts, shape, voxel, crop, zoom) <= most
    last = len(fits) if fits.all() else int(np.argmin(fits))  # the first that does not fit
    return tilts[int(rng.integers(last))] if last else turn


def _across(normal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random direction at right angles to `normal`."""
    v = np.cross(normal, rng.normal(size=3))
    return v / max(np.linalg.norm(v), 1e-9)


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _wavy(normal, extent: float, rng: np.random.Generator) -> Edge:
    """A wavy plane through the inner part of a crop of `extent` um."""
    waves = []
    for _ in range(3):
        length = extent * _logu(rng, 0.15, 1.5)
        height, k = 0.04 * length * rng.uniform(0, 1), _across(normal, rng) * 2 * math.pi / length
        waves.append([height, *k, rng.uniform(0, 2 * math.pi)])
    return Edge(np.asarray(normal, float), rng.uniform(-0.35, 0.35) * extent, np.array(waves))


def _in_plane(turn: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random direction in the plane that is seen, so that an edge stands about upright on it."""
    a = rng.uniform(0, 2 * math.pi)
    return turn @ np.array([0.0, math.cos(a), math.sin(a)])


def draw(cfg: dict, shape, voxel, crop, zoom: float, centre, modality: str, order, rng: np.random.Generator,
         mirror: bool = True) -> Field | None:
    """The distortion of one crop, or None for none. `shape` and `voxel` (um) are those of the block, `centre` that of the crop
    without distortion in um from the corner of the block, all with the thin axis first; `order` holds the axis of the block
    (z, y, x) of each. `mirror` is False if a label has a side. The centre moves if the crop would not fit otherwise. The zoom is
    reduced by up to 15 % for that, then the strength."""
    shape, voxel, centre, order = np.array(shape), np.asarray(voxel, float), np.asarray(centre, float), list(order)
    along = {name: np.eye(3)[order.index(i)] for i, name in enumerate("zyx")}  # the axes of the block
    hit = {k: rng.random() < cfg[f"{k}_prob"] for k in
           ("rotate", "mirror", "stretch", "squeeze", "wrong_size", "shear", "depth_shear", "bend", "joint", "opening", "crack",
            "tear")}
    hit["mirror"] &= mirror
    hit["depth_shear"] &= modality == "lightsheet"
    hit["joint"] &= modality == "lightsheet"
    if not any(hit.values()):
        return None
    matrix, flip = np.eye(3), np.eye(3)
    if hit["squeeze"]:
        matrix = np.diag(_squeeze(cfg["squeeze"], along, rng))
    elif hit["stretch"]:
        matrix = np.diag(np.exp(rng.uniform(-1, 1, 3) * cfg["stretch"]))
    wrong = _squeeze(cfg["squeeze"], along, rng) if hit["wrong_size"] else np.ones(3)
    if hit["shear"]:
        matrix = matrix @ (np.eye(3) + np.triu(rng.uniform(-1, 1, (3, 3)) * cfg["shear"], 1))
    if hit["depth_shear"]:
        matrix = matrix @ (np.eye(3) + rng.choice([-1, 1]) * rng.uniform(*cfg["depth_shear"]) * np.outer(along["x"], along["z"]))
    if hit["mirror"]:
        i = int(rng.integers(1 if crop[0] == 1 else 0, 3))
        flip[i, i] = -1
    soft = any(hit[k] for k in ("stretch", "squeeze", "wrong_size", "shear", "depth_shear", "bend"))
    room = shape / np.maximum(np.diag(matrix) * wrong, 1)
    turn = _turn(room, voxel, crop, zoom, cfg["tilt_deg"], 0.9 if soft else 1.0, rng) if hit["rotate"] else np.eye(3)
    turn = turn @ flip
    f = Field(voxel, _spacing(turn, voxel) * zoom, tuple(crop), centre, turn, matrix, wrong, zoom=zoom)
    if hit["bend"]:
        rows, (lo, hi) = [], cfg["bend_wave_um"]
        lo, cube, thin = max(lo, LEAST * float(f.spacing.max())), len(set(crop)) == 1, turn[:, 0]
        deep = 0.1 * shape[0] * voxel[0]  # um per wave: what a plane or slab may leave its plane, as its block is thin
        for _ in range(WAVES):
            length, k = _logu(rng, lo, max(lo, hi)), rng.normal(size=3)
            size = cfg["bend_strength"] * cfg["bend_um"] / cfg["bend_per_um"] * length / 2 / math.sqrt(WAVES) * rng.uniform(0, 2)
            if not cube:
                k -= k @ thin * thin
            k *= 2 * math.pi / length / np.linalg.norm(k)
            d = _across(k, rng) * size  # at right angles to the wave: bent tissue is hardly compressed
            if not cube:
                out = d @ thin
                d += thin * (np.clip(out, -deep, deep) - out)
            rows.append([*d, *k, rng.uniform(0, 2 * math.pi)])
        f = replace(f, bends=np.array(rows))
    extent = float((f.spacing * crop)[1:].min())
    if hit["tear"]:
        edge = _wavy(_in_plane(turn, rng), extent, rng)
        f = replace(f, kind=GAP, tear=replace(edge, at=-abs(edge.at)))  # at least about half of the crop stays
    if hit["joint"]:
        room = np.maximum((shape - 0.5) * voxel - (np.abs(turn) * (f.spacing * (np.array(crop) - 1))).sum(-1), 0)
        size = np.array(cfg["joint_um"]) * np.exp(np.clip(rng.normal(size=3), -2, 2) * cfg["joint_spread"])  # z, y, x
        shift = (size * rng.choice([-1, 1], 3)) @ np.stack([along[i] for i in "zyx"])
        reach = float(np.abs(turn.T @ along["y"]) @ (f.spacing * crop)) / 2
        f = replace(f, kind=JOINT, edge=Edge(along["y"], rng.uniform(-1, 1) * reach), width=_logu(rng, *cfg["joint_fade_um"]),
                    shift=np.clip(shift, -0.8 * room, 0.8 * room), step=cfg["joint_step"])
    elif hit["opening"]:
        openings = _openings(cfg, f, extent, rng)
        f = replace(f, kind=GAP, openings=openings) if openings else f
    elif hit["crack"]:
        normal, width = _in_plane(turn, rng), min(_logu(rng, *cfg["crack_um"]), extent / 4)
        most = min(math.radians(cfg["crack_turn_deg"]), width / extent)  # so that the piece does not turn into the other one
        f = replace(f, kind=GAP, edge=_wavy(normal, extent, rng), width=width, shift=-width * normal,
                    piece=rotation(turn[:, 0], rng.uniform(-1, 1) * most))
    return _fitted(f, shape)


def _squeeze(most, along: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Factors as those by which stated voxel sizes were wrong: of one axis of the image, of y and z alike, or of each axis."""
    way = int(rng.integers(3))
    if way == 0:
        return 1 + along["zyx"[int(rng.integers(3))]] * rng.uniform(*most)
    if way == 1:
        return 1 + (along["y"] + along["z"]) * rng.uniform(*most)
    return 1 + rng.uniform(*most, 3)


def _openings(cfg: dict, f: Field, extent: float, rng: np.random.Generator) -> tuple[Opening, ...]:
    """Up to `opening_most` tears that do not touch. With a torn edge the first one begins there, where it is widest."""
    out: list[Opening] = []
    (lo, hi), margin = cfg["opening_um"], 2 * math.sqrt(3) * STEP * float(f.spacing.max())
    lo = max(lo, 4 * STEP * float(f.spacing[1:].max()))  # shorter ones are lost between the points of the lattice
    if lo > hi:
        return ()
    for _ in range(int(rng.integers(1, cfg["opening_most"] + 1))):
        length, way = _logu(rng, lo, hi), _in_plane(f.turn, rng)
        centre = f.turn @ np.array([0, *(rng.uniform(-0.45, 0.45, 2) * (f.spacing * f.crop)[1:])])
        if f.tear and not out:
            way = f.tear.normal
            centre = centre - f.tear(centre) * way
        normal = np.cross(f.turn[:, 0], way)
        normal /= np.linalg.norm(normal)
        edge = _wavy(normal, length, rng)
        edge.at = 0.0
        edge.at = float(edge(centre))
        width = min(_logu(rng, *cfg["opening_width_um"]), length / 5)
        if width > extent / 4:  # hardly any tissue would be left to see; fine crops seldom meet a tear anyway
            continue
        o = Opening(edge, centre, way, length, width / 2,
                    _logu(rng, *cfg["opening_reach"]) * length)
        if all(np.linalg.norm(centre - p.centre) > o.radius + p.radius + margin for p in out):
            out.append(o)
    return tuple(out)


def _fitted(f: Field, shape: np.ndarray) -> Field | None:
    """The field with its centre, zoom and, if need be, strength such that all it shows lies in the block. None
    if nothing fits, as in a block of a small volume that is no larger than the crop: such a crop stays as it is."""
    for strength in (1.0, 0.5, 0.25, 0.0):
        g = replace(f, matrix=np.eye(3) + strength * (f.matrix - np.eye(3)), wrong=f.wrong**strength,
                    bends=f.bends * np.array([strength] * 3 + [1] * 4), shift=strength * f.shift if f.kind == JOINT else f.shift)
        if not strength:
            turn = np.round(f.turn) if (np.abs(np.round(f.turn)).sum(0) == 1).all() else np.eye(3)
            g = replace(g, turn=turn, spacing=_spacing(turn, g.voxel) * g.zoom, kind=NONE, edge=None, tear=None,
                        openings=(), bends=np.zeros((0, 7)))
        for _ in range(4):
            a, b, s, t = shown = g.branches(g.points(g.nodes()))
            if g.kind != NONE:  # the lattice needs both branches one step beyond the edge
                near = 2 * STEP * float(g.spacing.max())
                if g.kind == JOINT:
                    s, t = (s - 0.5) * g.width, (s + 0.5) * g.width
                at = np.concatenate([a[s <= near], b[t >= -near]])
            else:
                at = a.reshape(-1, 3)
            lo, hi = at.min(0) / g.voxel, at.max(0) / g.voxel
            over = float(((hi - lo) / (shape - 0.5)).max())
            if over <= 1:  # the first voxel at -0.25 or more, the last at n - 0.75 or less: the samplers stop at the edge
                least, most = 0.25 - lo, shape - 0.25 - hi
                centre = np.clip(g.centre / g.voxel, least, most)
                # whole voxels, so that a crop that is only turned by 90 degrees or mirrored at zoom 1 is not interpolated
                half = np.where(np.array(g.crop)[np.abs(g.turn).argmax(1)] % 2, 0.5, 0.0)
                whole = np.round(centre - half) + half
                g = replace(g, centre=np.where((whole >= least) & (whole <= most), whole, centre) * g.voxel)
                g.at_nodes = shown
                return g
            zoom = g.zoom / (over * 1.002)
            if zoom < max(1.0, 0.85 * f.zoom):
                break
            g = replace(g, spacing=g.spacing * zoom / g.zoom, zoom=zoom)
    return None


# ----- the sampler in torch


def _expand(lattice: torch.Tensor, crop) -> torch.Tensor:
    """The lattice (channels, z, y, x) at every voxel of the crop."""
    for ax, c in enumerate(crop, 1):
        i = torch.arange(c, device=lattice.device)
        k = i // STEP
        t = ((i % STEP).to(lattice.dtype) / STEP).reshape([-1 if a == ax else 1 for a in range(4)])
        a = lattice.index_select(ax, k)
        lattice = a + (lattice.index_select(ax, (k + 1).clamp_max(lattice.shape[ax] - 1)) - a) * t
    return lattice


def _sample(x: torch.Tensor, at: torch.Tensor, nearest: bool, blank) -> tuple[torch.Tensor, torch.Tensor]:
    n = x.shape
    if nearest:
        i = [torch.floor(a + 0.5).clamp(0, m - 1).long() for a, m in zip(at, n)]
        v = x[i[0], i[1], i[2]]
        return v, v != blank
    at = [a.clamp(0, m - 1) for a, m in zip(at, n)]
    low = [a.floor() for a in at]
    t = [a - b for a, b in zip(at, low)]
    low = [b.long() for b in low]
    total = share = 0.0
    for corner in range(8):
        w, i = 1.0, []
        for ax in range(3):
            up = corner >> ax & 1
            w = w * (t[ax] if up else 1 - t[ax])
            i.append((low[ax] + up).clamp_max(n[ax] - 1))
        v = x[i[0], i[1], i[2]].float()
        v, has = (torch.nan_to_num(v), ~v.isnan()) if isinstance(blank, float) and math.isnan(blank) else (v, v != blank)
        total, share = total + w * v * has, share + w * has
    return total, share


def warp(x: torch.Tensor, f: Field, nearest: bool = False, blank: float = 0) -> torch.Tensor:
    """The crop that `f` shows of the volume `x` (thin axis first), on the device of `x`. Voxels equal to `blank` hold no data and
    are not mixed into others. `nearest`: for labels, which keep their type; at a joint they are those of the branch that is shown
    more."""
    lattice = _expand(torch.from_numpy(f.lattice()).to(x.device), f.crop)
    none = torch.full((), blank, dtype=x.dtype if nearest else torch.float32, device=x.device)
    a, has_a = _sample(x, lattice[:3], nearest, blank)
    if f.kind == NONE:
        return a if nearest else torch.where(has_a > 0.5, a / has_a.clamp_min(0.5), none)
    b, has_b = _sample(x, lattice[3:6], nearest, blank)
    s, t = lattice[6], lattice[7]
    if f.kind == JOINT:
        u = (s + 0.5).clamp(0, 1)
        wb = u * u * (3 - 2 * u)
        wa, wb = (1 - wb) * (t >= 0), wb * (t >= 0)
    else:
        wa = (s < 0).float()
        wb = (1 - wa) * (t >= 0)
    if nearest:
        return torch.where(wa + wb > 0, torch.where(wb > wa, b, a), none)
    share = wa * has_a + wb * has_b
    return torch.where(share > 0.5, (wa * a + wb * b) / share.clamp_min(0.5), none)
