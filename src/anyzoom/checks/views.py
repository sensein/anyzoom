"""Views the harness evaluates on, and zoom stacks of them.

A :class:`View` is a (z, y, x) float32 volume of log(I+1) values (0 = no data, as stored in the snapshot bank), its voxel
size and origin in micrometers, and the bank manifest row it came from (stain, tissue, subject, donor, acquisition,
split, level). A *zoom stack* is the set of views that crop the same physical center at several pyramid levels; the
bank stores one per view center (levels 0-6).

Sources:

- :func:`load_public_sample`: ``snapshot-bank/v1/public-sample.npz`` (in the repo, 147 uint8 middle planes = 21 zoom
  stacks of levels 0-6, train split, one acquisition per main stain). Small, so tests and CI can use it.
- :func:`load_bank`: snapshot-bank shards on ORCD (``$ANYZOOM_WORK/snapshot-bank/v1``), rows selected through
  ``splits.json`` (held-out splits by default), shards checked against ``SHA256SUMS``.
- :func:`synthetic_stack`: a synthetic physical scene (a tissue edge plus blobs of fixed physical size) rendered at
  several voxel sizes, so the scale metrics can be checked against a known answer.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BANK = os.path.join(ROOT, "snapshot-bank", "v1")
PUBLIC_SAMPLE = os.path.join(BANK, "public-sample.npz")


@dataclass
class View:
    id: str
    volume: np.ndarray  # (z, y, x) float32 log(I+1); 0 = no data
    voxel_um: tuple  # (dz, dy, dx)
    origin_um: tuple | None = None  # physical position of voxel (0, 0, 0)'s corner
    level: int | None = None
    meta: dict = field(default_factory=dict)

    def group(self, unit: str = "acquisition") -> str:
        """Cluster label for bootstrap CIs: acquisition (subject|stain|sample|session), donor, subject or view."""
        m = self.meta
        if unit == "view":
            return self.id
        if unit == "donor":
            return str(m.get("donor") or m.get("subject") or self.id)
        if unit == "subject":
            return str(m.get("subject") or self.id)
        if unit == "acquisition":
            keys = [m.get(k) for k in ("subject", "stain", "sample", "acquisition")]
            return "|".join(str(k) for k in keys) if any(keys) else self.id
        raise ValueError(f"unknown group unit {unit!r}")

    @property
    def stack_key(self) -> str:
        m = self.meta
        if m.get("stack"):
            return str(m["stack"])
        return f"{m.get('shard') or self.group('acquisition')}|{m.get('tissue')}|{m.get('center_index')}"

    @property
    def data_mask(self) -> np.ndarray:
        return self.volume > 0

    def box_um(self):
        """(lo, hi) physical extent per axis, or None without an origin."""
        if self.origin_um is None:
            return None
        lo = np.asarray(self.origin_um, float)
        return lo, lo + np.asarray(self.volume.shape, float) * np.asarray(self.voxel_um, float)


def _row_view(row, arr, plane=False):
    sp = (float(row["voxel_z_um"]), float(row["voxel_y_um"]), float(row["voxel_x_um"]))
    org = [float(row["origin_z_um"]), float(row["origin_y_um"]), float(row["origin_x_um"])]
    if plane:  # the middle z plane of a 16-plane view
        nz = int(str(row.get("shape", "16x128x128")).split("x")[0])
        org[0] += (nz // 2) * sp[0]
    return View(
        id=row["view_id"],
        volume=np.ascontiguousarray(arr, np.float32),
        voxel_um=sp,
        origin_um=tuple(org),
        level=int(row["level"]),
        meta=dict(row),
    )


def load_public_sample(path=None) -> list[View]:
    """The committed public sample as (1, 128, 128) views in log(I+1) units (decoded from uint8 with each plane's
    lo / hi). Values of 0 in the uint8 plane are treated as no data only when the view's coverage is below 1."""
    z = np.load(path or PUBLIC_SAMPLE)
    meta = json.loads(bytes(z["__manifest__"]).decode())
    out = []
    for r in meta:
        img = z[r["view_id"]].astype(np.float32)
        lo, hi = float(r["plane_lo"]), float(r["plane_hi"])
        v = lo + img / 255.0 * (hi - lo)
        v = np.maximum(v, 1e-3)  # keep data voxels > 0 (0 means no data)
        if float(r.get("coverage", 1.0)) < 0.999:
            v[img == 0] = 0.0
        out.append(_row_view(r, v[None], plane=True))
    return out


def load_bank(
    bank_dir,
    manifest=None,
    splits_path=None,
    splits=("heldout_subject", "heldout_slab"),
    stains=(),
    levels=(),
    tissues=(),
    max_stacks=0,
    verify=True,
    sha256sums=None,
) -> list[View]:
    """Views from snapshot-bank shards. Rows come from the manifest, their split from ``splits.json`` (via
    ``anyzoom.checks.bank.select_rows``, which never trusts the manifest column alone). ``max_stacks`` keeps the first
    N zoom stacks per split (deterministic order) for quick runs."""
    from . import bank as D
    from . import snapshot as S

    manifest = manifest or os.path.join(BANK, "manifest.csv.gz")
    rows = S.read_manifest_csv_gz(manifest)
    split = S.load_split(splits_path)
    sums = D.read_sha256sums(sha256sums or os.path.join(BANK, "SHA256SUMS"))
    cache = D.ShardCache(bank_dir, sums)
    picked = []
    for which in splits:
        sel = D.select_rows(rows, split, which, stains=stains, levels=levels, tissues=tissues)
        if max_stacks:
            keys = []
            for r in sel:
                k = (r["shard"], r["tissue"], r["center_index"])
                if k not in keys:
                    keys.append(k)
            keep = set(keys[: int(max_stacks)])
            sel = [r for r in sel if (r["shard"], r["tissue"], r["center_index"]) in keep]
        for r in sel:
            r = dict(r)
            r["split"] = which  # from splits.json, not the manifest column
            picked.append(r)
    if verify:
        cache.verify(r["shard"] for r in picked)
    return [_row_view(r, cache.get(r["shard"], r["array_key"]).astype(np.float32)) for r in picked]


def zoom_stacks(views) -> list[dict]:
    """Group views into zoom stacks: [{"key", "levels": {level: View}}], ordered by key. Views without a level are
    skipped."""
    by = defaultdict(dict)
    for v in views:
        if v.level is not None:
            by[v.stack_key][int(v.level)] = v
    return [dict(key=k, levels=dict(sorted(by[k].items()))) for k in sorted(by)]


def common_region(a: View, b: View, ignore_z_if_plane=True):
    """Voxel slices of the physical region both views cover: (slices_in_a, slices_in_b), or None if they do not
    overlap. Uses origins and voxel sizes, so a view shifted near a volume border is handled. With a single-plane
    view (the public sample) the z axis is not intersected: each plane is taken whole."""
    ba, bb = a.box_um(), b.box_um()
    if ba is None or bb is None:
        return None
    sa, sb = [], []
    for ax in range(3):
        na, nb = a.volume.shape[ax], b.volume.shape[ax]
        if ax == 0 and ignore_z_if_plane and (na == 1 or nb == 1):
            sa.append(slice(0, na))
            sb.append(slice(0, nb))
            continue
        lo, hi = max(ba[0][ax], bb[0][ax]), min(ba[1][ax], bb[1][ax])
        if hi <= lo:
            return None
        out = []
        for v, n in ((a, na), (b, nb)):
            o, d = v.origin_um[ax], v.voxel_um[ax]
            i0 = int(np.clip(math.floor((lo - o) / d + 1e-6), 0, n - 1))
            i1 = int(np.clip(math.ceil((hi - o) / d - 1e-6), i0 + 1, n))
            out.append(slice(i0, i1))
        sa.append(out[0])
        sb.append(out[1])
    return tuple(sa), tuple(sb)


# ------------------------------------------------------------------------------------------------ synthetic scene


def _scene_blobs(lo, hi, density_per_mm3, seed, cell_um=200.0):
    """Points of a Poisson process that is the same whatever box is asked for: space is tiled into cells of cell_um and
    each cell's points come from a generator seeded by the cell's integer coordinates."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c0, c1 = np.floor(lo / cell_um).astype(int), np.floor(hi / cell_um).astype(int)
    lam = density_per_mm3 * (cell_um / 1000.0) ** 3
    pts = []
    for i in range(c0[0], c1[0] + 1):
        for j in range(c0[1], c1[1] + 1):
            for k in range(c0[2], c1[2] + 1):
                rng = np.random.default_rng([seed & 0xFFFFFFFF, i & 0xFFFFFFFF, j & 0xFFFFFFFF, k & 0xFFFFFFFF])
                n = rng.poisson(lam)
                if n:
                    pts.append((np.array([i, j, k]) + rng.random((n, 3))) * cell_um)
    if not pts:
        return np.zeros((0, 3))
    p = np.concatenate(pts)
    return p[np.all((p >= lo) & (p < hi), axis=1)]


def render_scene(
    origin_um,
    voxel_um,
    shape,
    seed=0,
    density_per_mm3=20000.0,
    blob_sigma_um=4.0,
    edge_x_um=None,
    background=4.0,
    tissue=6.0,
    blob_amp=1.5,
    noise=0.02,
):
    """Render the synthetic scene on one voxel grid. Tissue fills x >= edge_x_um (all of it when None) at log level
    ``tissue`` over ``background``; blobs (Gaussian, std blob_sigma_um, peak ``blob_amp`` log units at full resolution)
    are area-sampled: each blob's mass goes into its voxel, then a Gaussian of std blob_sigma_um / voxel spreads it, so
    a blob smaller than a voxel dims instead of vanishing. Noise is white, ``noise`` log units, seeded per grid."""
    from scipy import ndimage as ndi

    o, d, n = np.asarray(origin_um, float), np.asarray(voxel_um, float), np.asarray(shape, int)
    margin = 4 * blob_sigma_um
    pts = _scene_blobs(o - margin, o + n * d + margin, density_per_mm3, seed)
    if edge_x_um is not None:
        pts = pts[pts[:, 2] >= edge_x_um]
    idx = np.floor((pts - o) / d).astype(int)
    grid = np.zeros(tuple(n + 8), np.float32)  # 4-voxel pad on each side for blobs just outside
    ok = np.all((idx >= -4) & (idx < n + 4), axis=1)
    np.add.at(grid, tuple((idx[ok] + 4).T), 1.0)
    sig = blob_sigma_um / d
    # unit-peak blobs at full resolution: mass (2 pi)^(3/2) s^3 um^3, spread over voxels of volume prod(d)
    mass = (2 * math.pi) ** 1.5 * blob_sigma_um**3 / float(np.prod(d))
    dens = ndi.gaussian_filter(grid, sig, mode="constant") * mass
    dens = dens[4:-4, 4:-4, 4:-4]
    x = o[2] + (np.arange(n[2]) + 0.5) * d[2]
    tis = np.ones(n[2], np.float32) if edge_x_um is None else (x >= edge_x_um).astype(np.float32)
    v = background + (tissue - background) * tis[None, None, :] + blob_amp * np.log1p(dens) / math.log(2.0)
    rng = np.random.default_rng([seed & 0xFFFFFFFF, int(round(d[2] * 1000)), int(round(o[2]))])
    return (v + noise * rng.standard_normal(v.shape)).astype(np.float32)


def synthetic_stack(
    center_um=(1000.0, 5000.0, 5000.0),
    levels=(0, 1, 2),
    base_voxel_um=(2.44, 3.46, 2.44),
    shape=(16, 128, 128),
    seed=0,
    edge_offset_um=None,
    subject="syn0",
    stain="SYN",
    tissue="cortex",
    stack=None,
    **scene,
) -> list[View]:
    """One zoom stack of the synthetic scene: the same physical center cropped at each level (voxel size doubles per
    level, as in the bank). ``edge_offset_um`` puts a tissue / background edge that far from the center along x."""
    out = []
    edge = None if edge_offset_um is None else center_um[2] + edge_offset_um
    for lv in levels:
        d = tuple(b * 2**lv for b in base_voxel_um)
        o = tuple(c - s * v / 2 for c, s, v in zip(center_um, shape, d))
        vol = render_scene(o, d, shape, seed=seed, edge_x_um=edge, **scene)
        meta = dict(
            view_id=f"{stack or subject}-L{lv}",
            subject=subject,
            donor=subject,
            stain=stain,
            sample="0",
            acquisition=f"acq-{subject}",
            tissue=tissue,
            center_index=0,
            level=lv,
            split="synthetic",
            stack=stack or f"{subject}|{tissue}|{seed}",
        )
        out.append(View(id=meta["view_id"], volume=vol, voxel_um=d, origin_um=o, level=lv, meta=meta))
    return out
