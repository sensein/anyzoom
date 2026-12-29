"""The rule-made targets the 3-D U-Net (issue #12) was trained on, and the decoding of its nuclei head into instances.

There is no human annotation yet. Every target here is computed from the image by a hand-written rule, so by
a decision of sensein/allineate (docs/labels/DECISION-pseudo-labels.md there) it is a weak label of source ``program``: never
evaluation truth, weighted for training by
``truth.PseudoLabelPolicy`` (program 0.1 by default). Agreement of a model with these
rules is reported only as consistency with the rule, not as accuracy.

- ``acquisition_stats``: per acquisition, the Otsu threshold of the smoothed log intensity and the robust centre and
  scale of the tissue above it, from the acquisition's coarse views (levels >= 5, or its coarsest). Label-free; on a
  held-out acquisition it uses that acquisition's own views (transductive, as a deployed model on a new slab would).
- ``tissue_target``: the bank's tissue rule (``anyzoom.checks.snapshot.tissue_masks``: Otsu on smoothed log intensity) at the
  view's own resolution: tissue where the ``sigma_um``-smoothed view exceeds its acquisition's threshold. Voxels with
  no data (log(I+1) == 0: missing chunks, outside the strip) get weight 0.
- ``nuclei_target``: an interim rule, modelled on the pilot's bright-blob program: a
  difference of Gaussians (sigma 3.5 um, ratio 1.6) on the view's display range, thresholded at
  kappa * mean|DoG| + tau0 (kappa 1.0, tau0 0.03), kept inside tissue and where the in-plane Hessian at the same
  scale is blob-like (a step edge gives a DoG ridge that is not a cell), split into instances by a seeded watershed
  on the DoG, blobs under ``min_volume_um3`` dropped. It stands in until reference-model pseudo-labels (Cellpose,
  StarDist; issue #10) or human labels exist. Valid only where the rule makes sense (DECISION point 6): nuclear/somatic stains
  (YO, NN) and
  in-plane voxels of at most ``nuclei_max_voxel_um`` (4x levels 0-1, 15x levels 0-3; the survey's limit for
  instance tasks). Elsewhere the nuclei weight is 0.
- ``distance_target``: per-instance Euclidean distance to the instance boundary (physical units), divided by the
  instance's maximum: 1 at the centre, 0 at the edge and outside.
- ``decode_instances``: seeds at local maxima of the predicted distance inside the predicted foreground, then a
  watershed on the distance. Used for evaluation and as the reference for the browser port."""

from __future__ import annotations

import numpy as np

from .snapshot import otsu
from .truth import PseudoLabelPolicy

TARGETS_VERSION = "1"
# kappa 1.0 (the pilot program used 2.0): chosen by eye, comparing 2.0, 1.0 and 0.5, on two level-0 views of the
# train split (0029-cortex-0-L0, YO; 0014-cortex-0-L0, NN), for more recall of dim nuclei; no held-out view was
# looked at. Weak evidence: a hyper-parameter to tune against human labels once they exist.
NUCLEI_DEFAULTS = {"sigma_um": 3.5, "ratio": 1.6, "kappa": 1.0, "tau0": 0.03, "min_volume_um3": 50.0, "seed_sep_um": 3.5}
TISSUE_SIGMA_UM = 50.0
STATS_SIGMA_UM = 100.0  # the bank labels at ~100 um voxels, smoothed 1 voxel


def acq_key(row) -> str:
    return "|".join(str(row[k]) for k in ("subject", "stain", "sample", "acquisition"))


def spacing_um(row):
    return np.array([float(row["voxel_z_um"]), float(row["voxel_y_um"]), float(row["voxel_x_um"])], np.float32)


def program_provenance(kind: str, params: dict) -> dict:
    """The provenance record (schema of the labels of allineate) of a rule-made target."""
    return {
        "source": "program",
        "tool": f"anyzoom.checks.targets.{kind}_target",
        "tool_version": TARGETS_VERSION,
        "params": params,
    }


def policy_weight(prov: dict, policy: PseudoLabelPolicy | None = None) -> float:
    """Loss weight of every voxel labelled by ``prov``, as PseudoLabelPolicy.prov_weights computes it."""
    policy = policy or PseudoLabelPolicy()
    w = float(policy.source_weight.get(prov["source"], 0.0))
    if prov.get("tool") in policy.exclude_tools:
        return 0.0
    c = prov.get("confidence")
    if c is not None:
        w = 0.0 if c < policy.min_confidence else (w * c if policy.use_confidence else w)
    return w


# ------------------------------------------------------------------------------------------------- per acquisition


def acquisition_stats(rows, get_view, min_level=5):
    """{acq_key: {threshold, center, scale, n_views, levels}} from each acquisition's coarse views.

    threshold: Otsu on log intensity smoothed at STATS_SIGMA_UM over voxels with data; center: median of the smoothed
    tissue voxels above it; scale: half the 16-84 percentile range of the same voxels (floor 0.1)."""
    from scipy.ndimage import gaussian_filter

    by: dict = {}
    for j, r in enumerate(rows):
        by.setdefault(acq_key(r), []).append(j)
    out = {}
    for key, idx in sorted(by.items()):
        levels = sorted({int(rows[j]["level"]) for j in idx})
        use = [lv for lv in levels if lv >= min_level] or levels[-1:]
        vals = []
        for j in idx:
            if int(rows[j]["level"]) in use:
                v = np.asarray(get_view(j), np.float32)
                s = gaussian_filter(v, np.maximum(STATS_SIGMA_UM / spacing_um(rows[j]), 0.5), mode="nearest")
                vals.append(s[v > 0])
        vals = np.concatenate(vals) if vals else np.zeros(0, np.float32)
        if vals.size < 16:
            raise ValueError(f"{key}: no data in its coarse views; cannot set an intensity reference")
        t = otsu(vals)
        tis = vals[vals > t]
        if tis.size < 8:
            tis = vals
        p16, p50, p84 = np.percentile(tis, [16, 50, 84])
        out[key] = {
            "threshold": round(float(t), 4),
            "center": round(float(p50), 4),
            "scale": round(max(float(p84 - p16) / 2, 0.1), 4),
            "n_views": sum(int(rows[j]["level"]) in use for j in idx),
            "levels": use,
        }
    return out


def normalize_acquisition(x, stats):
    """Per-slab normalisation (survey recommendation): (log intensity - tissue median) / robust tissue scale."""
    return ((np.asarray(x, np.float32) - stats["center"]) / stats["scale"]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- targets


def tissue_target(v, sp, threshold, sigma_um=TISSUE_SIGMA_UM):
    """(tissue uint8, present bool) for a whole view: smoothed log intensity above the acquisition's threshold."""
    from scipy.ndimage import gaussian_filter

    v = np.asarray(v, np.float32)
    present = v > 0
    s = gaussian_filter(v, np.maximum(float(sigma_um) / np.asarray(sp, float), 0.5), mode="nearest")
    return ((s > threshold) & present).astype(np.uint8), present


def nuclei_target(v, sp, tissue, p01, p99, sigma_um=3.5, ratio=1.6, kappa=1.0, tau0=0.03, min_volume_um3=50.0, seed_sep_um=3.5):
    """Instance labels (uint16, 0 = background) from the DoG bright-blob rule, inside ``tissue``."""
    from scipy.ndimage import gaussian_filter, label, watershed_ift

    sp = np.asarray(sp, float)
    u = (np.asarray(v, np.float32) - float(p01)) / max(float(p99) - float(p01), 0.5)  # display range, as the pilot
    dog = gaussian_filter(u, sigma_um / sp, mode="nearest") - gaussian_filter(u, ratio * sigma_um / sp, mode="nearest")
    fg = (dog > kappa * float(np.abs(dog).mean()) + tau0) & tissue.astype(bool)
    fg &= _blob_like(u, sp, sigma_um)  # a step edge gives a DoG ridge, which is not a cell
    if not fg.any():
        return np.zeros(v.shape, np.uint16)
    size = [max(1, 2 * int(round(seed_sep_um / s)) + 1) for s in sp]
    seeds = _seeds(fg, dog, size)
    markers, n = label(seeds)
    lo, hi = float(dog[fg].min()), float(dog[fg].max())
    cost = np.round((hi - np.clip(dog, lo, hi)) / max(hi - lo, 1e-6) * 65000).astype(np.uint16)
    markers = markers.astype(np.int32)
    markers[~fg] = -1  # background marker: the flood stops at fg's border
    inst = watershed_ift(cost, markers)
    inst[inst < 0] = 0
    inst[~fg] = 0
    counts = np.bincount(inst.ravel())
    keep = counts * float(np.prod(sp)) >= float(min_volume_um3)
    keep[0] = False
    ids = np.zeros(counts.size, np.int64)
    ids[keep] = np.arange(1, int(keep.sum()) + 1)
    return ids[inst].astype(np.uint16)


def _blob_like(u, sp, sigma_um, min_ratio=0.15):
    """In-plane Hessian test at scale sigma: both curvatures negative (a bright spot, not a ridge or an edge), i.e.
    trace < 0 and det > min_ratio * trace^2 (eigenvalue ratio above about 0.25; 0.25 is the isotropic maximum of
    det / trace^2). Physical derivatives."""
    from scipy.ndimage import gaussian_filter

    s = sigma_um / sp
    lyy = gaussian_filter(u, s, order=(0, 2, 0), mode="nearest") / sp[1] ** 2
    lxx = gaussian_filter(u, s, order=(0, 0, 2), mode="nearest") / sp[2] ** 2
    lxy = gaussian_filter(u, s, order=(0, 1, 1), mode="nearest") / (sp[1] * sp[2])
    tr, det = lxx + lyy, lxx * lyy - lxy**2
    return (tr < 0) & (det > min_ratio * tr**2)


def _seeds(fg, score, size):
    """Local maxima of ``score`` inside ``fg`` (window ``size``), plus the maximum of every connected foreground
    component that has none, so no blob is lost to the background in the watershed."""
    from scipy.ndimage import label, maximum_filter, maximum_position

    seeds = fg & (score == maximum_filter(score, size=size, mode="nearest"))
    comp, n = label(fg)
    if n:
        has = np.zeros(n + 1, bool)
        has[np.unique(comp[seeds])] = True
        missing = [i for i in range(1, n + 1) if not has[i]]
        if missing:
            for pos in maximum_position(score, comp, missing):
                seeds[pos] = True
    return seeds


def _boundaries(inst):
    """Voxels of an instance with a 6-neighbour in a different instance (touching cells get separated)."""
    b = np.zeros(inst.shape, bool)
    for a in range(inst.ndim):
        sl0 = [slice(None)] * inst.ndim
        sl1 = [slice(None)] * inst.ndim
        sl0[a], sl1[a] = slice(0, -1), slice(1, None)
        x, y = inst[tuple(sl0)], inst[tuple(sl1)]
        d = (x != y) & (x > 0) & (y > 0)
        b[tuple(sl0)] |= d
        b[tuple(sl1)] |= d
    return b


def distance_target(inst, sp):
    """Per-instance normalised distance to the boundary (float32 in [0, 1])."""
    from scipy.ndimage import distance_transform_edt, maximum

    inst = np.asarray(inst)
    if not inst.any():
        return np.zeros(inst.shape, np.float32)
    inner = (inst > 0) & ~_boundaries(inst)
    d = distance_transform_edt(inner, sampling=np.asarray(sp, float)).astype(np.float32)
    n = int(inst.max())
    mx = np.zeros(n + 1, np.float32)
    mx[1:] = maximum(d, inst, index=np.arange(1, n + 1))
    den = mx[inst]
    out = np.where(den > 0, d / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    out[inst == 0] = 0
    return out


def decode_instances(fg_prob, dist, sp, fg_thr=0.5, seed_thr=0.6, min_volume_um3=50.0):
    """Instances (uint16) from the nuclei head. Foreground = fg_prob > fg_thr. Seeds = connected cores where the
    predicted normalised distance exceeds seed_thr (touching cells have separate cores, because the distance target
    falls to 0 between them), plus the distance maximum of every foreground component without a core. Then a
    watershed on -dist inside the foreground; objects under min_volume_um3 are dropped."""
    from scipy.ndimage import label, maximum_position, watershed_ift

    sp = np.asarray(sp, float)
    fg = np.asarray(fg_prob) > fg_thr
    dist = np.asarray(dist, np.float32)
    if not fg.any():
        return np.zeros(fg.shape, np.uint16)
    markers, n = label(fg & (dist > seed_thr))
    comp, nc = label(fg)
    if nc:
        has = np.zeros(nc + 1, bool)
        has[np.unique(comp[markers > 0])] = True
        missing = [i for i in range(1, nc + 1) if not has[i]]
        for k, pos in enumerate(maximum_position(dist, comp, missing) if missing else ()):
            markers[pos] = n + 1 + k
    cost = np.round((1.0 - np.clip(dist, 0, 1)) * 65000).astype(np.uint16)
    markers = markers.astype(np.int32)
    markers[~fg] = -1
    inst = watershed_ift(cost, markers)
    inst[(inst < 0) | ~fg] = 0
    counts = np.bincount(inst.ravel())
    keep = counts * float(np.prod(sp)) >= float(min_volume_um3)
    keep[0] = False
    ids = np.zeros(counts.size, np.int64)
    ids[keep] = np.arange(1, int(keep.sum()) + 1)
    return ids[inst].astype(np.uint16)


# ------------------------------------------------------------------------------------------------------ per view


class TargetMaker:
    """All dense targets of one bank view, with their loss weights (PseudoLabelPolicy x validity masks).

    ``tissue``/``tissue_w``: 0/1 and weight (0 where no data). ``nuc_fg``/``nuc_dist``/``nuc_w``: foreground,
    normalised distance and weight (0 outside the rule's valid stains and voxel sizes). ``nuc_inst`` (uint16) only
    when ``instances=True`` (evaluation)."""

    def __init__(
        self,
        stats,
        which=("tissue", "nuclei"),
        nuclei_stains=("YO", "NN"),
        nuclei_max_voxel_um=5.25,
        tissue_sigma_um=TISSUE_SIGMA_UM,
        nuclei=None,
        policy=None,
    ):
        self.stats, self.which = stats, tuple(which)
        self.nuclei_stains, self.nuclei_max_voxel_um = set(nuclei_stains), float(nuclei_max_voxel_um)
        self.tissue_sigma_um = float(tissue_sigma_um)
        self.nuclei = dict(NUCLEI_DEFAULTS, **(nuclei or {}))
        self.policy = policy or PseudoLabelPolicy()
        self.prov = {
            "tissue": program_provenance(
                "tissue", {"sigma_um": self.tissue_sigma_um, "threshold": "per-acquisition Otsu, acquisition_stats"}
            ),
            "nuclei": program_provenance(
                "nuclei", dict(self.nuclei, stains=sorted(self.nuclei_stains), max_voxel_um=self.nuclei_max_voxel_um)
            ),
        }
        self.weight = {k: policy_weight(p, self.policy) for k, p in self.prov.items()}

    def nuclei_valid(self, row) -> bool:
        return row["stain"] in self.nuclei_stains and float(row["voxel_x_um"]) <= self.nuclei_max_voxel_um

    def __call__(self, v, row, instances=False):
        sp = spacing_um(row)
        st = self.stats[acq_key(row)]
        tissue, present = tissue_target(v, sp, st["threshold"], self.tissue_sigma_um)
        out = {}
        if "tissue" in self.which:
            out["tissue"] = tissue
            out["tissue_w"] = present.astype(np.float32) * self.weight["tissue"]
        if "nuclei" in self.which:
            if self.nuclei_valid(row):
                inst = nuclei_target(v, sp, tissue, row["p01"], row["p99"], **self.nuclei)
                w = present.astype(np.float32) * self.weight["nuclei"]
            else:
                inst, w = np.zeros(v.shape, np.uint16), np.zeros(v.shape, np.float32)
            out["nuc_fg"] = (inst > 0).astype(np.uint8)
            out["nuc_dist"] = distance_target(inst, sp)
            out["nuc_w"] = w
            if instances:
                out["nuc_inst"] = inst
        return out
