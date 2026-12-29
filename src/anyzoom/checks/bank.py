"""Views of the snapshot bank (``snapshot-bank/v1``) for evaluation: the choice of rows, the shards with their checksums, and the
rule-made targets and use cases (``anyzoom.checks.cases``, issue #155) of a view.

One view is a 16x128x128 window at one pyramid level (0-6) with its anisotropic voxel size. The split of a row comes from
``splits.json``,
never from the manifest column alone. The targets are rules (``anyzoom.checks.targets``), not annotations: a model that matches
them
is consistent with the rule, not validated. Until December 2026 this was part of the training code (``hwseg.train.datasets``,
#646)."""

from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path

import numpy as np

from . import cases as CS
from . import snapshot as S
from . import targets as T
from .normalize import normalize

BANK = Path(__file__).resolve().parents[3] / "snapshot-bank" / "v1"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_sha256sums(path) -> dict:
    out = {}
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    h, name = line.split(None, 1)
                    out[name.strip()] = h
    return out


def select_rows(rows, split, which="train", stains=(), levels=(), tissues=()):
    """Rows of one split, filtered. The split comes from splits.json via split_of (never from the manifest column
    alone), and train selections are checked again with assert_train_only."""
    out = [r for r in rows if S.split_of(r, split) == which]
    if stains:
        out = [r for r in out if r["stain"] in set(stains)]
    if levels:
        out = [r for r in out if int(r["level"]) in {int(v) for v in levels}]
    if tissues:
        out = [r for r in out if r["tissue"] in set(tissues)]
    if which == "train" and out:
        S.assert_train_only(out, split)
    return out


def spacing_of(row):
    return np.array([float(row["voxel_z_um"]), float(row["voxel_y_um"]), float(row["voxel_x_um"])], np.float32)


class ShardCache:
    """Opens shards when they are first read. ``verify(shards)`` checks them against SHA256SUMS."""

    def __init__(self, bank_dir, sums=None):
        self.bank_dir, self.sums = str(bank_dir), sums or {}
        self._open: dict = {}

    def path(self, shard):
        p = os.path.join(self.bank_dir, shard)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: shard missing (data.bank_dir should hold the bank's shards/)")
        return p

    def verify(self, shards):
        for sh in sorted(set(shards)):
            want = self.sums.get(sh)
            if want is None:
                raise ValueError(f"{sh}: not in SHA256SUMS; set data.verify_shards=false to skip")
            got = sha256_file(self.path(sh))
            if got != want:
                raise ValueError(f"{sh}: sha256 {got} != SHA256SUMS {want}")

    def get(self, shard, key):
        z = self._open.get(shard)
        if z is None:
            z = self._open[shard] = np.load(self.path(shard))
        return z[key]


# What a set of views is made of. The values are those of the U-Net baseline (issue #12).
# A run directory brings its own (``settings``).
DATA: dict = {
    "bank_dir": "${ANYZOOM_WORK}/snapshot-bank/v1",  # holds shards/shard-XXXX.npz (manifest paths are relative)
    "manifest": str(BANK / "manifest.csv.gz"),
    "splits": str(BANK / "splits.json"),
    "sha256sums": str(BANK / "SHA256SUMS"),
    "verify_shards": True,  # check each shard's sha256 against SHA256SUMS
    "stains": [],
    "levels": [],
    "tissues": [],  # empty: all
    "dense": ["tissue", "nuclei"],  # the rule-made targets to compute
    "norm": "acquisition",  # view: the view's p01/p99; acquisition: per-slab tissue median and scale
    "nuclei_stains": ["YO", "NN"],  # where the interim nuclei rule is valid (elsewhere weight 0)
    "nuclei_max_voxel_um": 5.25,  # in-plane voxel limit for nuclei targets (4x levels 0-1, 15x 0-3)
    "tissue_sigma_um": 50.0,  # smoothing of the tissue rule
    "nuclei_rule": {},  # overrides of anyzoom.checks.targets.NUCLEI_DEFAULTS (e.g. kappa)
    "source_weights": {},  # overrides of PseudoLabelPolicy.source_weight
    "case": "",  # "" (whole views) | vol3d | vol3d_gaps | stack2d_gaps | plane2d
    "case_variants": [],  # empty: all variants (e.g. [s4] of stack2d_gaps, [chunk] of vol3d_gaps)
    "case_layout": "masked",  # masked: missing voxels are 0 (no data); compact: only the kept planes
    "case_targets": "observed",  # observed: targets count on kept voxels only; all: on any voxel with data
    "case_dir": str(BANK / "cases"),  # <case>.csv.gz from python -m anyzoom.checks.cases build
}
CHOICES = {
    "norm": ("view", "acquisition"),
    "case": ("", *CS.CASES),
    "case_layout": CS.LAYOUTS,
    "case_targets": ("observed", "all"),
}


def settings(run=None, overrides=()) -> dict:
    """DATA, with the ``data`` section of a run's configuration (``run``: a dict as ``unet.read_config`` gives it) and then
    ``data.key=value`` strings (values parsed as YAML) on top. Settings of a run that only its training used are left out."""
    import yaml

    d = copy.deepcopy(DATA)
    if run:
        d.update(dense=[], norm="view")  # what a run that does not name them was trained with
        d.update({k: copy.deepcopy(v) for k, v in run["data"].items() if k in d})
        d["source_weights"] = dict((run.get("loss") or {}).get("source_weights") or {})
    for o in overrides:
        key, eq, value = o.partition("=")
        key = key.strip().removeprefix("data.")
        if not eq or key not in d:
            raise ValueError(f"{o!r}: use data.key=value with one of {sorted(d)}")
        d[key] = yaml.safe_load(value)
    for k, allowed in CHOICES.items():
        if d[k] not in allowed:
            raise ValueError(f"data.{k} must be one of {list(allowed)}, not {d[k]!r}")
    for k, allowed in (("dense", ("tissue", "nuclei")), ("nuclei_rule", T.NUCLEI_DEFAULTS)):
        if set(d[k]) - set(allowed):
            raise ValueError(f"data.{k} {sorted(set(d[k]) - set(allowed))}: choose from {sorted(allowed)}")
    return {k: os.path.expandvars(v) if isinstance(v, str) else v for k, v in d.items()}


class BankViews:
    """The chosen ``rows``: ``view(j)`` (log intensity), ``normalize`` as the network's input, ``view_targets`` and
    ``apply_case``.
    ``stats_rows`` are the rows the per-acquisition statistics come from (default: ``rows``); pass the split's unfiltered rows so
    that
    a level filter does not change the intensity reference."""

    def __init__(
        self,
        rows,
        bank_dir,
        sums=None,
        verify=True,
        dense=(),
        norm="view",
        target_opts=None,
        stats_rows=None,
        case_layout="masked",
        case_targets="observed",
    ):
        if not rows:
            raise ValueError("BankViews: no rows (check data.stains/levels/tissues filters and the split)")
        self.rows, self.norm, self.case_layout, self.case_targets = list(rows), norm, case_layout, case_targets
        self.cache = ShardCache(bank_dir, sums)
        if verify:
            self.cache.verify(r["shard"] for r in self.rows)
        if case_layout == "compact":
            bad = [r["view_id"] for r in self.rows if "case" in r and not CS.compact_ok(r["case"])]
            if bad:
                raise ValueError(f"{len(bad)} case rows cannot use case_layout=compact (first: {bad[:3]})")
        self.acq_stats, self.maker = {}, None
        if dense or norm == "acquisition":
            keys = {T.acq_key(r) for r in self.rows}
            srows = [r for r in (stats_rows or self.rows) if T.acq_key(r) in keys]
            self.acq_stats = T.acquisition_stats(srows, lambda j: self.cache.get(srows[j]["shard"], srows[j]["array_key"]))
            self.maker = T.TargetMaker(self.acq_stats, dense, **(target_opts or {}))

    def __len__(self):
        return len(self.rows)

    def view(self, j):
        r = self.rows[j]
        return self.cache.get(r["shard"], r["array_key"]).astype(np.float32)

    def normalize(self, x, r):
        if self.norm == "acquisition":
            return T.normalize_acquisition(x, self.acq_stats[T.acq_key(r)])
        return normalize(x, r.get("p01"), r.get("p99"))

    def view_targets(self, j, v=None, instances=False):
        """(arrays, weights) of row j's whole view: compact arrays (tissue, present, nuc_fg uint8; nuc_dist float16; with
        ``instances`` nuc_inst uint16) and per-view weights (w_tissue, w_nuc; 0 where the rule is not valid)."""
        r = self.rows[j]
        v = self.view(j) if v is None else v
        t = self.maker(v, r, instances=instances)
        arrays = {"present": (v > 0).astype(np.uint8)}
        weights = {}
        if "tissue" in t:
            arrays["tissue"] = t["tissue"]
            weights["w_tissue"] = self.maker.weight["tissue"]
        if "nuc_fg" in t:
            arrays["nuc_fg"], arrays["nuc_dist"] = t["nuc_fg"], t["nuc_dist"].astype(np.float16)
            weights["w_nuc"] = self.maker.weight["nuclei"] if self.maker.nuclei_valid(r) else 0.0
            if instances:
                arrays["nuc_inst"] = t["nuc_inst"]
        return arrays, weights

    def apply_case(self, j, v, arrays=None):
        """Row j's use case (``row["case"]``, issue #155) applied to its whole view ``v`` and, if given, its compact
        target arrays (computed on the whole view, so targets exist at missing voxels). Returns (v', arrays',
        spacing, observed). Without a case: the inputs unchanged and every voxel observed. With
        ``case_targets=observed`` the ``present`` array (the dense loss weight) is 0 at missing voxels."""
        r = self.rows[j]
        c = r.get("case")
        if not c:
            return v, arrays, spacing_of(r), np.ones(v.shape, bool)
        vc, obs, planes = CS.apply_case(v, c, self.case_layout)
        if arrays is not None:
            arrays = {k: a[planes] for k, a in arrays.items()}
            if self.case_targets == "observed":
                arrays["present"] = (arrays["present"] * obs).astype(arrays["present"].dtype)
        return vc, arrays, CS.case_spacing(c, self.case_layout), obs


def build(d, which):
    """BankViews of the split ``which`` for the settings ``d``."""
    if "$" in d["bank_dir"]:  # fail here, not on './${ANYZOOM_WORK}/...'
        raise ValueError(
            f"data.bank_dir={d['bank_dir']!r}: environment variable not set (export ANYZOOM_WORK or set data.bank_dir)"
        )
    from .truth import PseudoLabelPolicy

    split = S.load_split(d["splits"])
    rows = S.read_manifest_csv_gz(d["manifest"])
    pool = rows
    if d["case"]:  # one row per case row (view x variant), issue #155
        pool = CS.join(rows, CS.read_case_manifest(d["case"], d["case_dir"]), split, which, d["case_variants"])
    policy = PseudoLabelPolicy()
    policy.source_weight.update(d["source_weights"])
    opts = dict(
        nuclei_stains=d["nuclei_stains"],
        nuclei_max_voxel_um=d["nuclei_max_voxel_um"],
        tissue_sigma_um=d["tissue_sigma_um"],
        nuclei=d["nuclei_rule"],
        policy=policy,
    )
    return BankViews(
        select_rows(pool, split, which, d["stains"], d["levels"], d["tissues"]),
        d["bank_dir"],
        read_sha256sums(d["sha256sums"]),
        d["verify_shards"],
        dense=d["dense"],
        norm=d["norm"],
        target_opts=opts,
        stats_rows=select_rows(rows, split, which),
        case_layout=d["case_layout"],
        case_targets=d["case_targets"],
    )
