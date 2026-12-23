"""Configuration: dataclass defaults, then a YAML file, then `key.sub=value` overrides.

Values are parsed as YAML, `${VAR}` and `${VAR:-default}` expand from the environment, and unknown keys are errors.
The config hash covers what changes a training result; it leaves out locations (`storage`, `run`), fetch settings and
logging cadence, so the same experiment resubmitted from another scratch directory resumes the same run.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .units import parse_bytes

FREE_CHECK_ABOVE = 2 * 10**12  # bytes kept without a look at the free space
MOST_BYTES = 5 * 10**12  # the project's share of the group scratch


@dataclass
class StorageConfig:
    # Root on BCS group flash scratch, for example /orcd/scratch/bcs/<NNN>/<user>/anyzoom.
    root: str = "${ANYZOOM_ROOT}"
    # Hard ceiling on everything anyzoom keeps under root. The three parts below must fit inside it.
    max_bytes: str = "2TB"
    cache_bytes: str = "300GB"  # raw range responses (fetch cache)
    pool_bytes: str = "1.5TB"  # decoded, sampled blocks that trainers read
    runs_reserve_bytes: str = "200GB"  # checkpoints and logs; not evicted, only checked
    pack_bytes: str = "512MiB"  # size at which a cache pack or pool shard is sealed
    # More than 2 TB may be kept only while the file system has at least this much free (storage.check_free).
    min_free_bytes: str = "20TB"
    # A full pool replaces its oldest blocks only as fast as trainers use them: this many crops per block, over all runs
    # that do not read a pinned list. 0: replace without limit.
    min_crops_per_block: int = 64

    def sizes(self) -> dict[str, int]:
        return {k: parse_bytes(getattr(self, k)) for k in
                ("max_bytes", "cache_bytes", "pool_bytes", "runs_reserve_bytes", "pack_bytes", "min_free_bytes")}

    def validate(self) -> None:
        s = self.sizes()
        parts = s["cache_bytes"] + s["pool_bytes"] + s["runs_reserve_bytes"]
        if parts > s["max_bytes"]:
            raise ValueError(
                f"storage: cache_bytes + pool_bytes + runs_reserve_bytes = {parts} bytes exceeds max_bytes = "
                f"{s['max_bytes']} bytes; lower one of them")
        if s["max_bytes"] > MOST_BYTES:
            raise ValueError(f"storage: max_bytes is at most {MOST_BYTES} bytes for this project")
        if s["pack_bytes"] * 4 > min(s["cache_bytes"], s["pool_bytes"]):
            raise ValueError("storage: pack_bytes must be at most a quarter of cache_bytes and pool_bytes")


@dataclass
class DatasetConfig:
    name: str = ""
    # Either a DANDI dandiset (assets listed from the public bucket) or explicit Zarr URLs.
    dandiset: str = ""
    version: str = "draft"
    include: list[str] = field(default_factory=lambda: ["*.ome.zarr"])
    exclude: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    url_bytes: str = ""  # approximate size of all `urls` together, e.g. 20TB, for the sampling share; the store is not listed
    modality: str = "unknown"
    # SPDX id, e.g. "spdx:CC-BY-4.0". Read from the dandiset's own metadata for DANDI sources; required for `urls`.
    license: str = ""
    weight: float = 1.0  # multiplies the dataset's sampling probability
    max_assets: int = 0  # 0: all matching assets
    # What the image shows, such as a stain or a diffusion map: a name of model.markers, or `path:<regular expression>` whose
    # group is looked up in the path of the asset, e.g. `path:_stain-([^_]+)`. Empty: unknown.
    marker: str = ""
    # For assets with several channels: the index of each channel to use and what it shows, e.g. {0: BRN2, 1: POPO-1}. They
    # become token groups of their own. Without it such an asset is an error.
    channels: dict[int, str] = field(default_factory=dict)
    # Size in the image over size in the original tissue along z, y, x, e.g. [4, 4, 4] after expansion. Voxel sizes are then
    # those in the original tissue, with a jitter of 10 % in training.
    tissue_scale: list[float] = field(default_factory=list)
    # Voxel sizes (z, y, x in um) of level 0 for assets whose metadata is wrong: path pattern -> size.
    voxel_um: dict[str, list[float]] = field(default_factory=dict)
    # slab: join assets that differ only in `_chunk-<n>` into one volume by their translations (sources/slab.py)
    stitch: str = ""

    def __post_init__(self):
        self.channels = {int(k): str(v) for k, v in self.channels.items()}  # JSON has text keys only
        for name, v in (("tissue_scale", self.tissue_scale), *(("voxel_um", v) for v in self.voxel_um.values())):
            if v and (len(v) != 3 or min(v) <= 0):
                raise ValueError(f"dataset {self.name!r}: {name} needs three positive numbers (z, y, x), not {v}")


@dataclass
class SourcesConfig:
    s3_base: str = "https://dandiarchive.s3.amazonaws.com"
    # The ORCD DANDI mirror. Blobs are kept current nightly; Zarr copies stopped in May 2026, so a mirrored Zarr is
    # used only if `anyzoom mirror-check` found it matching the bucket (use_mirror: auto).
    mirror_root: str = "/orcd/data/dandi"
    use_mirror: str = "auto"  # auto | never | always
    mirror_report: str = "${ANYZOOM_ROOT}/mirror/report.json"
    # writer: this process fetches misses and stores them (the DTN job); client: ask the DTN job through the request
    # queue and wait; direct: fetch without caching.
    fetch_mode: str = "writer"
    fetch_workers: int = 64  # threads, each with its own open connections; a 128^3 chunk is one request
    client_timeout_s: float = 600.0
    client_fallback_direct: bool = True
    # Direct channel from compute jobs to the transfer-node job (cache/channel.py): "http" (HMAC-signed requests
    # and replies, HTTPS when a certificate is given) or "off". Clients fall back to the file queue when it fails.
    channel: str = "http"
    channel_bind: str = ""  # default: the address the node's hostname resolves to, not 0.0.0.0
    channel_port: int = 0  # 0: any free port, published in <root>/fetchd/endpoint.json
    channel_allowed_prefixes: list[str] = field(default_factory=lambda: ["https://"])
    channel_tls_cert: str = ""
    channel_tls_key: str = ""
    datasets: list[DatasetConfig] = field(default_factory=list)
    # Data used for training must carry one of these licenses. Non-commercial (NC) or no-derivatives (ND) data would
    # bind the trained weights to the same terms, so they are left out for broader use of the released model.
    allowed_licenses: list[str] = field(default_factory=lambda: ["spdx:CC-BY-4.0", "spdx:CC0-1.0", "spdx:PDDL-1.0"])


@dataclass
class PoolConfig:
    dataset_power: float = 0.5  # dataset probability proportional to (number of blocks) ** power
    min_share: float = 0.05  # least share of the blocks for any modality
    tissue_fraction: float = 0.85  # share of blocks that are at least half tissue; the rest show edges and background
    max_level_voxel_um: float = 1600.0  # coarsest level sampled; within model.rope_voxel_um
    blocks_per_read: int = 4  # most blocks kept from one read of whole chunks (planes 4, slabs 2, cubes 1)
    compression: str = "zstd"  # Blosc compressor with bit shuffle, or none; lossless
    compression_level: int = 5
    # Share of the reads that also store the surroundings of their blocks from a level with voxels four times as large, for
    # samples with a context crop (issue 16). They take about 7 % of the pool at 0.5.
    context_share: float = 0.5
    seed: int = 0
    readers: int = 8  # reads done concurrently by the filler


@dataclass
class GeometryConfig:
    name: str = "slab"
    weight: float = 1.0
    # Crop and patch are in thin-first order: for planes and slabs the first axis is the one normal to the view.
    crop: list[int] = field(default_factory=lambda: [16, 128, 128])
    patch: list[int] = field(default_factory=lambda: [4, 8, 8])
    # Smallest and largest crop with `data.batching: packed`, thin axis first. Empty: the size of `crop`.
    low: list[int] = field(default_factory=list)
    high: list[int] = field(default_factory=list)
    # Block template stored in the pool for this geometry, thin axis first. Empty: derived by `DataConfig.template`.
    block: list[int] = field(default_factory=list)

    @property
    def oriented(self) -> bool:
        """Planes and slabs take one of three orientations; cubes have one."""
        return self.crop[0] < min(self.crop[1:])


@dataclass
class DataConfig:
    geometries: list[GeometryConfig] = field(default_factory=lambda: [
        GeometryConfig("plane", 0.3, [1, 256, 256], [1, 8, 8], [1, 64, 64], [1, 256, 256]),
        GeometryConfig("slab", 0.5, [16, 128, 128], [4, 8, 8], [4, 64, 64], [32, 256, 256]),
        GeometryConfig("cube", 0.2, [80, 80, 80], [8, 8, 8], [32, 32, 32], [80, 80, 80]),
    ])
    # fixed: one geometry per batch, with its `crop` and `patch`. packed: every batch holds all geometries, each sample has
    # its own crop size between `low` and `high`, and the patch follows from its voxel size (data/shapes.py).
    batching: str = "fixed"
    max_tokens: int = 1024  # per sample, with packed batches
    channel_dropout: float = 0.3  # of blocks with several channels: how often each channel but one is left out
    # Probability that a sample from a block with a stored context (pool.context_share) also gets a context crop: same
    # centre, size `crop`, voxels about four times as large.
    context_prob: float = 0.0
    # Source voxels per crop voxel, log-uniform and the same on every axis. At least 1: a crop is never upsampled.
    zoom: list[float] = field(default_factory=lambda: [1.0, 2.0])
    # window: a random display window per crop. acquisition: log intensity relative to the tissue of its slab or scan.
    normalization: str = "window"
    crops_per_block: int = 16
    min_pool_shards: int = 4  # trainers wait until the pool has this many shards
    # A file from `anyzoom pin` that names pool shards. Training then reads only these, sample i depends on the seed and
    # i alone, and the filler keeps them. Its SHA-256 is part of the run identity, its location is not.
    shard_list: str = ""
    # A file from `anyzoom light-table`: blocks of light-sheet slabs get even illumination when they are loaded. "": as stored.
    # Its SHA-256 is part of the run identity, its location is not (sources/light.py).
    even_light: str = ""
    # Code that cuts crops: compiled (needs numba, else the run stops), torch, or "": compiled if numba is there. Its name is part
    # of the run identity as `loader_code` (data/fast.py).
    loader_code: str = ""
    # Height of the voxels of slabs whose files state a wrong one. "": as stated. measured: configs/voxel_heights.tsv.
    # measured+inferred: with configs/voxel_heights_inferred.tsv, for a specimen without photos. Or a path to another table like
    # them. The SHA-256 is part of the run identity (sources/heights.py).
    voxel_heights: str = ""
    # Subtract the median of a bright crop before it is rounded to half precision, and add it again on the device.
    # Without it, values near 28,000 (HiP-CT) come in steps of 16 counts (data/dataset.py, `_middle`).
    crop_offset: bool = False
    # Distortions of the tissue: turns, bends, joints, cracks (data/distort.py). Empty: none. configs/distort.yaml has all values.
    distort: dict[str, Any] = field(default_factory=dict)
    # With a pinned list, how often each block is used (data/sampling.py). blocks: all equally often. tissue: by the tissue that
    # blocks do not share with others, balanced over the octaves of voxel size of each dataset.
    sampling: str = "blocks"
    # With `tissue`: the share of the crops of every dataset. Empty: as with `blocks`.
    shares: dict[str, float] = field(default_factory=dict)
    # With `tissue`: most crops per distinct block for an octave of a dataset, over the mean, unless it has more with `blocks`.
    max_views: float = 5.0
    pool_wait_s: float = 900.0  # trainers wait this long for min_pool_shards (they hold a GPU), then exit with code 4
    augment: dict[str, Any] = field(default_factory=lambda: {
        "log_prob": 0.5, "window_lo": [0.5, 5.0], "window_hi": [95.0, 99.9], "gamma": [0.5, 2.0],
        "quantize8_prob": 0.3, "bias_prob": 0.3, "bias_sigma": 0.2, "bias_contrast": 1.5,
        "seam_prob": 0.15, "seam_step": 0.5,
        # noise in log units at level 0, divided by noise_per_level for every doubling of the voxel size, and at most
        # noise_contrast times the contrast of the crop
        "noise_prob": 0.7, "noise_contrast": 0.7, "noise_sigma": [0.06, 0.4], "noise_per_level": 1.7, "noise_floor": 0.011,
        "missing_prob": 0.05, "invert_prob": 0.5, "monotone_prob": 0.3,
        "invert_modalities": ["ct", "mri", "xray"],
    })

    def template(self, g: GeometryConfig) -> list[int]:
        """Block shape stored for a geometry, thin axis first.

        By default each in-plane axis (every axis of a cube) holds the crop at the largest magnification. The thin
        axis holds 16 planes for a plane geometry and four crop depths for a slab, so one block serves several
        positions along it. With the default geometries: 16 x 512 x 512, 64 x 256 x 256 and 160 x 160 x 160.
        """
        if g.block:
            return list(g.block)
        full = [math.ceil(c * self.zoom[1]) for c in g.crop]
        if g.oriented:
            full[0] = 16 if g.crop[0] == 1 else max(full[0], 4 * g.crop[0])
        return full

    def context_template(self, g: GeometryConfig, count: int = 1) -> list[int]:
        """Shape stored around a read of `count` blocks from a level with voxels four times as large, thin axis first.

        It holds one crop of the size `crop` around the centre of any crop from any of the blocks.
        """
        extent = self.template(g)
        extent[0] *= count
        return [min(c + math.ceil((n - c) / 4) + 1, max(n, c)) for n, c in zip(extent, g.crop)]

    def validate(self) -> None:
        if not 1.0 <= self.zoom[0] <= self.zoom[1]:
            raise ValueError(f"data.zoom must satisfy 1 <= low <= high, got {self.zoom}; below 1 a crop is upsampled")
        if not 0 <= self.context_prob <= 1:
            raise ValueError(f"data.context_prob must be between 0 and 1, not {self.context_prob}")
        if self.distort:
            from .data.distort import check
            check(self.distort)
        if self.distort and self.context_prob:
            raise ValueError("data.distort does not work with data.context_prob: a stored context has no margin to turn it")
        if self.batching not in ("fixed", "packed"):
            raise ValueError(f"data.batching must be fixed or packed, not {self.batching!r}")
        if self.normalization not in ("window", "acquisition"):
            raise ValueError(f"data.normalization must be window or acquisition, not {self.normalization!r}")
        if self.sampling not in ("blocks", "tissue"):
            raise ValueError(f"data.sampling must be blocks or tissue, not {self.sampling!r}")
        if self.sampling == "tissue" and not self.shard_list:
            raise ValueError("data.sampling=tissue needs a pinned list, data.shard_list")
        if (self.shares or self.max_views != 5.0) and self.sampling != "tissue":
            raise ValueError("data.shares and data.max_views need data.sampling=tissue")
        if self.max_views < 1 or any(v < 0 for v in self.shares.values()) or (self.shares and not sum(self.shares.values()) > 0):
            raise ValueError("data.max_views must be at least 1, and data.shares positive")
        names = [g.name for g in self.geometries]
        if len(set(names)) != len(names):
            raise ValueError(f"data.geometries: names must be unique, got {names}")
        for g in self.geometries:
            block = self.template(g)
            if len(g.crop) != 3 or len(g.patch) != 3 or len(block) != 3:
                raise ValueError(f"geometry {g.name!r}: crop, patch and block need three values, thin axis first")
            if any(c % p for c, p in zip(g.crop, g.patch)):
                raise ValueError(f"geometry {g.name!r}: crop {g.crop} is not a multiple of patch {g.patch}")
            if any(b < c for b, c in zip(block, g.crop)):
                raise ValueError(f"geometry {g.name!r}: block {block} is smaller than crop {g.crop}")
            if self.batching == "packed":
                from .data.shapes import crop_shapes
                if not crop_shapes(g, block, [8, 8, 8], self.max_tokens):
                    raise ValueError(f"geometry {g.name!r}: no crop from {g.low or g.crop} to {g.high or g.crop} has at "
                                     f"most {self.max_tokens} tokens")


@dataclass
class ModelConfig:
    name: str = "vit"  # vit | primus_m | resenc_l: residual encoder U-Net | hier: small hierarchical transformer
    # (model/build.py). References for `anyzoom finetune` only (model/reference.py): dinov2_l | swin_unetr
    # primus_m, dinov2_l: start from published weights, by their name in configs/weights.yaml, and where the downloaded file is.
    init: str = ""
    init_file: str = ""
    channels: list[int] = field(default_factory=list)  # resenc_l, hier: per stage; empty for the full model
    blocks: list[int] = field(default_factory=list)  # resenc_l, hier: blocks per stage
    rank_input: bool = False  # hier: replace each intensity by its rank in the crop
    # The rest of this section is for the vit, except modalities, modality_dropout, conditioning, mask_ratio and norm_pix_loss.
    size: str = "vit_s"  # vit_s | vit_b | vit_l
    dim: int = 0  # 0: from size
    depth: int = 0
    heads: int = 0
    modalities: list[str] = field(default_factory=lambda: ["unknown", "lightsheet", "xray", "ct", "mri", "dmri", "oct"])
    markers: list[str] = field(default_factory=list)  # stains and maps that have an embedding; all others count as unknown
    modality_dropout: float = 0.3  # also for markers
    conditioning: bool = True  # adaptive layer norm on log2 voxel size and level; off for the ablation
    # Against a modulation that grows without bound (model/vit.py), for vit and primus_m.
    cond_norm: bool = False  # layer norm without weights, times 0.3, on the conditioning vector before the shared modulation
    mod_limit: float = 0.0  # L: shift, scale and gate of every block become L tanh(x / L). 0: no limit
    qk_norm: bool = False  # RMS norm with a learned scale on the queries and keys of each head, in the encoder
    # Shortest and longest rotary wavelength in um, and the voxel sizes they are meant to serve (`check_rope`).
    rope_min_um: float = 16.0
    rope_max_um: float = 410000.0
    rope_voxel_um: list[float] = field(default_factory=lambda: [0.34, 1600.0])
    # per_shape: one embedding and one prediction layer per patch shape. shared: one kernel of 8 x 8 x 8 voxels for all
    # shapes (model/vit.py, SharedPatch); needed for packed batches, whose patch shapes are not known in advance.
    patch_embed: str = "per_shape"
    # How samples with different token counts share a pass. groups: one list of tokens, and attention once per count. mask:
    # rows of about pack_tokens tokens with a block-diagonal attention mask. The result is the same, the speed is not
    # (anyzoom bench model).
    attention: str = "groups"
    pack_tokens: int = 1024
    # With a context crop, the share of the visible tokens per level is drawn from a Dirichlet distribution with this
    # concentration: 1 is uniform, large values split the tokens in proportion to the crops.
    context_concentration: float = 1.0
    decoder_dim: int = 384
    decoder_depth: int = 4
    mask_ratio: float = 0.75
    norm_pix_loss: bool = True

    def validate(self) -> None:
        if self.name not in ("vit", "primus_m", "resenc_l", "hier", "dinov2_l", "swin_unetr"):
            raise ValueError(f"model.name must be vit, primus_m, resenc_l, hier, dinov2_l or swin_unetr, not {self.name!r}")
        if self.init and (self.name not in ("primus_m", "dinov2_l") or not self.init_file):
            raise ValueError("model.init needs model.name=primus_m or dinov2_l, and model.init_file")
        if self.name == "dinov2_l" and not self.init:
            raise ValueError("dinov2_l is used with its published weights only: set model.init and model.init_file")
        if self.name == "primus_m" and not self.conditioning:
            raise ValueError("primus_m keeps parts of its blocks in the conditioning and has no version without it")
        if self.mod_limit < 0:
            raise ValueError("model.mod_limit cannot be negative; 0 is no limit")
        if self.name not in ("vit", "primus_m") and (self.cond_norm or self.mod_limit or self.qk_norm):
            raise ValueError(f"model.cond_norm, mod_limit and qk_norm are for vit and primus_m, not {self.name}")
        if self.init and (self.mod_limit or self.qk_norm):  # published scales and gates are block offsets
            raise ValueError("model.mod_limit and model.qk_norm would change the published network of model.init")
        if len(self.channels) != len(self.blocks):
            raise ValueError("model.channels and model.blocks need one value per stage")


@dataclass
class DistillConfig:
    """Self-distillation between levels (model/distill.py). Off unless `patch` or `pooled` is above 0."""

    mae: float = 1.0  # weights of the three losses
    patch: float = 0.0
    pooled: float = 0.0
    prototypes: int = 4096
    hidden: int = 2048
    bottleneck: int = 256
    balance: str = "center"  # or sinkhorn
    student_temperature: float = 0.1
    # At the start, and after a tenth of the run. In short trials 0.07 let all assignments drift to uniform.
    teacher_temperature: list[float] = field(default_factory=lambda: [0.04, 0.04])
    momentum: float = 0.996  # of the teacher at the start; rises to 1
    patch_tokens: int = 64  # hidden tokens per sample that the patch loss uses
    local_keep: float = 0.5  # share of the tokens of the fine crop that the student sees
    tolerance: float = 2.0  # misalignment between levels that the matching allows, in voxels of the coarse crop

    @property
    def on(self) -> bool:
        return self.patch > 0 or self.pooled > 0

    def validate(self) -> None:
        if min(self.mae, self.patch, self.pooled, self.tolerance) < 0:
            raise ValueError("the weights and the tolerance of distill cannot be negative")
        if self.balance not in ("sinkhorn", "center"):
            raise ValueError(f"distill.balance must be sinkhorn or center, not {self.balance!r}")
        if not 0 < self.local_keep <= 1 or not 0 <= self.momentum <= 1:
            raise ValueError("distill.local_keep must be above 0 and at most 1, and distill.momentum between 0 and 1")


@dataclass
class StudentConfig:
    """Training a small encoder to have the features of a large one (model/student.py), instead of masked autoencoding. Off
    without a teacher."""

    teacher: str = ""  # encoder.pt of a finished run
    depths: int = 4  # evenly spaced depths at which the features are compared

    def validate(self) -> None:
        if self.depths < 1:
            raise ValueError("student.depths must be at least 1")


@dataclass
class TrainConfig:
    samples: int = 30_000_000  # length of the run; steps follow from global_batch
    global_batch: int = 256  # over all GPUs and accumulation steps; part of the run identity
    max_batch_per_gpu: int = 0  # what fits in memory; larger shares are accumulated. 0: no limit. Not in the identity
    num_workers: int = 8
    lr: float = 1.5e-4  # for a global batch of 256; scaled linearly
    weight_decay: float = 0.05
    warmup_samples: int = 500_000
    clip_grad: float = 1.0  # largest norm of the gradient of all weights
    amp: str = "bf16"  # bf16 | none
    log_every: int = 50
    val_every: int = 500_000  # samples between two passes over the validation crops of the shard list; 0: never
    ckpt_every_s: float = 600.0
    keep_ckpts: int = 2
    keep_every: int = 0  # samples between checkpoints that are kept besides the last `keep_ckpts`; 0: none
    # single: one file from rank 0. sharded: a directory that all processes write. Each can be read by any number of processes.
    ckpt_format: str = "single"
    # Keep no activations of the transformer blocks and compute them again in the backward pass: less memory, more time.
    recompute: bool = False
    seed: int = 0
    compile: bool = False

    def validate(self) -> None:
        if not self.clip_grad > 0:
            raise ValueError("train.clip_grad must be above 0; .inf turns clipping off")
        if self.ckpt_format not in ("single", "sharded"):
            raise ValueError(f"train.ckpt_format must be single or sharded, not {self.ckpt_format!r}")

    @property
    def steps(self) -> int:
        return math.ceil(self.samples / self.global_batch)

    def split(self, world: int) -> tuple[int, int]:
        """Samples per GPU and forward pass, and passes accumulated per step, for a number of GPUs."""
        if self.global_batch % world:
            raise ValueError(f"train.global_batch {self.global_batch} does not divide over {world} GPUs")
        share = self.global_batch // world
        limit = self.max_batch_per_gpu or share
        accumulate = math.ceil(share / limit)
        if share % accumulate:
            raise ValueError(f"{share} samples per GPU do not divide into {accumulate} passes of at most {limit}; "
                             "change train.max_batch_per_gpu")
        return share // accumulate, accumulate


@dataclass
class RunConfig:
    root: str = "${ANYZOOM_ROOT}/runs"
    name: str = "pilot"
    id: str = ""  # replaces the config hash in the run directory name


@dataclass
class Config:
    storage: StorageConfig = field(default_factory=StorageConfig)
    sources: SourcesConfig = field(default_factory=SourcesConfig)
    pool: PoolConfig = field(default_factory=PoolConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    run: RunConfig = field(default_factory=RunConfig)

    # sections and keys left out of the hash
    _UNHASHED = {"storage": None, "run": None, "model": {"attention", "pack_tokens", "init_file"},  # speed and places
                 "sources": {"mirror_root", "use_mirror", "mirror_report", "fetch_mode",
                 "fetch_workers", "client_timeout_s", "client_fallback_direct", "s3_base", "channel",
                 "channel_bind", "channel_port", "channel_allowed_prefixes", "channel_tls_cert", "channel_tls_key"},
                 "train": {"num_workers", "log_every", "val_every", "ckpt_every_s", "keep_ckpts", "keep_every", "ckpt_format",
                           "recompute", "compile", "max_batch_per_gpu"},
                 "pool": {"readers", "compression", "compression_level"},
                 "data": {"min_pool_shards", "shard_list", "pool_wait_s", "even_light", "loader_code"}}

    # Keys added after the first runs, left out while they have their default, so that a run can go on with later code. Every new
    # key belongs here (tests/test_config.py).
    _LATER = {"sources.datasets": {"url_bytes": ""}, "": {"student": {"teacher": "", "depths": 4}},
              "model": {"cond_norm": False, "mod_limit": 0.0, "qk_norm": False}, "train": {"clip_grad": 1.0},
              "data": {"voxel_heights": "", "crop_offset": False, "distort": {}, "sampling": "blocks", "shares": {},
                       "max_views": 5.0}}

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def stability(self) -> dict[str, Any]:
        """The options against unstable training, for the records of a run."""
        return {**{k: getattr(self.model, k) for k in ("cond_norm", "mod_limit", "qk_norm")}, "clip_grad": self.train.clip_grad}

    def hash(self) -> str:
        d = self.to_dict()
        for section, keys in self._UNHASHED.items():
            if keys is None:
                d.pop(section, None)
            else:
                for k in keys:
                    d[section].pop(k, None)
        for place, keys in self._LATER.items():
            at: Any = d
            for part in filter(None, place.split(".")):
                at = at[part]
            for entry in at if isinstance(at, list) else [at]:
                for k, default in keys.items():
                    if k in entry and entry[k] == default:
                        del entry[k]
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: str, strict: bool = True) -> str:
    def sub(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        if strict:
            raise KeyError(f"environment variable {name} is not set (needed for {value!r})")
        return m.group(0)
    return _ENV.sub(sub, value)


def _build(cls, data: dict[str, Any], where: str):
    fields = {f.name: f for f in dataclasses.fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in fields:
            raise KeyError(f"unknown config key {where}{key}")
        ftype = fields[key].type
        default = fields[key].default_factory() if fields[key].default_factory is not dataclasses.MISSING else None
        if dataclasses.is_dataclass(default):
            kwargs[key] = _build(type(default), value or {}, f"{where}{key}.")
        elif key == "datasets":
            kwargs[key] = [_build(DatasetConfig, v, f"{where}{key}[{i}].") for i, v in enumerate(value or [])]
        elif key == "geometries":
            kwargs[key] = [_build(GeometryConfig, v, f"{where}{key}[{i}].") for i, v in enumerate(value or [])]
        elif isinstance(value, str) and ftype in ("float", "int"):
            try:  # YAML reads 3e-4 as text, because it wants a point in the number
                number = float(value)
                kwargs[key] = number if ftype == "float" else int(number)
                if kwargs[key] != number:
                    raise ValueError
            except (ValueError, OverflowError):
                raise ValueError(f"{where}{key} has to be {'a number' if ftype == 'float' else 'a whole number'}, "
                                 f"not {value!r}") from None
        else:
            kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> Config:
    """The config of a finished run, as saved with its weights. Settings that did not exist then get their defaults."""
    return _build(Config, data, "")


def _merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("augment",):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            raise KeyError(f"unknown config key {dotted}")
        cur = cur[p]
    if parts[-1] not in cur:
        raise KeyError(f"unknown config key {dotted}")
    cur[parts[-1]] = value


def load_config(path: str | os.PathLike | list | None = None, overrides: list[str] | None = None) -> Config:
    """Load one config file or several (later files merge over earlier ones), then apply overrides."""
    data = Config().to_dict()
    paths = [] if path is None else ([path] if isinstance(path, (str, os.PathLike)) else list(path))
    for p in paths:
        with open(p) as f:
            data = _merge(data, yaml.safe_load(f) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value: {item!r}")
        k, v = item.split("=", 1)
        _set_dotted(data, k, yaml.safe_load(v))
    cfg = _build(Config, data, "")
    cfg.storage.validate()
    cfg.data.validate()
    cfg.model.validate()
    cfg.distill.validate()
    cfg.student.validate()
    cfg.train.validate()
    if cfg.model.name != "vit":
        if cfg.data.context_prob:
            raise ValueError(f"model.name={cfg.model.name} has no input for a context crop; set data.context_prob=0")
    elif cfg.data.batching == "packed" and cfg.model.patch_embed != "shared":
        raise ValueError("data.batching=packed needs model.patch_embed=shared, because the patch shapes follow from the data")
    return cfg


def resolve_path(value: str) -> Path:
    return Path(expand_env(value)).expanduser()
