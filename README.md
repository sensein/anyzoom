# anyzoom

The goal of anyzoom is to train and disseminate a model that labels neuroanatomical structures in an image from any
sample and any imaging modality. Reaching any sample and any modality is the eventual aim; the current experiments
work toward it with the datasets at hand: light-sheet microscopy of cleared human tissue (DANDI:000108), ex vivo MRI
(DANDI:000243) and synchrotron HiP-CT (DANDI:001278, LINC).

The model sees what a viewer shows: a crop at one pyramid level, as a 2-D plane or a 3-D slab, with its per-axis voxel
size and level, and it is meant to label the structures that are visible at that scale. The pretrained encoder is
also the backbone for the segmentation model of [sensein/allineate#199](https://github.com/sensein/allineate/issues/199)
(builds on #13 and #14).

This repository holds the package and the ORCD (MIT Engaging) scripts for the pilot of the plan
[View-based neuroimaging transformer: pre-training plan and supporting reviews](docs/pretraining-plan.md)
(21 December 2026), which includes the model, literature and imaging reviews as appendices. The pilot tests whether
self-supervised pretraining on streamed multi-scale data, conditioned on voxel size and level, helps label structures
when annotations are scarce.

Status: the data path, model and trainer run end to end on CPU (one process and two-process DDP) against DANDI:000243,
000108 and 001278. Nothing has run on ORCD yet; GPU throughput, pool fill rate, the direct channel between jobs and
partition entitlements are still to be measured (Pilot 0 in the plan).

## Layout

```
src/anyzoom/
  config.py            dataclass defaults + YAML + key=value overrides; config hash for run identity
  storage.py           layout of ANYZOOM_ROOT on BCS scratch and the 2 TB budget
  cache/
    packstore.py       size-capped, append-only pack cache (few inodes, FIFO eviction, one writer, many readers)
    http.py            HTTP range requests with retries
    channel.py         authenticated direct channel to the transfer-node job (HMAC-signed HTTP, optional TLS)
    queue.py           file-based request queue between compute jobs and the transfer-node job (fallback)
    fetcher.py         mirror -> cache -> network, in writer / client / direct mode
    zarrstore.py       read-only Zarr v2/v3 store over HTTP that reads through the fetcher (sharded v3 included)
  heldout.py           held-out donors, slabs and specimens (configs/heldout.yaml), enforced in filler and loader
  validation.py        tissue on which runs are compared (configs/validation.yaml), and the choice of the fixed crops
  sources/
    dandi.py           asset listings from the public DANDI bucket; ORCD mirror paths
    mirror.py          checks whether the ORCD mirror holds a current copy of each asset
    ngff.py            OME-NGFF 0.4-0.6 multiscales -> per-level voxel size in um
  pool/
    fill.py            block sampling (dataset ** 0.5, one template per geometry and orientation, log-uniform level,
                       85 % of blocks in tissue) and the filler
    tissue.py          tissue masks from a coarse level, cached in ANYZOOM_ROOT/masks
    pins.py            pinned shard lists for runs that are to be compared
    shards.py          tar shards of compressed blocks, sealed at pack_bytes, evicted oldest first
  segment.py           labels of a whole volume as an OME-Zarr label image
  release.py           license check of finished runs and model cards
  fetchd.py            the transfer-node job: cache owner, request server, optional pool filler
  data/                crops from the pool (planes, slabs, cubes; continuous zoom), display-like augmentation, distortions
  model/               3-D ViT with RoPE in micrometres and adaptive-layer-norm conditioning; MAE with tube masking
  train/loop.py        restart-safe pretraining (single GPU or DDP)
configs/               pilot.yaml (sources, budget), heldout.yaml, validation.yaml, pilot1_vits_mae.yaml, pilot1_vits_mae_stable.yaml,
                       pilot2_vitb_mae.yaml, smoke.yaml
slurm/                 setup_env, mirror_check, dtn_fetchd, fill, channel_check, train, train_multi, finetune, segment
scripts/orcd.sh        login-node driver: env | mirror | fetch | status | train | stop
records/               one file per experiment, result, decision and tip, and the credits; the website is made from them
scripts/site/build.py  the website of records/ as plain HTML
snapshot-bank/          views of DANDI:000108 at seven zoom levels: lists, split, and a small sample; src/anyzoom/checks/ runs models on them
docs/pretraining-plan.md  the complete plan with Appendices A to C and the staged-plan figure
docs/labeling-agent.md        how an agent labels any crop: what to think of first, the tools, and where they fail
docs/structure-visibility.md  which structures are visible at which voxel size and window, and which labels can be trained on
```

## Data path on ORCD

```
DANDI S3 / other HTTPS ──range requests──> dtn_fetchd (mit_data_transfer)
                                              │ owns ANYZOOM_ROOT/cache   (cap 300 GB)
                                              │ fills ANYZOOM_ROOT/pool   (cap 1.5 TB)
compute jobs ──signed HTTP(S) to host:port──>│  (endpoint in ANYZOOM_ROOT/fetchd/endpoint.json)
            └──fallback: queue/pending/*.json>│
trainers (GPU partitions) read pool shards only
```

* **One job on the data transfer node owns the network and the cache.** `slurm/dtn_fetchd.sbatch` runs
  `anyzoom fetchd --fill` on `mit_data_transfer`. ORCD lets jobs submit jobs, so trainers and extra fillers submit it
  themselves (`anyzoom ensure-fetchd`) when no daemon is running or queued; `ANYZOOM_AUTOSTART=0` turns that off. It reads OME-Zarr stores with HTTP range requests, keeps every
  response in the pack cache, and writes sampled blocks into the pool. Absent Zarr chunks are remembered, so empty
  regions cost one request.
* **Other jobs reach it over an authenticated channel.** The daemon listens on its node's cluster address (the
  address its hostname resolves to, not 0.0.0.0) and publishes host and port in `fetchd/endpoint.json`. At each start
  it writes a new 256-bit secret to `fetchd/token` (mode 0600 in a 0700 directory, so only your account can read it).
  The secret never crosses the network: every request carries a timestamp, a nonce and an HMAC-SHA256 of the method,
  path, timestamp, nonce and body, and the daemon refuses a wrong MAC, a clock skew over 60 s or a reused nonce.
  Every reply is signed over the request's nonce and the body, so a client detects tampering. The daemon fetches only
  `https://` URLs (`sources.channel_allowed_prefixes`), so the secret cannot turn it into a proxy to internal
  addresses. The data are public archive objects and travel unencrypted by default; set `sources.channel_tls_cert`
  and `sources.channel_tls_key` for HTTPS, with clients pinned to that certificate.
* **The file queue is the fallback.** When the channel cannot be reached (a firewall between partitions, a daemon
  restarting on another node), a client writes a request file to `queue/pending/`; the daemon claims it, fetches every
  (URL, byte range) into the cache and replies with where each object landed. The client retries the channel after a
  minute, and after `client_timeout_s` it can fetch directly (`client_fallback_direct`). Extra fillers
  (`slurm/fill.sbatch`) use client mode, so only the daemon talks to the network.
* **Check it on ORCD before relying on it.** `slurm/channel_check.sbatch` runs `anyzoom channel-check` on a compute
  partition and reports whether the daemon is reachable and authenticates from there. This has not been tested on
  ORCD yet: whether `mit_data_transfer` nodes accept connections from compute nodes, and on which interface, is
  unverified. If they do not, everything still works through the queue. An SSH tunnel from the
  compute node to the transfer node (`ssh -N -L`) is another route, but it needs a key on the cluster and is not set
  up by these scripts.
* **Reads cover whole chunks.** A plane or slab block is thinner than a chunk, so one read gives up to four planes or
  two slabs. Blocks are stored with Blosc (zstd, bit shuffle), which decodes in about 7 ms per block. `metrics.jsonl`
  reports how many crops each block has served (`reuse_mean`, `reuse_p95`).
* **Inodes.** Responses go into 512 MiB pack files with one index each, and blocks into 512 MiB tar shards, so 2 TB is
  under 10,000 files and the 1 M inode cap on scratch is not reached.
* **Restarts.** The daemon requeues itself before the time limit; claimed requests of a dead daemon return to the
  queue; an unsealed pack or shard is discarded and the filler resumes the same block sequence.

### The 2 TB limit

`storage.max_bytes: 2TB` covers everything under `ANYZOOM_ROOT`. It is split into fixed caps, checked when a config
loads: `cache_bytes` 300 GB + `pool_bytes` 1.5 TB + `runs_reserve_bytes` 200 GB. The cache and the pool each evict
their oldest packs or shards before a write would pass their cap; several fillers share the pool cap equally. The
trainer checks checkpoints, logs and tissue masks against the reserve and keeps only the newest checkpoint if they pass it.
`anyzoom storage` (or `scripts/orcd.sh status`) reports usage, and the transfer-node job refuses to start when the root
is over budget. All caps are configurable.

### The ORCD DANDI mirror

DANDI Compute keeps a mirror of the DANDI bucket under `/orcd/data/dandi` (dandi-compute-core `docs/backup.md`,
commit `ca09306`, 18 December 2026; status on the `backup-status` branch of `dandi-compute/dandi-compute-global-logs`,
updated 21 December 2026):

* **Blobs are current.** They are copied nightly to `/orcd/data/dandi/{001,002}/s3dandiarchive/blobs/` and verified by
  checksum (every head checked on 20 or 21 December).
* **Zarr copies stopped in May 2026.** The Zarr backup line in the crontab is commented out, and the dashboard lists no
  Zarr content. All pilot sources (DANDI:000108, 000243, 001278 HiP-CT) are Zarr, so the mirror cannot be relied on
  for them.

`anyzoom mirror-check` (`slurm/mirror_check.sbatch`) compares each selected asset with the bucket: Zarr metadata must
be identical and a random sample of objects must be present at the same size; blobs must match in size. With
`sources.use_mirror: auto`, assets found current are read from the mirror and the rest through the fetch cache. The
check reads the live `partitions.json` on the cluster when it exists, and a copy otherwise.

## Data and weight licenses

The trained weights are meant for broad reuse, so training uses only data without non-commercial (NC) or
no-derivatives (ND) terms: data under such terms would bind the weights to the same terms. The rule is enforced in
code. `sources.allowed_licenses` (default CC-BY-4.0, CC0-1.0, PDDL-1.0) is checked against the license each
dandiset declares in its own metadata; a dataset outside it stops the filler, and a source given by URL must state
its license in the config. Every pool block records its source's license, and the trainer skips any block whose
license is not allowed and records the rule in `run.json`.

The pilot sources were checked on 21 December 2026 against their dandiset metadata: DANDI:000108, 000243 and 001278
are all CC-BY-4.0. SELMA3D 2024 (CC BY-NC) is not used.

The same rule applies to pretrained weights: nothing is initialised from, or distilled from, a checkpoint with NC or
ND terms. No pretrained weights are used at present. The OpenMind checkpoints (CC-BY-4.0) are planned only as an
initialisation ablation; share-alike checkpoints such as nnFoundation (CC-BY-SA-4.0) would require the derived
weights to carry the same license and are not planned.

Before weights are released, `anyzoom licenses <run> <results of finetune> --out licenses.json` lists the licenses of all data,
labels, and weights that went into them, from the records of the runs. It ends with exit code 1 if one is not free of
non-commercial, no-derivatives, and share-alike terms or not stated. `anyzoom card <run> --results <directory> --out MODEL_CARD.md`
writes the model card: training data with citations, held-out specimens, results with intervals, and limits. It refuses a run that
fails the license check, and results of another encoder.

## Slabs

An acquisition of DANDI:000108 images a slab as up to 13 overlapping strips, one asset each. With `stitch: slab` in the
dataset entry (set in `configs/pilot.yaml`), strips that differ only in `_chunk-<n>` are read as one volume
(`src/anyzoom/sources/slab.py`, ported from allineate's `StreamedSlab`): strips are placed by their translations, repeated
strips are dropped, and brightness is adjusted and blended in the overlaps. Faults of the metadata are corrected: positions in the
wrong unit (35 acquisitions), a strip with a voxel size of 1 um (6), and strips without the depth of the slab (10)
([example](docs/figures/slab-stitching.jpg)). The 4,236 strips form 541 slabs, 476 of them eligible for pretraining. Each
block records the overlaps it contains (`seams_y`) and how many strips of its slab could not be read.

Some tissue was expanded before imaging, so its voxels are smaller in the original tissue than the source states. `tissue_scale` in a
dataset entry gives the factor before a fill. For blocks that are already in the pool, `anyzoom pin --tissue-scale 'PATTERN=2.1'`
writes the factor into the shard list, and the loader divides the voxel sizes. In training, the size of such crops varies by 10 %,
because the factor is known only approximately.

## Held-out tissue

`configs/heldout.yaml` lists the donors, slabs and specimens that never enter pretraining. Only the four
development donors in it are used to choose settings.
It applies to every config and cannot be switched off. The filler removes matching assets and logs how many, the
trainer skips any pool block that matches, and `run.json` records the file's SHA-256. At present it holds out donor
SChmi53, slab 156 of MITU01 and the two slabs that touch it (DANDI:000108), specimens Hb1 and Ha1 (DANDI:001278), I46
(DANDI:000722), and sixteen donors of DANDI:000026.

## Validation

`configs/validation.yaml` sets tissue of the training donors aside: eight slabs of DANDI:000108 with all their stains, about 5 %
of its data, and parts of the MRI and HiP-CT scans. No run trains on these blocks. `anyzoom pin` chooses 2,000 crops from them, as
equal in number as possible for each combination of dataset, geometry and level, and writes them into the shard list. A run on the
list scores them at the start, every `train.val_every` samples (500,000), and at the end, and writes the mean losses, over all crops
and for each dataset, level and geometry, to `validation.jsonl`.

The crops are shown without augmentation, and with the same masks each time, at mask ratios 0.5 and 0.75 for every model. The
losses of runs with different mask ratios, geometries or conditioning can therefore be compared, the latter for each geometry.
Runs with different `data.normalization` predict different targets and need another comparison, such as a linear probe. Each of
the MRI and HiP-CT sets comes from one specimen, so their coarse levels are trained on and not scored.

A list can bring regions of its own, which then hold in place of that file, so older lists keep their blocks. `pilot-v2` is made from
the shards of `pilot-v1` with [`configs/pins/pilot-v2.yaml`](configs/pins/pilot-v2.yaml):

```bash
"$PY" -m anyzoom.cli pin -c configs/pilot.yaml --name pilot-v2 --spec configs/pins/pilot-v2.yaml
```

It leaves out slabs 90 to 107 of MITU01, whose loss is reported apart, a gap of five slabs on both sides, and ten stores with impossible
positions. The validation parts of the MRI and HiP-CT scans are set to 0 (no data) in every block and context that reaches into them,
so they are scored at coarse levels too. The loss skips patches without data.

With `data.sampling: tissue` the blocks of a list are not used equally often, but by the tissue that they do not share with other blocks
(`data/sampling.py`), balanced over the octaves of voxel size of each dataset; `data.shares` also sets the shares of the datasets.
`anyzoom sampling -c CONFIG` prints the crops and the views of distinct tissue for a config, next to those of the default.

The same three breakdowns of the training loss are in `metrics.jsonl` (`loss_by_dataset`, `loss_by_level`, `loss_by_geometry`), each
as the mean and the number of samples since the last line.

`anyzoom compare RUN_DIR ...` prints score R of each run, its part for each dataset, the loss in the held-out region beside that of
the validation crops, and the stop rules that apply. With `--reference RUNS --setting RUNS --noise RUNS` it also says whether the
setting replaces the reference by the rule in `docs/pilot-analysis.md`. Runs are paired by their seeds. It refuses runs that have
not finished, that have other seeds than the plan, or that differ in the data, the length or the loss, and it gives no verdict when
a stop rule applies.

`anyzoom report RUN_DIR --out docs/runs/NAME` (extra `figures`) copies the records of a run without paths, host names, and job ids,
and draws two figures: the losses, and validation crops with the hidden patches as the newest checkpoint predicts them. It needs the
shards of the list, but no GPU, and it can be used while the run goes on.

`anyzoom overfit RUN_DIR` shows whether a run learns its blocks by heart: it scores the newest checkpoint on 2,000 crops of blocks
that the run trains on, without augmentation, against the validation crops. The training loss in the log cannot show this, because
it is measured on augmented crops. The run can go on meanwhile.

At the end, `anyzoom transfer` scores finished runs on tissue that no run has seen: the donor SChmi53 (light-sheet) and the specimen
Hb1 (HiP-CT). The blocks are read once, on a node with network access, and kept under `runs/transfer`, apart from the pool:

```bash
"$PY" -m anyzoom.cli transfer-draw -c configs/pilot.yaml -c configs/transfer.yaml     # 1,500 blocks, about 8 GB, 1,000 crops
"$PY" -m anyzoom.cli transfer <run> [<run> ...]                                       # writes <run>/transfer.json
```

The loss is compared with that of the validation crops at equal modality, geometry, and voxel size (to a factor of two), because
the loss depends on all three. The result is reported and is not used to choose settings
([docs/pilot-analysis.md](docs/pilot-analysis.md)).

## Snapshot bank and checks

`snapshot-bank/v1/` lists 3,234 views of DANDI:000108 at seven zoom levels, with their split into training and held-out tissue and a
small public sample ([README](snapshot-bank/v1/README.md)). `scripts/snapshots/snapshot_bank.sh` builds the images again.
`anyzoom.checks` runs a model on these views, or on synthetic ones, and measures what needs no labels: agreement between
neighboring levels, stability when the brightness changes, and behavior on empty views ([docs/checks.md](docs/checks.md)). With
labels from people it also measures accuracy. It needs a checkout of this repository.

```bash
uv run --extra structures python -m anyzoom.checks run --model builtin:otsu-tissue --public-sample --out OUT
```

## Batches

`data.batching` sets how crops are combined:

- `fixed` (default): each batch holds one geometry with its `crop` and `patch`.
- `packed`: each batch holds planes, slabs and cubes. Every sample has its own crop size between `low` and `high` of its
  geometry, with at most `data.max_tokens` tokens. The patch follows from the voxel size, so that a token is as close to
  isotropic in micrometres as sides of 1, 2, 4 and 8 voxels allow. It needs `model.patch_embed=shared`: one kernel of 8 x 8 x
  8 voxels serves every patch shape. Attention stays within a sample, and each sample has the same weight in the loss.
  Levels smaller than the smallest crop are used down to half its size, with padding that is neither shown nor scored.

```bash
scripts/orcd.sh train configs/pilot1_vits_mae.yaml data.batching=packed model.patch_embed=shared
```

`model.attention` chooses between two ways to run samples of different length, `groups` and `mask`. They give the same result;
`anyzoom bench model` shows which one is faster on a GPU.

## Even light

In the slabs of DANDI 000108 the light varies along each strip and with depth. sensein/allineate has measured this, and its viewer
shows the slabs corrected. `anyzoom light-table` collects those corrections for the slabs of a pinned list, and with
`data.even_light: <file>` the loader applies them to blocks and validation crops, so the pool stays as it is
([light.py](src/anyzoom/sources/light.py)). Blocks without a correction are used as stored; `run.json` and
the log count them. The file belongs to its list: a run on another list stops.

* The joints between strips stay as they are in the pool: blurred, and shifted by the offset between the strips.
* The validation crops are corrected too, so the validation losses of runs with and without this option cannot be compared.
* The segment and transfer tests still see light-sheet images as stored.

```bash
anyzoom light-table -c configs/pilot.yaml --pin pool/pins/a.json --corrections allineate/datasets/000108/illumination \
  --source sensein/allineate@<commit> --out even-light.npz
```

With `numba` installed (extra `train`), the loader cuts, resamples, and corrects crops with compiled code
([fast.py](src/anyzoom/data/fast.py)). Without it, it uses torch, and so it always does for blocks that are not uint16. The two
differ in the rounding of a crop, so runs that are compared with each other should use the same one. `data.loader_code=compiled`
stops a run that finds no numba, and `data.loader_code=torch` leaves the compiled code out. `run.json` records which one was used,
and a run that restarts with the other one stops.

The loader sends crops in half precision, which has steps of 16 counts near 28,000, the usual value in HiP-CT. The contrast of such a
crop can be about 100 counts. With `data.crop_offset=true` the loader subtracts the median of a crop first if it is above 2048, and
the trainer adds it again, so that most voxels keep their exact value. It is off by default, so that older runs repeat, and it is
part of the config's hash, so a run cannot change it on a restart. It also applies to the validation crops: scores of HiP-CT with and
without it cannot be compared.

## Voxel heights

Many light-sheet files of DANDI 000108 state a wrong voxel height (y), by -7 % to +12 %, and with it a wrong depth (z). With `data.voxel_heights: measured`
the loader uses the height in [configs/voxel_heights.tsv](configs/voxel_heights.tsv), found by comparing the slabs with their
photos, both for the crop and for the conditioning. The value of the file stays in the block's record as `voxel_um_stated`.
`measured+inferred` adds [configs/voxel_heights_inferred.tsv](configs/voxel_heights_inferred.tsv) for MITU01h3, which has no photos:
the ratio between its stains is measured, the absolute height is inferred from MITU01, and for IBA1, SST and NPY it is an assumption.
Another table can be given as a path. `run.json` and the log give the table and how many training blocks and validation crops it
changes, with inferred and assumed heights counted apart. The default is off, so that older runs repeat.

* The heights are nominal, sure to about 2 %; the microscope settings decide. The ratio between the stains is known better. For NN
  and LEC, 3.456 um came from an earlier fit to the same photos, so the later check against them is not independent.
* Depth (z) changes by the same factor, which keeps the relation z = y / 1.414 that the files state. Measured: the voxel of YO is
  smaller than that of NN by the same factor in z and y (z over y 1.003, 37 images), and equal in x. Not measured: the absolute z, and
  that z of NN and LEC changes from 2.564 to 2.444 um where y changes from 3.625 to 3.456 um.
* In YO from November 2021 on, x also shifts with depth, by about 0.07 voxel per voxel. A voxel size cannot repair that.
* The voxels of the pool don't change. Its strips were joined at the places and heights that the files state, and so were the tissue
  masks. In images with a wrong height, half of the joints are off by more than 0.15 mm and one in ten by more than 0.5 mm, with this
  option or without it. Only blocks inside one strip are right throughout.
* A pool that is filled anew should join the strips at corrected places. The list of corrected places (version 3.4 or later) has two sets: one
  for the stated heights and one for the proposed heights, which for YO differ by session. Places and heights must come from the same
  set. The table here is for blocks that were joined as stated.

## Intensity augmentation

`src/anyzoom/data/augment.py` changes each crop (on the GPU, with numbers that the loader draws) as an instrument and a
viewer would: noise that depends on the voxel size, a bias field, strip seams for light-sheet, a display window with gamma, and, for X-ray, CT and MRI, inversion and monotone
maps. Voxels without data stay 0 and take no part in the window. Noise and bias are limited by the contrast of the crop,
so that a scan with little contrast stays readable ([examples](docs/figures/augmentation.jpg)). With
`data.normalization: acquisition` the random window is replaced by the log intensity relative to the tissue of the slab
or scan, whose median and scale the filler stores with every block.

## Distortions of the tissue

People recognize tissue that is turned, squeezed, bent or torn. `-c configs/distort.yaml` makes such crops for training
([issue 124](https://github.com/sensein/anyzoom/issues/124)). It is off by default, and no run has used it yet.

* **Kinds:** turns and mirroring, stretch, squeeze, shear, bends, shifted strip joints, tears that close at both ends with the tissue
  beside them pushed aside, cracks with a moved piece, and torn edges. Each has its own probability. Sizes are in micrometers or
  ratios, so a large bend turns a fine crop and bends a coarse one. The file says which sizes were measured and which are assumed.
* **One interpolation.** The loader reads zoom and distortion in one step from the stored block, which is twice as large as the crop.
  Turned corners therefore hold tissue. Near zoom 2 the block has no room left, so such crops turn only by about multiples of 90
  degrees. If a distortion does not fit, the zoom is reduced by up to 15 %, then the strength.
* **Voxel size.** The model is told the mean voxel size of the distorted crop. `wrong_size_prob` is the exception: the tissue is
  squeezed and the model is not told, as with a wrong size in a file. This makes the size input less certain on purpose.
* **Strength of bends.** `bend_strength` is 1 for the measured size. Nothing folds over at any strength.
* **Labels.** `anyzoom finetune ... distort=configs/distort.yaml` gives image and labels the same distortion, labels by nearest
  neighbor. Nothing is mirrored if a class has a side. `distort.Field.inverse` finds the place of a voxel in the distorted crop.
* **Validation** crops are never distorted. `anyzoom distorted RUN ...` scores a second copy of them, distorted alike for every run.
* **Not there:** folds, because the pool has no sections, and runs with a context (`data.context_prob`), which are refused.

`scripts/orcd_tools/distort_sheet.py` draws training crops with every kind.

## Model

A plain 3-D ViT (Primus-style) with per-axis patch sizes (1x8x8 planes, 4x8x8 slabs, 8x8x8 cubes), rotary position
encoding on each token's physical centre in micrometres (wavelengths 16 um to 410 mm, for voxels of 0.34 um to
1.6 mm), and adaptive layer norm driven by
per-axis log2 voxel size, level and an instrument embedding (dropped with probability 0.3). Pretraining is MAE with
tube masking for slabs and per-patch normalised targets. `model.conditioning=false` is the ablation the zoom survey
asks for. Encoder sizes with conditioning: `vit_s` 23 M, `vit_b` 90 M, `vit_l` 312 M parameters; one modulation layer
is shared by all blocks (adaLN-single), so conditioning adds 3 to 6 %.

In a run of `vit_s` the output of this modulation layer grew from about 1 to 100 within a million samples, and the loss rose for
good ([issue 26](https://github.com/sensein/anyzoom/issues/26)). Four options are meant to prevent this. All are off by default,
and none has been shown to help yet. `configs/pilot1_vits_mae_stable.yaml` turns on the first three for the test.

| Option | Effect |
| --- | --- |
| `model.cond_norm=true` | the vector that enters the modulation layer gets a fixed length, about the one it has in a new model |
| `model.mod_limit=3` | shift, scale and gate `x` of every block become `3 tanh(x / 3)`: 0.5 stays 0.5, 1.5 becomes 1.39, 2.6 becomes 2.1, and 100 becomes 3 |
| `model.qk_norm=true` | queries and keys of every encoder head get an RMS norm with a learned scale |
| `train.clip_grad` | the largest gradient norm, 1 by default |

With `data.context_prob` above 0, a sample can hold a second crop with the same centre and voxels four times as large
(pyramid level L+2). Both crops form one sequence: positions are micrometres from the first voxel of the finer crop, a
learned vector marks the coarser one, and every token is modulated by the voxel size and level of its own crop. The number
of visible tokens is fixed, and its split between the two crops is drawn from a Dirichlet distribution
(`model.context_concentration`). The loss covers the masked patches of both. The encoder also runs without a second crop,
with the same weights. Only blocks with a stored context have one (`pool.context_share`, half of the reads), so
`data.context_prob=1` gives a context to about half of the samples.

An image can have several channels. `channels` of a dataset names those to use, for example `{0: BRN2, 1: POPO-1}`, and
an asset with more channels than one and no such choice stops the filler. Each channel becomes a group of tokens with an
embedding of what it shows, if `model.markers` lists that name, and is masked on its own; the features are the mean over the
channels. `marker` names the stain or map of single-channel images, also from their path. With one channel of unknown content
the model is the one described above. For diffusion MRI use scalar maps (mean b0, mean diffusion-weighted signal, FA): maps
of directions are refused, because they would have to turn with the axes of a crop. `tissue_scale` gives the size in the image
over that in the original tissue, for example after expansion. Voxel sizes are then those in the tissue, varied by 10 % in
training. `voxel_um` replaces wrong voxel sizes for some assets.

`configs/distill.yaml` adds self-distillation between pyramid levels, meant for the scale-up
(`src/anyzoom/model/distill.py`). A teacher, the moving average of the encoder, sees the coarse crop of a sample whole. The
student predicts the teacher's assignments to learned prototypes at hidden tokens of that crop (`distill.patch`, as in iBOT)
and, from the fine crop alone, for the mean of the teacher's tokens at the same place (`distill.pooled`). Tokens of two levels
are matched by position in micrometers, with a tolerance of two coarse voxels. The log has `teacher_entropy`,
`prototype_use` and `feature_rank` to detect collapse. With both weights at zero the model is the MAE. The teacher is saved as
`teacher.pt`.

`configs/student.yaml` trains a small encoder to have the features of a finished large one (`src/anyzoom/model/student.py`), for
use in a browser: `student.teacher=<run>/encoder.pt`. Both see the same whole crops, and the loss is 1 minus the cosine of their
features at four depths. The student has to have the modalities and markers of the teacher, and may be a ViT, the hierarchical
encoder, or a CNN. The run records what the teacher was trained on, because the license check and the model card need it.

`model.name: primus_m` selects a transformer with the block structure of Primus-M (`src/anyzoom/model/primus.py`, 157 M
parameters with conditioning). It can start from the OpenMind weights, which were trained on head and neck MRI:

* `configs/weights.yaml` lists the file with its commit, SHA-256, license and attribution. `model.init` names the entry and
  `model.init_file` the downloaded file. A different checksum, an unknown or missing tensor, or a license with non-commercial,
  no-derivatives or share-alike terms stops the run.
* Conditioning starts at zero, so the loaded network is unchanged at the first step. On a crop of 160 x 160 x 160 voxels its
  features differ from those of the published code by less than 1e-5.
* Positions. The checkpoint counts them in tokens of 8 x 8 x 8 voxels. Here a position in micrometers is divided by eight
  voxels of the crop, so tokens eight voxels apart are treated alike at every voxel size, as in the original. Physical size
  reaches the network through the conditioning only. The learned absolute embedding is stretched over the crop.
* Patch shapes. A patch with fewer than eight voxels along an axis is read as if each voxel were repeated, so its weights are
  sums over the 8 x 8 x 8 kernel.
* The kernel was trained on z-scored images. The mean and standard deviation of rendered crops are folded into it.

`configs/pilot2b_primusm_mae.yaml` trains it from random weights, and with `configs/pilot2c_openmind.yaml` on top from the
published ones. Every finished run writes `MODEL_CARD.md` next to `encoder.pt`, with the data, the licenses, and the
attribution of the weights that it started from.

`model.name: resenc_l` selects the convolutional control, a residual encoder U-Net in nnU-Net's ResEnc-L configuration
(102 M parameters, `src/anyzoom/model/resenc.py`, written from the published description). It pools an axis only while its
voxels are not much larger than those of the finest axis, takes voxel size, level and instrument by FiLM, and is
pretrained with the mask, target and loss of the ViT. Hidden voxels have no influence on its encoder.
`configs/pilot3_resencl_mae.yaml` trains it. It takes no context crop.

`model.name: hier` selects a hierarchical transformer of 9.8 M parameters (`src/anyzoom/model/hier.py`), small enough to
run in a browser without distillation. Five stages merge tokens by two; attention reads the crop on the grid of the last
stage, with rotary positions in micrometres; voxel size, level and instrument form a global token. It uses only operations
that ONNX has as standard, with 2-D convolutions. `model.rank_input` replaces intensities by their ranks in the crop, so
that the result does not depend on the display window. `configs/pilot3_hier_simmim.yaml` trains it.

## Labels

`configs/ontology.yaml` lists the structures, each with an UBERON or Cell Ontology identifier, a parent, and a size range
with its source. The size decides what a view can show of a structure (`Ontology.shown`): an outline if it is at least three
voxels across and fits in the view, a density if it is countable and smaller, and otherwise nothing.

`src/anyzoom/model/decoder.py` turns the feature maps of any encoder into labels. `QueryDecoder` has one learned query per
structure and reads voxel size and level; `LinearProbe` is one linear layer, which separates the quality of the encoder from
the capacity of the decoder. The probability of a structure is the product over the structure and those that contain it. In
the loss, each image counts only for the structures that its source annotates, unlabeled voxels are unknown, and a coarse
label (cortex) says nothing about the finer ones inside it (layers). `anyzoom.model.load_encoder(path)` loads a trained
encoder, and `encoder.features(group, taps)` returns its maps after chosen blocks or stages.

Not yet implemented from the plan: cross-level iBOT for the scale-up, OpenMind initialisation, and the evaluation
harness.

## Running on ORCD

Once per user (see the orcd-remote skill for ssh, uv and the allocation guard):

```bash
git clone git@github.com:sensein/anyzoom.git ~/anyzoom && cd ~/anyzoom
mkdir -p ~/.config/anyzoom
echo 'export ANYZOOM_ROOT=/orcd/scratch/bcs/<NNN>/$USER/anyzoom' > ~/.config/anyzoom/env.sh   # orcd_storage.py lists <NNN>
# if personal scratch is near its file limit, also set ANYZOOM_ENV and UV_CACHE_DIR to directories on group scratch
# (the environment is about 5.5 GB; it counts toward the 2 TB project limit, see docs/orcd-bringup.md)
mkdir -p ~/.orcd-jobs && cp <orcd-remote skill>/scripts/orcd_alloc_guard.py ~/.orcd-jobs/
scripts/orcd.sh env          # uv sync --locked --extra train on a compute node
```

Measured limits, partitions and test results from the first run: [docs/orcd-bringup.md](docs/orcd-bringup.md). The
transfer partition caps a job at 8 CPUs.

Pilot:

```bash
scripts/orcd.sh mirror       # which pilot assets the ORCD mirror holds current copies of
scripts/orcd.sh fetch        # transfer-node job: fetch cache + pool filler (training jobs also start it if needed)
scripts/orcd.sh status       # budget, pool, jobs
sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/channel_check.sbatch configs/pilot.yaml   # channel reachable from compute?
# plan placement first: orcd_submit.py --plan --gpus 1 --gpu-type l40s --cpus 16 --mem 96G --time 6:00:00
scripts/orcd.sh train configs/pilot1_vits_mae.yaml   # waits at most data.pool_wait_s (900 s) for data.min_pool_shards
#   (2,400 in configs/pilot.yaml), then exits with code 4: fill the pool first (or pin a shard list)
SBATCH_FLAGS="-p <owned partition> --gres=gpu:h100:1" scripts/orcd.sh train configs/pilot1_vits_mae.yaml model.conditioning=false
sbatch --gres=gpu:h100:4 -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/train_multi.sbatch configs/pilot.yaml configs/pilot2_vitb_mae.yaml
scripts/orcd.sh stop
```

Training reads only the pool, so GPU jobs never touch the network. Runs are in `$ANYZOOM_ROOT/runs/<name>-<hash>`
with `run.json`, `starts.jsonl`, `metrics.jsonl` (loss, samples/s, data-wait fraction, block reuse), `validation.jsonl`,
checkpoints and,
at the end, `encoder.pt`. Resubmitting a config resumes its run; a change to the model, data, run length or global
batch starts a new one.

The log also has the largest absolute shift, scale and gate over the samples of one pass and all blocks (`mod_shift`,
`mod_scale`, `mod_gate`, before `model.mod_limit`), the mean length of the conditioning vector (`cond_length`, before
`model.cond_norm`), and the gradient norms of the modulation layer, the conditioning, the patch embedding and the first block
(`grad_norm_ada`, `_cond`, `_embed`, `_block0`). When `grad_norm` stays above 10 times its median for three logged steps in a row
after warm-up, the log has a line that starts with `ALARM`, and `grad_alarm` is true for as long as that lasts. The run goes on.
`grad_norm_max` is the largest norm before clipping of all steps since the row before, not only of the step of the row.

A step whose gradient is not finite changes no weights: the optimizer and the teacher are left as they are, and the learning rate
and the data go on as if the step had been taken. Such steps are counted (`skipped` in the log and in `DONE.json`, and in the
table of `anyzoom compare`), and `skipped.jsonl` names the blocks of each batch. The run stops with `ABORTED.json` after 20 of them
in a row, or, from step 1,001 on, when they are more than 1 % of all steps so far.
`train.keep_every=1000000` keeps a checkpoint every million samples besides the last two, unless the storage reserve is full.

`train.samples` and `train.global_batch` count over all GPUs. The share per GPU follows from the GPU count, and larger
shares than `train.max_batch_per_gpu` are accumulated, so a preempted job can resume on one, two or four GPUs.

Runs that are to be compared need the same data. Pin a set of shards and train on that list:

```bash
"$PY" -m anyzoom.cli pin -c configs/pilot.yaml --name pilot-v1 --check   # writes pool/pins/pilot-v1.json
scripts/orcd.sh train configs/pilot1_vits_mae.yaml data.shard_list='${ANYZOOM_ROOT}/pool/pins/pilot-v1.json'
```

`anyzoom verify` reads random blocks of the pool again from their source and counts the ones that differ, for one filler with
`--filler 1`. Run it before pinning. It exits with 1 if a block differs, and names the shard and the region.

With a list, sample i depends on the seed and i only, so an interrupted run sees the same samples as an uninterrupted
one. The filler keeps pinned shards, which count toward the pool cap, and stops when they fill it. Without a list,
training reads what the pool holds at the time, and `run.json` says that the sampling is not reproducible.

A full pool replaces its oldest blocks only as fast as trainers use them: `storage.min_crops_per_block` crops per block
(default 64), counted over all runs without a pinned list. Until then the filler waits.

For half of the reads (`pool.context_share`) the filler also stores the surroundings of the blocks from a level with voxels
four times as large, for samples with a context crop. `anyzoom pool` gives their size as `context_bytes`.

`anyzoom export` writes the encoder of a finished run, or one with random weights, as ONNX graphs in 32 and 16 bits for a
browser, and checks them against PyTorch (`src/anyzoom/export.py`). `scripts/webgpu_timing/run.mjs` times them with ONNX
Runtime Web in headless Chromium and reports the time per tile and per view (results in
[docs/webgpu-timing.md](docs/webgpu-timing.md)):

```bash
uv sync --extra train --extra export
uv run anyzoom export -c configs/pilot.yaml -c configs/pilot1_vits_mae.yaml --out /tmp/vit_s   # or --encoder runs/.../encoder.pt
npm install --prefix /tmp/web onnxruntime-web@1.31.1 playwright && npx --prefix /tmp/web playwright install chromium
node scripts/webgpu_timing/run.mjs /tmp/vit_s --deps /tmp/web --out timing.json     # --node: WASM without a browser
```

Labeled sets for evaluation are listed in [docs/evaluation-sets.md](docs/evaluation-sets.md) and read by `anyzoom evalset`.
`anyzoom finetune` compares a pretrained encoder with the same architecture from random weights at several label fractions
([docs/label-efficiency.md](docs/label-efficiency.md)). `anyzoom incontext` measures how well frozen features carry labels from a few
example views to another acquisition, without training, and compares this with Segmento
([docs/incontext-evaluation.md](docs/incontext-evaluation.md)).

`anyzoom segment` labels a whole volume with a decoder that `anyzoom finetune --keep-weights` has trained:

```bash
"$PY" -m anyzoom.cli segment -c configs/pilot.yaml --encoder <run>/encoder.pt --decoder <directory>/NAME.pt \
    --source dandi:000108/<path without _chunk-n> --out labels.ome.zarr               # lists the levels; add --level N to run
```

The source is a DANDI asset, a slab of strips, or any OME-Zarr image. The result is an OME-Zarr label image at the place of the
source, with the class names, ontology terms, and the checksums of the weights in its metadata, so Neuroglancer shows it over the
image. Overlapping crops are averaged. A class gets an outline if the voxel size allows it or the decoder was scored on it at
about this voxel size; countable classes that are too small get a density per mm^3 under `density/`. `slurm/segment.sbatch`
spreads the blocks of a volume over an array of jobs. The output counts toward `storage.runs_reserve_bytes`; keep finished
volumes on other storage.

NIfTI images are sampled after `anyzoom convert` has written them as OME-Zarr under `$ANYZOOM_ROOT/converted` (extra
`nifti`). It takes the NIfTI assets that the datasets of a config select, and never a held-out one. Voxel sizes come from the
affine, axes are turned to z, y, x without resampling, and level 0 keeps the values of the file. The converted copies count
toward `storage.runs_reserve_bytes`. `--file scan.nii.gz --out scan.ome.zarr` converts a single file, with `--labels` for a
label map. The filler reports assets that it leaves out because of their type.

Benchmarks print one JSON object per case, with host, job id, CPU count and commit:

```bash
"$PY" -m anyzoom.cli bench fill -c configs/pilot.yaml                 # per dataset: cost per asset, blocks/s, time per stage
"$PY" -m anyzoom.cli bench loader -c configs/pilot.yaml               # crops/s for 1 to 32 workers; needs a filled pool
"$PY" -m anyzoom.cli bench loader -c configs/pilot.yaml --pinned --seconds 60 data.shard_list=<list>   # with reads from storage
"$PY" -m anyzoom.cli bench model -c configs/pilot.yaml                # samples/s and memory for vit_s, vit_b, vit_l
```

`bench fill` separates the one-time cost of an asset (metadata and tissue mask) from the steady rate. A new pool starts
slowly, because its first reads almost all go to assets without a mask.

## Records and website

<https://sensein.group/anyzoom/> shows what was run, what came out and what was decided. It is made from the files in `records/`,
which are the source. Records are added and not rewritten: a correction is a dated line in `notes`, or a new record that replaces
the old one (`status: replaced` and `replaced_by`). Failed and stopped runs are recorded too.

1. Before the run: add `records/experiments/<id>.yaml` with the question, the rule that will decide, and a link to where the rule
   is written. Copy the form of a file that is there.
2. After the run: `uv run anyzoom record RUN_DIR ... --id <id>` adds commit, config hash, data list with its SHA-256, seed,
   hardware type and encoder. It takes only fields that are named in the code, so host names, job ids and paths stay out.
   `--numbers` prints the last validation of each run.
3. Add `records/results/<id>.yaml` with the numbers and their limits, and `records/decisions/<id>.yaml` for what followed.
4. `uv run anyzoom record` checks all records; CI does the same. `uv run python scripts/site/build.py --out _site` builds the site.

## Local use

```bash
uv sync --extra train --group dev
uv run pytest                                # ANYZOOM_NETWORK_TESTS=1 also reads DANDI:000243
ANYZOOM_ROOT=/tmp/az uv run anyzoom fill -c configs/smoke.yaml --max-blocks 40
ANYZOOM_ROOT=/tmp/az uv run anyzoom train -c configs/smoke.yaml
```

The training scripts follow allineate's preemption-safe templates (`train/slurm/`, Apache-2.0).

## License

Code: Apache-2.0. Data: the DANDI and LINC sources in `configs/pilot.yaml` are CC-BY-4.0 (see Data and weight
licenses).
