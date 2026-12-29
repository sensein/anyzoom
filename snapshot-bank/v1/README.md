# Snapshot bank v1

> This page comes from sensein/allineate, where this work was done until December 2026. Issue numbers without a repository are
> numbers of sensein/allineate, and so are paths that are not found here.

A fixed, versioned set of multi-zoom views from DANDI 000108 (light-sheet imaging of the human brain), built by
`scripts/snapshots/snapshot_bank.py` and the library in `src/anyzoom/checks/snapshot.py` (issue #8). It exists so that candidate models can be
compared on the same real variation in stain, subject, scale and tissue type.

## What is in it

- **3234 views** from 36 acquisitions. A *view centre* is a point chosen in one tissue stratum. Each of the 462 centres is
  cropped at pyramid levels 0-6, giving a zoom stack: a 16 x 128 x 128 voxel window (z, y, x) of log(I+1), stored as float16,
  with every level centred on the same physical point.
- **Voxel sizes:** z and x run from 2.4-2.6 um (level 0) to about 164 um (level 6), and y from 3.5-3.6 um to 232 um. The
  15x subject U01hm15x starts at 0.34 um (z, x) and 0.48 um (y).
- **Strata:** every stain x level x tissue combination that was sampled (15 stains x 7 levels x 7 tissue types = 735
  strata) has at least one view. YO, NN and LEC have 14 views per stratum: 12 train, 1 held-out subject, 1 held-out slab.
  The 12 minor stains (ABETA, CD31, CR, GFAP, IBA1, MBP, NPY, PTAU, PV, SMI, SMI312, SST) have **only 2 views per
  stratum, each from a single acquisition**. That covers the stratum, but it is too thin for per-stain conclusions.
  `counts.csv` has every number.
- **Tissue types:** cortex, white_matter, edge, sulci, vessels, empty and seam (strip seams). These are **heuristic labels
  on a ~100 um grid, not annotations**: an Otsu tissue mask, morphological closing for sulci, distance to the exterior for
  edge and empty, an Otsu split of interior intensity for cortex versus white matter, top-hat energy for vessels, and strip
  ends inside strip overlaps for seams. See `tissue_masks` in `src/anyzoom/checks/snapshot.py`. Review them in the contact sheet
  before relying on them.
- **Do not rely on `cortex` and `white_matter`** (issue #80). The bank calls the brighter tissue cortex. Against the MRI of
  the same brain that is partly right in some images, swapped in others, and close to chance in more than half
  ([SLAB-RULES.md](../../docs/snapshot-tissue-types.md)). Results grouped by these two types need the same warning.
- **Proportions are stratified by design, not population prevalence.** The bank has equal numbers per stratum. In the
  sampled acquisitions, the share of label-level voxels with data in each mask is:

  | mask | share | mask | share |
  |---|---|---|---|
  | empty | 0.554 | edge | 0.049 |
  | cortex | 0.155 | sulci | 0.033 |
  | white_matter | 0.113 | vessels | 0.032 |
  | seam | 0.027 | | |

  The masks overlap (vessels and seam lie inside tissue), so the shares do not add up to 1. They are in
  `summary.json` (`natural_prevalence`).
- **Data gaps:**
  - Some DANDI levels have a `.zarray` but no chunks, and zarr fills those with zeros. Views with no stored chunks, or
    almost no data, are dropped and listed in each part's `dropped_views` (none in this build).
  - Views with some chunks missing are kept. They are marked by `chunks_missing > 0` in the manifest (64 views).
  - Levels missing per strip are listed in `summary.json` (`levels_missing`).
  - MITU01 LEC sample 100, strip 11, has a z translation about 200 mm off from the other strips. It is dropped
    (`strips_misplaced`).

## Splits (reserved before sampling; `splits.json` covers all 541 acquisitions)

- **Donors are not DANDI subjects.** MITU01h3 shares MITU01's slab coordinates, and U01hm15x re-images mEhm samples. The
  splits group them into donors MITU01, mEhm and SChmi53 (the `donor` column). "Train spans 2-4 subjects" therefore
  means 1-2 donors: NN and LEC train data come from donor MITU01 only, and YO from MITU01 and mEhm.
- **heldout_subject:** donor SChmi53, every acquisition.
- **heldout_slab:** MITU01 slab 156 (pinned in `config.json`), every stain and session, matched by donor and slab number.
- **excluded_adjacent:** MITU01 slabs 155 and 157 are physically adjacent to the held-out slab. They are kept out of both
  train and evaluation.
- **For training code:** use `anyzoom.checks.snapshot.load_split()` and `assert_train_only(rows)`. Rows that are missing from
  the split file are classified by donor and slab number and are never defaulted to train.

## Files

| file | content |
|---|---|
| `manifest.csv.gz` | one row per view: subject, donor, stain, sample, acquisition, strip, level, voxel size, origin, box, tissue and flags, intensity stats, chunk presence, thumbnail and shard paths |
| `counts.csv` | views per stain x level x tissue (all splits and train only) |
| `splits.json`, `config.json` | split assignment and the full sampling config (seed 20261215) |
| `summary.json` | totals, gaps, natural prevalence, and provenance (git commit and time) |
| `public-sample.npz` | 147 uint8 middle planes, one per main stain x tissue x level, plus their manifest rows (`__manifest__`) |
| `contact-sheet-sample.html` | self-contained contact sheet of the public sample |
| `SHA256SUMS` | checksums of these files and of every shard |

The shards, thumbnails, full contact sheet and per-shard provenance (command, host, Slurm ids, con-duct logs) stay on
ORCD scratch under `$ANYZOOM_WORK/snapshot-bank/v1/`.

## Use-case manifests (`cases/`, issue #155)

`cases/<case>.csv.gz` holds one row per view and variant for the four data geometries of
[docs/checks-use-cases.md](../../docs/checks-use-cases.md): which planes are kept, which box is missing, the plane
spacing, the gap fraction and the field of view. They are recipes on the shards, not images. `cases/summary.json`
has the counts and parameter ranges. Rebuild with `python -m anyzoom.checks.cases build` (deterministic; a test compares the
committed files with a rebuild). Splits are those of `splits.json`.

## Regenerate

`ANYZOOM_WORK=/your/scratch/anyzoom-work bash scripts/snapshots/snapshot_bank.sh` runs three steps:

1. Plan the bank. This needs no network.
2. Run a Slurm array with one restart-safe shard per acquisition. Chunks stream from DANDI S3; whole zarrs are never
   downloaded.
3. Assemble the bank into this directory.

Shards are reused only for the same acquisition key and plan hash. The plan hash covers the config and the list of images (`assets.json.gz`).

## Data source and licence

The image data come from DANDI:000108, "Light sheet imaging of the human brain", by Kamentsky L, Marx S, Park J,
Su-Arcaro C, Moukheiber M, Zhao V, et al. (2023), DANDI archive, <https://dandiarchive.org/dandiset/000108>. The data are
licensed CC-BY-4.0. `public-sample.npz`, `contact-sheet-sample.html` and the shards are derived from that data
(cropped, log-transformed and contrast-stretched), and are shared under CC-BY-4.0 with this attribution.
