# Modeling use cases by data geometry (issue #155)

> This page comes from sensein/allineate, where this work was done until December 2026. Issue numbers without a repository are
> numbers of sensein/allineate, and so are paths that are not found here.

Part of the modeling plan (#160). Data brought into annotation does not have one geometry. It comes as 3-D volumes
(with or without gaps), as stacks of 2-D sections far apart compared with their in-plane resolution, or as a single
plane. Models are tuned per case, and every modeling issue (#156, #157, #158, and the existing #12, #13, #14, #17)
reports on the benchmark of each case it claims.

This note defines the cases, the benchmark built for each from the snapshot bank (#8), which existing models and
pseudo-labels apply, what known truth exists, and the evaluation rules. Code: `src/anyzoom/checks/cases.py` (case recipes and
manifests), the `data.case` setting of `src/anyzoom/checks/bank.py`,
`src/anyzoom/checks/protocol.py` (evaluation rules) and `src/anyzoom/checks/cases_bench.py` (the benchmark run).

## The cases

Axes follow the bank: (z, y, x), with z the plane axis. "In-plane" is (y, x). Voxel sizes are in micrometers.

| case | what it represents | in-plane voxel | plane spacing | gap fraction | field of view (in-plane / z) |
|---|---|---|---|---|---|
| `vol3d` | 3-D volume, no gaps: a light-sheet slab, an MRI or micro-CT volume | 0.34-164 (x), 0.48-232 (y) | = z voxel (0.34-164) | 0 | 43 um - 30 mm / 5 um - 2.6 mm (16 planes) |
| `vol3d_gaps` | 3-D volume with small gaps: missing zarr chunks, a few dropped or damaged planes, stitching holes | as `vol3d` | = z voxel | about 0.01-0.12 simulated (1-2 non-adjacent planes, or one box of 4-8 planes x 32-64 x 32-64 voxels); real missing chunks as recorded | as `vol3d` |
| `stack2d_gaps` | 2-D stack with gaps: every *n*th plane, a sparse section series | as `vol3d` | 2, 4 or 8 x z voxel (variants `s2`, `s4`, `s8`) | 0.50, 0.75, 0.875 | 43 um - 30 mm / up to 2.6 mm |
| `plane2d` | a single 2-D plane: one section, or a view of one plane | as `vol3d` | none | all but one plane | 43 um - 30 mm / one plane |

Exact ranges per case, from the manifests, are in `snapshot-bank/v1/cases/summary.json` and in
[Benchmark sizes](#benchmark-sizes).

**Limits of the bank as a source.** Bank views are 16 planes deep, so a simulated stack cannot be sparser than every 8th
plane (2 planes per view), and its plane spacing is at most 8 times the z voxel. Real section series are sparser: a
histology series with 1 um pixels and 50-500 um between sections has a spacing ratio of 50-500. Benchmarks for that
range need taller boxes streamed from DANDI (a `ZarrPatches`-style sampler with the same case recipes, still donor-
and slab-held-out) or other datasets (below). The z axis is also the only plane axis; sections cut along y or x are
not simulated.

### Cases from other datasets (issue #162)

The datasets of #162 add geometries the light-sheet bank does not have. They are listed here so the benchmark can grow
into them; no manifest is built for them in this change.

| case | what it represents | dataset | voxel size and geometry | known truth | licence |
|---|---|---|---|---|---|
| `mri3d_iso` | isotropic 3-D MRI, ex vivo or in vivo | DANDI:000243 (ex vivo human brainstem, 7 T, T2w GRE) | 50 um isotropic; OME-Zarr (zarr v3, NGFF 0.6 `sequence` transforms) pyramid of 6 levels (50 um to about 1.6 mm), plus the NIfTI | MNI-space ROIs of four subcortical auditory nuclei (medial geniculate body, inferior colliculus, superior olivary complex, cochlear nucleus) from this specimen's MRI, from BigBrain histology and from in vivo 7 T fMRI, in the paper's repository; they need registration back to the specimen. Labels in the specimen's own space: not found public | data CC-BY-4.0 (DANDI); atlas repository BSD-3-Clause; the BigBrain-derived ROI follows BigBrain's terms (research use, no commercial use without consent) |
| `mri3d_iso` (macaque, cross-species) | multimodal macaque template | DANDI:001372 (LINC macaque), the gallery's template page | MRI 0.25 mm and blockface 0.15 mm, aligned to NMT v2 | template segmentations (to be checked when #162 inventories it) | CC-BY-4.0 |
| `multires3d` | the same structure at several fields of view: HiP-CT overview and zooms, micro-CT punches | DANDI:001278 (LINC human), the gallery's MRI-X-ray page | HiP-CT whole hemisphere at 20.07, 4.257 and 2.201 um; a chunk at 10.07 and 0.857 um; micro-CT punches at 8.99, 3.69, 2.14 and 0.369 um; registered by affine transforms in the gallery's Neuroglancer state | an MRI-derived whole-hemisphere segmentation (NIfTI) at 120 um; cerebellum annotations named in #162 not located yet | CC-BY-4.0 |
| `multimodal3d` | registered stacks of different modalities: MRI, dMRI, HiP-CT, micro-CT, blockface | DANDI:001278, 001372 | T2*-weighted MRI 120 um, dMRI 400 um (colour FA, tractography as precomputed annotations), HiP-CT and micro-CT as above | tractography and the Pathway Atlas bundles (Maffei et al., bioRxiv 2026; data "coming soon" on the gallery) | CC-BY-4.0 |
| `vol3d` (other light-sheet) | light-sheet of cleared brain, other labs | SELMA3D 2024 (BioImage Archive S-BIAD1196 annotated, S-BIAD1197 unannotated) and SELMA3D 2026 (adds LINC macaque and human light-sheet; S-BIAD2106, S-BIAD2110) | patches of whole mouse and human brain light-sheet | annotated patches of nuclei, c-Fos+ cells, vessels and amyloid plaques (2024) | CC BY 4.0 (S-BIAD1196, S-BIAD1197); 2026 sets not checked |

What a manifest for one of these would need: the asset (DANDI path and zarr URL, with the dandiset version pinned),
the pyramid level, a box per view in voxels and its physical origin, the voxel size and axis order (MRI volumes are
in RAS or LPS physical space, not z-y-x light-sheet order), the split (a whole specimen is one donor, so a dataset with
one specimen can only be an external test set, never split), the label asset and its registration to the image when
truth exists, and the licence and citation per row. The loader needs OME-Zarr 0.6 metadata (`anyzoom.checks.stream` reads
the transforms of 0.4 only, #242) and NIfTI for the label volumes.

## Benchmark sizes

Each case is a manifest (`snapshot-bank/v1/cases/<case>.csv.gz`, one row per view and variant) built by
`python -m anyzoom.checks.cases build`. Images stay in the bank's shards on ORCD; a manifest row is a recipe (kept planes, a
missing box) applied when the view is loaded. Splits come from `splits.json` through `snapshot.split_of`, and the
manifest's own `split` column is checked against it when it is joined to the bank, so the held-out donor (SChmi53)
and the held-out slab (MITU01 slab 156) stay held out, and the excluded adjacent slabs stay excluded. The benchmark
is the two held-out splits. Training a case-specific model uses the train rows of the same manifest.

| case | rows (views) | train rows | held-out subject rows (variants) | held-out slab rows (variants) | plane spacing um | gap fraction | in-plane FOV um (y) | z extent um |
|---|---|---|---|---|---|---|---|---|
| `plane2d` | 3234 (3234) | 2940 | 147 (mid 147) | 147 (mid 147) | - | 0.9375-0.9375 | 60.928-29696 | 0.33658-164.096 |
| `stack2d_gaps` | 9702 (3234) | 8820 | 441 (s2 147, s4 147, s8 147) | 441 (s2 147, s4 147, s8 147) | 0.67316-1312.77 | 0.5-0.875 | 60.928-29696 | 3.02922-2461.44 |
| `vol3d` | 3170 (3170) | 2878 | 145 (full 145) | 147 (full 147) | 0.33658-164.096 | 0-0 | 60.928-29696 | 5.38528-2625.54 |
| `vol3d_gaps` | 3234 (3234) | 2940 | 147 (chunk 72, planes 73, real 2) | 147 (chunk 70, planes 77) | 0.33658-164.096 | 0.0166-0.5 | 60.928-29696 | 5.38528-2625.54 |

`vol3d` leaves out the 64 views with real missing chunks (2 of them in the held-out subject); they are the `real` variant of `vol3d_gaps`, where the gap fraction is the share of missing chunks (up to 0.5). In-plane field of view along x is 43 um - 21 mm (x voxels are smaller than y).

Every held-out split has a single donor, so donor-grouped intervals are not possible inside a split: intervals
resample acquisitions, and the report says so (`ci95.unit`). Per class there are about 21 views per tissue stratum per
split, under the guideline of 30 positives; per-class numbers are rough.

## Which models and pseudo-labels apply

| model or label | `vol3d` | `vol3d_gaps` | `stack2d_gaps` | `plane2d` |
|---|---|---|---|---|
| 3-D U-Net baseline (#12, `unet3d-inlog`): tissue, nuclei, view stratum | yes, as trained (levels 0-6) | runs, but zero-filled gaps degrade it (62 training views had real missing chunks, mostly at levels 5-6); see the first run below | masked: fails (most planes empty); compact: runs without a voxel-size input (`model.spacing_input` is off) and holds up fairly well | compact only: the plane is repeated by `dense_eval.predict`'s edge padding, a degenerate 3-D input |
| hand-programmed hierarchical models (`hier_regions`, `hier_cells`, `hier_vessels`; taken out in December 2026, #646) | yes, inside their zoom range (4-160 um/px regions; 0.5-128 cells and vessels) | yes, with the same caveat as the U-Net | 3-D convolutions and pooling: compact stacks only with the true plane spacing | not designed for one plane |
| tissue rule (`targets.tissue`, bank strata `snapshot.tissue_masks`) | yes | yes (computed from the whole view, so it exists at missing voxels: in-fill can be scored against it) | yes, per kept plane | yes, per plane |
| nuclei rule (`targets.nuclei`, YO and NN, in-plane voxel <= 5.25 um) | yes | yes | its 3-D blob test needs neighbouring planes: valid on kept planes only for `s2`, otherwise a 2-D variant is needed | needs a 2-D variant |
| synthetic-data detectors ([#157](https://github.com/sensein/allineate/blob/main/docs/models/SYNTH-DETECT.md): `synth-det3d`, `synth-det2d`, 2-D to 3-D linking) | yes (synthetic F1 0.73 on visible nuclei; CellSeg3D mesoSPIM centroid F1 0.81-0.85, masks poor) | yes: trained with the gap recipes, the only model that keeps detecting on masked gaps | masked: `synth-det3d`; compact: either, `synth-det2d` linked best at s4-s8 in Python (the browser joins planes by watershed, unevaluated) | `synth-det2d` (compact) |
| task heads (#17), scale-adaptive model (#13), pretraining (#14) | report here once trained | report here | report here | report here |

All of these labels are rule-made (source `program`, weight 0.1, docs/labels/DECISION-pseudo-labels.md). Agreement
with them, or between models, is consistency.

## Known truth

No case has known truth on DANDI 000108 today. Sources, by case:

| source | `vol3d` | `vol3d_gaps` | `stack2d_gaps` | `plane2d` | status |
|---|---|---|---|---|---|
| synthetic volumes with known labels (#157: AnyStar-style nuclei, SynthSeg-style structures; `anyzoom.checks.views.synthetic_stack`) | yes | yes (apply the same case recipes) | yes | yes | nuclei built in #157 (`hwseg.synth.generator`, visibility-aware truth); SynthSeg-style structures not built; the older synthetic stack has blobs and a tissue edge only |
| the bank's own whole views, as truth for the image at missing voxels | no | yes (missing voxels are known) | yes | yes | available now; it is truth about the image, not about labels, so it scores in-fill and degradation, not segmentation accuracy |
| human annotations from the annotation tool (MVP, #152) | yes, if a volume is traced on many planes | yes | yes: the tool annotates shapes bound to planes, so traced planes are a stack with gaps | yes: one traced plane | none yet; the export (#152 goal 5) feeds `anyzoom.checks.accuracy` |
| public labeled light-sheet nuclei, 3-D | yes | by applying the recipes | by applying the recipes | by applying the recipes | see the table below |
| public labeled 2-D nuclei and layers | no | no | partly (sections) | yes | see the table below |

Public labeled data checked for this note (licence as stated on the dataset's own page; "not found" means no licence
was found, not that there is none):

| dataset | content | licence | fit |
|---|---|---|---|
| SELMA3D 2024, BioImage Archive S-BIAD1196 | light-sheet of cleared whole mouse and human brain; annotated patches of nuclei, c-Fos+ cells, vessels, plaques | CC BY 4.0 | closest to 000108 (human brain light-sheet); voxel size and counts to check |
| CellSeg3D mesoSPIM ground truth (Achard et al., eLife 2025), Zenodo 11095111 | 3-D instances of TPH2-tdTomato cells (labeled "nuclei") in a cleared mouse brain, mesoSPIM light-sheet; voxel size not published | CC-BY-4.0 | 3-D nuclei, light-sheet; used in #157 (`hwseg.synth.public`) |
| NIS3D (NeurIPS 2023 datasets track), Zenodo 11456029 | dense 3-D nuclei instances in embryos (zebrafish, fly, mouse) with per-cell annotator confidence | CC-BY-4.0 | generic dense-nuclei check, not brain |
| BlastoSPIM, Figshare 26540593 | light-sheet mouse embryo nuclei, 3-D instances, anisotropic (0.208 um in-plane, 2 um z) | CC0 | anisotropic 3-D nuclei |
| EmbedSeg datasets (Platynereis, mouse skull and organoid nuclei) | 2-D and 3-D instance masks | CC-BY 4.0 per the release page (repository licence not asserted) | AnyStar's evaluation sets come partly from here |
| NucMM-Z, NucMM-M | EM zebrafish and micro-CT mouse cortex nuclei, 3-D | not found | AnyStar evaluation sets |
| BBBC038 (Data Science Bowl 2018) | 2-D nuclei instances, fluorescence and histology | CC0 | `plane2d` |
| NuInsSeg, Zenodo 10518968 | 2-D H&E nuclei instances | CC-BY-4.0 | `plane2d` |
| TissueNet; Cellpose dataset | 2-D cells and nuclei | non-commercial terms (modified Apache; HHMI research terms) | usable for internal evaluation only |
| BigBrain manual layer annotations (Wagstyl et al., PLoS Biol 2020) | six cortical layers traced on 13 BigBrain sections (51 regions), 5 um | "research purposes only, no commercial use without written consent" (BigBrain FTP) | the only human cortical layer truth found; `plane2d` and `stack2d_gaps` for #156 |
| Julich-Brain cytoarchitectonic maps | areas, not layers | CC BY-NC-SA 4.0 per its RRID record (not confirmed on EBRAINS) | areas for #158 |

No public light-sheet or Nissl human cortex dataset with layer labels was found.

## Evaluation rules (all modeling issues)

Implemented in `src/anyzoom/checks/protocol.py`, on top of `anyzoom.checks.metrics`, `anyzoom.checks.voxels`,
`anyzoom.checks.stats` and `anyzoom.checks.accuracy` (the harness of #16; PR #65 adds instance detection, boundary
error and ROC-AUC to the same package and does not overlap with this module).

1. **Accuracy only on known truth.** `protocol.truth_kind(source)` gives `accuracy` for synthetic, public, human and
   consensus truth and `consistency_not_accuracy` for program, pseudo-label, model and self comparisons; every report
   carries it. The case benchmark on 000108 is all consistency today.
2. **Imbalance-aware metrics.** `protocol.classification` (multiclass) and `protocol.binary_from_counts` (voxel masks)
   report prevalence, accuracy with the majority floor and lift, balanced accuracy with chance, macro-F1, per-class
   precision, recall and F1, PR-AUC with its prevalence floor and lift, MCC, and positives per class. When any class has
   fewer than 30 positives (0 included; for voxel masks, positives are views with any positive voxel), the summary
   scores and their intervals are withheld (null) and only per-class numbers and counts are reported.
3. **Donor-grouped, resampled.** `protocol.repeated_group_folds` and `protocol.resampled_cv` (repeated group-wise
   k-fold) and cluster-bootstrap intervals over donors, falling back to acquisitions when there are too few donors
   (`protocol.groups_for`), never to views or voxels.
4. **Nested selection, objective first.** `protocol.Objective` is declared before scoring and recorded;
   `protocol.nested_select` chooses among methods, thresholds or settings on inner group folds and reports only on
   outer held-out groups, with how often each candidate was chosen. Probability cutoffs on dense outputs use
   `accuracy.nested_cutoff`.

The bank has three donors (MITU01, mEhm in train; SChmi53 held out), so donor-grouped CV inside the bank has at most
two training donors per fold. Until more donors or external truth exist, the held-out donor and slab stay a fixed
external test, CV runs on training donors with acquisitions as the fallback unit, and results say which unit was used.

## Running the benchmark

```bash
# load every case and evaluate a run (consistency only); add data.sha256sums=... for shards rebuilt on ORCD
python -m anyzoom.checks.cases_bench --out "$ANYZOOM_WORK/cases-bench/<run>" --run "$RUN_DIR" \
    data.sha256sums=$ANYZOOM_WORK/snapshot-bank/v1/SHA256SUMS
python -m anyzoom.checks.cases_bench --out "$ANYZOOM_WORK/cases-bench/load-only"     # without --run: load only
```

For each case, split and variant, `cases_bench.json` holds the number of views, the observed voxel fraction, the
planes and plane spacing, and for each dense output (tissue, nuclei foreground): `vs_rule` (against the rule targets on
kept voxels), `vs_full` (against the same model's whole-view prediction on kept voxels), and for masked layouts
`infill_vs_rule` and `infill_vs_full` (on the missing voxels).

## First run: the 3-D U-Net baseline on each case (consistency only)

Run `unet3d-inlog` (the regenerated baseline of the model card, step 3000, config hash `e11b00df5e04`) on all
held-out views of every case, on CPU (16 cores, about 7 min for both layouts). Records
(kept outside the repository, see [its docs/models/runs/README.md](https://github.com/sensein/allineate/blob/main/docs/models/runs/README.md)): `unet3d-inlog/cases_bench.json` (masked layout, all cases) and `cases_bench_compact.json` (compact
layout of `stack2d_gaps` and `plane2d`; the single plane is repeated by edge padding). Each cell is held-out subject /
held-out slab. Tissue cells are Dice with a 95 % interval over acquisitions (each split has one donor). "vs rule" is
the tissue rule on kept voxels (`vs_rule`); "vs whole view" is the same model's prediction on the whole 3-D view, on
the same kept voxels (`vs_full`).

| case, layout | variant | tissue Dice `vs_rule` | tissue Dice `vs_full` | nuclei: predicted vs rule foreground share |
|---|---|---|---|---|
| `vol3d`, masked | full | 0.90 [0.86, 0.93] / 0.93 [0.91, 0.95] | 1 / 1 (identical input) | 0.0101 vs 0.0089 / 0.0106 vs 0.0095 |
| `vol3d_gaps`, masked | chunk | 0.80 [0.74, 0.87] / 0.87 [0.84, 0.89] | 0.84 [0.80, 0.90] / 0.87 [0.83, 0.94] | 0.0001 vs 0.0112 / 0.0003 vs 0.0085 |
| `vol3d_gaps`, masked | planes | 0.69 [0.59, 0.79] / 0.63 [0.46, 0.75] | 0.67 [0.56, 0.77] / 0.66 [0.50, 0.75] | 0.0000 vs 0.0063 / 0.0000 vs 0.0103 |
| `vol3d_gaps`, masked | real (2 views, subject only) | withheld (n = 2) | withheld (n = 2) | - |
| `stack2d_gaps`, masked | s2 | 0.00 [0.00, 0.01] / 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] / 0.00 [0.00, 0.00] | 0.0000 vs 0.0089 / 0.0000 vs 0.0095 |
| `stack2d_gaps`, masked | s4 | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] | 0.0000 vs 0.0087 / 0.0000 vs 0.0097 |
| `stack2d_gaps`, masked | s8 | 0.12 [0.06, 0.17] / 0.07 [0.04, 0.12] | 0.10 [0.06, 0.16] / 0.07 [0.04, 0.10] | 0.0000 vs 0.0090 / 0.0000 vs 0.0093 |
| `stack2d_gaps`, compact | s2 | 0.88 [0.82, 0.92] / 0.91 [0.89, 0.93] | 0.94 [0.93, 0.95] / 0.95 [0.95, 0.96] | 0.0069 vs 0.0089 / 0.0077 vs 0.0095 |
| `stack2d_gaps`, compact | s4 | 0.84 [0.81, 0.86] / 0.85 [0.80, 0.88] | 0.88 [0.86, 0.90] / 0.88 [0.84, 0.90] | 0.0049 vs 0.0087 / 0.0049 vs 0.0097 |
| `stack2d_gaps`, compact | s8 | 0.80 [0.78, 0.81] / 0.83 [0.82, 0.85] | 0.83 [0.79, 0.86] / 0.85 [0.84, 0.87] | 0.0095 vs 0.0090 / 0.0100 vs 0.0093 |
| `plane2d`, masked | mid | 0.05 [0.05, 0.05] / 0.04 [0.03, 0.04] | 0.05 [0.04, 0.05] / 0.04 [0.03, 0.04] | 0.0000 vs 0.0087 / 0.0000 vs 0.0096 |
| `plane2d`, compact | mid | 0.78 [0.71, 0.83] / 0.91 [0.88, 0.94] | 0.82 [0.78, 0.88] / 0.94 [0.91, 0.96] | 0.0147 vs 0.0087 / 0.0162 vs 0.0096 |

Nuclei summary scores are withheld everywhere: the nuclei rule is valid on 28 held-out views per split (YO and NN,
in-plane voxels of 5.25 um or less), and only 16 / 22 of them have nuclei, under the 30-positive minimum. The last column
is therefore the predicted foreground share next to the rule's, from the summed voxel counts in the records. Tissue
PR-AUC vs rule, with its prevalence floor: 0.98 / 0.98 on `vol3d` (floor 0.44 / 0.50), 0.62-0.80 on masked stacks,
0.91-0.96 on compact stacks, 0.96 / 0.97 on the compact single plane.

What this suggests (consistency, not accuracy):

- **Zero-filled gaps break the baseline.** With missing voxels set to 0 (the bank's "no data", and how DANDI's missing
  chunks look), one or two missing planes lower tissue Dice by about 0.2-0.3 and one missing chunk-like box by
  0.06-0.10, and in both the model predicts almost no nuclei, even on the planes that have data. A likely cause,
  **not tested by an ablation**, is instance norm: it normalizes each tile by its own statistics, and zeros far below
  the acquisition-normalized tissue range would shift them (see the card's "intensity blindness" section). The two
  held-out views with real missing chunks (n = 2, too few to summarize) show the same pattern in their counts: the
  model marks far more tissue than the rule there.
- **Compact stacks hold up better than expected** for a model without a voxel-size input: tissue Dice vs rule stays
  at 0.80-0.91 with planes 2-8 times sparser, and the predicted nuclei share stays near the rule's. The single plane,
  repeated, keeps tissue at 0.78 / 0.91.
- The rule targets on compact stacks come from the whole view, so they are not degraded with the input. The `vs_full`
  column isolates the effect of the geometry on the model alone.

For the next models: train with the case recipes as augmentation (`data.case`), mask or ignore missing planes rather
than feeding zeros, or add a validity channel; test the instance-norm hypothesis with the batch-norm variant
(`unet_baseline_bn.yaml`); and report on this benchmark in both layouts.


## Open questions

- Plane axis: sections are simulated along z only. Annotators may trace on y or x planes; a case variant per axis is
  cheap to add if needed.
- Sparser stacks (spacing ratio 50-500) need streamed boxes or other datasets; which dataset first?
- `plane2d` for 3-D models: pad by repetition (now), pad with empty planes, or require 2-D models.
- Whether `vol3d_gaps` should also simulate the 000108-specific gaps (strip seams, missing levels) rather than generic
  chunks and planes.
