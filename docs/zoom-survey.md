# Zoom and content survey of the snapshot bank (issue #9)

> This page comes from sensein/allineate, where this work was done until December 2026. Issue numbers without a repository are
> numbers of sensein/allineate, and so are paths that are not found here.

This survey asks how image statistics in DANDI 000108 change with zoom level and with tissue content, and what that
implies for a scale-adaptive model (#13). It uses snapshot bank v1 (#8): 3234 views (16 x 128 x 128 voxels of
log(I+1)), with zoom stacks at levels 0-6, 15 stains and 7 heuristic tissue types.

- Code: `src/anyzoom/checks/zoomstats.py` (per-view statistics, estimator validation, cluster bootstrap) and
  `scripts/snapshots/zoom_survey.py` (the `stats` and `summarize` steps). Tests are in `tests/test_zoomstats.py`.
- `docs/models/ARCHITECTURE_SURVEY.md`, the path named in the issue, points here.
- Outputs: `per_view.csv.gz` and `summary.json` (every table below, with CIs) are under `$ANYZOOM_WORK/issue9/out/` on
  ORCD. The figures are no longer in the repository (#646, December 2026).
- Revision 2 follows the review of PR #35. The noise, autocorrelation and blob-scale estimators were fixed and validated,
  and every number below was recomputed. Several first-round claims did not survive; they are listed at the end.

## How to read the numbers

- **Model-facing numbers come from the train split only** (2940 views, 30 acquisitions; checked with
  `assert_train_only`). The held-out subject (donor SChmi53) and the held-out slab (MITU01 slab 156) are reported on
  their own, never pooled with train.
- **Uncertainty.** Each estimate is a median over views (or, for flags, a share). Its 95 % CI comes from a percentile
  bootstrap that resamples whole acquisitions, not views.
  - For YO, NN and LEC that is 6 train acquisitions per stain, and a percentile bootstrap over 6 clusters under-covers,
    so read the CIs as optimistic.
  - Donors would be the more honest unit, but there are too few of them: NN and LEC train data come from one donor
    (MITU01), YO from two (MITU01 and mEhm). The CIs therefore describe variation between acquisitions, not between
    people.
- **Minor stains.** The 12 minor stains have one acquisition each. They are pooled into one "minor" group of 12
  acquisitions, and no per-stain conclusion is drawn.
- **Labels are heuristics, and per-slab ones.** `tissue_masks` builds each tissue type from an Otsu tissue mask and an
  Otsu split of interior intensity computed per slab, plus distance and top-hat rules, on a ~100 um grid. Every "tissue"
  result describes those rules, not anatomy, and the probe below measures agreement with them, which is not validation.
- **Units.** Intensities are in log(I+1) units, as stored in the bank. A difference of 1.0 is a factor of e in linear
  intensity. Noise is in the same units, so it is roughly the relative noise of the linear signal.
- **Native resolution.** Level 0 is 2.3-2.6 um in z and x and 3.2-3.6 um in y, except for the 15x subject (U01hm15x),
  which starts at 0.34 um. The 15x subject is one YO acquisition in train plus 6 minor stains. "4x" and "15x" below
  refer to these two native resolutions.

### Statistics and estimator checks

All statistics are computed per view in `zoomstats.view_stats`.

| quantity | definition | validity check |
|---|---|---|
| intensity | coverage, quantiles of log intensity, dynamic range (p99 - p1), RMS contrast, Michelson contrast, peak excess (p99.9 - p50) | exact |
| noise | Immerkaer Laplacian estimator per z plane, using only voxels whose whole 3x3 neighbourhood is data; median over planes; SNR = signal std / noise | recovers white-noise sigma within 10 %, unchanged by data/no-data borders and holes (tests) |
| noise-adjusted peak excess | peak excess - 3.09 x noise (3.09 sigma is p99.9 - p50 of pure Gaussian noise) | separates peak loss from noise averaging |
| ACF length | 1/e crossing of a mask-aware autocorrelation: one global mean, unbiased per-lag normalisation, white-noise variance removed at lag 0; searched to half the axis | validated on isotropic synthetic Gaussian fields of known length, cropped from a larger grid; table below |
| blob scale | argmax over sigma = 1-16 voxels (half octaves) of the scale-normalised in-plane LoG energy, after subtracting the expected white-noise energy at each scale | Gaussian blobs of std b peak at sqrt(2) b; pure noise gives about zero energy (tests). Views at either end of the range are flagged and reported as shares |
| spectrum | slope of the radially averaged in-plane power spectrum between 0.05 and 0.35 cycles per voxel | not validated |
| object density | bright LoG maxima above 5x the noise-only response, at r = 5 um and at a fixed 2-voxel scale | not validated |

**ACF estimator on synthetic fields of known length.** Mean of 8 fields; "cens" is the share of fields where the ACF
never fell below 1/e within half the axis.

| true length (voxels) | 2 | 4 | 6 | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|---|---|
| x (128 voxels) | 2.0 | 4.0 | 6.0 | 7.8 | 11.2 | 15.9 | 18.6 | 25.4 | 31.6 (cens 0.13) |
| y (128 voxels) | 2.0 | 4.0 | 5.9 | 8.1 | 12.9 | 14.4 | 18.2 | 30.0 (cens 0.13) | 28.7 |
| z (16 planes) | 2.0 | 4.0 | 6.4 (cens 0.25) | 7.1 (cens 0.38) | 8 (cens 1) | 8 (cens 1) | - | - | - |

- **Ceilings.** Within 20 % of the truth with no censoring, the estimator is reliable up to **16 voxels in-plane** and
  **4 voxels in z**. Beyond those lengths the estimates are biased low and noisy.
- **Censoring.** `view_stats` sets the censoring flag (`acf_*_cens`) when the ACF never drops below 1/e, or when the
  estimate exceeds the ceiling.
- **How to read lengths.** Medians that include censored views are lower bounds. Lengths are therefore reported as a
  share past the ceiling plus the median of the uncensored views.

## Findings

### 1. Fine 4x levels show 3-6-voxel texture; from level 2 on, most views are dominated by structure longer than the window can measure

*Cortex and white-matter views, train split. Left: median ACF length along x, with 95 % acquisition CIs; the dotted
line is the 16-voxel ceiling. Middle: share of views past the ACF ceiling. Right: share of views whose noise-corrected
LoG argmax sits at the 16-voxel limit (^) or the 1-voxel limit (v). Dashed lines: the single 15x YO acquisition (no CI).*

- **Fine levels (4x levels 0-1, 2.4-5 um voxels).**
  - In YO and NN, most cortex views have a measurable ACF length (4x acquisitions only).
    - YO cortex: 0 % past the ceiling at level 0 and 20 % at level 1. The uncensored median is 5.0 then 2.6 voxels
      (12 then 13 um).
    - NN cortex: 8 % then 33 % past the ceiling, and 5.7 then 4.5 voxels.
    - LEC cortex is already 50 % then 75 % past the ceiling (uncensored median 8.6 then 4.3 voxels).
  - The LoG argmax medians are 1-5.7 voxels at level 0. Up to 25 % of views sit at the upper limit, and up to 83 % at
    the lower limit, mostly in white matter at low SNR.
  - Where it is measurable, this is cell-scale texture of roughly 10-20 um.
- **From 4x level 2 on (10 um voxels and coarser).**
  - Most views are past the ceiling. Cortex and white matter: 60-100 % at level 2 and 67-100 % at levels 3-6.
  - The LoG argmax is at the 16-voxel limit in 58-100 % of views at levels 3-6.
  - So the largest-variance structure in these windows is longer than about 16 voxels (more than 160 um at level 2):
    tissue boundaries, cortical bands, the tissue edge. How long it is cannot be measured from 128-voxel windows.
  - White matter in NN and LEC is past the ceiling already at level 0 in 50 % of views. Its SNR there is 0.55-0.72, so
    slow intensity variations dominate.
- **15x behaves differently.** The 15x YO acquisition keeps measurable fine texture down to 22 um voxels. At level 6
  (21.6 um) its uncensored ACF length is 2.4 voxels and 75 % of views have their LoG argmax at 1 voxel. The 4x YO
  views at level 3 (19.6 um) are 90 % past the ceiling, with 80 % at the 16-voxel LoG limit. That 15x side is one
  acquisition and 4 views per stratum, and specimen, region, optics and exposure differ. It shows only that the level
  index and voxel size together still do not fix what a view looks like.
- **Log-log slopes of ACF length (um) against voxel size are not estimates.** Over all levels they come out at 1.26-1.55,
  but that is driven by the ceiling: censored values are pinned near 64 voxels, in-plane, at coarse levels. Restricted
  to uncensored views, the slopes range from 0.36 to 1.77 by stain at 4x levels 0-2, and stay unstable across stains
  because uncensored coarse views are few and selected. There is no evidence here for a single power law, either a
  fixed physical size (slope 0) or a fixed voxel size (slope 1).
- **z cannot be characterised with this bank.** With 16 planes the z ceiling is 4 voxels, and 30-100 % of 4x cortex
  and white-matter views are past it in every stratum, so z/x anisotropy is not reported. The y/x ratio of ACF lengths
  in um (median 0.7-1.9 by stratum at 4x levels 0-1) mixes censored values and is not interpreted.

### 2. Intensity, contrast and noise shift with zoom differently in each tissue

*YO, NN and LEC 4x acquisitions, train split; median per level and tissue (CIs in `summary.json`).*

- **Median intensity is nearly constant across levels 0-4** within a tissue. For example, NN cortex stays at 6.2-6.3
  from level 0 to level 4. It drops at levels 5-6, where 10-21 mm windows mix tissue with background. Tissue sets the
  level (main stains at 4x, level 0: cortex 6.0-7.0, white matter 4.8-6.1).
- **Dynamic range grows with zoom-out.** p99 - p1 is 0.5-1.8 log units at levels 0-1 and 4.6-5.4 at level 6,
  because coarse windows hold several tissue types.
- **Noise falls and SNR rises.** These are medians per stain group, level and tissue, with the noise estimator now
  restricted to data interiors.
  - Level 0: noise 0.06-0.40 and SNR 0.6-4.5. The high end is sulci and empty views, which are dark, low-count
    background.
  - Level 3: noise 0.012-0.08 and SNR 3.6-41.
  - Level 6: noise 0.011-0.05 and SNR 22-120.
  - Noise falls more slowly than white noise would under 2x2x2 mean pooling (about 2.8x per level) and levels off.
    That points to correlated noise or striping, or to texture leaking into the estimator; neither is resolved here.
- **No evidence for peak loss beyond noise averaging.** Within a zoom stack, raw peak excess drops by 0.12
  [0.05, 0.16] log units at level 1, and dynamic range is 0.77 [0.69, 0.91] of its level-0 value. Over the same step
  the noise term (3.09 x noise) drops by 0.24 [0.16, 0.32]. The noise-adjusted peak excess *rises* by 0.17
  [0.13, 0.20] at level 1 and 0.29 [0.20, 0.38] at level 2. So the first-round "mean pooling loses peaks" claim is not
  supported: the drop is what averaging away noise would produce. Genuine loss of cell peaks may still happen, but this
  statistic cannot show it.

### 3. Acquisition is a large, label-free nuisance in intensity; level drives contrast, noise and texture scale

*Median log intensity of cortex and white-matter views per acquisition, train split. Colours: YO blue, NN orange, LEC
green, minor stains grey.*

Variance shares come from sequential fits (acquisition, then tissue, then level). The 95 % CIs resample acquisitions,
counting each resampled copy as a distinct acquisition. Main stains: 18 acquisitions, views with coverage above 0.5.

| statistic | acquisition | tissue | level | residual |
|---|---|---|---|---|
| median intensity | 0.21 [0.10, 0.31] | 0.43 [0.36, 0.52] | 0.04 [0.01, 0.08] | 0.33 |
| dynamic range | 0.14 [0.05, 0.22] | 0.04 [0.03, 0.07] | 0.43 [0.35, 0.53] | 0.39 |
| log noise | 0.14 [0.06, 0.20] | 0.01 [0.01, 0.06] | 0.41 [0.29, 0.57] | 0.44 |
| log ACF length (x, voxels) | 0.07 [0.02, 0.13] | 0.02 [0.02, 0.04] | 0.36 [0.29, 0.43] | 0.55 |
| median intensity, all 15 stains (30 acquisitions) | 0.26 [0.19, 0.34] | 0.38 [0.33, 0.45] | 0.02 [0.01, 0.05] | 0.33 |

- **Acquisition is the larger nuisance for intensity.** It explains about a fifth to a quarter of the variance in view
  median intensity, and level explains little. Within one stain, cortex medians span about 2-3 log units across
  acquisitions. This needs no labels.
- **Level is not a small effect overall.** It explains 36-43 % of the variance in dynamic range, noise and ACF length.
  Level barely moves mean intensity, but it changes contrast, noise and texture scale.
- **Held-out sets against the train acquisitions.** For each held-out view: is it outside the range of the train
  per-acquisition medians in its stain, level and tissue stratum, and how far is it from their median? With 6 train
  acquisitions, a new acquisition from the same population falls outside their range with probability 2/7 (about
  0.29). There is one view per stratum, so these are summaries over 49 strata.

  | set | stain | share outside range: median intensity | median shift (log units) | share outside range: noise |
  |---|---|---|---|---|
  | held-out subject | NN | 0.39 | -0.96 | 0.48 |
  | held-out subject | LEC | 0.35 | -0.71 | 0.41 |
  | held-out subject | YO | 0.14 | +0.36 | 0.17 |
  | held-out slab | NN | 0.08 | +0.12 | 0.27 |
  | held-out slab | LEC | 0.18 | +0.54 | 0.43 |
  | held-out slab | YO | 0.00 | -0.37 | 0.37 |

  - The held-out donor's NN and LEC views are about 0.7-1.0 log units darker than the typical train acquisition, and
    somewhat more often outside the train range than an exchangeable new acquisition would be (0.35-0.39 against about
    0.29).
  - The held-out slab is mostly within range.
  - Normalisation and augmentation therefore have to absorb shifts of about 1 log unit. The data do not show that a
    new donor is far outside the spread between train acquisitions.

### 4. Probe on view-level features: normalisation, texture and scale conditioning

This is a cheap check, not a model. A softmax probe predicts the 7 heuristic tissue types from view-level features,
with leave-one-acquisition-out CV on train. The bank has equal numbers per type, so the prevalence of each class is
1/7 by design and chance balanced accuracy is 0.14. Feature sets:

| set | features |
|---|---|
| raw | absolute intensity quantiles and coverage |
| rawtex | raw plus scale-free texture: LoG energy profile, log ACF lengths in voxels, spectral slope, log SNR |
| acqonly | quantiles minus the acquisition's median view intensity (per-slab normalisation), and coverage |
| acq | acqonly plus texture |
| view | per-view standardised quantile shape plus texture |
| +vox | any of the above with log2 voxel size added |

**Circularity.** The labels are per-slab Otsu thresholds on intensity. Per-acquisition normalisation therefore
reproduces part of the way the labels were made, so its advantage in this probe is expected by construction. It is not
evidence that per-slab normalisation helps a model see anatomy.

**Transductive normalisation.** The per-acquisition reference, the median view intensity, is computed from each
acquisition's own unlabelled views, held-out acquisitions included. This is what a deployed model would do on a new
slab, but it is transductive.

**Balanced accuracy (95 % CI over acquisitions)**

| train levels -> test levels | raw | rawtex | acqonly | acq | view |
|---|---|---|---|---|---|
| all -> all | 0.30 [0.27, 0.32] | 0.37 [0.34, 0.39] | 0.36 [0.34, 0.38] | 0.40 [0.38, 0.41] | 0.28 [0.26, 0.30] |
| coarse (4-6) -> fine (0-2) | 0.29 [0.25, 0.32] | 0.23 [0.21, 0.24] | 0.35 [0.33, 0.38] | 0.26 [0.23, 0.28] | 0.16 [0.14, 0.18] |
| fine (0-2) -> coarse (4-6) | 0.22 [0.20, 0.23] | 0.24 [0.22, 0.26] | 0.24 [0.21, 0.26] | 0.22 [0.19, 0.24] | 0.14 [0.13, 0.16] |

**Paired differences in balanced accuracy.** These are on the same views, with the bootstrap resampling acquisitions
(the same draw for both arms).

| comparison | all -> all | coarse -> fine | fine -> coarse |
|---|---|---|---|
| texture: rawtex - raw | +0.073 [0.049, 0.096] | -0.062 [-0.099, -0.022] | +0.023 [0.007, 0.038] |
| per-slab normalisation: acqonly - raw | +0.061 [0.027, 0.094] | +0.066 [0.029, 0.102] | +0.021 [0.000, 0.047] |
| normalisation on top of texture: acq - rawtex | +0.028 [0.002, 0.054] | +0.032 [0.010, 0.056] | -0.022 [-0.046, 0.000] |
| per-slab against per-view: acq - view | +0.120 [0.098, 0.139] | +0.097 [0.072, 0.129] | +0.071 [0.049, 0.092] |
| raw+vox - raw | +0.015 [0.002, 0.030] | -0.010 [-0.033, 0.014] | -0.006 [-0.027, 0.018] |
| rawtex+vox - rawtex | +0.004 [-0.007, 0.015] | +0.001 [-0.018, 0.020] | -0.011 [-0.031, 0.006] |
| acqonly+vox - acqonly | +0.011 [0.001, 0.022] | -0.016 [-0.037, 0.003] | -0.037 [-0.054, -0.019] |
| acq+vox - acq | +0.008 [-0.006, 0.022] | +0.008 [-0.015, 0.032] | +0.010 [-0.006, 0.026] |
| view+vox - view | +0.008 [-0.002, 0.018] | -0.004 [-0.015, 0.007] | +0.018 [0.007, 0.029] |

**Class-wise metrics, all -> all** (recall / precision per class)

| set | BA | macro-F1 | MCC | cortex | white matter | edge | sulci | vessels | seam | empty |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 0.30 | 0.28 | 0.18 | 0.45 / 0.31 | 0.15 / 0.19 | 0.18 / 0.21 | 0.26 / 0.21 | 0.18 / 0.20 | 0.10 / 0.18 | 0.76 / 0.58 |
| rawtex | 0.37 | 0.36 | 0.26 | 0.39 / 0.35 | 0.19 / 0.27 | 0.38 / 0.35 | 0.32 / 0.29 | 0.27 / 0.27 | 0.23 / 0.32 | 0.79 / 0.63 |
| acqonly | 0.36 | 0.34 | 0.25 | 0.41 / 0.36 | 0.31 / 0.26 | 0.22 / 0.25 | 0.43 / 0.35 | 0.20 / 0.24 | 0.12 / 0.18 | 0.81 / 0.74 |
| acq | 0.40 | 0.39 | 0.30 | 0.39 / 0.37 | 0.29 / 0.35 | 0.37 / 0.33 | 0.42 / 0.36 | 0.29 / 0.30 | 0.23 / 0.30 | 0.78 / 0.72 |
| acq+vox | 0.40 | 0.40 | 0.30 | 0.41 / 0.38 | 0.29 / 0.34 | 0.42 / 0.37 | 0.41 / 0.35 | 0.28 / 0.29 | 0.21 / 0.30 | 0.79 / 0.74 |
| view | 0.28 | 0.26 | 0.16 | 0.34 / 0.27 | 0.11 / 0.21 | 0.31 / 0.27 | 0.17 / 0.22 | 0.24 / 0.22 | 0.21 / 0.26 | 0.55 / 0.39 |

**Held out**, trained on all train views: 147 views and 3 acquisitions per set, point estimates with no CI.

| set | metric | raw | rawtex | acqonly | acq | acq+vox | view |
|---|---|---|---|---|---|---|---|
| held-out subject | BA / macro-F1 / MCC | 0.27 / 0.23 / 0.15 | 0.30 / 0.27 / 0.19 | 0.42 / 0.41 / 0.32 | 0.39 / 0.38 / 0.29 | 0.40 / 0.40 / 0.30 | 0.22 / 0.19 / 0.09 |
| held-out slab | BA / macro-F1 / MCC | 0.35 / 0.34 / 0.25 | 0.35 / 0.33 / 0.25 | 0.40 / 0.37 / 0.30 | 0.36 / 0.35 / 0.26 | 0.37 / 0.36 / 0.27 | 0.16 / 0.14 / 0.02 |

What the probe supports:

- **Texture and per-slab normalisation each add about 0.06-0.07** balanced accuracy over raw quantiles in all -> all,
  and combining them adds a little more (acq - rawtex +0.03 [0.00, 0.05]). The normalisation part is partly circular,
  as explained above.
- **Per-view standardisation is clearly worst** (acq - view +0.10 to +0.12 in every regime). It discards the absolute
  intensity that these labels are built on, so this too reflects the labels.
- **Cross-scale transfer is poor**, and texture does not transfer from coarse to fine (rawtex - raw -0.06). The best
  coarse -> fine set is acqonly (0.35); the best fine -> coarse sets reach only about 0.24. Training on all levels is
  better than either direction of transfer.
- **A voxel-size input does almost nothing** for these features. The paired gains are at most +0.015 [0.002, 0.030]
  (raw, all -> all), and one is a loss: -0.037 for acqonly, fine -> coarse. Several CIs exclude zero, but every effect
  is small and the sign is not consistent.
- Absolute accuracy is low because these are 7-26 summary numbers per view. The probe ranks input transforms on
  heuristic labels, and does not estimate what a U-Net can do.

## Recommendation for #13 (scale-adaptive model)

Each row says what evidence survived the review, and how strong it is.

| design choice | recommendation | evidence (strength) | alternatives |
|---|---|---|---|
| **Input normalisation** | Robust per-slab normalisation of log intensity (subtract the slab's median tissue intensity, divide by a slab-level robust scale), computed once per slab at a coarse level. Do not standardise per view by default. | **Label-free:** acquisition explains 21 % [10, 31] of view intensity variance (26 % over all stains), level 4 %; the held-out donor is shifted about 0.7-1.0 log units (moderate). **Probe:** per-slab normalisation helps, but this is circular with per-slab Otsu labels (weak). | Rank normalisation (the pilot front end) as an ablation or second channel: exactly invariant to monotone maps. It cannot be judged with intensity-defined labels, so test it on annotations (D3/D4). |
| **Intensity and noise augmentation** | In the log domain: additive shift of at least ±1, multiplicative scale 0.7-1.4, gamma, and noise with sigma 0.01-0.4, larger at fine levels and for dark (background, sulcal) regions. | Held-out donor shift of about 1 log unit; spread of acquisition medians within a stain of 2-3 log units; measured noise 0.06-0.40 at level 0 and 0.01-0.05 at level 6 (moderate). | Per-view noise estimate as a conditioning input. |
| **Scale conditioning** | Give per-axis log2 voxel size (z, y, x) to every stage through FiLM, which costs very little, and train with random level choice across 0-6 and both native resolutions. Treat it as a hypothesis: the #13 report must include the ablation with conditioning off. | **For:** level explains 36-43 % of the variance in dynamic range, noise and ACF length (moderate); 4x and 15x differ at matched voxel size (one acquisition; weak). **Against:** the probe shows only small, inconsistent gains from a voxel-size input (+0.015 at most). | No conditioning (the C2 baseline with level randomisation) is the control. Conditioning on an acquisition or magnification embedding is an option if voxel size alone does not explain the 4x/15x difference. |
| **Multi-level input** | Feed the target level L plus the same centre at L+2 (4x coarser), especially for L of 0-2. | At 4x levels 0-1 the 128-voxel window mainly shows 3-6-voxel texture. From level 2 on, most windows are dominated by structure past the 16-voxel ceiling (moderate; it rests on a validated estimator). Fine -> coarse probe transfer is at most 0.24 against 0.35 coarse -> fine (weak, heuristic labels). | A hierarchical 3-D transformer with spatially reduced attention, reaching the same context from one large crop. It is the second candidate, preferred if browser memory allows the larger crop. |
| **Receptive field** | Cell and vessel heads: about 30-50 um (3-6 voxels at level 0 is the measured texture scale, so 3^3 kernels and 2-3 stages). Tissue and layer heads: at least the full window at the coarse input level. | Cell-scale texture of 10-20 um at 4x levels 0-1 where measurable (moderate; LEC is mostly past the ceiling even there). For tissue, the data give only a lower bound (more than 16 voxels at 10 um voxels or coarser, so more than about 160 um). The 1 mm figure comes from cortical anatomy, not from this survey. | Dilated convolutions or a global pooling token in place of the second level. |
| **z handling** | Use per-axis voxel sizes, not one scale number. Do not choose z kernels from this bank; measure z structure on deeper views first. | The z ceiling is 4 voxels with 16 planes, and 30-100 % of views are past it, so z structure is unmeasured. y is 1.4x coarser than x by acquisition design. | Anisotropic first kernels (1x3x3) if a deeper bank shows short z structure. |
| **Small objects across the pyramid** | Restrict instance-level cell tasks to voxels of 5 um or less (4x levels 0-1, 15x levels 0-3), and predict density at coarser levels. | Geometry: a 5 um radius is under 0.7 voxel from about 7 um voxels on. The data do not show peak loss beyond noise averaging. | A max- or p99-pooled pyramid channel is untested. It is not recommended until a direct test, such as counts of annotated cells across levels, shows that mean pooling hides cells. |

**Candidates.** Train candidate 2 (scale-conditioned multi-resolution input: levels L and L+2, FiLM on voxel size) as
the primary #13 model, and run the conditioning ablation. Train the hierarchical transformer second, with the same
normalisation and augmentation so the comparison isolates the architecture. Keep C2 (3-D U-Net with domain
randomisation, using the augmentation ranges above) as the control. Do not use per-view standardisation or rank
normalisation as the default input; their value has to be tested on annotations, not on these heuristic labels.

## What changed after review, and what did not survive

The first round had estimator bugs. These claims were withdrawn or rewritten:

- **Noise.** Partly covered views counted data/no-data borders as noise and read up to 0.3-0.6. The interior-only
  estimator fixes this. Cortex and white-matter values barely changed, but edge, sulcal and empty views did. SNR, the
  ACF noise correction and the blob threshold were recomputed.
- **ACF.** The old estimator demeaned each line and used a biased 1/n normalisation, which capped lengths: a true 8
  read 2.8 in z, and in-plane lengths saturated near 13-20. The validated estimator shows most views from 4x level 2
  on are beyond what the window can measure.
  - "Window-limited at about 15 voxels" and "two regimes with fixed physical size, then fixed voxel size" are withdrawn.
    The 1.35-1.47 slopes were artefacts of that ceiling.
  - The 15x "fixed 13-30 um" curve is withdrawn with them.
- **Blob scale.** Medians piled up at sigma = 1 and 16. These are now noise-corrected and reported as shares at each
  limit. The old "26 against 372 um" comparison was two limit hits and is withdrawn.
- **"Mean pooling loses peaks".** Not supported once noise averaging is accounted for. The max-pool recommendation is
  downgraded to untested.
- **Probe.** The old texture-and-normalisation bundle confounded the two. With them separated, both help about equally,
  and the normalisation gain is partly circular. Paired CIs and class-wise metrics were added. The voxel-size effect is
  now quantified, as small and inconsistent, rather than "nothing".
- **"Variance shares make the same point as the probe".** Withdrawn. The shares show a label-free acquisition nuisance;
  they say nothing about the probe's tissue discrimination.
- **Held-out donor.** It was described both as "beyond the spread of train acquisitions" and as "mostly within" it.
  It is now compared with the range of train acquisition medians: shifted about 1 log unit, and only modestly more often
  outside the range than a new acquisition would be.

## Limitations and what is not done

- **Thin data.** 6 train acquisitions per main stain from 1-2 donors, the minor stains with one acquisition each, and
  the 15x comparison on one YO acquisition. The CIs cover variation between acquisitions only, and under-cover with 6
  clusters.
- **Heuristic, per-slab labels.** The probe measures agreement with intensity rules. Real validation needs viewer
  annotations (D3/D4).
- **Window limits.** In-plane lengths are measurable to 16 voxels, z lengths to 4. Larger structure is reported only as
  a lower bound.
- **Noise estimator.** Immerkaer's estimator still picks up fine texture in tissue. No read-noise or Poisson model was
  fitted.
- **Not done (remaining for #9):**
  - small U-Nets per level, testing scale conditioning and multi-level input with a real model;
  - a blob-presence probe;
  - inference cost in the browser;
  - a strip-banding metric (seam views are in every table, but there is no dedicated metric);
  - review by the model leads.

## Reproduce

```bash
python scripts/snapshots/zoom_survey.py stats --bank $ANYZOOM_WORK/snapshot-bank/v1 --out $ANYZOOM_WORK/issue9/out --workers 16
python scripts/snapshots/zoom_survey.py summarize --out $ANYZOOM_WORK/issue9/out --figs $ANYZOOM_WORK/issue9/figs
```

The `stats` step takes about 2 minutes on 16 cores and the `summarize` step about 2 minutes; we ran both as Slurm jobs.
Both are deterministic: the seeds are fixed.
