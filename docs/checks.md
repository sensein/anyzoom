# Evaluation harness (issue #16)

> This page comes from sensein/allineate, where this work was done until December 2026. Issue numbers without a repository are
> numbers of sensein/allineate, and so are paths that are not found here.

`src/anyzoom/checks/` evaluates a segmentation model on the snapshot bank (#8) and writes a JSON report, a
self-contained HTML report and a Markdown section for the model card. The registry gates (#6) can consume the same
JSON.

There is no dense ground truth for DANDI 000108. Most of what the harness measures is therefore **consistency**: does
the model give the same answer when something that should not matter changes? Consistency is necessary, not
sufficient: a model can be perfectly consistent and consistently wrong. Accuracy is reported only against human or
consensus labels (the gold set and the held-out subject of [docs/labels/QA.md](https://github.com/sensein/allineate/blob/main/docs/labels/QA.md) of sensein/allineate). Those labels do not
exist yet, so on real data the accuracy family reports "not run".

**Status: part of #16.** Built: the five families below, the report outputs and the gate mapping, and, inside the
accuracy family, the metrics QA.md lists for instances, boundaries and probabilities (see
[Instance detection, boundary error and ROC-AUC](#instance-detection-boundary-error-and-roc-auc)):

- instance detection against truth: one-to-one matching by IoU (masks) and by centroid distance (cells), precision /
  recall / F1 at IoU 0.5, average precision over IoU 0.5-0.9, splits and merges, counts per area or volume against
  truth;
- boundary error for regions and layers (cortex / white matter, layers 1-6): ASSD, HD95 and a boundary F-score, in
  micrometers;
- ROC-AUC next to PR-AUC, with the prevalence and a partial ROC-AUC over the false-positive rates that matter at that
  prevalence.

Declared in QA.md or the issue but **not built yet** (details under [What is not done](#what-is-not-done)):

- the inter-annotator agreement ceiling shown next to model numbers: left to the agreement step of #25
  (`anyzoom.checks.agreement`, milestone M2 of the merge design, `ANNOTATION-MERGE.md` in PR #57, not merged);
- a gold-set manifest with a version check (the report records each label document's hash and version, but nothing
  checks them against a released gold set);
- any accuracy number on real data (no annotations exist).

## The five families

All intervals are 95 % percentile bootstrap CIs that resample whole clusters, never voxels. Consistency families
resample acquisitions by default (`--ci-unit`). Accuracy resamples donors (`--accuracy-ci-unit`: donor, subject or
acquisition; never views). With fewer than 2 donors (the held-out subject split always has one), accuracy CIs resample
acquisitions instead, and with fewer than 2 acquisitions no interval is given. With 2 to 4 clusters no interval is
given either (`stats.MIN_CI_CLUSTERS` = 5): a percentile bootstrap over so few clusters has only 3 to 35 distinct
draws, so its interval is the spread of those clusters, not a 95 % CI. Such numbers keep their estimate, with `lo` and
`hi` null and `n_clusters` next to them; the report prints "no CI: 3 clusters", and an accuracy split says so in its
`ci_note` and in `ci.ci_withheld`. This applies to every family (`stats.summary`, `stats.share` and
`stats.bootstrap_metric`). The report and the card section name the unit each split actually used.

The threshold counts the clusters that inform each metric, not the clusters in the split (#131). With five donors and
all truth positives in one of them, recall is one donor's recall: every draw without that donor has no recall and is
dropped, and every other draw repeats the same donor, so the percentile interval collapses onto the estimate (0.40 with
"0.40-0.40" in the review's case). `stats.bootstrap_metric` therefore records, for every metric, `n_clusters` (the
clusters that inform it), `n_clusters_total` and `n_valid_draws` (the finite draws, out of `n_boot`, that the interval
is taken from), and withholds the interval of a metric with fewer than 5 contributing clusters while keeping its
estimate; the report prints "no CI: 1 of 5 clusters inform it". A cluster informs a metric when the metric is defined
on that cluster alone: donors with truth positives for recall, F1, `ap_dsb` and the count ratio; donors with predicted
instances for precision; donors with background voxels for the false-positive rate, so donors without positives stay
in the false-positive metrics. For the class-averaged summaries (balanced accuracy, macro-F1, MCC, macro PR-AUC and
ROC-AUC) it is the fewest donors holding any one class present in the split.

| # | family | what is compared | main numbers |
|---|---|---|---|
| 1 | **scale** (`consistency.scale_consistency`) | each pair of levels (a < b) of a zoom stack, over the physical region both views cover (from origins and voxel sizes) | absolute difference of each class fraction; log2 ratio of the gate quantity (b / a); IoU per foreground class after resampling level a's labels to level b's grid (area-weighted); object density ratio; share of pairs inside the registry's levels range |
| 2 | **contrast** (`consistency.contrast_consistency`) | each view against itself after a monotone intensity map (gain x0.25 / x4, gamma 0.5 / 2, log-contrast 0.5 / 2, as in the registry) or added noise (total noise x2 / x4) | IoU per foreground class with the untransformed prediction; share of labels changed; ratio of the gate quantity |
| 3 | **empty views** (`consistency.empty_behavior`) | zeros, flat, dark (I x 0.002), saturated (min(I, q30)) made from each view; the bank's heuristic `empty` stratum | foreground fraction (worst and median); objects found; share over the registry's 0.001 |
| 4a | **reference agreement** (`consistency.reference_agreement`) | the model and each reference model on the same views | foreground Dice / IoU / Cohen's kappa; Dice per same-name class (or `--class-map`); object F1 at IoU 0.5 and count ratio |
| 4b | **strata agreement** (`consistency.strata_agreement`) | the model's class against the bank's heuristic stratum of the view (view classifiers), or its majority label in a ~100 um box at the view center (dense models) | the imbalance-aware report of `anyzoom.checks.metrics`; lenient agreement with any stratum flagged at the center |
| 5 | **accuracy** (`accuracy.accuracy`) | the model against human / consensus label documents | per split (never pooled): prevalence, floors and lift, balanced accuracy, macro-F1, per-class precision / recall / F1 (= Dice) / IoU / PR-AUC / ROC-AUC, multiclass and one-vs-rest MCC, with donor-grouped CIs; the false-positive rate on background voxels; positives per class; instance detection (cells, vessel segments) and boundary error (regions, layers) with CIs; the same per stratum (stain x level band x tissue); per-class cutoffs by nested subject-grouped CV |

Definitions used throughout:

- **Fraction** of a class: the share of data voxels (log(I+1) > 0) labeled with that class. **Foreground**: every
  class except `background`, `bg`, `empty` and `none`, unless the model says otherwise.
- **Objects**: 3-D connected components of an object class (cells, vessel segments), counted when their centroid lies in
  the region. **Density**: objects per mm^3 of data voxels, or per mm^2 for single-plane views.
- **Gate quantity**: the density of the first object class for cell models, otherwise the foreground fraction
  (vessels, regions; connected vessel segments merge at coarse levels). This is what the gates compare. Set it with `EvalModel(..., gate_quantity="density" | "fg_fraction")`. Pairs where both sides have none of it are counted as
  `both_empty` and left out of the ratios.
- **IoU** of two empty masks is 1.0. Such cases are counted.
- **log2 ratios** are capped at +-10. A quantity that vanishes (b = 0 < a) counts as -10 and one that appears
  (a = 0 < b) as +10, so these pairs stay in the medians instead of being dropped.
- **Positives** (accuracy): for cells and vessel segments, the number of truth instances (distinct instance ids, or
  3-D connected components with `--instance-connectivity` when the truth has none, the same instances detection
  matches); for regions and layers, the number of views where the class is
  present. A split or stratum where a foreground class has 1 to 29 positives (`--min-positives`, default 30, as in
  QA.md) is not summarized as a single number: no balanced accuracy, macro-F1, MCC or PR-AUC, only per-class numbers.
  A stratum with no foreground positives (empty views) reports false positives only.
- **False positives on background** (accuracy): the share of truth-background voxels predicted as any foreground
  class, the predicted foreground fraction, and the number of views with any false-positive voxel; for strata without
  positives, also the share of voxels predicted as each absent class. Balanced accuracy, macro-F1 and MCC cannot show
  false positives on an empty view, so these numbers are reported overall (with a CI) and per stratum.
- **Background classes**: a model with several (`background`, `empty`, ...) is evaluated with them merged into one,
  so predicting any of them on a truth-background voxel is correct.
- **Undefined MCC** (constant truth or prediction) is null in the JSON, in both the multiclass and the binary
  metrics, never 0.
- **PR-AUC and ROC-AUC, and their CIs**: one estimator gives the estimate and every bootstrap draw (see
  [ROC-AUC](#roc-auc) below).
- View classifiers (such as `tiny3d` of `anyzoom.checks.unet`, which outputs one class per view): scale and contrast report
  whether the predicted class stays the same (`same_top`) and the total-variation distance between the probability
  vectors. Empty-view behavior reports the probability on foreground classes.

## Instance detection, boundary error and ROC-AUC

These are part of the accuracy family: they compare the model with human or consensus labels, so they are accuracy
(on the gold set or a held-out subject), never consistency. Each is computed per view, summed or averaged over the
views of a split, and given a 95 % cluster-bootstrap CI over the same clusters as the split's other numbers (donors,
else acquisitions; never views or voxels). Strata get point estimates. Defaults can be changed with
`accuracy(..., shape=ShapeOptions(...))` or the CLI options below; the report records them under
`families.accuracy.settings.shape`.

**Two conventions to know before reading a detection score:**

- **AP_DSB is not COCO AP.** `ap_dsb` is the fixed-threshold score of the 2018 Data Science Bowl, as Cellpose and
  StarDist report it: AP(t) = TP / (TP + FP + FN) at IoU threshold t, averaged over the thresholds. The model's
  instances have no confidence score, so nothing is ranked, and the report does not call it mAP. Reports written before
  the rename used the key `map`; `instances.summarize` still writes `map` as an alias, and `render` reads either.
- **Truth without instance ids counts touching objects as one.** Its true instances are then the connected components
  of the class (26-connected by default). Two cells that touch become one true instance, which changes the positives
  and every detection score. The report shows a warning for each such class, with the number of views; `report.json`
  has it in the split's `warnings` and in `views_without_ids` of the detection entry, and `accuracy()` raises a Python
  warning. To avoid it, give the label set instance ids.

**Instance detection** (`instances.py`), for the instance classes (`nucleus_soma`, `vessel_segment` and the model's
object classes). The true instances are the instance ids of the label set (or its connected components when it has
none), restricted to the annotated voxels. The model's instances are the connected components of its predicted class
inside the annotated voxels (26-connected by default; `--instance-connectivity face` for 6). The same setting makes
the true instances of a label set without ids, and the positives of the split and its strata are counted on those same
maps, so the summary and the detection table always count the same objects and flag the same minimum (#132: a diagonal
line of 30 voxels is 30 nuclei with face connectivity and one with full connectivity, in both). So a model's object
outside the annotated part of a view is neither a hit nor a false positive.

- **Matching by IoU**: one to one, pairs need IoU >= the threshold, and the matching maximizes the number of pairs,
  then their summed IoU. At thresholds of 0.5 and above, greedy matching by decreasing IoU gives exactly that
  optimum: instances within one label map are disjoint, so an instance overlaps at most one other with IoU > 0.5
  (and at IoU exactly 0.5 only as two halves inside it, which tie). Below 0.5, the Hungarian algorithm
  (`scipy.optimize.linear_sum_assignment`) runs on each connected group of candidate pairs.
- **Reuse**: `anyzoom.checks.truth.instance_agreement` (used by `anyzoom.checks.voxels` for its instance F1 at IoU 0.5, and by
  the reference-agreement family) matches greedily too. The new matcher gives the same matched / unmatched counts and
  mean IoU at every threshold >= 0.5 (tested on random label maps), so one implementation could serve both without
  changing any training number. `labels.py` and the training code are left unchanged here; pointing
  `instance_agreement` at `instances.match_iou` is a one-line follow-up for its owners.
- **Matching by centroid distance** for point-like classes (`nucleus_soma`): centroids in micrometers (voxel centers
  at (i + 0.5) x voxel size, so anisotropic voxels count correctly), pairs at most `--centroid-max-um` apart (default
  5 um, about a soma radius), the most pairs, then the smallest summed distance. A cell is one voxel or less from
  level 2 on, where IoU says little and the centroid still does; raise the distance for coarse levels.
- **Scores**: precision, recall and F1 at the first threshold (`--iou-thresholds`, default 0.50, 0.55, ..., 0.90, as
  QA.md asks), per threshold, and **AP_DSB** (`ap_dsb`, above).
- **Splits and merges**: a predicted instance belongs to the true instance that holds more than half of its voxels
  (`--split-merge-fraction`, 0.5 to 1). A true instance with two or more predicted instances is a split. A predicted
  instance holding more than half of each of two or more true instances is a merge. More than half of an instance can
  lie in at most one other, so no tie is broken and the counts do not depend on the ids (tested).
- **Counts per area against truth**: the numbers of true and predicted instances, their ratio (with a CI), and both as
  densities per mm^3 of annotated voxels (per mm^2 for single-plane views).
- A class with 1 to 29 true instances in a split is flagged `below_minimum` (QA.md); its numbers are still shown, since
  they are per class. ROC entries carry the same flag, counted in the class's positives unit (instances, or views for
  region classes), and `report.html` marks both "(below minimum)".

**Boundary error** (`boundary.py`), for the other foreground classes (tissue, cortex, white matter, layers):

- A boundary voxel of a class is a voxel of it with a face neighbor that is annotated and of another class. Neighbors
  outside the view or outside the annotation do not count: the edge of a crop, or of the annotated part of it, is not a
  boundary of the region. So boundaries are measured only where the annotation covers both sides; an unannotated band
  along an uncertain boundary leaves nothing to measure there (tested).
- Distances run between voxel centers, from each boundary voxel of one side to the nearest boundary voxel of the
  other, with the voxel size as sampling (`scipy.ndimage.distance_transform_edt`), so anisotropic voxels are handled.
- **ASSD** (average symmetric surface distance) pools the distances of all boundary voxels of both sides over the
  views of the split. **HD95** is, per view, the larger of the two directed 95th percentiles (the convention of MONAI
  and DeepMind's surface-distance package), averaged over the views. The **boundary F-score** at `--boundary-tol-um`
  (default 50 um) counts the boundary voxels within the tolerance of the other side's boundary, pooled.
- When only one side has a boundary in a view (an empty prediction or an empty truth), its distances are set to the
  view's diagonal, the largest distance in it, and the view is counted as one-sided; its F-score contribution is 0.
  When neither side has a boundary (the class is absent from both, or fills the annotated voxels in both), the view
  is left out and counted.
- One tolerance in micrometers is used for every level. At levels 5-6 a voxel is 70-230 um, so read the boundary
  F-score per stratum (level band) there.

<a id="roc-auc"></a>**ROC-AUC** (`roc.py`), per class one-vs-rest, for models that give probabilities:

- The estimate is the Mann-Whitney statistic: the probability that a random positive voxel scores above a
  random negative one, ties counting one half. It is reported next to PR-AUC and its floor (the prevalence), as
  QA.md asks ("ROC-AUC only alongside PR-AUC"), never alone. Macro ROC-AUC (over the classes present) joins macro
  PR-AUC in the split's summary and its CI, and is withheld below the minimum of positives like the other
  single-number summaries.
- ROC-AUC does not depend on prevalence: at 1 % prevalence a model can reach 0.99 while most of its positive calls
  are wrong. To make it prevalence-aware, each class also gets `fpr_max` = min(1, prevalence / (1 - prevalence)), the
  false-positive rate at which false positives equal all the positives (beyond it, precision is below 0.5 even at
  full recall), and **McClish's standardized partial ROC-AUC** over FPR in [0, fpr_max]: 0.5 is chance and 1 is
  perfect, and with balanced classes it equals ROC-AUC.
- **The estimate and its CI use one estimator** (#115), for PR-AUC, ROC-AUC, the partial AUC and their macro averages.
  Scores are counted per view in groups, and the same function turns the counts of all views, or of a bootstrap draw,
  into the metric. Each distinct score of a positive is a group, and so are the negatives between two of them. This
  loses nothing, so the numbers equal the exact ones, ties included (tested on every draw). A class with more than
  4,096 distinct positive scores uses 4,096 of them at even ranks, in the estimate and the draws alike; ROC-AUC then
  differs from the exact value by less than 0.00013.
- Before, the estimate was exact and the draws used 512 fixed bins. A model whose scores all lie near 1 then got an
  interval of 0.50 to 0.50 around an ROC-AUC of 0.79. Reports written before this change have `binned_est` for the old
  value.
- **A percentile interval can still miss its estimate**, when the statistic is biased under resampling. That is
  information, so the interval is never moved. It did not happen in 800 intervals over 100 random cases, where the 512
  bins missed 279.

In `report.json`, each accuracy split has `detection` (per instance class), `boundary` (per region class) and `roc`
(`per_class`) blocks, each with its `ci`, plus `shape_ci` (clusters and replicates). The per-class report gains
`roc_auc`, `roc_auc_floor`, `roc_pauc_std` and `roc_fpr_max` next to `pr_auc` and `pr_auc_floor`, and each stratum gains
`detection` and `boundary` point estimates. `report.html` shows the three tables under each split; the card section
adds a macro ROC-AUC column and instance-detection and boundary-error tables.

Cost: on 48 synthetic views of 16 x 128 x 128 voxels per task (cells with 60 instances per view; regions with one
boundary), the accuracy family with these metrics and 1000 replicates took about 5 s and 1.4 GB on CPU (Slurm job
33384872). The bootstrap reuses per-view counts, distances and score histograms, so it never revisits voxels.

## How the scale family handles the field of view

A zoom stack crops the same physical center at levels 0-6. Each level is 16 x 128 x 128 voxels, so the field of view
doubles with each level. The comparison uses only the region both views cover. For adjacent levels, that region is
the whole finer view and the central 8 x 64 x 64 voxels of the coarser one. A pair is skipped if the coarser region is
narrower than `--min-common-vox` (8) voxels in-plane, which keeps pairs up to 4 levels apart. A model's declared range
matters here. A cell model finds nothing at level 4, where a cell is smaller than a voxel. Restrict `--levels` to the
range the model claims; pairs outside it are reported as `both_empty`, not as consistent.

## Cutoffs: nested, subject-grouped cross-validation

For probabilistic outputs, each foreground class gets a probability cutoff (that class against the rest). The objective
is declared before the run: `--objective mcc` (the default), `f1` or `balanced_accuracy`.

- Folds hold out whole groups: donors by default, or acquisitions when there are fewer than 3 donors (the cutoff
  result names its `group_unit`). Folds never split the views of one acquisition, and never voxels.
- **Outer loop**: for each outer fold, the cutoff is chosen on the other groups only, by an inner group-wise CV. The
  chosen cutoff maximizes the objective averaged over the inner held-out folds; ties go to the cutoff nearest 0.5. It
  is then applied to the held-out groups. The pooled held-out numbers estimate how the whole procedure does on new
  subjects. For a fixed grid of cutoffs, the inner CV amounts to maximizing the group-averaged objective on the
  training groups.
- **With a tuning set** (`--tune-truth`, labels from training subjects): the nested CV runs on the tuning set. The
  final cutoff (chosen on all tuning groups) is then applied unchanged to each evaluation split. The run fails if the
  tuning set shares a donor or a view with the evaluated items, or if donors are missing so this cannot be checked.
- **Without a tuning set**: the nested CV runs inside each evaluation split, and only its outer-fold numbers are
  reported. Cutoffs are never chosen on the gold set and then reported on it.
- At least 3 groups (donors, else acquisitions) are needed. With fewer, the cutoffs report "not run" and only argmax
  results are given.

## Models

A model is a Python callable `fn(volume, voxel_um)`. `volume` is a (z, y, x) float32 array of log(I+1), where 0 means
no data. `voxel_um` is (dz, dy, dx) in um. The callable returns one of:

- `(C, z, y, x)` probabilities;
- `(z, y, x)` integer labels;
- `(C,)` probabilities or an integer for the whole view.

Wrap it with `anyzoom.checks.models.EvalModel(fn, classes, background=..., object_classes=...)`.

| `--model` spec | adapter |
|---|---|
| `torch-run:RUN_DIR` or `torch-run:CKPT.pt` | a run of the former training code (config.yaml + newest readable checkpoint; `anyzoom.checks.unet.build`). The input is normalized as in training (p01 -> 0, p99 -> 1 over data voxels, `anyzoom.checks.normalize`). The spacing input is log2 um, passed when `forward` takes `spacing`. Class names are the bank strata for `data.task: tissue`. `models.torch_model(module, classes, pad_multiple=...)` wraps any module. |
| `onnx:PATH` | onnxruntime (optional dependency; the adapter raises a clear ImportError without it). Input `x` (1, 1, z, y, x), optional second input spacing (1, 3). Class names come from `--classes` or `PATH.json` (`{"classes": [...]}`). |
| `builtin:otsu-tissue`, `builtin:log-blobs`, `builtin:voxel-blobs`, `builtin:constant` | baselines and controls. Otsu tissue is a contrast-robust region baseline. log-blobs detects cells at a fixed physical radius (5 um; it finds nothing once sigma is under 0.7 voxels). voxel-blobs uses a fixed voxel scale: it is a negative control that the scale family must flag. constant gives a floor for every metric. |
| `python:package.module:factory` | any factory that returns an `EvalModel`, for models that need custom code. |

## Running it

```bash
# seconds, no data: the committed public sample (21 zoom stacks, levels 0-6, one plane each)
python -m anyzoom.checks run --model builtin:otsu-tissue --public-sample --out out/otsu

# ORCD: held-out splits of the bank (default heldout_subject + heldout_slab), with reference models
python -m anyzoom.checks run --model torch-run:$ANYZOOM_WORK/runs/unet-xxxx \
    --bank-dir $ANYZOOM_WORK/snapshot-bank/v1 --reference builtin:otsu-tissue --levels 0-6 --out out/unet

# once people have labeled views of the bank (one truth file per view, written by anyzoom.checks.truth.write_truth)
python -m anyzoom.checks run --model onnx:unet.onnx --bank-dir ... --truth gold/ --truth-set regions \
    --tune-truth tune/ --objective mcc --out out/unet-gold

python -m anyzoom.checks render out/unet/report.json      # re-render HTML / Markdown from the JSON
```

Run bank evaluations in a Slurm job (CPU is enough for the built-ins and programs; use `--device cuda` for large
models). Useful options:

- `--levels`, `--stains`, `--tissues`: select views.
- `--max-stacks`: the first N zoom stacks per split.
- `--max-views`: subsample views for the contrast, empty and reference families.
- `--n-boot`: number of bootstrap replicates.
- `--min-positives`: positives per foreground class needed to summarize a split or stratum (default 30).
- `--iou-thresholds` (default 0.50-0.90 in steps of 0.05; the first is the headline threshold), `--centroid-max-um`
  (5), `--split-merge-fraction` (0.5), `--instance-connectivity` (`full` or `face`): instance detection.
- `--boundary-tol-um` (50): tolerance of the boundary F-score.
- `--families`: run a subset of the families.

Outputs in `--out`:

- `report.json`: schema `anyzoom.checks.report` 1.0.0. It holds per-row details and aggregates for every family, the
  model description, a data summary (counts per split, stain, level and stratum; sha256 of the manifest and split
  files), the settings, provenance (git commit, dirty flag, Slurm job, package versions) and the gate mapping. It
  records no host name and no command line. Paths are made relative: to the repository, else `$ANYZOOM_WORK/...`, else
  `~/...`, else `.../` plus the last two components.
- `report.html`: one file, inline CSS and SVG, no scripts, nothing fetched. It has a summary table and dot-and-interval
  charts for scale and contrast, with the tables as the table view. It follows the light / dark system setting.
- `card-section.md`: `## Evaluation (anyzoom.checks)` with "Consistency, not accuracy" and "Accuracy against human
  annotation" subsections and the limits of the run.

## Registry gates and model cards

`anyzoom.checks.report.gate_content(report)` maps a report to the per-model format of
`docs/models/gates/content.json` in sensein/allineate, which `scripts/model_gates/report.py` there reads. So a model that is to
run on the page is gated by the rules of its registry. With `ALLINEATE` as a checkout of sensein/allineate:

```bash
python -m anyzoom.checks run --model onnx:unet.onnx --bank-dir ... --out $ALLINEATE/docs/models/eval/unet \
    --registry $ALLINEATE/packages/app/site/models/registry.json --gate-content $ALLINEATE/docs/models/gates/content.json --gate-model-id unet
cd $ALLINEATE && python scripts/model_gates/report.py --apply   # needs a registry entry with id "unet" and gate_report / card paths
```

| gate | harness source | passes when (thresholds from `src/anyzoom/checks/gates.json`, or `--registry`) |
|---|---|---|
| detects_something | overview: every view of the cortex and white-matter strata (tissue interior) | each has a non-empty result |
| empty | empty family, synthetic kinds in `gates.empty.views` | worst foreground fraction <= `max_foreground_fraction` |
| intensity | contrast family, transforms in `gates.intensity.transforms` (noise is reported but not gated) | min IoU >= `min_iou` and every ratio in `density_ratio` |
| levels | scale family, adjacent level pairs within `--levels` | every ratio in `gates.levels.density_ratio` |

Coverage and time measure the browser path and are not produced by the harness; their scripts left with the programs that they measured
(#646). A model gated only through the harness therefore stays `experimental`, which is the decision rule of #6.

No registry gate uses the accuracy family, including the new detection, boundary and ROC numbers. The registry has
no accuracy gate, and QA.md sets no pass/fail cutoff on agreement (point 4). They reach the report and the model card,
not `gate_content`, which is unchanged.

If `docs/models/eval/<id>/card-section.md` exists, `scripts/model_gates/report.py` appends it to the generated card of model `<id>` (both in
sensein/allineate).

What the harness does:

- It runs on bank views from several acquisitions and the held-out splits.
- It covers every adjacent level pair in the selected range.
- For 16-plane views, it counts objects per mm^3 in 3-D.
- It keeps the bank's no-data convention: 0 stays 0, and data stays data (raw value at least 1) after an
  intensity map.

## Tests

`tests/test_checks.py` runs on CPU, with no network and no bank shards, in about 25 s. It covers:

- known-answer synthetic scenes. A scene oracle passes the scale family, the voxel-scale detector fails it, and Otsu
  keeps IoU > 0.95 across levels and monotone intensity maps, where a fixed threshold fails.
- empty views.
- reference agreement.
- strata agreement on the public sample.
- accuracy from truth files: pseudo labels are refused, the class hierarchy is applied, nested CV folds never
  share groups, tuning-set cutoffs are applied, and fewer than 3 groups gives "not run".
- with one donor, CIs and cutoff folds use acquisitions; with one acquisition there is no CI; `view` is refused.
- positives counted as instances (by id, and by connected components without ids) or views; splits and strata under
  the minimum get no single-number summary.
- false positives on empty views, merged background classes, null MCC where undefined, and the tuning / evaluation
  disjointness check (in the API and the CLI).
- no host name and no absolute paths in report.json, report.html and the card section.
- the bootstrap shortcuts against `anyzoom.checks.metrics`.
- the torch-run, dense torch and ONNX adapters (ONNX vs torch parity; skipped without onnxruntime).
- the CLI end to end. The HTML is self-contained, and `render` reproduces it from the JSON.
- the gate mapping.

`tests/test_checks_units.py` covers the helpers and edge branches. `tests/test_checks_metrics.py` (40 test
functions, 94 cases, about 30 seconds) covers instance detection, boundary error and ROC-AUC:

- known answers: a perfect match, a split, a merge, empty prediction or truth (both for detection and boundaries), a
  shift by 1, 2 or 4 voxels along each axis with anisotropic voxels (ASSD = HD95 = k x voxel size, the boundary F-score
  switching at the tolerance), crop edges and unannotated bands that are not boundaries;
- brute force on small random cases: Hungarian matching and point matching against every one-to-one matching,
  splits and merges from their definition, boundary voxels, ASSD, HD95 and boundary F from all pairwise distances;
- greedy matching equal to Hungarian at IoU >= 0.5 and to `labels.instance_agreement`, and greedy not optimal below;
- ROC-AUC equal to the Mann-Whitney statistic (with ties), the histogram version equal to the exact one on binned
  scores, and the partial AUC reacting to prevalence where ROC-AUC does not;
- invariance of every detection count to relabeling the instance ids;
- the accuracy family (detection with a merge, a split and the annotated part of a view; boundary error with a known
  shift; ROC-AUC next to PR-AUC, withheld below the minimum), the HTML and card sections, and the CLI end to end;
- the review cases of #131 and #132: five donors with all positives in one (recall 0.40 keeps its estimate, its
  interval is withheld with 1 of 5 contributing donors, the false-positive rate keeps all five) against positives
  spread over five donors (every metric gets its interval); the positives and the detection count the same truth
  instances, with the same minimum flag, for face and full connectivity and for explicit instance ids;
- the detection score under its name `ap_dsb`, and a report with the earlier key `map` rendering the same page.
- the estimate and every bootstrap draw against the exact estimators, with tied scores (#115), intervals that contain
  their estimate on 30 random cases, an interval that is not moved when it misses, and the warning for truth without
  instance ids.

The tests were run against deliberately broken versions of the code, one change at a time: greedy matching below
0.5, no IoU tie-break in the Hungarian matching, centroids at voxel corners, ties broken by id in splits and merges,
distances without the voxel size, HD95 from pooled distances, crop edges as boundaries, one-sided views dropped, ROC
ties as separate steps, `fpr_max` = prevalence, boundaries measured across unannotated voxels, and predicted instances
counted outside the annotation. Each broken version fails at least one test. Reversing the greedy order changes
nothing at IoU >= 0.5, as the argument above says it must; only the below-0.5 test notices it.

## Runs so far

One run on the bank's held-out splits (Slurm job 33306507, commit 603ae02, CPU, `--n-boot 1000`, CIs over
acquisitions). Its outputs are not committed. It is a smoke test of the harness on real views, not a model comparison:
the held-out splits have 6 acquisitions and 2 donors, so the intervals under-cover. The two `program:` models have since been taken out (#646).

| model | views | wall time | scale: adjacent-level log2 ratio (median) | in [0.5, 2] | worst contrast IoU | worst synthetic empty fg | gates (detects / empty / intensity / levels) |
|---|---|---|---|---|---|---|---|
| `builtin:otsu-tissue` | 294 | 1:18 | fg fraction 0.03 [-0.00, 0.08] | 0.81 | 0.88 (noise x4) | 0.98 | pass / fail / fail / fail |
| `builtin:voxel-blobs` (negative control, levels 0-3) | 168 | 0:19 | density -2.23 [-3.08, -1.74] | 0.20 | 0.05 (noise x4) | 1.00 | fail / fail / fail / fail |
| `program:hier_regions` (levels 2-6) | 210 | 6:08 | fg fraction 0.00 [0.00, 0.00] | 0.81 | 0.99 (noise x4) | 0.00 | pass / pass / fail / fail |
| `program:hier_cells` (YO and NN, levels 0-1, 16 views per family) | 56 | 4:33 | density -2.52 [-3.23, -1.90] | 0.13 | 0.43 (noise x4) | 0.04 | pass / fail / fail / fail |

The negative control fails every gate, as it should. Otsu labels most of a flat or saturated synthetic view as tissue.
`hier_regions` keeps a median IoU of 0.99, but in 63 of its 480 contrast rows one class drops below IoU 0.5. In 50 of
those the IoU is 0: cortex or white matter is in only one of the two predictions, or the two do not overlap. These
come mostly from the sulci, vessels, empty and level-5 cortex views. The cell program finds about 5x fewer cells per
volume at each coarser level, the same trend as the voxel-scale detector.

## What is not done

- **No accuracy on real data**: the gold set and the held-out-subject annotations do not exist yet (issue #10 protocol,
  annotation issues). The code path is tested on synthetic truth files only.
- **No gold-set manifest or version check**: the report cites the content hash of each truth file, but there is no released gold-set manifest to check them against yet.
- **Inter-annotator agreement next to model numbers** (the ceiling of QA.md) is left to the agreement step of #25
  (`anyzoom.checks.agreement`, from the raw author layers of merged annotations). It can reuse `instances.detect` and
  `boundary.boundary_stats` for pairwise object and boundary agreement. `allineate.labels.semantic_agreement` (in sensein/allineate) computes the
  semantic part, but the report does not include it yet. The card section says so under its detection and boundary
  tables.
- Instance detection and boundary error:
  - the model's instances are connected components of its predicted class: models that output instance ids (a
    distance or flow decoder, such as the U-Net's nuclei head in #12) need an instance output in `EvalModel`, which
    does not exist yet;
  - point annotations (`type: point` in the label schema) are not read as truth; centroid matching uses the centroids
    of the true instance masks;
  - AP_DSB has no score ranking (COCO-style AP would need a confidence per predicted instance);
  - the boundary tolerance is one number in micrometers for every level;
  - the reference-agreement family still reports object F1 at one IoU threshold (`instance_agreement`) and no
    boundary error; it is consistency either way.
- Accuracy for view classifiers: the label schema has no view-level truth.
- The flat (non-hierarchical) programs are not wrapped as reference models. Cellpose / StarDist / cellfinder /
  VesselBoost need their ONNX files, fetched at run time in the browser. Once those are on disk, they can be loaded
  with `onnx:` plus the right normalization.
- The public sample holds single middle planes as uint8 with a per-plane contrast stretch. It exercises the code, but
  numbers from it describe that rendering, not the 16-plane float views.
- Bootstrap CIs over the bank's few acquisitions (6 per main stain in train; 3 per held-out split) and 1-2 donors
  under-cover, and with fewer than 5 clusters they are withheld (estimates only). The report says so whenever there
  are fewer than 6 acquisitions or 3 donors.
- `torch-run:` reads the runs of the training code that was here until December 2026 (#646): `tiny3d` and `unet3d`, from the run's
  `config.yaml` and its checkpoints (`src/anyzoom/checks/unet.py`).
