# Analysis plan of the pilot evaluation

Written on 22 December 2026, before any encoder of the pilot was trained or evaluated (issue 27, directive 1). It can be changed
until the first evaluation starts. Later changes are listed at the end with their date and reason.

## Question
Does pretraining help to label structures in donors that the encoder has not seen, when few labels are available? The answer enters
gate A, which decides on the scale-up.

## Data
| Set | Role | Donors | What it can support |
| --- | --- | --- | --- |
| `cortical_layers` (MRI, labels by people) | primary | 12 | an interval and a test over donors |
| Development donors I55, I63, I64, EXC022 of DANDI:000026 (MRI, labels by people) | choice of settings only | 4 | a check of settings, no statement about new donors |
| `subcortical_nuclei` (diffusion MRI, labels by people) | second set of gate A | 2 | the direction of the effect in each donor; no interval |
| `supersynth` (MRI, labels by a network) | secondary, reported as agreement | 2 | as above |
| `oct_vessels`, `hipct_fibers`, `uct_axons` | not in the comparison | 1 each | nothing about new donors: adapting and testing would use the same acquisition |

All these donors are held out from pretraining (`configs/heldout.yaml`). The pretraining data come from **three donors**: MITU01,
whose two hemispheres are the subjects `sub-MITU01` and `sub-MITU01h3` (light-sheet), S01 (MRI), and Hb2 (HiP-CT). The primary set
is MRI at 0.12 to 0.15 mm. **A positive result therefore says nothing about light-sheet, X-ray, or OCT.** Labels of several donors
do not exist for them, and new annotation is on hold (issues 2 and 23).

## Primary comparison
- **Models:** ViT-S of run 1a and ViT-B of run 2a, each against the same architecture from random weights.
- **Adaptation:** the whole encoder is trained with the decoder (`full`). A frozen random encoder would be a weak opponent.
- **Labels:** 10 % of the labeled sections of the training donors.
- **Measure:** mean Dice over white matter, infragranular, and supragranular layers in the test donor.
- **Unit:** the donor. Each of the twelve is the test donor once, with one validation donor and ten training donors. Results of a
  donor are averaged over seeds first. The twelve models share training donors, so the donors are not fully independent; the interval
  can be somewhat too narrow.
- **Estimate:** the mean paired difference with its 95 % bootstrap interval, and the p-value of a sign-flip test over donors.
- **Several tests:** two models, corrected by Holm's method: the smaller p-value has to be below 0.025 and the larger one below
  0.05.
- **Relevance:** a mean difference below 0.02 Dice is reported as too small to matter, whatever its p-value.

## Gate A
All of these are needed for "proceed":

1. The loader keeps the GPUs busy for more than 80 % of the time in the runs of the pilot.
2. ViT-B or ViT-S passes the primary comparison (10 % of the labels) with a difference of at least 0.02 Dice. Satra confirmed
   this threshold on 22 December 2026, before the first pilot run.
3. For the same model, the difference at 10 % of the labels is above 0 for both donors of `subcortical_nuclei`. This replaces the
   interval on a second set, which two donors cannot give.

If 2 holds and 3 does not, or the other way round, the result is inconclusive. If 2 fails, the report recommends a change of the
design or a stop. Satra decides.

## Secondary comparisons
Reported with intervals and uncorrected p-values, as hints for the design and not as findings:

- The primary comparison at 1, 5, 25, and 100 % of the labels, and with a frozen encoder.
- One change at a time on `cortical_layers`, at 10 % of the labels, `full` and `frozen`: conditioning (1a against 1b), planes with
  slabs and cubes against slabs and cubes only (1c), mask ratio (1d), normalization (1e), context crop (1f), and OpenMind weights
  (2c against 2b).
- Scores of each class, and the F1 of objects or the error of the density where a set has objects.
- Labels from a few example views without training (`docs/incontext-evaluation.md`).
- The references DINOv2 (frozen) and SwinUNETR (from random weights), on the same crops. They give a scale and are not candidates.
- Checks without labels: agreement between neighboring levels, stability under changes of the display, and empty views.
- Reconstruction loss on tissue of the held-out donor SChmi53 (light-sheet) and of Hb1 (HiP-CT), against the loss on the
  validation crops of the training donors at equal modality, geometry, and voxel size (`anyzoom transfer`).

The first report has transformers only (runs 3a and 3b are postponed). It can say whether pretraining helps a transformer, and not
whether a transformer is the better choice.

## Settings
- `anyzoom finetune` with its defaults: sections of 1.6 mm, crops of 80 x 80 x 80 voxels at level 0, patches of 8 x 8 x 8, 1,000
  steps, and the learning rates 1e-3, 3e-4, and 1e-4. The validation donor chooses the learning rate and the step, for each arm by
  itself.
- One seed for `cortical_layers`, because twelve donors matter more than repeats, and three seeds for `subcortical_nuclei`.
- The first ten cells give the cost. If the whole grid would exceed 200 L40S GPU-hours, the 25 % and 1 % columns are left out
  first, then the secondary comparisons on `subcortical_nuclei`. The primary comparison is not reduced.
- A cell that fails for a technical reason is repeated with the same seed. No result is left out for its value.
- Test donors are scored once. The settings of the pretraining are chosen from its validation crops and from the development donors
  (next section), not from the evaluation sets (issue 26).

## Choice of settings of the pretraining
Fixed on 23 December 2026, before the first run on the shard list `pilot-v2` and before any label was scored. It decides on the
sampling, the size of the model, and the learning rate (issue 26).

### Score R
The reconstruction loss on the fixed validation crops of the shard list, with the same masks for every run. Lower is better.

1. A cell is a dataset and an octave of the voxel size of the crop: the geometric mean of its three sides, from 2^n up to 2^(n+1)
   um.
2. The loss of a cell is the mean over its crops. A cell counts if the list has at least 40 crops for it. With the fixed masks, 11
   of the 2,119 crops, all HiP-CT, have nothing to predict at one of the ratios. They still count as crops of the list.
3. The mean over the cells of a dataset, then over the three datasets, then over the mask ratios 0.5 and 0.75, is R.

R is read at the end of a run. It is compared only between runs on the same list with the same patches and the same normalization.
Every octave counts equally, whatever its share of the training crops, so R by itself favors a balanced sampling. Point 3 of the
rule is there for this reason.

### One input for all runs
Every run on `pilot-v2` gets the same input, whatever its group, sampling, size or rate:

| Setting | What it does | Why |
| --- | --- | --- |
| `data.even_light: ${ANYZOOM_ROOT}/pool/pins/pilot-v2.even-light.npz` | corrects the uneven light of light-sheet slabs | light that varies along the strips is not tissue |
| `data.voxel_heights: measured+inferred` | replaces wrong voxel sizes | the stated sizes are known to be wrong by up to 12 % |
| `data.crop_offset: true` | keeps the detail of bright crops | half precision loses up to 8 % of the spread of a HiP-CT crop |
| `data.loader_code: compiled` | one code cuts all crops | compiled code and torch round differently |

Training blocks, validation crops and the held-out region are treated alike. `anyzoom compare` refuses runs that differ in one of
the four, and runs on `pilot-v2` that lack one. Losses of run 1a, which had none of them, cannot be compared with these.

- **Light.** The file comes from `anyzoom light-table` for this list, with the corrections of `datasets/000108/illumination` in
  sensein/allineate at commit `050a62a`; its SHA-256 begins with `7a1ae7b7adb2`. Slabs without a correction stay as stored, in all
  runs the same: 10 % of the light-sheet training blocks, 17 % of the validation crops, and 24 % of the crops of the held-out
  region, most of them from slab 104 LEC. The loss of that region is therefore reported twice, over all crops and over those with
  even light, against the same kind of validation crops. Fixed before any result: the number over all crops is the result, and the
  other stands beside it to show how much the missing corrections matter. Neither enters the rule.
- **Voxel sizes.** MITU01 is measured. For NN, LEC and YO of `sub-MITU01h3` the ratio is measured and the absolute size inferred.
  The sizes of IBA1, SST and NPY of `sub-MITU01h3` are an assumption: it changes 693 training blocks, all IBA1, and leaves 8,650 as
  stated. Satra decided on 23 December 2026, before any result, that all runs of the first round use the corrected sizes,
  also for `sub-MITU01h3`. The cells of R go by the stated sizes, as in the shard list, in all runs the same.

### Rule
A setting replaces the reference only if all of these hold:

1. **Size of the gain.** R, averaged over seeds 0 and 1, is lower by at least 1 % of the reference, and by more than 2 s. Here s is
   the standard deviation of R over the three seeds of the reference with the present sampling at 3 M crops. With two seeds, 2 s is
   twice the standard error of the difference.
2. **Every seed.** The sign is the same for each seed.
3. **Nothing gets worse.** The part of R of no dataset is worse by more than 1 %, and neither is the loss of light-sheet level 0 or
   level 1.
4. **Labels.** With a frozen linear probe on the four development donors, leaving one donor out, the mean Dice is not lower by more
   than 0.01. This point counts only if the probe can tell a trained encoder from brightness: on run 1a the features of the trained
   encoder have to be better than local brightness and contrast over the whole crop.

Otherwise the simpler setting stays: the present sampling, and the smaller model. If 1 to 3 hold and 4 fails, the result is
inconclusive. If the probe cannot be used, 1 to 3 decide, the report says so, and settings that change the loss itself (mask ratio,
weights in the loss) are not compared.

- **Seeds.** The reference has seeds 0, 1 and 2. Every other sampling and every size has seeds 0 and 1. No seed is added after a
  result is seen.
- **Smallest gain that can be detected:** the larger of 1 % and 2 s / R. It is reported with every comparison. If s is above 0.5 %
  of R, a gain of 1 % cannot be detected, and "no difference found" then does not mean "no difference".
- **Runs that are compared** have finished and are equal in the shard list, the tables for even light and voxel heights, the loader
  code, the length, the loss and the crops of every cell. Runs of one group differ only in the seed. The runs that give s may
  differ from the reference in length, sampling and learning rate, because s is measured once, always with the present sampling. For
  runs of 10 M crops at another rate this s is only an estimate.
- **Two samplings that pass:** the balance over scales (A1) stays, unless the balance over scales and techniques (A2) passes the
  same rule against A1.
- **Learning rate of a size:** the rate with the lower R at 3 M crops, seed 0. This is a choice among equals and not a
  replacement, so the rule does not apply to it. Sizes are compared at 10 M crops, each at its own rate.

### Stop rules
- **A run** stops if the gradient alarm is set, if a loss is not finite, or if R rises at three validations in a row after the
  warm-up. It is reported and not started again with other settings.
- **After the three seeds of the reference:** stop if the standard deviation of R is above 1.5 % of R. Only a gain above 3 % could
  be detected then.
- **After the samplings:** if neither A1 nor A2 passes, the present sampling stays, and the sizes are compared with it.
- **After the sizes:** if no larger size is better by 1 %, ViT-S with 12 blocks stays.
- **Overfitting:** a size is dropped if its training loss falls while its validation loss rises, for any dataset. In numbers: the
  validation loss of the dataset ends more than 1 % above its lowest value after the warm-up, and its mean training loss before the
  last validation is lower than before that lowest value. For samplings this is reported and decides nothing.
- **No verdict:** if a stop rule applies to any run of a comparison, the comparison gives no verdict and names the run and the
  rule. All rows of the logs count, also those that a restart repeated. The simpler setting then stays, and nothing is run again
  with other settings.
- **Cost:** a report at 45 H100-hours. A run of 30 M crops needs its own approval.

### Region held out within a donor
Slabs 90 to 107 of `sub-MITU01`, with all stains, sessions and levels, are in no training block of `pilot-v2`. The slabs on both
sides, 85 to 89 and 108 to 112, are left out as well and used for nothing. The loss there is compared with the loss on the
validation slabs, at equal voxel size. It says whether the encoder carries over to another part of the same brain. It says nothing
about new donors, the other hemisphere shows the mirrored anatomy and is trained on, and these slabs were also prepared as one
group (issue 92), so the place and the preparation cannot be told apart. It is reported apart and does not enter the rule. Run 1a
was trained on these slabs.

The ends of the MRI and the HiP-CT scans that serve for validation are blanked in every training block at every level, with a gap.
Before, blocks at coarse levels showed them. The HiP-CT scans of one hemisphere show the same tissue at several voxel sizes, so the
validation tissue of one scan is blanked in all the others too, by the positions that the archive publishes. These were compared
with the images: the largest error found is 0.6 mm, and the gap allows for 1 mm.

### Limits of the validation crops
- **Neighbors.** Consecutive light-sheet slabs lie 2.0 mm apart by the positions in the files, with no gap. Validation slabs 20,
  115 and 150 of `sub-MITU01` have direct neighbors in training. They are other pieces of tissue, but near ones. Only the region
  held out within the donor has a gap, of about 10 mm on each side.
  The light-sheet part of R is therefore reported beside the loss in that region.
- **Octave of the block and of the crop.** Sampling goes by the voxel size of a block, and R by that of the crop after the zoom.
  Light sheet at 128 to 256 um has 40 validation crops but no training blocks of that octave, only blocks of finer levels whose
  voxels the zoom makes larger.
- **Coarse levels of the archive.** Which filter made them was not checked. The nearest training voxel is at least 7 voxels of the
  coarser level away from a validation crop, so only a wide filter could carry tissue across.
- **MRI at 128 to 256 um.** Its training blocks cover the tissue of about 3 distinct blocks. In 3 M crops each of these is seen
  about 11,100 times with the present sampling and with A1, and about 4,600 times with A2. The encoder may learn them by heart.
  The loss of this cell is therefore also reported by itself and over the training time. It still counts in R.
- **MRI.** The scan is one brainstem. Whether its donor is also one of the light-sheet or HiP-CT donors is not known. It cannot
  show the held-out slabs, which are from a hemisphere.
- **Reproducibility.** Batches are the same on one CPU type. Between types a few voxels differ slightly. Runs that are compared
  should use the same GPU and CPU type where possible, and each run records both.

### Later
The same tissue of one hemisphere is scanned at 15.7, 7.9, 2.4, 1.8 and 0.86 um. That allows a rare test of what the size input does:
true resolution against down-sampled images of the same place. No work on this now.

### Test with three inputs
On frozen features, with the same labels and the same linear head: local brightness and contrast without a model, the encoder with
random weights, and the trained encoder. The second minus the first is what the architecture gives, the third minus the second
what the training gives.

It runs on the four development donors, first with run 1a. The settings of the test are tuned on the same donors, so it is an early
check and no evidence about new donors. It is reported as differences for each donor, without a p-value. All twelve donors of
`cortical_layers` stay closed until gate A.

**Which table decides** (23 December 2026). The test gives two tables, and the main one decides: two donors train the head, depth
and weight decay are chosen on a third, and the fourth is scored. "Trained features are better than brightness" means that the
mean Dice over the three classes, without background, is higher than with brightness and contrast over the whole crop in at
least 3 of the 4 donors, **and** that the mean of the differences of the donors is above zero. "Trained is better than random"
is defined the same way, with the mean over the random networks. The second table, with the settings tuned on the donors that
are scored, decides nothing, and neither does the repeat on 64 principal components.

**Result with run 1a** (23 December 2026, code `c2f838e5`). By the definitions above, trained features are better than brightness
and contrast over the whole crop, and better than random weights, each in 4 of 4 donors.

| Input | Mean Dice (range over donors) | Balanced accuracy | MCC |
| --- | --- | --- | --- |
| Most frequent class | 0.185 (0.180 to 0.188) | 0.333 | none |
| Brightness of the patch | 0.688 (0.627 to 0.726) | 0.694 | 0.554 |
| Brightness and contrast of the whole crop | 0.759 (0.708 to 0.793) | 0.754 | 0.645 |
| Random weights, 3 seeds | 0.682 (0.579 to 0.801) | 0.692 | 0.556 |
| Trained weights | 0.796 (0.746 to 0.832) | 0.796 | 0.703 |
| Ceiling: one true label per token | 0.878 (0.846 to 0.896) | 0.878 | 0.818 |

| Donor | Random minus brightness | Trained minus random | Trained minus brightness |
| --- | --- | --- | --- |
| I55 | -0.004 | +0.042 | +0.038 |
| I63 | -0.213 | +0.251 | +0.038 |
| I64 | +0.008 | +0.031 | +0.038 |
| EXC022 | -0.094 | +0.130 | +0.035 |

![Dice of each donor and class for brightness and contrast, random weights and trained weights, with the ceiling](figures/three-inputs-dice.png)

- The classes are white matter, infragranular and supragranular layers, with a prevalence of 0.383, 0.349 and 0.268.
- The gain over brightness is small, and the architecture alone does not give it: random weights are no better than brightness.
- With 64 principal components, which decides nothing, trained minus brightness is +0.016 to +0.071.
- **Limits:** four donors, MRI only, no claim of significance, and no evidence about new donors or about light sheet. In 2 of the 4
  donors the head on the brightness of the patch did not converge in 300 steps, and in one donor the head of one random network.
  For two donors the weight decay chosen for the trained features lies at the end of its grid.
- The shard list of run 1a has none of these donors: its MRI is DANDI 000243 only.

## Changes
All on 23 December 2026. When they were made, no run on `pilot-v2` had started, and no encoder of the pilot had been scored
on labels.

- **A cell needs 40 crops,** not 30, before it counts in R. Reason: 40 is what the shard list aims for in every cell. One cell stays
  below it, HiP-CT at 256 to 512 um with 9 crops, and does not count under either number. Set before any R was read.
- **HiP-CT tissue shared by several scans** is blanked in all of them. Reason: the validation tissue of one scan was in training
  blocks of another, which would have made HiP-CT losses look too good, most for a sampling with more HiP-CT.
- **Seeds** are fixed: 0, 1 and 2 for the reference, 0 and 1 for all others. Reason: the rule spoke of "common seeds", so a seed
  could have been added after a result. Set before any R was read.
- **The limit of the spread is relative:** 1.5 % of R, not 0.01. Reason: the gain is relative too. At the expected R of about 0.65
  the two are about the same, so the rule is no easier than before. The smallest gain that can be detected is always reported. Set
  before any R was read.
- **Overfitting and "no verdict"** are defined in numbers, as `anyzoom compare` applies them. Reason: a review found that the
  command could name a winner although a stop rule applied. Set before any R was read.
- **One input for all runs:** even light, corrected voxel sizes, the offset of bright crops, and one loader code. Reason: these came
  into the loader after the plan was written, and a mixture of runs with and without them could not be compared. Set before the
  first run on `pilot-v2`.
- **The runs that give s** may differ from the reference in length, sampling and learning rate. Reason: they are the three runs with
  the present sampling at 3 M crops. A2 against A1, and sizes at 10 M crops with their own rate, could not be judged otherwise. Set
  before any R was read.
- **Limits of the validation crops** are written down, and which losses are reported apart because of them: MRI at 128 to
  256 um, and light sheet in the held-out region.
- **Score R, the rule, and the stop rules** are added. Reason: a review of the plan found that the runs had no measure fixed in
  advance, and that the mean loss over all crops moves with the mixture of the crops.
- **Development donors** I55, I63, I64 and EXC022 are added and held out from pretraining. Reason: settings should also be checked
  on labels, and the evaluation donors may not be used for it. The four were outside the evaluation already, because the label
  agent calibrates its method on them (issue 56). The labels of I57, the fifth such donor, are lines and not areas, so I57 is not
  used.
- **Test with three inputs** is added, on the development donors only. Reason: features of a network with random weights can look
  right as well, so the gain from the training has to be measured. Satra decided on 23 December 2026 that all twelve donors of
  `cortical_layers` stay closed.
- **Pretraining donors are three, not four.** `sub-MITU01` and `sub-MITU01h3` are the hemispheres of one person. Reason: the plan of
  the runs counted them as two.
- **A region held out within MITU01,** and the blanked ends of the MRI and HiP-CT scans. Reason: generalization to other parts of
  a brain can be measured only if it is fixed before the runs.
- **The table that decides the test with three inputs, and what "better" means,** are written down before the test is run.
  Reason: the code reports two tables, and the rule named none.
- **A guard in the trainer:** a step whose gradient is not finite changes no weights, is counted and is reported; too many stop the
  run. Steps with a finite gradient are computed as before. Added on 23 December 2026, **after** run R2 with seed 1 (sampling A1) failed:
  a nearly blank crop in its first batch made the gradient of the untrained model overflow. That run is kept and reported as
  failed. A1 with seed 1 is run again, with the same list, seed and settings, on the code with the guard, as a new run, and the
  rule is applied to it. This departs from "nothing is run again" above, decided for this one failure, whose cause is a defect of
  the trainer and not of a setting.
