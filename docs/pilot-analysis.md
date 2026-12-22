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
| `subcortical_nuclei` (diffusion MRI, labels by people) | second set of gate A | 2 | the direction of the effect in each donor; no interval |
| `supersynth` (MRI, labels by a network) | secondary, reported as agreement | 2 | as above |
| `oct_vessels`, `hipct_fibers`, `uct_axons` | not in the comparison | 1 each | nothing about new donors: adapting and testing would use the same acquisition |

All donors are held out from pretraining. The primary set is MRI at 0.12 to 0.15 mm. **A positive result therefore says nothing about
light-sheet, X-ray, or OCT.** Labels of several donors do not exist for them, and new annotation is on hold (issues 2 and 23).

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
- Test donors are scored once. The setting of run 2a is chosen from the validation crops of pretraining, not from these sets
  (issue 26).

## Changes
None.
