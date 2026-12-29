# Label efficiency

`anyzoom finetune` compares a pretrained encoder with the same architecture from random weights at 1, 5, 10, 25 and 100 % of the
labels of an evaluation set ([evaluation-sets.md](evaluation-sets.md)). `anyzoom finetune-report DIR` makes the tables. What the pilot compares, and what counts
as a result, is fixed in [pilot-analysis.md](pilot-analysis.md).

```bash
anyzoom finetune -c configs/pilot.yaml --set subcortical_nuclei --encoder mae=<run>/encoder.pt --out <dir> --list   # the cells
anyzoom finetune -c configs/pilot.yaml --set subcortical_nuclei --encoder mae=<run>/encoder.pt --out <dir>
anyzoom finetune-report <dir> > report.md
```

`slurm/finetune.sbatch` runs the grid as an array with a limit on concurrent jobs.

## Protocol

- **Arms.** `mae` and `mae-scratch` have the same architecture. The labeled units, the crops of each step, the first weights of
  the decoder, the learning rates that are tried, and the scored views are the same for both. Encoders with equal weights give
  equal results.
- **Modes.** `frozen` trains the decoder only. `full` trains the encoder too.
- **Split.** By donor. With three donors or more each is the test donor once. With two, each is tested by a model of the other.
- **Label budget.** Sections of 1.6 mm across an acquisition (`unit=section`), or whole acquisitions (`unit=acquisition`).
  Sections without any label count only next to labeled ones. A fraction is at least one unit, and the report gives the true
  fraction. Smaller draws are part of larger ones. Units with the class that is rarest so far come first.
- **Validation.** Another training donor, or a fifth of the sections when there is only one training donor. These sections lie
  next to training sections, so the validation score is optimistic then. It only chooses the learning rate and the step.
- **Display.** Training uses the augmentation of pretraining without inversion. Scored images have a fixed window.
- **Scores.** Dice, IoU, recall, precision, prevalence and area under the precision-recall curve per class; mean Dice, balanced
  accuracy and Matthews correlation; F1 of objects at IoU 0.5 and the error of the density for sets of objects. Objects are cut
  at the borders of the scored crops.
- **Intervals.** 95 % bootstrap over donors, after averaging over seeds. None with fewer than three donors. Paired differences also
  get the p-value of a sign-flip test over donors, from five donors on.
- **Files.** One JSON file per cell and two views with predictions. Weights only with `--keep-weights`.

Fields of the plan are set with `--plan steps=500 crop=[16,128,128] patch=[4,8,8] level=1`.

## References

Two published models give a scale for the results. They are not candidates, and the report marks them as references.

| Config | Model | Mode | Crop |
| --- | --- | --- | --- |
| `configs/reference_dinov2.yaml` | DINOv2 ViT-L of photographs, applied to every plane by itself | `frozen` only | any; the planes lie across the first axis of the crop |
| `configs/reference_swinunetr.yaml` | SwinUNETR-v2 of MONAI from random weights | `full` only | sides that are multiples of 32 |

In cubes and in all scored views the first axis is z of the volume. For slabs the training crops are cut across all three axes.
Both models use the decoder, the crops and the labels of the other arms. A crop that suits all arms, for example
`--plan crop=[96,96,96]`, is needed to compare them, and the same `--out` puts them into one report. Install the packages with
`uv sync --extra train --extra references`, on ORCD with `ANYZOOM_EXTRAS=references` for `slurm/setup_env.sbatch`.

Without `--encoder`, a config with `model.init` compares the published weights with random ones, for example OpenMind without
further pretraining.

## Checks without labels

`anyzoom.checks` ([checks.md](checks.md)) measures agreement between neighboring levels, stability under monotone intensity maps, and
behavior on empty views. A run made with `--keep-weights` is given to it as a model:

```bash
ANYZOOM_FINETUNED=<dir>/<cell>.pt ANYZOOM_ENCODER=<run>/encoder.pt \
    python -m anyzoom.checks run --model python:anyzoom.finetune:eval_model ...
```

## What a view can show

Each result lists what `configs/ontology.yaml` expects of a view with its voxel size (outline, density or none). The report puts it
beside the measured Dice. Running the same set at several levels (`--plan level=1`) shows where a class stops being found.
