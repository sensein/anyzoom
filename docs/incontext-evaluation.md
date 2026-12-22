# Labels from a few example views

`anyzoom incontext` measures how well the features of a frozen encoder carry labels from a few labeled views to a view of another
acquisition, without training (issue 64). The results are secondary and do not enter gate A. No trained encoder has been evaluated
yet; the tables follow here.

```bash
anyzoom incontext -c configs/pilot.yaml --set subcortical_nuclei --encoder mae=<run>/encoder.pt --example-level -1 0 1 \
    --plan level=1 --out <dir>
anyzoom incontext --out <dir> --report > report.md
```

## Protocol
- **Readout.** Every token of an example view gets the class that covers most of its labeled voxels, background included. Tokens
  without a labeled voxel are left out. The score of a class at a token of the target is the mean cosine with the examples of that
  class, weighted by the softmax of the cosines. The scores are enlarged to the voxels, and the highest one gives the label.
- **Examples.** Equally many for all classes, at most 2,048, spread evenly over the views. If a class has fewer than 64, the
  others have 64 and this class all that it has. A class that no example view shows is never predicted.
- **Settings.** The depth of the features, the temperature, and the number of examples are chosen once for all encoders on the
  validation units, with four example views, and kept in `settings.json`.
- **Splits.** By donor as in [label-efficiency.md](label-efficiency.md). `cortical_layers` has twelve donors;
  `subcortical_nuclei` and `supersynth` have two. A set with one donor would be split by acquisition and called within-specimen. The
  sets with one acquisition (`hipct_fibers`, `oct_vessels`, `uct_axons`) are refused, because examples and targets would share it.
- **Example views.** 1, 2, 4, and 8, with three draws each. A larger draw contains the smaller ones. All encoders get the same views.
- **Neighboring levels.** With `--example-level -1 0 1` the examples come from the level below and above too, at the same places.
  The report gives the paired difference.
- **Scores and intervals.** As in the label-efficiency comparison: Dice per class for each acquisition, averaged over the draws, and
  a bootstrap over donors, or over acquisitions within a specimen.

## Segmento as a baseline
[Segmento](https://arxiv.org/abs/2612.18696) segments new structures from labeled examples. It discards the voxel size and
resamples each view so that its longest side has 128 voxels. It runs in an environment of its own and exchanges files:

```bash
anyzoom incontext -c configs/pilot.yaml --set subcortical_nuclei --plan level=1 --out <dir> --export <views>
segmento-env/bin/python scripts/segmento/predict.py <views>        # the header says how to install it
anyzoom incontext -c configs/pilot.yaml --set subcortical_nuclei --plan level=1 --out <dir> --score segmento=<views>
```

Code `55560f6` and weights `v0.1` are fixed. The filter that keeps only as many objects as the examples hold is off for nuclei,
vessels, axons, and fibers. Some of its training data are non-commercial (KiTS23, TotalSegmentator MRI). It is used here for
comparison only. Labels that Segmento made (issue 56) are neither examples nor truth in this comparison.
