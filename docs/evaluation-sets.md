# Evaluation sets

Labeled public data for testing encoders. Each set has a file in `configs/eval/` with its source, license, specimens, class
map, and how the labels were made. `src/anyzoom/evalsets.py` reads them.

A score against labels drawn by people is reported as **accuracy**. A score against automatic labels, an atlas, or labels of
unknown origin is reported as **agreement**, because the labels can be wrong in the same way as the model.

| Set | Image | Labels | Specimens | License | Labels made by | Labeled |
| --- | --- | --- | --- | --- | --- | --- |
| `subcortical_nuclei` | diffusion MRI, 0.4 mm, b=4000 mean divided by b=0 | ten subcortical nuclei | Ha1, Hb1 | CC-BY-4.0 | people (accuracy) | see below |
| `cortical_layers` | FLASH MRI, 0.12 to 0.15 mm, a block around Brodmann areas 44 and 45 | white matter, infragranular and supragranular layers | 12: HCPA1, I38, I41, I46, I48, I52, I53, I58 to I62 | CC-BY-4.0 | people, with a program in between (accuracy) | counted for I46: 3.5, 3.5, and 2.9 cm3 |
| `development_layers` | as `cortical_layers` | as `cortical_layers` | 4: I55, I63, I64, EXC022 | CC-BY-4.0 | people, with a program in between (accuracy) | for the choice of settings only, never a result about new donors |
| `oct_vessels` | serial-sectioning OCT, 20 um | vessels | I46, one block of 6 mm | CC-BY-4.0 | people (accuracy) | 256,745 voxels (2.05 mm3) |
| `uct_axons` | micro-CT, 0.36 um | axon segments | Hb1, one trim of 0.7 mm | CC-BY-4.0 | program (agreement) | 1,138 segments, 45 mm in total |
| `hipct_fibers` | HiP-CT, 0.86 um | white-matter fibers | Hb1, internal capsule | CC-BY-4.0 | not stated (agreement) | not counted; 20 % of the voxels in one place |
| `supersynth` | FLASH MRI, 0.12 mm; labels 1 mm | white matter, cortex, other tissue | Ha1, Hb1 | CC-BY-4.0 | SuperSynth network (agreement) | white matter 229 and 160 cm3, cortex 229 and 197 cm3 |
| `cellseg3d_nuclei` | mesoSPIM light-sheet | nuclei | 1 mouse | CC-BY-4.0 | people (accuracy) | 2,632 nuclei; cannot be loaded yet |
| `selma3d_2024` | light-sheet | c-Fos cells, vessels, nuclei, plaques | not stated | CC-BY-NC-4.0 | people (accuracy) | cannot be loaded yet; external test only |

Volumes of the subcortical nuclei in mm3:

| Specimen | subthalamic | substantia nigra | zona incerta | pallidum, internal | pallidum, external | pedunculo-pontine | red nucleus | Forel H2 | mammillary | habenula |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ha1 (right) | 71.0 | 247.2 | 60.9 | 271.2 | 460.9 | 3.5 | 215.9 | 26.0 | 34.7 | 19.2 |
| Hb1 (left) | 89.7 | 193.3 | 53.8 | 247.4 | 579.9 | none | 139.3 | 8.3 | 15.0 | none |

![Labels over the images](figures/evaluation-sets.jpg)

Each pair shows the image and the labels over it. Top: vessels in OCT; nuclei in Ha1. Middle: nuclei in Hb1; axon segments in
micro-CT, projected over 17 um. Bottom: fibers in HiP-CT. Made with `anyzoom evalset --figure`, at the places in the files.

![Layers over the image, specimen I46](figures/evaluation-cortical-layers.jpg)

White matter, infragranular layers, and supragranular layers in I46. Outside the colored block nothing is labeled.

## Limits of each set

- **`cortical_layers`** has the most donors and is the set for label efficiency with intervals. People drew every tenth slice, a
  program filled the slices between, and people corrected the result. Value 0 means that nobody looked, so false detections
  outside the block are not counted. Large vessels in the sulci are inside the supragranular label. Six of the 18 labeled
  specimens are left out: KC001 is donor MITU01 of DANDI:000108, which is in the pretraining pool, and on I55, I57, I63, I64 and
  EXC022 the label agent calibrates its method (issue 56).
- **`development_layers`** holds the four of these whose labels are areas. Settings of the pretraining and of the test with three inputs
  are chosen on them (`docs/pilot-analysis.md`). Code that tunes a method opens them through `HeldOut.for_development`, which refuses
  all other donors; for pretraining they are held out like the rest.

- **`subcortical_nuclei`** covers deep structures that no other set has. With two donors a model can be adapted
  on one and tested on the other, in both directions. An interval over donors is not possible. The published paper lists ten
  nuclei per specimen, but the file of Hb1 has no pedunculopontine nucleus and no habenula.
- **`oct_vessels`** is one region of one donor, and OCT is not among the pretraining sources. It tests transfer to an unseen
  instrument.
- **`uct_axons`** misses many dark fibers that are visible in the image. Only recall is
  informative: how much of what is labeled does a model find. Additional detections may be axons and do not count against it.
- **`hipct_fibers`** follows the bright structures of the image closely, large round ones included. This suggests a method based
  on intensity, but the dataset does not say so.
- **`supersynth`**: the file names say `res-500um`, and the voxels in the files are 1 mm.
- Coarser levels of label files are not used. In `hipct_fibers` they are maxima: 20 % of the voxels are labeled at level 0 and
  nearly all at level 4. Labels for a coarse view are computed from level 0, by the class that covers most of each voxel.

## Sets not used

- **Multiscale HiP-CT labels** (Zenodo 15397768) show kidneys only (four kidneys, three donors;
  [article](https://pmc.ncbi.nlm.nih.gov/articles/PMC12880754/)), and the article does not state a license for the data.
- **DANDI:001372 macaque template**: the white-matter mask is a threshold (FA above 0.25), and the regions are left, right and
  cerebellum. Neither is a test of a segmentation model. The template is an average of four macaques, which would all have to be
  held out. They stay available for pretraining.
- **Regions of four auditory nuclei for DANDI:000243**: in MNI space, not registered to the image; one version derives from
  BigBrain, whose terms exclude commercial use.

## Rules in code

- A set without a license is refused. A set whose license is not CC0 or CC-BY, or without the role `label_efficiency`, is refused
  for any use that trains weights (`EvalSet.require(training=True)`).
- Every specimen has to be in `configs/heldout.yaml`, so that pretraining never reads it.
- A label value that the file of a set does not explain is an error.

## Use

```bash
uv sync --extra nifti
uv run anyzoom evalset -c configs/pilot.yaml                                    # list the sets
uv run --with pillow anyzoom evalset -c configs/pilot.yaml --name oct_vessels --figure vessels.jpg
```

`supersynth` and `cortical_layers` download images of 2.4 to 4.9 GB per specimen on first use and convert them once. That needs
about 10 GB of memory for the smallest and an estimated 25 GB for the largest.
