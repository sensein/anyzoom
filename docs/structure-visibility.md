# Which structures can be seen where, and which labels can be trained on

22 December 2026, issue #56. Table for programs: [`configs/structure_visibility.yaml`](../configs/structure_visibility.yaml).
What was tried, with failures: [structure-ledger.md](structure-ledger.md).

**The readings here are a model's, not an expert's.** I looked at rendered views, named what I saw, drew outlines, and let a
program fit the borders. Confidences are my own. "Accuracy" is used only where people had drawn the reference. Agreement
between tools, or between a tool and my labels, is called agreement.

**My eye is too lenient, so nothing here is "usable" on my reading alone.** On 22 December a person judged the border of
cortex and white matter in three light-sheet slabs. I had read the same random places before. We gave the same answer at 11 of 26,
and at the other 15 I was the more lenient one. Four verdicts are used now:

- **usable:** people drew the reference on the same specimens.
- **with limits:** people drew a reference, but there are faults, or it is on other specimens.
- **unchecked:** rests on my eye. Do not train on it before a person has checked it.
- **not usable.**

## What to change in the project

1. **Use voxel sizes of the tissue, not of the microscope, for donor mEhm (`sub-mEhm`, `sub-U01hm15x`), with a value per
   acquisition.** The slabs were cut at 1 mm and measure 2.0 to 3.2 mm in the images, and nuclei are larger on all three axes.
   The [table below](#expansion-of-donor-mehm) gives the values. This affects the pretraining pool, not only labels. Since #72 a
   data source can state this as `tissue_scale`; no config sets it for this dandiset yet. #79 corrects faults in the metadata of
   this dandiset, not the expansion.
2. **Loosen the visibility rule, and let it depend on contrast.** The rule of #21 says "none" for tissue, white matter and
   cortex at 1 mm, where all three are plainly visible. It says "outline" for six cortical layers at 120 um in MRI and HiP-CT,
   where I see two groups in MRI and almost nothing in HiP-CT. Numbers are [below](#the-rule-of-issue-21).
3. **Show the model windows fitted to the tissue.** A window on the tissue raised the separation of a structure from its
   surroundings 1.3 to 1.9 times over a wide window, measured on data that was not used to choose it.
4. **Do not derive white matter from intensity in light-sheet data.** In YO it is as bright as cortex in one slab, and in the
   expanded MBP slab the myelin stain is dark where it does not reach. An earlier rule ("white matter is dimmer") fails here.
5. **Start label training with cortex and white matter in MRI only.** The program that made those labels was scored against
   human borders in two other brains, and it is off by at most one voxel of 0.5 to 0.6 mm (median). In HiP-CT nobody has scored
   it. In light-sheet the borders are wrong in many places. Cells, vessels and named layers in DANDI:000108 are not ready.
   A stain can show white matter bright in one session and dark in the next, [in the same slab](#the-sign-of-the-contrast), so
   the pool needs both.
6. **Vessel labels wait for one license.** VesSynth is the only tool here with good vessel labels, in HiP-CT and
   in MRI. The question is already open as issue 8 of its repository.

## Review of the work this builds on

### Xu et al., "Solving 3D Brain MRI Tasks Out of the Box with a Frozen Multimodal Language Model"

[arXiv 2612.30321](https://arxiv.org/abs/2612.30321), 18 December 2026; code at `fdu-farm/Generalist-MRI`, commit `c29496d`, MIT.
A frozen model looks at slices, writes a program for that scan, checks the overlay and revises.

- **Supported:** the approach is best on 5 of 9 tasks without training. Locating a structure works better than naming the
  tissue inside it: correcting only the labels inside the found tissue would add 11.7 points (pediatric tumors) and 15.1
  points (infant tissue). Revising by looking again is unreliable: 5 of 20 final tumor masks were worse than the first.
- **Weaker than it reads:** public benchmarks may have been in the model's training data, which the authors say. The one
  external test has 20 cases, and its baselines received an empty channel. An AUC of 0.958 for tumor grade hides that 7 of 8
  grade III tumors were graded wrong.
- **Not covered:** anything but MRI at clinical resolution. HiP-CT, light-sheet and layers are new here.
- **Used here:** its loop (observe, program, judge the overlay, revise at most a few times, keep the earlier candidate),
  extended from choosing slices to choosing level, window and gamma.

### Earlier work in sensein/allineate

| Work | Established | Not established, or wrong |
| --- | --- | --- |
| `contrast_ranges.json` (allineate#180) | windows and gammas that spread tissue intensity for YO, NN, LEC at levels 3 to 6 | which structure appears. Four of its fields are chosen by hand, and it says so |
| `ZOOM-LABELS.md` (allineate#209) | tissue labels; honest tests on phantoms with and without white matter | gray and white matter, depth bands. It turned them off itself |
| `LEVELSETS.md` (allineate#156) | depth between two given borders | the borders. It assumes white matter is dimmer than cortex in YO, which is not so in slab 127 |
| `SYNTH-DETECT.md` (allineate#157, allineate#225) | centroid F1 of 0.81 to 0.86 on mouse nuclei with human labels | use on MITU01: in the view tested here it finds 59 cells where simple blobs find 1,358 |

Reused: the slab stitching of this repository, the illumination correction of allineate#233, the detector above, and the rule
to choose on one part and report on another.

## Method

1. **Look, coarse to fine.** Whole specimen first, then three planes, then finer levels, with scale bars.
2. **Outline** a structure on 3 to 10 planes. `outline.interpolate` joins the outlines, and `outline.fit_boundary` moves the
   surface by at most 0.2 to 0.7 mm to where the intensity changes. For tissue classes, `classes.two_classes` starts from two
   intensities read off the picture and follows their drift.
3. **Judge the overlay** in another plane, then accept, revise or reject. At most four rounds.
4. **Measure.** AUC between the inside and the surroundings, leaving out the band where the border was drawn. AUC does not
   change under a monotone display curve, so it describes the level. `display_separation` describes the window. Windows were
   chosen on the left side, the upper half or one scan, and reported on the other.

A caveat for the measurements: borders were partly placed by intensity, so AUC values for HiP-CT gray and white matter are
optimistic. They show that a class is separable once found, not that it was found correctly.

**Held-out tissue.** `structures.io.open_image` checks `configs/heldout.yaml` before it reads anything. SChmi53, slabs 155 to
157, Ha1, Hb1 and the twelve specimens of #67 were not opened. KC001 was not opened either.

## How far the readings can be trusted

| Test, against labels drawn by people | n | Result | For comparison |
| --- | --- | --- | --- |
| Hippocampus, clinical MRI (MSD Task04), masks frozen before the references were opened | 5 cases | Dice 0.81 whole, 0.78 mean of the two parts | the paper: 0.80; trained models: 0.85 to 0.87 |
| Gray/white border, ex vivo MRI at 120 to 150 um (DANDI:000026) | 2 specimens not used to choose anything | median error 0.12 and 0.15 mm (one voxel); Dice of cortex 0.97 and 0.97 | |
| Gray/white border at 480 to 600 um, by the program that made the whole-brain labels (`brain_fit.py`), run on whole hemispheres of the same specimens | the same 2 | Dice of cortex 0.93 (I55) and 0.97 (I63), of white matter 0.91 and 0.96; median border error 0.6 mm (one voxel) and below one voxel | tuning specimens: cortex 0.94 (I64), 0.91 (EXC022) |
| Two layer groups, same specimens, before seeing any example | 2 | Dice 0.73 and 0.63 (inner), 0.79 and 0.74 (outer) | |
| Two layer groups, after seeing three other specimens | 2 | Dice 0.84 and 0.86 (inner), 0.83 and 0.87 (outer) | Segmento with two examples: 0.74 and 0.80, 0.57 and 0.74 |
| Nuclei in mouse light-sheet (CellSeg3D, Zenodo 11095111) | 5 volumes, 2,082 nuclei | centroid F1 0.91; mask Dice 0.37, and 0.56 after one revision | `synth-det3d`: 0.81 to 0.86 in its own report |

- **The Dice values for the blocks are inflated.** They are computed inside the region that people labeled. Calling all of that
  region cortex already gives 0.74 to 0.77. With a margin of 1.5 mm around it, which also holds cortex that nobody labeled,
  cortex falls from 0.97 to 0.89 and 0.91 (fine blocks), and from 0.93 and 0.97 to 0.83 and 0.89 (`brain_fit.py`). The border
  error does not depend on this choice.
- **At 600 um the cortex of I55 comes out slightly thin.** The review found that 11 % of the cortex drawn by people is called white
  matter there.
- I55 and I63 had been opened for the fine blocks before `brain_fit.py` existed. It was fixed on the unlabeled brain and frozen
  before it was scored. On that brain it also uses the deep nuclei of SynthSeg as a mask, which the scored runs did not.
- `layers_fit.py` (fine blocks) and `brain_fit.py` (whole brain) are different programs. The program for HiP-CT
  (`classes.two_classes`) and the outlines of the brainstem have not been scored on human labels at all.
- Every tenth slice of the fine blocks was drawn by hand and the rest interpolated. The scores of the two kinds differ by less than 0.01.
- In the hippocampus, my third round lowered the mean from 0.788 to 0.782. In the nuclei it changed F1 from 0.911 to 0.906.
- **Blind reading.** 16 views of the brainstem with hidden plane, level and window, read for 8 structures: 12 found, 3 missed,
  6 named where I have no label, 107 correctly absent. All misses but one were at 800 um. The six extra ones lie within 2.5 mm of the
  planes where I stopped outlining. A second reading in another order gave the same answer in 127 of 128 cases. I had seen the
  views before, so this is not an independent repeat.

![Ex vivo MRI with human labels and this method](figures/structures-mri-layers.jpg)

*Specimen I63, not used to choose the method. Red: white matter, green: inner layers, blue: outer layers.*

## What is visible, by modality

### MRI

![Brainstem at 200 um, full range, tissue window and labels](figures/structures-mri-brainstem.jpg)

- **Best level for nuclei and tracts: 200 um** (level 2 of DANDI:000243). 50 um adds vessels and fascicles, not borders.
- Red nucleus and substantia nigra stay recognizable to 1.6 mm. The folded ribbon of the inferior olive is lost between 200 and
  400 um, the colliculus and the small tracts by 800 um.
- **Window 6500 to 19000** for the midbrain and 7000 to 23000 for the medulla. Gamma 0.5 suits dark nuclei, and gamma 2 the
  bright central gray. With the full range, the separation of the red nucleus falls from 3.5 to 2.1.
- Whole brain at 0.5 to 1 mm: cortex, white matter, striatum, pallidum, thalamus and ventricles.
- Vessels are dark and visible from 50 to 200 um.
- Layers: two groups at 120 um. I cannot see six.

![Whole ex vivo brain](figures/structures-mri-brain.jpg)

### HiP-CT

![HiP-CT hemisphere and midbrain](figures/structures-hipct.jpg)

- **The full intensity range hides the brain.** Gray and white matter differ by about 800 of 65,536 gray values. The window 28000
  to 30000 opens it (28700 to 29410 for the border alone).
- White matter is visible to 2 mm, cortex to 1 mm, the best level for both is 250 to 500 um.
- At 38 to 76 um: red nucleus, crus, substantia nigra, mammillary body, oculomotor nerve, optic tract, decussation. The red nucleus
  has nearly the brightness of its surroundings (contrast-to-noise 0.4). Texture and capsule show it, and here a wide window is
  better. A purely measured search would have called it invisible.
- **Vessels are dark in the midbrain scan and mostly bright in the scan of the subthalamic block of the same donor.** Polarity has
  to be checked per scan.
- Layers: faint bands in parts of the hemisphere scan at 126 um, none in the slab scan at 94 um.

### Light-sheet

![Light-sheet slab before and after correction, vessels and cells](figures/structures-lightsheet.jpg)

- **Read slabs after the illumination correction and on the surface halfway through the slab.** On a flat plane large parts of
  slab 127 are dark, because the slab is bent.
- **YO shows bands of the cortex from 41 to 164 um** (levels 4 to 6), in slab 127 with 200 to 305 and gamma 2. A bright band in mid-cortex,
  280 um wide (median of 168 places), is probably layer IV. The dark rim inside it could be layer VI or the first white matter.
- **Cells: 5 um shows as much as 2.6 um to the eye.** In slab 127 the finest level adds blur and noise, not detail, and cells touch,
  so outlines are not possible there. In slab 164 single nuclei stand apart (see "Cells" below).
- **NN** in slab 127 changes in brightness by blocks and shows rows of dots at 2.6 um, which the detector takes for cells.
- **LEC** vessels are strings at 2.6 to 10 um in a maximum over 40 to 60 um. In single planes they are dots.
- **mEhm** is expanded. I first read the dark core in MBP as cortex. The fibers radiating from it, the
  thickness of the rim (8.8 mm in the image, 2.8 mm when divided by the expansion) and the slab thickness show that it is white matter. The
  threshold label built on the first reading was rejected.

### Slabs of four regions in YO, NN and LEC

![Slabs 24 and 164 in three stains, and the labels](figures/structures-slabs.jpg)

*Bottom row: first labels. **Slabs 24 and 127 are not usable, a person found most checked border places off or wrong. In slab 164 all
checked places were off by a little, so it is not usable either.***

Slabs 24, 72 and 164 of MITU01 were chosen by their place along the brain before any was opened. Slab 127 was repeated. All were
corrected with allineate `46095360` and read on the surface halfway between their faces, at 73 to 82 um (level 5).

- NN in slab 164 is the clearest view of the cortex in light-sheet: cortex bright, white matter dark, a bright band in the middle,
  and a sharp inner border. LEC shows the border in slab 24 and barely in slabs 127 and 164.
- **First labels of cortex and white matter: not usable in slabs 24, 127 and 164.** I drew 44 to 62 strokes per
  slab, a random forest learned from them within the same slab, and I corrected strokes once. The numbers I had for them were all
  my own: strokes left out were predicted right for 82 to 95 % of their voxels, and a second stain with the same strokes put the
  border 0.2 to 0.6 mm away (median). They did not show the errors that a person found.
- **Slab 72 is not usable.** Most of its cut faces are not cortex, the contrast is weak in NN, and the border is ragged. Its
  deep nuclei are clearly visible in NN and YO and were not labeled.

What the correction said, and what it did not say:

| Acquisition | Result |
| --- | --- |
| 127 NN | **refused:** neighboring strips do not show the same tissue where they overlap (spread 0.29, usually below 0.15). Not forced, not used |
| 72 LEC | warning: strips 9 and 10 do not line up. **Seen: strips are cut short, and in six of ten the tissue lies 19 to 42 mm off NN along x** (a poor match, so the values are rough). Not used |
| 72 YO | no warning. **Seen: strips 2 to 6 lie 0.4 to 1.3 mm off NN along x**, so the right edge is broken. Not used |
| 72, all stains | one repeated strip dropped (chunk 11) |
| 24 YO | no warning. Strips 3, 4 and 6 of 9 are missing in the archive (known list). Used only as a check |
| 24 NN, 24 LEC, 127 YO, 127 LEC, 164 YO, 164 NN, 164 LEC | no warning, positions as stored |

`estimate` compares neighboring strips only, so it cannot see a shift that several strips share. Comparing the outline of the tissue
between two stains of the same slab finds it (`slab_stain_shift.py`).

**Does the correction make structures here? No.** The review of allineate#240 found accepted slabs with false bright structures, where
tissue is torn or missing and the depth gain jumps (known: 64 LEC and 104 LEC of MITU01). None of them is used here. In every slab
that I labeled, the gain in the three labeled planes stays between 0.63 and 1.73 times its median (`slab_gain.py`), well below the
3 times that marks a jump. The gain maps show strips and smooth changes with depth, and the borders I labeled are also there in the
stored images.

| Slab, stain | Highest gain over median | Lowest | Correlation with the stored image (log) |
| --- | --- | --- | --- |
| 24 NN | 1.19 | 0.87 | 0.98 |
| 24 LEC | 1.73 | 0.79 | 0.89 |
| 24 YO | 1.38 | 0.68 | 0.99 |
| 127 YO | 1.51 | 0.63 | 0.93 |
| 127 LEC | 1.16 | 0.66 | 0.94 |
| 164 NN | 1.16 | 0.77 | 0.92 |
| 164 YO | 1.47 | 0.69 | 0.98 |
| 164 LEC | 1.13 | 0.76 | 0.95 |

### Check by a person

A person judged the border on zoomed crops of 7 mm. The random places were drawn along the border before anyone had seen them. The
doubtful ones were chosen by me.

| Slab | Random places judged | Right | Off by a little | Wrong | Can't tell or no answer | Doubtful places: wrong |
| --- | --- | --- | --- | --- | --- | --- |
| 24 | 8 of 9 | 2 | 4 | 2 | 1 | 3 of 3 |
| 127 | 9 of 9 | 2 | 3 | 4 | 0 | 3 of 3 |
| 164 | 9 of 9 | 0 | 9 | 0 | 0 | 1 of 3 |

The lines that the person drew (27 lines, 199 mm) lie a median of 0.36 to 0.41 mm from my border in each of the three slabs. What went wrong, seen at the zoom of the check:

- **Bands of the cortex were taken for white matter** (127-1, 127-2, 127-10): the forest goes by brightness and depth, and in YO inner cortex
  can look like white matter.
- **My own strokes crossed into cortex** (127-4, 127-5). I drew them on the whole slab, where this cannot be seen.
- **Thin tips of white matter are cut off** (24-1, 24-7, 127-9) by features smoothed at 80 um and more.
- **A tear in white matter was taken for the surface of the brain** (24-5), so the tissue beside it became cortex.
- **Smooth borders are shifted** by 0.3 to 0.7 mm (24-6, 24-8).
- **In slab 164 the cortex was 0.33 mm too thin,** in every direction, so it is not an offset of pixels. The forest used the distance to the surface, and
  my strokes lay in the outer cortex, so it learned that deep cortex is white matter. The same forest without that distance puts the
  border at +0.05 mm.

### Where a person puts the border

![Brightness and graininess across the drawn lines](figures/structures-border-profile.png)

**One definition for all slabs: the border is where brightness and graininess change most steeply at the inner edge of cortex.** In NN of slab
164 the steepest fall of brightness lies within 0.08 mm of the line in 17 of 19 lines. Graininess fades 0.1 to 0.2 mm further in, partly
because it is measured over a window of that size.

YO shows a thin dark band at this edge. In round 1 (shown) its darkest point lies just outside the lines. In round 2 the lines of slab 127 run along
the darkest point. So the border runs through the band or along its outer side. The person did not comment on it. All lines come from one person and three slabs.

### The border done again

![First and second label at four places that a person judged](figures/structures-border-redo.jpg)

*Top: first label. Bottom: second label.*

1. **The MRI of the same brain gives the course.** Its image (not its labels) is carried to the slab by the links of allineate#237 and
   fitted again, within the plane and through it, by local correlation. The border of the MRI alone was still 0.1 to 0.9 mm from the
   lines that the person drew.
2. **The slab gives the exact place.** In slab 24 by the local brightness of NN and LEC, at most 0.9 mm from the MRI border. In slab 127 by how
   grainy YO is. In slab 164 by brightness and graininess of NN, and brightness alone for the last 0.35 mm.
3. **Checked at the zoom of the review** over the whole border, with some places set by eye (`border_by_eye.py`).

Distance of the drawn lines to both labels. **The lines guided the second labels, so this is not a test of them.**

| Slab | Drawn | First label: median, 90 %, direction | Second label: median, 90 %, direction | Within 0.2 mm, second |
| --- | --- | --- | --- | --- |
| 24 | 28 mm | 0.36, 0.91, +0.36 mm | 0.15, 0.28, +0.14 mm | 73 % |
| 127 | 31 mm | 0.41, 1.33, +0.13 mm | 0.21, 0.56, +0.17 mm | 49 % |
| 164 | 141 mm | 0.36, 0.80, -0.33 mm | 0.11, 0.29, +0.07 mm | 79 % |

A plus means that the label puts the border too deep, into white matter. In slab 127 two of five lines are 0.35 to 0.45 mm off, because
graininess, not brightness, sets the border there.

### Second check by a person

The second labels of slabs 24 and 127 were frozen, and new random places were drawn at least 3 mm away from the first ones. **So this is a
test of the second labels.**

| Slab | Places | Right | Off by a little | Wrong | Can't tell | Lines drawn there: median, 90 %, direction |
| --- | --- | --- | --- | --- | --- | --- |
| 24 | 9 random | 4 | 5 | 0 | 0 | 0.15, 0.48, -0.12 mm |
| 24 | 3 doubtful | 0 | 3 | 0 | 0 | 0.20, 0.49, +0.08 mm |
| 127 | 9 random | 4 | 4 | 0 | 1 | 0.12, 0.27, +0.02 mm |
| 127 | 3 doubtful | 0 | 2 | 0 | 1 | 0.20, 0.44, +0.12 mm |

- **No random place is wrong any more** (6 of 17 were wrong in the first check). "Right" went from 4 of 17 to 8 of 18.
- Lines were drawn mostly where the border was off, so their distance is not the error over the whole border.
- **Slab 24 has no stable bias.** The lines of round 1 say +0.14 mm, those of round 2 -0.09 mm, and all together -0.03 mm. It was not shifted as a whole.
- The largest misses: a torn rim of cortex above white matter was not seen (24-4), and a stretch had been left unlabeled (127-6).
- My own readings before the check agreed at 8 of 16 places. I was more lenient at 5 and stricter at 3.

Three versions are kept for each of the three slabs:

1. `_round2`: the label as it was checked.
2. `_round2_margin`: the same with 0.3 mm on both sides of the border set to unknown. **This is the one to train on.**
3. `_final`: moved to the lines of the person, with the same margin. It changes 1 % of the area (slab 164: 0.2 %), and **it was not tested again.**

**Slab 164, round 3:** of 9 random places 8 are right and 1 is off by a little. The 3 doubtful ones are off by a little, a median of 0.26 mm. My own readings agreed at 7 of 9 and were stricter at 2.
At 164-7 the person asked what the bright area beside the border is (x 38, y 33 mm). It is smooth in YO (half the grain of the cortex next to it), dark in NN, and gets brighter with depth in YO: superficial white
matter, by my reading. The label says white matter there.

**Graininess separates cortex from white matter where brightness does not.** Cells make cortex grainy at 40 um, and fibers are smooth. The
chance that a voxel of cortex has the higher value, in masks of the MRI at least 1 mm from the border:

| Slab, stain | Graininess | Brightness |
| --- | --- | --- |
| 24 YO | 0.91 | 0.11 |
| 72 YO | 0.82 | 0.57 |
| 127 YO | 0.96 | 0.50 |
| 164 YO | 0.95 | 0.75 |
| 24 NN | 0.90 | 0.11 |
| 72 NN | 0.83 | 0.52 |
| 164 NN | 0.91 | 0.87 |

Graininess has the same sign in all seven images, while brightness flips. For a model, input that keeps detail at 40 um or finer should matter more here than the
window.

### The sign of the contrast

Is white matter brighter or darker than cortex? All YO and NN acquisitions of MITU01 were measured (issue #92). White matter and cortex
come from the MRI of the same brain through the alignment of allineate#237, at least 1 mm from the border, so they do not depend
on the brightness of the slab. The number is the chance that white matter is brighter: above 0.6 is bright, below 0.4 dark.

| Slabs | Imaged | NN: bright, mixed, dark | YO: bright, mixed, dark |
| --- | --- | --- | --- |
| 10 to 26 | Oct 2021 to Mar 2022 | 13, 2, 0 | 12, 2, 1 |
| 28 to 44 | Aug to Nov 2021 | 0, 0, 13 | 10, 2, 1 |
| 53 to 86 | Aug 2021 to Jan 2022 | 9, 3, 0 | 7, 4, 2 |
| 90 to 107 | Sep to Nov 2021 | 7, 5, 1 | 3, 10, 0 |
| 109 to 128 | Jul to Sep 2021 | 0, 0, 16 | 13, 4, 0 |
| 147 to 154 | Jun to Jul 2021 | 0, 0, 6 | 5, 1, 0 |
| 158 to 172 | Jun to Jul 2021 | 0, 0, 14 | 3, 4, 7 |
| All | | 29, 10, 50 of 89 | 53, 27, 11 of 91 |

- **The same slab shows both kinds.** Sample 20 of `sub-MITU01h3` was imaged three times in NN with the same voxel size: 0.50 on
  30 November 2021, 0.08 on 2 December and 0.14 on 15 December. So neither the tissue nor the voxel size sets the sign.
- **In NN it changes in blocks of neighboring slabs,** abruptly (25 is 0.76, 28 is 0.17). Slabs that were processed together would explain
  it. The files name no batches, and place and date run together, so this is an inference.
- **YO does not go with NN** (r = 0.12).
- **The coarse image shows haze more than cells.** At 5 um, bright cells sit in the cortex of sample 20 in all three sessions. What changed is
  the light between them: white matter had 1.03, 0.66 and 0.77 times that of cortex (12 places in one slab).
- An earlier table on this page used my own borders. For slab 127 in YO it gave 0.24, and the MRI gives 0.50.

### Cells

Cellpose-SAM (`cpsam_v2`) against the blob detector. CellSeg3D has human labels; YO and NN have none, so there I can only compare
the two programs and look. Three settings were fixed
before scoring. What follows on YO and NN is for the voxels as they are, the best of the three.

| CellSeg3D, 5 volumes, 2,082 nuclei | Precision | Recall | Centroid F1 | F1 of whole objects at overlap 0.5 | Dice of the mask |
| --- | --- | --- | --- | --- | --- |
| Blobs (my detector) | 0.97 | 0.86 | 0.91 | 0.03 | 0.37 |
| Blobs, masks revised once | 0.88 | 0.94 | 0.91 | 0.28 | 0.56 |
| Cellpose-SAM, voxels as they are | 0.69 | 0.83 | 0.75 | 0.12 | 0.48 |
| Cellpose-SAM, cubic, enlarged to 15 pixels per nucleus | 0.22 | 0.83 | 0.35 | 0.09 | 0.56 |
| Cellpose-SAM, plane by plane, enlarged to 30 pixels | 0.69 | 0.21 | 0.32 | 0.00 | 0.09 |

- **On human labels the simple blob detector finds nuclei better than Cellpose-SAM.** The masks of Cellpose-SAM are a little
  worse than the revised blob masks, and neither program outlines single nuclei well. The nuclei are about 5 voxels wide, below the 7.5 pixels
  the model was trained on. Enlarging the image splits them (`cubic, enlarged`) or loses them (`plane by plane, enlarged`).
- **YO in slab 164 at 2.6 um: this works.** Cellpose-SAM finds 2,693 nuclei (44,000 per mm3) and the blobs 2,684. 91 % of the one
  lie within 10 um of the other, and 92 % the other way; about 17 % would do so by chance. In the plane I looked at, nearly every bright nucleus has one
  outline. Outlines are generous: 18 um against 14 um measured by the reviewer. Not checked by a person; at best for places and counts, not for outlines.
- **YO in slab 127 at 2.6 um, where `synth-det3d` found 59 cells: not usable.** Cellpose-SAM finds 2,195 objects, but
  only 43 % lie near a blob, they cover a third of the tissue, and many hold several cells.
- **NN:** in slab 72 at 2.6 um it follows the bright cells (1,131, 96 % near a blob, but only 60 % of the blobs). In slabs 24, 127
  and 164 it finds 24 to 114 cells where I see many more. It ignores the rows of instrument dots that fool the other two programs.
- **At 5 um Cellpose-SAM fails in both stains.** It merges neighbors or finds few cells.

### Expansion of donor mEhm

Thickness of all 11 YO slabs of `sub-mEhm` at level 5, one strip at a time, along the normal of the slab. The side files give a cut
of 1000 um for every slab, so thickness in mm is the linear expansion if the cut was exact. MITU01 slabs of the same nominal cut
measure 0.55 to 0.90 mm with the same program (medians of 11 acquisitions). They are thinner than the nominal cut, so the factors
of mEhm may be higher than the table says: about 2.7 to 4.3 if the cut was 0.75 mm, near the middle of that range.

| Sample | Median thickness (um) | 10th to 90th percentile | Nuclei, against 14 um in MITU01 |
| --- | --- | --- | --- |
| ADO6R2 | 2030 | 1640 to 2260 | 2.1 times |
| 112O6R2 | 2180 | 1810 to 2480 | |
| ADO6R3 | 2100 | 1630 to 2410 | |
| 112O6R3 | 2550 | 2250 to 3010 | |
| ADO6R4 | 2780 | 2560 to 3020 | |
| ADO6R6 | 2800 | 2160 to 3220 | |
| ADO6R5 | 2890 | 2640 to 3130 | 2.5 times |
| ADO6R8 | 3050 | 2620 to 3430 | 2.7 times |
| controlO6R7 | 3200 | 2970 to 3510 | |
| 112O6R8 | 3200 | 2970 to 3650 | 1.6 times (quartiles 1.1 to 2.3) |
| controlO6R4 | 3210 | 3120 to 3360 | 2.3 times |

- Rounds 2 and 3 are expanded about 2.0 to 2.6 times and rounds 4 to 8 about 2.8 to 3.2 times. The number after R looks like the
  staining round, so the tissue seems to swell further between rounds. That is my reading of the names.
- The strongest evidence does not depend on the cut: the reviewer of #74 measured that the ADO6 block grows along x from 21.6 mm
  in R2 to 29.5 mm in R8, which is 1.37 times.
- The ratios of the nuclei are lower bounds of the expansion.
- Nuclei grow on all three axes (medians for ADO6R8: 34, 43 and 43 um), so this is not an error of the z spacing alone. The nuclei
  were measured by the reviewer of #74, with equivalent sphere diameters, 11 to 2,120 nuclei per sample.
- **`sub-U01hm15x` is expanded too.** Its nuclei measure about 25 um (29 and 11 nuclei). The thickness cannot be measured, because
  each scan is 0.69 mm deep and cuts the tissue in most places.
- An earlier version of this page gave one factor of 3.3 to 3.4 for the donor. That came from four slabs with a cruder method.

## The rule of issue 21

`Ontology.shown`, as it was before these readings, compared with what I saw. `configs/ontology.yaml` has since taken over the sizes,
the 1.5 voxels for sheets and strings, and a largest voxel per instrument for layers and vessels (`seen_to_um`). The two layer
groups are classes of the evaluation set `cortical_layers` only.

| View | Rule | Seen | Proposed change |
| --- | --- | --- | --- |
| HiP-CT and MRI at 1.0 mm | tissue, cortex, white matter: none | all three outlined | `tissue` and `white_matter`: lower size 6000 um in place of 1500 |
| HiP-CT at 2.0 mm | none | tissue and white matter outlined, cortex blurred | same |
| MRI at 0.12 mm | six layers outlined | two groups, 1.3 to 1.6 mm (inner) and 1.0 to 1.3 mm (outer); cortex 2.4 to 3.0 mm (medians of 4 brains, human labels, BA 44/45) | add the two groups as classes; make single layers depend on the instrument |
| HiP-CT at 0.13 mm | six layers outlined | faint bands in places | same |
| YO at 164 x 232 um | layers: none | a 280 um band is still traceable | for sheets, 1.5 voxels suffice; for `layer_4` in YO, 200 to 380 um in place of 300 to 750 |
| LEC at 5 um | vessels: density | traceable as lines | long structures: 1 to 2 voxels suffice |
| HiP-CT at 19 to 76 um | vessels: density | lumens outlined | upper size about 400 um in place of 40 |
| YO at 2.6 and 5 um | cells: density | rough count, no outlines | agrees |

The rule tests size only. Whether a structure is visible also depends on contrast, so the table should hold a voxel range per
class **and instrument**.

## Labels

Two arms: (a) my outlines and classical code, (b) existing tools. Volumes stay on the cluster, with a manifest. They are OME-Zarr
label images in the coordinates of their source, except where the table says otherwise. **0 means unknown, not background.**

| Label set | Voxel | Arm | Verdict |
| --- | --- | --- | --- |
| Whole ex vivo brain: cortex, white matter | 500 um | (a) | **with limits.** The program was scored on two other brains. This brain was seen by a model on every 10th plane and has the faults listed below |
| Whole ex vivo brain: caudate, putamen, pallidum, thalamus, ventricles, hippocampus with amygdala | 500 um | SynthSeg (b), unchanged | unchecked: one specimen, seen by a model. The ventral striatum is split by a straight line, and part of the pallidum and of the upper caudate is missed |
| HiP-CT hemisphere: cortex, white matter | 252 um | (a) | unchecked: seen by a model, never scored. Deep nuclei, ventricles, cerebellum and brainstem unknown |
| HiP-CT slab: cortex, white matter | 189 um | (a) | unchecked: cut faces unknown |
| Brainstem: 17 labels of 9 structures | 200 um | (a) | unchecked: one specimen; colliculus and lemniscus not usable |
| HiP-CT midbrain: red nucleus, crus, mammillary body, oculomotor nerve | 76 um | (a) | unchecked: cut by the field of view |
| Slabs 24 and 127 of MITU01: cortex, white matter, three planes around the middle of the slab | 73 to 82 um | (a) | **not usable:** [a person found](#check-by-a-person) 13 of 17 random border places off or wrong |
| Slabs 24 and 127, second label from the MRI and the slab | 37 to 41 um | (a) with the links of allineate#237 | **with limits: checked by a person.** At 18 random places 8 right, 9 off by a little, 0 wrong, 1 undecided. Use the version with a margin of 0.3 mm |
| Slab 164, second label by the same method | 41 um | (a) with the links of allineate#237 | **with limits: checked by a person.** At 9 random places 8 right, 1 off by a little. Use the version with a margin of 0.3 mm |
| Slab 164 of MITU01, first label | 82 um | (a) | **not usable:** a person found all 9 random border places off by a little |
| Lines of the border drawn by a person, slabs 24, 127 and 164 | vector, mm | drawn by the project lead on 22 December 2026 | reference for the border; round 1 guided the second labels, round 2 tested those of slabs 24 and 127, round 3 that of slab 164 |
| Slab 164, YO: nuclei in a block of 1 mm | 2.6 um | Cellpose-SAM (b) | unchecked: places and counts seen by a model. Marked as made by a tool with non-commercial training data |
| YO band and rim, on the curved mid-surface and not in source coordinates | 41 um | (a) | not usable until the layer is named |
| Vessels in three crops: HiP-CT midbrain and block, brainstem MRI | 19, 32 and 100 um | VesSynth (b) | seen by a model, **not for training**: weights without a license |
| YO cells, LEC vessels, one site | 2.6 and 5 um | (a) | not usable |

Faults of cortex and white matter in the whole brain (plane numbers are 500 um voxels of the volume in RAS order):

- **Corrected on 22 December: the back of the corpus callosum was labeled cortex** (coronal 128 to 146, axial 117), with the fornix
  and the septum, 4.0 mL in all. The review found it. The program used the callosum mask only to keep the callosum out of the rim.
  Inside that mask, cortex is now white matter where I see white matter, and unknown elsewhere. The region and the
  intensity limits were set by eye for this brain, so another brain needs its own. This step is not in the
  scores against human labels above.
- Corrected on the same day: a dark band under the pallidum was called white matter (0.9 mL). It is now unknown.
- The last 8 to 10 mm of the left occipital pole are unknown, because the image is too dim there.
- Gray matter under the septum and in the basal forebrain is counted as cortex.

Leave a band of one voxel around every border unknown. That is the size of the error against human borders in MRI.

### Tools

| Tool | Version | Weights, training data | Where it worked | Where it did not |
| --- | --- | --- | --- | --- |
| SynthSeg robust | 2.0 in FreeSurfer 8.0.0-1 | Apache-2.0; trained on label maps, no images; terms of each label map not checked | ex vivo whole brain: most of the deep nuclei and ventricles | thin gyral white matter and the cerebellar tree on the same brain; an isolated brainstem gives an empty result |
| Segmento | v0.1, `d8d20a7` | Apache-2.0; part of the training data is non-commercial (allowed by decision on #56, recorded in the provenance) | from my left half to the right half of the brainstem: agreement 0.90 (red nucleus), 0.81 (olive), 0.77 (nigra) | layers (above); HiP-CT white matter 0.74 because it shrinks every volume to 128 voxels a side; MRI examples for a HiP-CT target swap gray and white |
| Cellpose-SAM | 4.2.1.1, `cpsam_v2` of `7c61431` | code and weights BSD-3-Clause; **training data include non-commercial sets (CC BY-NC)**, allowed by the project owner and recorded in the provenance | YO in slab 164 at 2.6 um | YO in slab 127; NN in three of four slabs; every view at 5 um; mouse nuclei below the blob detector |
| `synth-det3d` | v2 | CC-BY-4.0; synthetic data | mouse nuclei (its own report) | YO, NN and LEC views of slab 127 |
| VesSynth | `1f02f40` | code MIT, **no license for the weights** | dark vessels in the HiP-CT midbrain (19 um) and block (32 um) and in the brainstem MRI (100 um): the lines follow the vessels I see | the bright vessels of the block, which it is not made for. Labels are not for training until a license is stated |

Segmento scored 0.90 on the five hippocampus cases, but that dataset is in its training data, so the number says nothing here.

**Not run because of terms:** nnInteractive (CC BY-NC-SA weights), MedSAM2 (CC BY-SA weights).
Whether CellSeg3D is among the training data of Cellpose-SAM is not checked: the paper could not be opened. **Not run for lack of need or
time:** SAM 2.1 (Apache-2.0), HippUnfold, the histological atlas tool of FreeSurfer.

## Where a person's time would help most

No annotation is planned, and nothing above depends on it. Times are guesses.

| What | Views | Minutes |
| --- | --- | --- |
| Name the bands of the cortex in YO on the mid-surface of slab 127, and say where white matter starts | 4 | 20 |
| Confirm the expansion per sample of mEhm and U01hm15x with the group that made the data | none | 10 |
| Mark cells in YO at 2.6 um, in slabs 127 and 164 | 4 of 0.3 mm | 40 |
| Check the brainstem labels, above all the ends of nigra, lemniscus and peduncle | 9 | 30 |
| Check the HiP-CT cortex labels at fused sulci and in the insula | 6 | 20 |

## Limits

- One specimen per modality for most structures. Nothing here measures transfer to another brain, except the MRI blocks.
- My readings, my outlines and my judgment of overlays are not independent of each other.
- Substantia nigra, optic tract, claustrum and hippocampus were seen in HiP-CT or light-sheet views and not labeled.
- The expansion values rest on a nominal cut of 1 mm. For U01hm15x only the size of nuclei is known.
- The illumination correction leaves slow brightness differences. The labels of slabs 24, 127 and 164 use the merged version
  (allineate#235). The results on bands and vessels of slab 127 still use the version before the repair.
