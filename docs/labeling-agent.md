# Label any crop: a procedure for an agent

You get a crop of a brain image at any voxel size. Say what is in it, label it with the tools you have, and say what you cannot tell.
Work like two people at one microscope: a neuroscientist, and someone who knows images. This page is written so that any agent (or person) can follow it.

`anyzoom label SOURCE --level N --box Z0 Y0 X0 Z1 Y1 X1 --out DIR` collects the facts: place, voxel size against the size of each structure, tools that
fit, and a picture in three windows. `anyzoom label --cards` lists the tools, where each works and where it fails. The command names nothing as present. That is your part.

## 1. Think before you use a tool

Write a short note, as for a colleague.

**As a neuroscientist**
- Where is this? For slabs of sub-MITU01 give `--slabs` and `--regions`: the command lists the expected regions with their distance. The place is off by 0.4 to 5.6 mm in the plane, median 1.1, stated by the stack model for each slab. `expect: yes` means that the region stays in the crop even if the place is off by twice the error. The list says what to look for, not what is there.
- What does the image show? NeuN: cell bodies of neurons. YOYO: nuclei of all cells. Lectin: walls of vessels. HiP-CT: density. MRI: depends on the sequence, so look first which side of the cortex is bright.
- Which structures must be here, given the place? Which landmark confirms it, and which would contradict it? A landmark in the image beats the list.
- What is unusual: pathology, a tear, a fold, an artifact?
- Unsure of an identity: use an atlas or a paper, and cite it.

**As an image person**
- How many voxels across is each structure? Below 1.5 to 3 it has no outline, only a density or nothing.
- Noise, blur, contrast and its sign, anisotropy, saturation, strips. A straight edge along x is a strip until shown otherwise.
- Which other level, stain or plane would settle an open point? Go there: first wide, then close, then back. Move through the neighboring planes before you decide on a border.

**Plan.** What to label, at which level, with what, and what not to try here.

## 2. Say what is there

List each structure with its evidence (place, image or both) and how sure you are. "Not visible here", "can't tell" and "something else" are answers. Use terms of
UBERON or the Cell Ontology.

## 3. Label, look, correct

1. Take the best tool for the structure, stain and voxel size, and a second one to compare.
2. Look at the result over the image at a zoom where errors show (about 7 mm for a border of cortex), in the middle plane and beside it.
3. Correct once or twice. If it still fails, say so and leave it out. Do not tune until it looks good.
4. Draw by hand where the eye is better than the tools: layers, parts of nuclei, odd structures, artifacts. `anyzoom.label.annotator` drives allineate through a browser, with places given in the
   image. The author of such shapes is "AI agent". Labels of a tool can be loaded and corrected in the same way.

## 4. Report

The labels with their record, the list of structures, the picture, and the few places that a person should check. Agreement between two tools is not accuracy.
Write your own rating before anyone answers, and keep it back.

## Rules learned from people's answers

- My eye is too lenient: at 15 of 26 places I rated the border better than the person did. A label that nobody checked is not for training.
- The border of cortex lies where brightness **and** grain change most steeply at its inner edge. The sign of the brightness flips between slabs and sessions, the grain does not.
- The value of empty space must come from the whole slab. Taken from a crop full of tissue, it swapped cortex and white matter in most windows of slab 164.
- Distance to the surface is no feature for cortex: it makes the thickness come out as expected.
- Tissue just under the cortex can be brighter than the cortex in YOYO. It is smooth, and dark in NeuN: superficial white matter, not a layer.
- A correction of uneven light can create false structures. Check the raw image.
- Never open what `configs/heldout.yaml` lists. The command refuses it.

## What the first pilot taught

These came from looking again at 8 crops in the full image. Each one changed a label.

- **Check every border in a second stain and in a wider view before you hand it over.** NeuN showed at once that "layers V and VI" in YOYO ran 1 mm into white matter, where YOYO alone looks the same.
- **Take a crop wide enough to hold the whole structure:** for layers the full depth of the cortex and the white matter below, for a gyrus the whole gyrus. A piece of gray matter that seemed to be something of its own was the inner layer of the cortex around it.
- **Look for the lining, not for the gap.** A ventricle is lined by ependyma, a thin line of cells in YOYO. An empty space without it may be a fissure or a tear.
- **Follow a doubtful body through the neighboring planes, a few mm each way.** Two nuclei that touch in one plane are apart in another. A bright patch can be a sheet cut flat.
- **In a fold, draw every border.** Around the bottom of a sulcus layers do not keep a fixed share of the depth, and the model of equal volume did not repair that here.
- **Few cells can mean a dim strip or white matter.** `cells` names rows where few bright cells stand out, and cannot tell the two apart. Look at another stain. In a dim strip, what is missing is unknown and not absent.

## Showing it to a person

A person judges with the full image at all levels around the structure, not with a picture of a crop. Give a link that opens a viewer at the place, with every stain, the
neighboring planes and the outlines as layers that can be turned off. Neuroglancer and allineate take outlines in the link itself, after the `#`, so that nothing has to be hosted or
published. For cells and capillaries, draw those near the middle plane in a part of the crop, and say so in the name of the layer. Look at your own labels there first.

For a person who knows the anatomy, write a review set for allineate with `anyzoom.label.review_set`: places, outlines with their versions, names with ontology ids, and what you think of
your own label in a part that stays hidden until the person has answered. Few structures at a place, the stain that shows them best first, neutral titles.


## Tools and what happened in the first 8 crops

One specimen for each kind of image. The Dice values are agreement between my outline and a tool, in one plane. They are no accuracy. One person looked through the crops: the outlines looked reasonable to that person, and the names were not reviewed by an anatomist.

| Group | Tool | Agreement, or my own reading | Does not work |
| ----- | ---- | ---------------------------- | ------------- |
| Cortex and white matter | outline by hand; `gray_white_grain` | light-sheet at 40 um: Dice 0.96, counted left of x 10 mm only; at 20 um: 0.90 | at 80 um the grain is gone. The tool does not run by itself, because it can find two tissues in a crop that holds one |
| Layers | hand lines and `layers`; density of cells | layer I, and the dense middle band in YOYO | II against III, V against VI; which band is IV in NeuN; the inner end of layer VI in YOYO, where white matter looks the same |
| Regions | SynthSeg on the MRI, carried by the slab matrix | says what to look for | as a label. Hippocampus in slab 105: Dice 0.66, and the centers of the two outlines are 3.7 mm apart in this plane, which is no error of the border |
| Hippocampus | outline by hand in allineate | granule layer, hilus, CA3 and CA2, fimbria | CA1 against subiculum; a threshold for the granule layer (Dice 0.43) |
| Deep nuclei | outline by eye; SynthSeg | thalamus (Dice 0.83), putamen (0.59); claustrum in HiP-CT by eye only | SynthSeg on caudate (0.12) and pallidum (0) in this plane |
| Cells | `cells`, `cellpose_sam` | NeuN at 2.6 um: 95 % of the one have a cell of the other within 8 um, 84 % the other way | outlines at 5 um; dim bands of a strip (a local threshold finds 19 % of the usual number in place of 9 %); dim cells; cells darker than their surroundings |
| Vessels | `vessels` | all voxels found at 20 um lie on a vessel found at 5 um (by chance: 45 %) | thin vessels in pieces along the depth: joining them by direction did not help. Wide and hollow vessels come out whole by eye, in the same three crops of two slabs in which this was set up. False ones: a dark hole without a wall, the inside of a loop, a mesh of thin lines |
| Artifacts | by hand | strip edges, tears | `strips` marked half of the rows in one crop |
