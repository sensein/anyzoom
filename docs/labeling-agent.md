# Label any crop: a procedure for an agent

You get a crop of a brain image at any voxel size. Say what is in it, label it with the tools you have, and say what you cannot tell.
Work like two people at one microscope: a neuroscientist, and someone who knows images. This page is written so that any agent (or person) can follow it.

`anyzoom label SOURCE --level N --box Z0 Y0 X0 Z1 Y1 X1 --out DIR` collects the facts: place, voxel size against the size of each structure, tools that
fit, and a picture in three windows. `anyzoom label --cards` lists the tools, where each works and where it fails. The command names nothing as present. That is your part.

## 1. Think before you use a tool

Write a short note, as for a colleague.

**As a neuroscientist**
- Where is this? For slabs of sub-MITU01 give `--slabs` and `--regions`: the command lists the expected regions with their distance. The place is off by 1 to 4 mm. It says what to look for, not what is there.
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
- Distance to the surface is no feature for cortex: it makes the thickness come out as expected.
- Tissue just under the cortex can be brighter than the cortex in YOYO. It is smooth, and dark in NeuN: superficial white matter, not a layer.
- A correction of uneven light can create false structures. Check the raw image.
- Never open what `configs/heldout.yaml` lists. The command refuses it.

## Tools and what happened in the first 8 crops

One specimen for each kind of image, rated by the agent alone. A person has not answered yet.

| Group | Tool | Works | Does not work |
| ----- | ---- | ----- | ------------- |
| Cortex and white matter | outline by hand; `gray_white_grain` | light-sheet at 20 and 40 um: Dice 0.90 and 0.94 between the two | at 80 um the grain is gone, the tool fails |
| Layers | hand lines and `layers`; density of cells | layer I, and the dense middle band in YOYO | II against III, V against VI; which band is IV in NeuN |
| Regions | SynthSeg on the MRI, carried by the slab matrix | says what to look for | borders: the hippocampus of slab 105 was 3.7 mm off |
| Hippocampus | outline by hand in allineate | granule layer, hilus, CA3 and CA2, fimbria | CA1 against subiculum; the threshold finds the granule layer with Dice 0.43 only |
| Deep nuclei | outline by eye; SynthSeg | thalamus (Dice 0.83 between the two), putamen, claustrum in HiP-CT | SynthSeg on caudate and pallidum in this plane; substantia nigra against subthalamic nucleus |
| Cells | `cells`, Cellpose-SAM | NeuN at 2.6 um: 95 % of the one have a cell of the other within 8 um | outlines at 5 um; dim bands of a strip; dim cells |
| Vessels | `vessels` | large and small vessels in lectin at 5 and 20 um | hollow vessels come out as two walls; pieces along the depth |
| Artifacts | by hand | strip edges, tears | `strips` marked half of the rows in one crop |
