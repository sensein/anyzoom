# Ledger of issue #56: what was tried

22 December 2026. Rows 36 to 44 follow the review of #74, rows 45 to 54 are the slabs and Cellpose-SAM, rows 55 on follow the checks by a person. "Seen" means that a model looked at the overlay. Scores are against human labels where the entry says so.
Programs are in `scripts/structures/`. They read and write below the directory in `ANYZOOM_LABELS`.

| # | Image | Attempt | Result | Kept |
| --- | --- | --- | --- | --- |
| 1 | MSD hippocampus, 5 cases drawn by seed | outlines on 8 to 10 sagittal views, fitted to intensity (round 1) | human labels: 0.782 whole, 0.752 mean of the parts | no |
| 2 | same | round 2: shift by up to 1.5 voxels to the best match, more weight on intensity. Reason: coronal views showed two cases one voxel too high | 0.819, 0.788 | 2 cases |
| 3 | same | round 3: smoothed across slices, because of spikes in the head | 0.815, 0.783 | 3 cases. Submitted mix: 0.814, 0.782, so round 2 alone was better |
| 4 | DANDI:000026 blocks | three classes by local intensity, border of the layers at 62 % | layers too thin, noise in the air | no |
| 5 | same | border at 70 %, outermost 0.9 mm always outer layer | I55 and I63 before any example: inner 0.73 and 0.63, outer 0.79 and 0.74 | reported as "before" |
| 6 | same, after opening I64, I57, EXC022 | border at 86 %, chosen on I64 (error 0.17 mm) and confirmed on I57 (0.17 mm) | I55 and I63: inner 0.84 and 0.86, outer 0.83 and 0.87 | yes |
| 7 | EXC022, embedded in gray medium | air threshold | empty mask | no |
| 8 | same | brain surface by watershed between medium and tissue, then as above, with the drift of both classes tied | cortex 0.88, inner 0.68, outer 0.74; outer gyri lose the inner layers | tuning only |
| 9 | labels of I57 | read as filled regions | they are lines (three surfaces), so only distances were scored | |
| 10 | DANDI:000243 | red nucleus and nigra from 5 to 7 outlined planes | seen, good; nigra cut at its rostral end on purpose | yes |
| 11 | same | olive ribbon by a threshold inside the outline | seen, good; fills part of the hilum on the right | yes |
| 12 | same | colliculus, lemniscus, peduncle | low contrast, fit moves 40 to 60 % of the outline | marked not usable or with limits |
| 13 | same | SynthSeg 2.0 at 400 um | empty result, quality scores below 0.08 | no |
| 14 | ds002179 brain, 500 um | SynthSeg robust | quality 0.72 to 0.91; deep nuclei follow the image, gyral white matter and cerebellar tree do not | nuclei, ventricles |
| 15 | same | cortex and white matter refitted from 14 with a local two-class fit | **wrong**, found in review: lateral frontal and temporal cortex called white matter up to the surface on both sides. I had checked it in a window (8 to 44) that hides the dim cortex there | replaced by 39 |
| 16 | HiP-CT hemisphere | two-class fit, 8 mm drift, narrow acceptance | buried gray matter in the bright middle called white | no |
| 17 | same | drift 6 mm, all voxels beyond each class accepted, 5 rounds | seen, good for cortex; thalamus split. Found in review: the fluid in the atrium called cortex | after 41 |
| 18 | HiP-CT slab | as 17 | seen, good except a gray rim on the cut faces | rim removed |
| 19 | HiP-CT midbrain | red nucleus fitted by intensity | contrast-to-noise 0.4, ragged border | outline used instead |
| 20 | YO at 5 um | blobs of 8 to 34 um counted per level | the noise estimate fails where the blob is smaller than a voxel; numbers discarded | no |
| 21 | CellSeg3D, 5 volumes | blobs, threshold 9, half height | human labels: F1 0.911, mask Dice 0.37 | reported |
| 22 | same | threshold 5.5, masks at 35 % height, because dim cells were missed | F1 0.906, mask Dice 0.56 | reported |
| 23 | CellSeg3D | `synth-det3d` with a decoder of my own at the wrong scale | 3,500 to 6,700 objects per volume; not a fair test, not scored | no |
| 24 | YO, NN, LEC at 2.6 um, one view | blobs against `synth-det3d` v2 with its own thresholds | YO 1,358 against 59; NN: detects rows of instrument dots; LEC: 1,301 false cells | neither |
| 25 | LEC at 5 um | ridges after removing the glow | seen: follows vessels where they are bright, noise elsewhere | shown, not usable |
| 26 | YO slab 127, corrected | clicked points joined along the ridge | seen: good on 4 of 5 paths, detours at two sulci. Distance of clicks to the ridge about 0.26 mm | shown, not named with certainty |
| 27 | mEhm MBP | dark core called cortex | **wrong**: the core is white matter that the stain does not reach | rejected |
| 28 | NN slab 127, corrected | overview | brightness jumps by blocks along the strips; not readable | no |
| 29 | Segmento | left half of the brainstem to the right half | agreement: red nucleus 0.90, olive 0.81, nigra 0.77, pyramid 0.67, mammillary body 0.67, colliculus 0.66, lemniscus 0.45 | not used, own labels are at hand |
| 30 | Segmento | hippocampus with 3 and 8 human examples | 0.90 whole; the dataset is in its training data | not counted |
| 31 | Segmento | layers with 2 human examples | human labels: inner 0.74 and 0.80, outer 0.57 and 0.74 | no |
| 32 | Segmento | HiP-CT hemisphere to slab | agreement 0.74 and 0.77; loses white matter in the middle | no |
| 33 | Segmento | MRI brain to HiP-CT | agreement 0.01 and 0.37: gray and white swapped | no |
| 34 | VesSynth | HiP-CT midbrain and block, brainstem MRI | seen: follows dark vessels in all three; misses the bright vessels of the block. About 1 % of voxels labeled | kept apart, not for training: no license for the weights |
| 35 | Blind reading | 16 brainstem views, 8 structures, twice | 12 found, 3 missed, 6 beyond the labels; 127 of 128 answers repeated | reported |
| 36 | ds002179 brain | local two-class fit with the outermost cortex held as gray | lateral cortex right; the bright middle of the white matter flips to cortex | no |
| 37 | same | white matter held where it is more than 9 mm from a surface | wrong: buried cortex in fused sulci is that deep | no |
| 38 | same | as 36, each class following the one with more voxels nearby | whole regions flip together | no |
| 39 | same | one gain field for both classes, started from the cortical rim (`classes.gray_and_white`) | seen on every 10th plane in three directions: good, but I missed the callosum (row 43). Unknown: specks beside the deep nuclei, slivers in sulci, the dimmest 0.4 % | yes |
| 40 | hemispheres of DANDI:000026 at 480 to 600 um | the program of 39, frozen before scoring | human labels: cortex 0.93 (I55) and 0.97 (I63), 0.83 and 0.89 with a 1.5 mm margin; tuning specimens 0.94 and 0.91 | reported |
| 41 | HiP-CT hemisphere | fluid, thin shells on cut faces, brainstem and the back of the atrium set to unknown | seen in 42 planes: good. A few small deep patches of cortex are still called white matter (planes 398, 416) | yes |
| 42 | mEhm, U01hm15x | thickness of all slabs from single strips | mEhm 2.0 to 3.2 mm, different per sample; U01hm15x is cut by the scan | replaces the single factor |
| 43 | ds002179 brain | cortex inside the callosum mask set to white matter where seen, else unknown. Reason: the review found the back of the callosum labeled cortex | 4.0 mL before, 0 after. Seen on coronal 100 to 260, with every 4th plane from 120 to 148, axial 105 to 123 and sagittal 118 to 142: callosum and fornix are white matter, cingulate cortex is intact | yes |
| 44 | same | dark band under the pallidum, called white matter, set to unknown | seen in the views of row 43; 0.9 mL | yes |
| 45 | slabs 24, 72, 127, 164 | correction of allineate `46095360`, 12 acquisitions | 11 fitted, 1 refused (127 NN), 1 warning (72 LEC) | 7 used, 1 as a check |
| 46 | same | outlines of the tissue compared between stains, strip by strip | 72 YO 0.4 to 1.3 mm off in five strips and 72 LEC 19 to 42 mm off in six (rough), without a warning that says so | both excluded |
| 47 | same | strokes and a random forest within each slab, round 1 | borders follow the image in 24, 127 and 164. Three of my strokes crossed a border | replaced |
| 48 | same | round 2: strokes corrected, ventricle and cut faces unknown | seen: better in 24, 127 and 164. Unseen strokes right: white 0.82 to 0.91, cortex 0.85 to 0.95. Slab 72: 0.74 and 0.89, ragged | 24, 127, 164 |
| 49 | slabs 24 and 164 | the same strokes on YO alone | border 0.59 and 0.23 mm from the labels (median) | check only |
| 50 | CellSeg3D | Cellpose-SAM at 30 pixels per nucleus in three directions | stopped after 10 minutes without a result: 1.6 billion voxels per volume | no |
| 51 | CellSeg3D | Cellpose-SAM: voxels as they are; enlarged to 15 pixels; plane by plane at 30 pixels | centroid F1 0.75, 0.35, 0.32; blobs 0.91 | no |
| 52 | YO, slabs 127 and 164 | Cellpose-SAM, voxels as they are | 164: agrees with the blobs both ways (0.91, 0.92). 127: 0.43 and large merged objects | 164 at 2.6 um |
| 53 | NN, slabs 24, 72, 127, 164 | same | follows bright cells in 72, finds few in the others | no |
| 54 | slabs 24, 127, 164 | gain of the correction in the labeled planes, and corrected against stored images, after the warning in allineate#240 | gain 0.63 to 1.73 times its median; no structure that is not in the stored image | labels kept |
| 55 | slabs 24, 127 | a person judged random places of the border at a zoom of 7 mm | 4 right, 4 off by a little, 6 wrong of 14; doubtful places 4 of 4 wrong. My own reading of the same places agreed at 7 of 14 and was more lenient at the rest | labels withdrawn |
| 56 | MITU01, NN and YO | sign of the contrast in 180 acquisitions, white matter from the MRI | changes in blocks in NN and between sessions of one slab; not with voxel size | reported |
| 57 | slab 24, 127 | MRI border by the affine link alone | drawn lines at 0.12 to 0.86 mm (median) | start |
| 58 | same | fit by local correlation, first versions | **wrong**: a constant in a denominator made uniform tissue look correlated, and buried folds moved away. Seen in the overlay, not in the score | rejected |
| 59 | same | fixed, with the direction of each stain given, surface rim left out | seen: follows buried folds in both slabs; dim gyri of the MRI fail in slab 127 | start of 60 |
| 60 | same | border moved to where the slab changes: brightness in 24, graininess of YO in 127 | drawn lines at 0.13, 0.14, 0.14, 0.16 and 0.42 mm (median). Five rounds in slab 24 let it wander, so two rounds and a limit of 0.9 mm | not checked by a person |
| 61 | slabs 24, 72, 127, 164 | graininess against brightness | graininess 0.82 to 0.96 in seven images, brightness 0.11 to 0.87 | reported |
| 62 | slab 164 | all places judged by the person | 9 of 9 random places off by a little, cortex too thin by 0.33 mm. Over all three slabs my reading agreed at 11 of 26 and was more lenient at 15 | label withdrawn |
| 63 | same | the first forest again without one part at a time | without the distance to the surface the offset goes from -0.33 to +0.05 mm; without the coarse features it stays at -0.28 mm | cause found |
| 64 | slabs 24, 127, 164 | brightness and graininess across the drawn lines | the person's line lies on the steepest change of brightness | definition |
| 65 | slab 164 | MRI, then brightness of NN alone | loses white matter where it is as bright as cortex | rejected |
| 66 | same | MRI, then brightness with graininess, brightness alone for the last 0.35 mm; five places set by eye, one of them by the person's comment | drawn lines at 0.11 mm (median) | not checked by a person |
| 67 | slabs 24, 127 | second labels judged by the person at new random places | 8 right, 9 off by a little, 0 wrong, 1 undecided of 18; drawn lines at 0.15 and 0.12 mm (median) | with limits |
| 68 | slab 127 | dark band of YO, read as white matter from round 1 | **not confirmed**: in round 2 the lines run along its darkest point | statement withdrawn |
| 69 | slab 24 | shift the whole border by the bias of round 2 | round 1 gives the opposite sign (+0.14 and -0.09 mm) | no |
| 70 | slabs 24, 127 | border moved to all drawn lines, two places painted, one set to unknown | 1 % of the area changes | final version, not tested again |
| 71 | slab 164 | border moved to the lines of round 3 | 0.2 % of the area changes | final version, not tested again |
| 72 | 8 pilot crops of the labeling agent | outlines by hand and by eye, one or two tools each | [table](labeling-agent.md#tools-and-what-happened-in-the-first-8-crops) | outlines looked reasonable to one person, names not reviewed |
| 73 | strips in slab 58, 40 um | rows off the running median | half of all rows marked | not used; the strip edge was drawn by hand |
| 74 | cortex at 80 um, slab 105 | graininess | white matter comes out as cortex | not used |
| 75 | layers in a fold | equal volume in place of a fixed share of the depth | sulcus: range of the I/II border 0.16-0.40 against 0.19-0.35; bank: worse | not kept, borders drawn by hand |
| 76 | cells | threshold that follows the noise in the plane | people's nuclei: F1 0.81 and 0.81, with half of each volume dimmed 0.73 and 0.77 | kept as an option |
| 77 | thin vessels | pieces joined by direction over 35 um | 22 gaps closed, pieces not fewer (114 and 130) | not kept |
| 78 | wide and hollow vessels | body at a coarser scale, and what a closed wall encloses | whole by eye, in the same three crops of two slabs in which it was set up | kept; false ones in a hole without a wall, a loop and a mesh |

**Resources.** GPU: 1.8 GPU-hours, of which 0.24 were lost to a job that held an L40S during a slow download and 0.17 to a setting that was too large. Disk: 30 GB, of which the labels take less than 10 MB.
GPU jobs: 34012515 (canceled), 34017418 (failed import), 34020755 (Segmento), 34022200 (VesSynth), 34040256 (canceled), 34044847 and 34047175 (Cellpose-SAM, stopped when the runs that count were done).
