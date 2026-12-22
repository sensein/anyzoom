# View-based neuroimaging transformer: pre-training plan and supporting reviews

Dec 21, 2026 · Satra


> **Repository copy.** This is the complete plan and its three appendices, exported on 21 December 2026 from the
> working document (revision 30). Three details were changed for the public copy: the name of the lab's partition, a
> pointer to internal working drafts, and the diagram, which is redrawn as `figures/staged-plan.svg`.
>
> **Where the repository differs from the text, or later checks corrected it:**
>
> - Scratch use is limited to 2 TB in total (`configs/pilot.yaml`: cache 300 GB, pool 1.5 TB, runs 200 GB). The text
>   budgets a 2 TB pool plus about 1 TB of checkpoints; the 2 TB limit takes precedence.
> - DANDI:000108 has five subject folders but three donors: `sub-MITU01` and `sub-MITU01h3` are one donor, and
>   `sub-mEhm` and `sub-U01hm15x` are one donor (allineate `bank-manifests/v1/splits.json`). The third, SChmi53, is
>   held out.
> - DANDI:000108 reaches 0.34 x 0.48 x 0.34 um voxels in `sub-U01hm15x`. The text gives 2.56 um as its finest voxel.
> - DANDI:000243 is 6.1 GB because it stores the image twice: a 3.0 GB OME-Zarr and a 3.1 GB NIfTI.
> - All micro-CT in DANDI:001278 is from specimen Hb1, which is held out, so no micro-CT is available for pretraining.
> - The ORCD mirror holds current DANDI blobs, but its Zarr copies stopped in May 2026 (see the README).
> - A compressed pool block takes 4.0 MB (light-sheet), 5.9 MB (HiP-CT) or 6.6 MB (MRI), measured on 32 blocks each.
>   The text counts on 3 to 4 MB, so 1.5 TB hold about 350,000 blocks, or 22 M samples at 64 crops per block.
> - Rotary wavelengths run from 16 um to 410 mm. The text's range, 1 um to 10 mm, aliases above about 625 um per voxel.
> - The review of Segmento was added after the export, on 21 December 2026: Backbone choice, Browser and cluster,
>   Protocol item 8, Open questions and Appendix B.5.
>
> The work items derived from this plan are tracked in the repository's issues.

## Summary and design target

The recommended backbone is a plain 3-D vision transformer in the style of Primus, with rotary position encoding (RoPE) in physical units and voxel-size and level conditioning, pretrained first with masked autoencoding (MAE) and then with cross-level self-distillation. A matched CNN (nnU-Net ResEnc-L with a voxel-size input) is the control, and a trained hierarchical encoder that follows the existing `hier1` design is the second candidate. The pilot needs about 150 to 300 H100 GPU-hours and 200 to 400 L40S GPU-hours over three to four weeks; the scale-up needs about 2,600 H100 GPU-hours. All GPU-hour and throughput figures are estimates; their assumptions are stated under Throughput and cost estimates.

The closest published design is MuViT (CVPR 2026): crops from several pyramid levels share one world-coordinate frame, RoPE runs on those coordinates, and pretraining is a multi-level MAE. MuViT is 2-D and has no released weights; the recommended backbone extends it to 3-D in micrometres. The imaging review (Appendix C) adds that the main risk for such a model is transfer to a new specimen, instrument or beamline, not transfer to a new zoom.

**Design target.** The model sees what the viewer shows: a crop at one pyramid level, as a 2-D plane (xy, xz or yz) or an anisotropic 3-D slab (for example 16 x 128 x 128 voxels). Each crop carries its per-axis voxel size and its level. One set of weights must run from about 0.37 um voxels (micro-CT punches in DANDI:001278; HiP-CT zooms reach 0.857 um) to about 1.6 mm voxels (the coarsest MRI level), a range of roughly 4,000. The pretrained encoder is the backbone for the single model of allineate #199 that segments tissue, cortex and white matter, laminae and cells in whichever view is shown.

**What already exists in allineate.** The repository already has most of the plumbing this plan relies on:

- a training pipeline on ORCD with streamed DANDI 000108 crops at random pyramid levels (`data.kind: zarr`), described as the hook for self-supervised pretraining (`train/README.md`);
- Slurm templates that survive preemption (`--requeue`, `--signal=B:USR1@120`, periodic checkpoints, identity checks on restart, index-deterministic sampling);
- a 5.5 M parameter 3-D U-Net with a FiLM voxel-size input, exported to ONNX and run in the browser on WebGPU;
- the zoom survey (`docs/survey/ZOOM-SURVEY.md`), which recommends per-axis log2 voxel-size conditioning, a coarser second input level, and per-slab normalisation, and asks for an ablation with conditioning off;
- the hand-programmed hierarchical transformer `hier1` (`docs/hierarchical/SPEC.md`), which takes the voxel size as an input token and runs one weight file at every level;
- an evaluation harness with donor-grouped bootstrap intervals and label-free consistency checks across levels and intensity maps.

**How this document is organised.** The plan comes first. Appendix A reviews multi-scale architectures and medical and microscopy foundation models; Appendix B reviews 2026 papers and repositories; Appendix C reviews multi-scale anatomical imaging techniques and public datasets. Findings that drive a decision are stated once in the plan, and the appendices keep the supporting tables.

**Scope of the sources.** The plan draws on the allineate repository at commit `12c244c` (20 December 2026), primary sources for models and licenses, and metadata read anonymously from the DANDI S3 bucket. The GitHub pages of issues #199, #13 and #14 could not be read because of the fetch service’s rate limit; the scope above follows the request and the repository’s own references to #13 (scale-adaptive model) and #14.

## Instruments and visible structure by scale

A general model has to decide, for each view, which structures the voxel size and field of view make visible, and segment those. The structures visible in a view depend on the instrument’s contrast and on the voxel size, not on the dataset. The table lists the instruments in the DANDI and LINC data named for this work, with the voxel range that the archives’ pyramids span. Appendix C, Tables C1 and C2, give the voxel size at which each structure class becomes visible across all anatomical techniques.

| Instrument (example data) | Voxel range, finest to coarsest level | Contrast | Fine views | Middle views | Coarse views |
| --- | --- | --- | --- | --- | --- |
| Light-sheet, cleared human tissue ([DANDI:000108](https://dandiarchive.org/dandiset/000108)) | 2.56 x 3.63 x 2.56 um to 164 x 232 x 164 um | stain-specific fluorescence (YO nuclei, NeuN, lectin, IBA1, others) | nuclei, somata, capillaries | cell clusters, vessels, laminae | tissue, cortex and white matter, sulci |
| Light-sheet, cleared mouse and human tissue (SELMA3D, mesoSPIM; evaluation only, because of NC or unconfirmed licenses) | 0.54 to 6 um at full resolution | c-Fos, vessels, nuclei, plaques, microglia, axons | cells, plaques, vessels, axons | density, vessel trees | regions |
| Synchrotron HiP-CT ([DANDI:001278](https://dandiarchive.org/dandiset/001278)) | 0.857 um to about 2.5 mm | X-ray phase contrast | vessels, fibre bundles, large somata | laminae, nuclei boundaries | whole-hemisphere anatomy |
| Micro-CT punches (DANDI:001278) | 0.369 to 9 um | X-ray absorption | vessels, fibres | tissue texture | sample outline |
| Ex vivo MRI ([DANDI:000243](https://dandiarchive.org/dandiset/000243), 001278, macaque template in 001372) | 50 um to about 1.6 mm | T2-weighted, T2\*-weighted | brainstem nuclei, laminae in some contrasts | grey and white matter, nuclei | ventricles, lobes |
| Diffusion MRI (001278, 001372) | 250 to 400 um | several channels (colour FA, mean diffusivity) | tract boundaries | tracts | whole-brain bundles |
| Blockface photography (001372) | 150 um | reflected light | grey and white matter | regions | whole brain |
| Serial OCT (DANDI:000722; PS-OCT also in 001278) | micrometre scale (not read) | scattering, orientation | vessels, fibre orientation | laminae | tissue |

**Requirements for the model.** Four requirements follow, and they are part of the shortlist criteria.

1. **Contrast.** Bright-on-dark fluorescence, X-ray phase contrast and MRI contrasts differ in polarity and texture. Pretraining augmentations include random monotone intensity maps and polarity inversion for CT and MRI. A modality embedding is given with dropout, so the model also runs when the modality is unknown.
2. **Channels.** Most sources have one channel; diffusion MRI has several. Channels enter as separate token groups with a channel embedding, so the same encoder accepts one or many channels. The pilot uses single-channel sources only.
3. **Resolvability.** Each class in the label ontology carries a physical size range, as `hier1` does for nuclei, somata and clusters. A class is segmented as objects when its size spans at least about three voxels and fits inside the field of view. Below that, the model predicts a density map (objects per mm^2 or mm^3), as the zoom survey recommends for cells at coarse levels. Classes outside both ranges are reported as not resolvable in this view.
4. **Open label set.** A query-based decoder (Mask2Former style) takes one learned query per ontology term, keyed to UBERON and Cell Ontology identifiers. Free-text prompts are not relied on, because SAM 3 failed on nuclei and other specialised concepts in 2026 tests. A label-tree loss lets datasets labelled at different depths of the hierarchy share one head, and a scalar input like UnSAMv2’s granularity slot (Apache-2.0) carries log voxel size and level to the decoder. The allineate label schema already stores ontology CURIEs (issue #148). Point and box prompts, as in SAM, cover visible structures that have no term yet. A few labeled examples are another way to specify such a structure (in-context segmentation); the pilot measures this as a secondary result (see Protocol).

Electron microscopy, expansion microscopy, spatial omics and in vivo clinical MRI are outside the data named here, although in vivo MRI checkpoints (OpenMind) are considered as initialisation. The next section lists what the model needs in order to take them on later.

## Requirements for instruments beyond the pilot data

To cover expansion microscopy, electron microscopy, spatial omics and X-ray nanotomography, the model needs to be conditioned on more than voxel size: also on the tissue scale factor, the contrast or stain, and the channel set, and its targets should change with zoom so that it is asked only for structures that are visible at the current level. These requirements come from the imaging review (Appendix C); none changes the pilot, but the pilot’s interfaces should leave room for them.

**Conditioning and input**

- **Tissue-referred voxel size.** Expanded and cleared samples have two voxel sizes, the microscope voxel and the tissue voxel, and file metadata often records only the first. Condition on per-axis voxel size referred to the original tissue, using the expansion or shrinkage factor (ExM 4 to 20x, mELAST 3 to 4.5x, solvent clearing up to 60 % shrinkage, dehydration or paraffin 40 to 60 % by volume, SHIELD swelling of mouse brain above 60 %), with about 10 % jitter in training to absorb expansion-factor error between gels.
- **Correctable metadata.** Voxel sizes may change after acquisition (28 % sectioning compression in H01), so conditioning accepts per-axis values that can be corrected.
- **Modality and stain descriptor.** The same structure appears with opposite polarity across instruments: EM membranes are dark while dense expansion stains are bright, OCT scattering inverts Gallyas myelin contrast, and X-ray white matter changes sign with dehydration. A modality token and display-like augmentation (inversion, gamma, window) bridge these.
- **Variable channels.** Channel counts range from 1 to over 60 (multiplexed protein imaging, PRISM barcodes), and channel meaning changes by antibody and round in multiplexed light-sheet. Per-channel tokens carry a marker identity. In spatial omics the DAPI or nucleic-acid channel, often with polyA, 18S rRNA or membrane stains, is a shared anatomy input at 0.1 to 0.2 um per pixel; whether raw images are released must be checked per dataset.
- **Orientation-valued channels.** dMRI, PS-OCT and 3D-PLI store orientations per voxel. Either use scalar derivatives (b0, mean DWI, FA) or accept orientation channels with augmentation that rotates the stored vectors. Indices such as axon diameter are sub-voxel model estimates, not visible structure.
- **Planes or slabs by anisotropy.** STPT (285:1), serial-section EM (4 x 4 x 40 nm, 10:1), DHARANI 3-D (3.75:1) and most spatial omics (sections 200 to 500 um apart) are plane sources at fine levels. FIB-SEM, HiP-CT, synchrotron micro-CT, fMOST (6:1) and light-sheet (2:1) are slab sources. Serial-section EM becomes isotropic near 8x in-plane downsampling and inverts beyond it; the 11.7T MRI data are 5:1.

**Targets that depend on zoom**

- Gate each label class by its characteristic size, masking classes smaller than a few voxels at the current level with the thresholds in Appendix C, Table C1. This extends the resolvability requirement above.
- Tie the label hierarchy to level: synapses and neurites at 4 to 100 nm; cell instances with class or subclass at 0.3 to 2.5 um; laminae as depth or probability at 2 to 100 um; nuclei, areas and tissue classes at 100 um and above. At MRI voxel sizes, predict cortical depth or laminar probability rather than hard layer masks, since in vivo MRI gives intensity profiles across depth, not discrete bands.
- Labels are re-derived per level. As an estimate from resolution arithmetic (not a published study), 4 nm EM downsampled 8x keeps membranes and most neurites but loses vesicles; at 64x only somata, nuclei, vessels and myelinated axons remain, and a neurite instance becomes neuropil or a tissue class.
- In spatial omics, tie taxonomy depth to level: subclass or supertype instances at the finest zoom, cell-type density for laminae and nuclei at middle zoom, CCF or BARseq area labels at the coarsest zoom. The 5.4 million Zhuang MERFISH cells with CCF coordinates can project laminar and areal targets onto CCF-registered light-sheet volumes without new annotation; human data have no single common framework.
- Treat spatial-omics cell masks and atlas projections as weak labels, and record the segmentation method as metadata. Sequencing-based outputs (Visium, Slide-seq, Stereo-seq) are count rasters, not images: use them as coarse labels aligned to a paired H&E or nucleic-acid image, with bin size as conditioning.
- In sparse data (genetically targeted neurons, barcoded cells), treat unlabelled voxels as unknown, not background.

**Transfer between instruments**

- ExA-SPIM is the expanded analogue of the DANDI and LINC light-sheet data, so a correctly conditioned model can transfer between them.
- At about 10 nm, dense expansion images match EM in content but not in contrast.
- XNH looks like EM at 3 to 10x coarser voxels, and its published segmentation reused an EM network pretrained on CREMI, so EM pretraining transfers.
- HiP-CT gives a physical pyramid from about 25 um to 1 um in the same organ, but finer levels are separate acquisitions with their own contrast and noise, not upsampled copies; gray values are not calibrated across scans or beamlines.

**Sampling, augmentation and formats**

- Stratify crops by dataset, modality and level rather than by bytes, or DANDI 000108 (376.7 TB, against about 6 GB for 000243) dominates.
- Model instrument artifacts as nuisances: light-sheet stripes and depth falloff, tile seams and vignetting, slab and section faces every 0.3 to 4 mm, missing sections, X-ray rings, phase fringes and radiation bubbles, OCT speckle, stain drift, tears and folds. Keep seam and slab metadata so evaluation can report performance near seams.
- Each major volume uses a different container (precomputed, N5, OME-Zarr, DVID, webKnossos), and each needs a streaming adapter; HiP-CT JPEG2000 stacks need conversion or a dedicated reader.

## Backbone choice

The first three entries of the shortlist are trained and compared in the pilot; the last two are reference baselines. No published 3-D model, and no 2026 model, takes physical voxel size and pyramid level as inputs for microscopy or for promptable segmentation, so that part of the backbone is new work. The architectures and foundation models behind the ranking are reviewed in Appendix A, and the 2026 work in Appendix B.

Ranking criteria, in order: handles any voxel size and level without resampling; accepts every instrument in the instrument table (contrast, channels); accepts 2-D planes and 3-D slabs with one set of weights; works with a query-based decoder for an open label set; license of reusable weights; a path to the browser; maturity of code.

| Rank | Model and recipe | Why | Initialisation | Runs where |
| --- | --- | --- | --- | --- |
| 1 | Plain 3-D ViT in the style of Primus, with RoPE in micrometres, adaptive layer norm on per-axis log2 voxel size and level, per-axis patch sizes and NaViT packing; MAE in the pilot, MAE plus cross-level iBOT in the scale-up; query-based decoder | Meets every criterion. MAE scales and tolerates variable token counts. Physical RoPE gives one position system from 0.3 um to 1.6 mm | from scratch; Primus-M OpenMind (CC-BY-4.0) as an ablation | ViT-B and ViT-L on cluster GPUs; a distilled ViT-S in the browser |
| 2 | nnU-Net ResEnc-L with a FiLM voxel-size input (the existing `unet3d` FiLM path, scaled up), masked-convolution pretraining as in nnssl | Strong on small, local objects (nnFoundation found the CNN ahead on localised tasks). Matched control for the ViT, with the same data and augmentations | OpenMind ResEnc-L (CC-BY-4.0) | ResEnc-L on cluster GPUs; distilled into the 5.5 M U-Net class that already runs in the browser |
| 3 | Trained hierarchical encoder that follows `hier1`: stride-2 overlapped patch merging in physical units, depthwise-convolution feed-forward (as in SegFormer3D), voxel-size token; SimMIM-style masked pretraining | Matches the hand-programmed `hier1` that already runs in WGSL at every level. Hierarchy suits cells and laminae. Small enough to run in the browser without distillation | from scratch; reimplemented, because SegFormer3D code is GPL-3.0 | browser and cluster |
| 4 | DINOv2 ViT-L, frozen, on 2-D planes | Strong 2-D features at any image size; a baseline for the plane views | DINOv2 (Apache-2.0) | cluster; ViT-S/14 variant in the browser |
| 5 | Swin-UNETR or SwinUNETR-v2 (MONAI) | Mature tooling. Fixed windows, resampling and CT-only self-supervised weights make it a reference baseline only | MONAI bundle (Apache-2.0) | cluster |

**Architecture choices for rank 1**

- A plain encoder with a light decoder (Primus) fits best. MAE works on a variable number of tokens, and RoPE is the natural place to put voxel size: each axis’s rotary frequency is set in micrometres, so token positions are physical coordinates at every level without resampling. MuViT (CVPR 2026, code BSD-3-Clause, no weights) is the design reference; its Dirichlet allocation of visible tokens across levels during multi-level MAE is adopted.
- Physical RoPE is not enough on its own. A controlled 2026 study found that position encoding in physical units gave no average robustness to spacing change, so voxel-size variety during pretraining and continuous voxel-size sampling carry the robustness; conditioning stays an ablation.
- A fixed 8^3 token does not suit 16 x 128 x 128 slabs or 2-D planes. Per-axis patch sizes chosen from the spacing ratio (the SPAD rule), FlexiViT-style resizing of the patch embedding, and NaViT packing let 2-D and 3-D crops share a batch.
- Voxel size and level also enter through FiLM or adaptive layer norm on log2 spacing per axis. RoPE encodes geometry; the conditioning signal tells the network what scale of anatomy it is seeing. HyperSpace supports the idea, but a full hypernetwork is too heavy for a ViT.
- Hierarchical encoders (Hiera, Swin) fit cells and laminae well, but their masking schemes break under variable token grids. Hierarchy is better placed in the decoder, with UNETR-style taps from intermediate encoder blocks.
- Scale-equivariant networks cover about 1.4x of scale, against about 4,000x here. Conditioning covers the range at lower cost.
- Design references only: Horus (December 2026) uses tokens of fixed physical size and re-reads flagged coarse cells at finer grain, close to a zoom-driven viewer; LAD (MICCAI 2026) learns per-axis scale factors for anisotropic 3-D RoPE. Their licenses are in Appendix B.

**Pretraining recipe**

- **Pilot: MAE.** It is simple, works on a variable number of visible tokens, and is the recipe behind the strongest open 3-D checkpoints (OpenMind, nnFoundation). FOMO25, nnFoundation and a controlled 2026 brain MRI comparison favour MAE-type objectives for segmentation.
- **Scale-up: MAE plus iBOT-style self-distillation across levels.** DINO’s global and local crops map onto pyramid levels: a global crop at level L and local crops of the same physical box at L-1 and L-2. This is a cross-scale consistency objective, close to VoCo’s position-aware contrast. The best-documented light-sheet recipe is DINOv2 with iBOT on a Primus-M encoder (SELMA3D 2026 entry).
- **A hybrid objective is expected to be needed.** In SELMA3D 2024 no single self-supervised strategy helped both spot-like and tree-like structures, FOMO25 found that no single objective helps every task, and the 2026 multimodal light-sheet model combines distillation with masked reconstruction.
- **Voxel-size and level conditioning has to be added here.** It is not in any public recipe.

**Initialisation and licenses.** All public checkpoints were pretrained on radiology or natural images. Little transfer is expected at micrometre levels, so initialisation from OpenMind is an ablation, not the default.

| Status | Weights |
| --- | --- |
| Usable without conditions beyond attribution | OpenMind ResEnc-L and Primus-M, SSL3D challenge checkpoints (17 brain MRI encoders) (CC-BY-4.0); DINOv2, SAM 2.1, VoCo, CT-FM, MedSAM, UnSAMv2 (Apache-2.0); Cellpose-SAM (BSD-3); RAMEN and D-RoPE weights (MIT) |
| Share-alike | nnFoundation CNN and ViT, MedSAM2 (CC-BY-SA-4.0): derived weights must carry the same license. nnFoundation is the strongest MRI warm start |
| Usable with conditions | DINOv3: derived weights ship under the DINOv3 license with its attribution line and use restrictions; SAM 3 and models built on it (SAM License) |
| Permissive license, NC training data | Segmento (Apache-2.0): at least two of its 159 training datasets are NC (KiTS23, TotalSegmentator MRI). It may make candidate labels, tagged with their origin, and its architecture may be reused ([issue 56](https://github.com/sensein/anyzoom/issues/56)). Use for initialisation or distillation is not settled |
| Not suitable as initialisation | 3DINO, Neuro-JEPA, Brain2Vec (no derivatives); VISTA3D, CellSAM, Hiera, Horus, SPECTRE, VoxTell, nnInteractive, the 2026 masked and predictive MRI comparison (non-commercial); BrainIAC, Curia-2 (research only); BrainSegFounder (UK Biobank terms) |

**Used as tools, not as backbones.** SAM 2.1 (Apache-2.0), MedSAM2 (CC-BY-SA-4.0), micro-sam and Cellpose-SAM (BSD-3) serve for interactive annotation in the viewer, which produces the labels that the label-efficiency curves need. CellSeg3D’s WNet3D is a light-sheet nuclei baseline on its own data.

**In-context segmentation.** Segmento (December 2026; code and weights Apache-2.0) segments new structures in 3-D volumes from a few labeled examples without retraining. It serves as an evaluation baseline and does not change the ranking: it resamples every volume to 128^3 voxels and discards the physical voxel size, its training data are mostly clinical CT and MRI, and some of those data carry NC terms. Its cross-attention head has 0.2 M parameters and is separate from its encoder, so a head of this kind on the pretrained backbone is a candidate for the scale-up. It may also make candidate labels, tagged with their origin ([issue 56](https://github.com/sensein/anyzoom/issues/56)). Appendix B.5 gives the details.

**Not shortlisted.** Models with no-derivative, non-commercial or data-access terms (table above). Scale-equivariant networks cover too narrow a range of scales. HyperSpace’s per-spacing weights are too heavy for a ViT; its idea survives as the conditioning signal.

## Browser and cluster

The browser runs small students distilled from cluster teachers; the cluster runs pretraining, the large teachers, and batch segmentation of whole datasets. The student is designed from the start at 1 M to 25 M parameters and uses only 2-D convolution, matrix multiplication and standard attention, with any 3-D convolution expressed as depth-folded 2-D convolution. The split follows what allineate has already measured:

- The 5.5 M parameter U-Net takes 87 ms per 16 x 128 x 128 tile on an L40S through ONNX Runtime Web 1.31.1 on WebGPU, with every convolution on the GPU (`docs/dev/ONNX-BROWSER.md`).
- The viewer’s time budget is 60 s per view, and default WebGPU limits (128 MiB storage buffers) already fail coverage for some current models (`docs/models/STATUS.md`).
- fp16 weights need the `shader-f16` feature, which the L40S under headless Chromium did not offer; int8 `ConvInteger` does not run on WebGPU and was slower and less accurate on the CPU.

In 2026, browser feasibility is set mainly by onnxruntime-web operator support and activation memory, not by parameter count; onnxruntime-web 1.30 still runs 3-D convolution with a naive WebGPU shader. Two 2026 results support the browser path (details in Appendix B, Table B6). CellMap runs 3-D U-Nets of 5.6 M and 10.7 M parameters on WebGPU inside a Neuroglancer fork reading OME-Zarr, at 0.74 to 0.9 s per 148^3 to 172^3 block in fp16 on an Apple M-series GPU, by rewriting 3-D convolution as 2-D convolution folded over depth (about 16x faster). ReCo-KD distilled an nnU-Net teacher into 1.6 M to 8.9 M students that kept about 98 % of the teacher’s Dice on 110 brain structures, which is the size range the browser can afford.

Segmento’s [demo](https://segmento.csail.mit.edu/demo/) is a third example: a 94.6 M parameter 3-D U-Net runs on WebGPU at 128^3 voxels with ONNX Runtime Web 1.31.1, the version that allineate uses. The download is 189 MB (weights stored in fp16, computed in fp32). Two of its choices apply to our export: the encoder and the head are separate graphs, so encoder features are computed once per volume and reused, and the head processes target voxels in chunks that limit its activations to about 256 MB. The authors report no browser run time.

| Model | Browser (WebGPU) | Cluster GPU | Notes |
| --- | --- | --- | --- |
| ViT-S student (about 22 M; 44 MB in fp16) | yes | training, distillation | about 65 GFLOP per 1,024-token tile (estimate), similar to the current U-Net; MatMul, Softmax, LayerNorm and GELU run on ORT-Web WebGPU; RoPE tables and the conditioning vector are passed as inputs, so no custom operators are needed |
| ViT-B (about 86 M; 172 MB in fp16) | desktop GPUs only, as an option | yes | download size and laptop memory limits make it a poor default |
| ViT-L (about 300 M) | no | yes | teacher for distillation, pseudo-labels and batch segmentation |
| Trained `hier1`-style encoder (under 10 M) | yes | training | can run in the existing WGSL engine or through ONNX |
| ResEnc-L (about 102 M, CNN) | no | yes | distilled into the 5.5 M U-Net class |
| DINOv2 ViT-S/14 and SAM 2.1 Hiera-T for planes | yes | training | 2-D only; 3-D by slices |

The cluster outputs that the viewer needs (segmentations of whole datasets at fixed levels) are written as OME-Zarr label layers and streamed, as the archive images are. Precision in the browser: fp16 where the adapter offers `shader-f16`, otherwise fp32. 4-bit weight-only quantisation (ONNX `MatMulNBits`) is worth testing for ViT-B; whether ORT-Web runs it on WebGPU for this graph was not checked. Appendix B lists which other 2026 models are feasible, borderline or cluster-only in the browser.

## Data: sources, streaming and sampling

Crops are streamed from the archives’ public Zarr stores into a rolling pool of sampled blocks on group flash scratch; no asset is downloaded whole. Anonymous reads from the `dandiarchive` S3 bucket worked for every store listed here. Pre-training uses only sources without non-commercial (NC) terms, so that the released weights are not bound by CC-BY-NC; NC-licensed sources stay in the appendices, marked NC, and serve at most as external tests. All DANDI and LINC sources below are CC-BY-4.0. Further streamable sources for later stages (HiP-CT Human Organ Atlas, ExA-SPIM, BigBrain, DHARANI, EM volumes) are listed in Appendix C, Table C11.

### Sources

| Source | Instrument | Size | Specimens | Levels and voxel size | Store | Stage |
| --- | --- | --- | --- | --- | --- | --- |
| [DANDI:000108](https://dandiarchive.org/dandiset/000108) | light-sheet, human, SHIELD-cleared slabs (YOYO-1, anti-NeuN, lectin; Chung lab, MIT) | 376.7 TB, 4,245 OME-Zarr assets | 5 subjects, 147 slabs | 7 levels, 2.564 x 3.625 x 2.564 um to 164 x 232 x 164 um (z, y, x); 128^3 chunks | Zarr v2, NGFF 0.4, uint16 | pilot |
| [DANDI:000243](https://dandiarchive.org/dandiset/000243) | 7 T ex vivo MRI, brainstem, T2w | about 3 GB in the draft read from S3 (6.1 GB listed on the dandiset page) | 1 | 6 levels, 50 um to about 1.57 mm | Zarr v3 sharded, NGFF 0.6, int16 | pilot |
| [DANDI:001278](https://dandiarchive.org/dandiset/001278) (LINC gallery, human) | HiP-CT (hemisphere at 20.07, 4.257, 2.201 um; block at 10.07, 0.857 um), micro-CT punches (0.369 to 9 um), T2\* MRI 120 um, dMRI 400 um, PS-OCT | 6.9 TB | 3 (Ha1, Hb1, Hb2) | 8 levels per HiP-CT asset | Zarr v3 sharded, NGFF 0.5 | pilot (Hb2 HiP-CT, Ha1 MRI; Hb1 held out); dMRI in scale-up |
| [DANDI:001372](https://doi.org/10.48324/dandi.001372/0.261124.1639) (LINC macaque) | MRI 250 um, blockface 150 um, dMRI and tractography | 67.1 GB | 4 subjects; template from M1 to M4 | single resolution | NIfTI, BIDS | scale-up |
| DANDI:000026 | light-sheet, human BA44/45 | 38.5 TB | 20 | not read | OME-Zarr | scale-up, after inspection |
| DANDI:002051, 000722, 000874, 001513 | multiplexed fluorescence, serial OCT, multimodal brainstem | 0.01 to 3.7 TB | 1 to 4 each | not read | OME-Zarr | scale-up, after inspection |
| NWB microscopy dandisets | mostly 2-photon calcium imaging | 140 dandisets | many | functional time series | NWB | low weight, mean images as 2-D planes only |

DANDI:001412 (2.3 PB) and 001769 (116 TB) are LINC working areas named “Scratch”; their use needs the LINC team’s agreement. Both LINC dandiset pages carried a December 2026 notice that the repository is under NIH review for possible changes.

**Excluded from pre-training.** The SELMA3D 2024 data page gives CC BY-NC, so those volumes are NC and are not used. The arXiv CC BY-NC-ND license covers the challenge paper’s text, and the CC BY 4.0 Zenodo records hold the 2025 and 2026 challenge design PDFs, not image data; no license was found for the 2025 and 2026 image data, so they stay out until one is confirmed. The Duke CIVM mouse MRI and light-sheet data (CC BY-NC-SA, Appendix C) are also left out.

**Effect of the exclusion.** SELMA3D was a scale-up source only, so the pilot does not change. Its 35 volumes (over 6 x 10^11 voxels, about 1.2 TB as uint16) are about 0.3 % of the stored volume of DANDI:000108, although under the square-root dataset weighting they would have drawn a larger share of samples. The loss is in coverage: no mouse light-sheet remains, the c-Fos, plaque and microglia stains drop out, and the finest light-sheet voxel becomes the 2.56 um of DANDI:000108 instead of 0.54 um. ExA-SPIM data (mouse and macaque, 0.375 um effective; the Pasteur set is CC BY 4.0) is the candidate replacement once its per-dataset licenses are checked (Appendix C, Table C11).

**Held out from pretraining.** Every specimen that appears in an evaluation set: the held-out donor SChmi53 and slab 156 of DANDI:000108 (as in `splits.json`), the specimens of the known-truth sets in the evaluation section, and Hb1 of DANDI:001278, which carries the fibre segmentation.

### Reading and the block pool

- **Readers.** `tensorstore` reads Zarr v2 and sharded Zarr v3 asynchronously; `hwseg.data` reads Zarr v2 only and needs this addition. For DANDI:000108, `hwseg.data.StreamedSlab` stitches a slab’s strips by their OME translations and evens out intensity between strips; the pretraining loader reuses it. NIfTI sources are converted once to sharded Zarr v3 in the run area, since they are small. miao (HHMI, April 2026) is an OME-NGFF PyTorch loader that picks the coarsest level meeting a target voxel size through TensorStore, but its repository has no license file, so reuse needs the authors’ permission.
- **Metadata per crop.** Per-axis voxel size and axis order from the NGFF `multiscales` transforms, converted to micrometres (the MRI stores are in mm); level index; instrument; specimen; physical origin of the crop.
- **Block pool.** Prefetch jobs on CPU partitions (`mit_preemptable`, `mit_data_transfer`) read chunk-aligned blocks (for example 64 x 256 x 256 voxels, 8 MiB as uint16, about 3 to 4 MB compressed) at sampled positions and levels, and write them into tar or sharded Zarr files of about 1 GB, so the 1 M inode cap is never reached. A pool of 2 TB holds about 550,000 blocks. Trainers draw about 16 crops from each block read and pass over the pool about 4 times, so each block gives about 64 crops and one pool gives about 35 M samples. Prefetchers replace the oldest pool files continuously.
- **Bandwidth (estimates).** Scale-up draws about 1 billion samples, so about 30 pool refreshes and 60 to 100 TB read from S3 over two to three weeks, about 50 to 100 MB/s sustained. Trainers read about 175 MB/s per H100 from the pool at 700 samples/s; eight H100s need about 1.4 GB/s, against 2.8 to 3 GB/s measured for bcs flash scratch reads (orcd-remote skill, one sample).
- **Local mirror.** `/orcd/data/dandi` holds DANDI archive mirrors. If it contains DANDI:000108 and 001278, prefetchers read it instead of S3; this was not checked.

### Sampling

1. **Dataset.** Probability proportional to the number of distinct blocks to the power 0.5, so DANDI:000108 does not crowd out the smaller instruments; minimum share 5 % per instrument in the pilot.
2. **Level.** A target voxel size drawn from a continuous log-uniform distribution over the range the viewer shows for that asset, read from the nearest finer level and resampled, so coarse levels are not undersampled and intermediate zooms are covered. Continuous magnification sampling (2026) closed 3.5 to 4.4 point gaps left by discrete-level training. Positions are uniform over the asset’s volume.
3. **Content.** A coarse-level tissue mask (the existing tissue rule) keeps about 85 % of crops in tissue and 15 % at edges, background and empty or saturated views, because the viewer shows those too.
4. **Geometry.** 30 % 2-D planes (xy, xz, yz), 50 % slabs of 4 to 32 planes, 20 % near-cubic crops. In-plane sizes from 64 to 256 voxels. Per-axis patch sizes follow the spacing ratio, and token counts are packed to about 1,024 per sample.
5. **Second level.** With probability 0.5, the same centre at level L+2 is added as a context crop, as the zoom survey recommends for levels 0 to 2.

### Display-like intensity augmentation

The viewer shows a window (lo, hi) and a gamma on top of raw intensity, often after a log transform and with 8-bit display. Augmentations reproduce that: log or linear intensity; window bounds drawn from the crop’s 0.5 to 5th and 95th to 99.9th percentiles; gamma 0.5 to 2; clipping; 8-bit quantisation with probability 0.3; noise that grows at fine levels and in dark regions (sigma 0.01 to 0.4 in log units, from the zoom survey); smooth bias fields; strip seams and missing chunks as zeros; polarity inversion and random monotone maps for CT and MRI. The SELMA3D 2026 entry raised Dice from 78.4 to 83.0 with percentile clipping, though its range was tuned with validation labels. The zoom survey’s alternative, per-slab normalisation of log intensity, is run as an ablation.

## Model and training on Slurm

The pilot trains ViT-S and ViT-B with MAE on one GPU each; the scale-up trains ViT-B and ViT-L with MAE plus cross-level self-distillation on four to eight GPUs with DDP. Training reuses allineate’s preemption-safe templates.

### Model sizes against GPUs

| Size | Params (encoder) | Width x depth | Fits (bf16, about 1,024 tokens per sample) | Role |
| --- | --- | --- | --- | --- |
| ViT-S | about 22 M | 384 x 12 | L40S 48 GB, batch 256 | pilot; browser student |
| ViT-B | about 86 M | 768 x 12 | L40S at batch 128, H100 at batch 256 | pilot and scale-up |
| ViT-L | about 300 M | 1024 x 24 | H100 80 GB or H200 141 GB, with activation checkpointing | scale-up teacher |

The MAE decoder has 4 to 8 blocks of width 384 to 512. The pilot compares masking ratios of 0.5 and 0.75, because CANVAS (CVPR 2026, whole mouse brain light-sheet) found ratios of 0.15 to 0.55 and anisotropic 4 x 8 x 8 patches better than the 0.75 default. Slabs use tube masking along z so the encoder cannot copy neighbouring planes, and visible tokens are allocated across the target level and its context level with a Dirichlet draw, as MuViT does. A shared encoder accepts 2-D and 3-D crops; 2-D crops are one-plane 3-D crops with a 1 x p x p patch.

**Conditioning.** Per-axis log2 voxel size in micrometres, level index, and an instrument embedding (dropped with probability 0.3) feed a small MLP whose output sets adaptive layer-norm scale and shift in every block. RoPE frequencies are set in micrometres, log-spaced from about 1 um to 10 mm, so attention sees physical distances. The ablation with conditioning off, which the zoom survey asks for, is part of the pilot.

### Partitions

The orcd-remote skill lists the classes of partitions; actual entitlements and GPU ceilings could not be read from here and need `orcd_resources.py --gpus --idle` and `orcd_submit.py --plan` on the cluster.

| Order | Partition | Use | Notes |
| --- | --- | --- | --- |
| 1 | the lab’s partition, `ou_bcs_normal`, `ou_bcs_high` (owned) | pilot runs, evaluation, the last stretch of scale-up runs | highest priority tiers; group GPU ceilings (`GrpTRES`) apply and are shared with the lab |
| 2 | `mit_preemptable`, `ou_bcs_low` | bulk of the scale-up, prefetchers, label-efficiency sweeps | largest pool; `PreemptMode=REQUEUE` with `GraceTime=0` on `mit_preemptable`: a preempted job is killed without warning |
| 3 | `mit_normal_gpu` | fallback | L40S, H100 and H200; most congested |

GPUs are requested by model (`--gres=gpu:h100:4`), and a multi-partition submission is sized to be valid on every partition listed. Every GPU job starts with the allocation guard from the orcd-remote skill.

### Restart-safe checkpointing

The existing templates already do most of this (`train/README.md`):

- `--requeue` and `--signal=B:USR1@120`: before the time limit, the batch script touches a `STOP` file, the trainer checkpoints at the next step and exits with code 3, and the script requeues the job.
- Preemption on `mit_preemptable` is a hard kill, so recovery relies on periodic checkpoints: `ckpt_every` set to about 10 minutes of work, `keep_ckpts` at least 2, fsync before rename, and fallback to the previous checkpoint if the newest is unreadable.
- Sample `i` comes from a generator seeded by `(seed, i)`, and step `s` uses samples `s*B` to `s*B+B-1`, so a resumed run sees the samples an uninterrupted run would. The pool adds one more key: the pool refresh id recorded with each checkpoint.
- On restart, `run.json` must match the config hash, the input files and the world size.

Two changes are needed for the scale-up:

1. **Elastic world size.** Preemptible jobs restart on whatever GPUs are free. The global batch stays fixed and gradient accumulation absorbs a change in GPU count, so the identity check should compare the global batch rather than the world size.
2. **Sharded checkpoints.** A ViT-L state with AdamW is about 4 to 5 GB (bf16 weights, fp32 master weights and two moments). Saving it with `torch.distributed.checkpoint` from all ranks takes a few seconds at 1 GB/s per writer on flash scratch, so a 10-minute interval costs under 1 % of training time.

## Throughput and cost estimates

An H100 trains a ViT-B with MAE at an estimated 600 to 1,000 samples per second on 1,024-token crops, so compute is cheap and the data path sets the pace. Every number in this section is an estimate from arithmetic, not a measurement; the pilot’s first job is to measure them.

| Model, MAE, about 1,024 tokens per sample | H100 | H200 | L40S |
| --- | --- | --- | --- |
| ViT-S | 2,000 to 3,000 samples/s | similar to H100 | 700 to 1,000 samples/s |
| ViT-B | 600 to 1,000 samples/s | 700 to 1,100 samples/s | 250 to 350 samples/s |
| ViT-L | 250 to 400 samples/s | 300 to 450 samples/s | not recommended |

**Assumptions.**

- Training cost of about 6 x parameters x tokens per sample. The encoder sees 25 % of the tokens (masking ratio 0.75); the decoder sees all of them. Attention adds 10 to 30 % at 1,024 tokens.
- ViT-B: about 1.3 x 10^11 FLOP in the encoder and about 1.5 x 10^11 in an 8-block decoder, so about 3 to 3.5 x 10^11 FLOP per sample. ViT-L: about 6.7 x 10^11.
- Achieved throughput of 30 to 40 % of dense bf16 peak (H100 and H200 about 990 TFLOP/s, L40S about 360 TFLOP/s). H200 gains 10 to 20 % from memory bandwidth.
- Cross-level self-distillation adds a teacher forward pass, about 30 % more cost per sample.
- Ranges assume the loader keeps the GPU busy. The repository’s U-Net was input-bound at 8 to 18 % GPU use until targets were cached (`train/README.md`), so the loader benchmark comes first.

### GPU-hours by stage

| Stage | Work | H100 GPU-h | L40S GPU-h | Wall time |
| --- | --- | --- | --- | --- |
| Pilot 0 | reader, block pool and loader benchmark (CPU only) | 0 | 0 | 1 week; about 1,000 to 2,000 CPU core-hours |
| Pilot 1 | ViT-S MAE, 30 M samples x 3 ablations (conditioning off and on; 3-D only against 2-D plus 3-D) | about 15 |  | 1 to 2 days |
| Pilot 2 | ViT-B MAE, 30 M samples x 2 (best ViT-S setting; with OpenMind initialisation) | about 20 to 30 |  | 1 to 2 days |
| Pilot 3 | ResEnc-L and `hier1`-style encoder with the same data, 30 M samples each | about 40 |  | 2 days |
| Pilot 4 | label-efficiency fine-tunes: 5 label fractions x 3 seeds x 4 tasks x 6 models |  | 100 to 200 | 1 week |
| Pilot total, with 2x margin for debugging and data stalls |  | 150 to 300 | 200 to 400 | 3 to 4 weeks |
| Scale 1 | ViT-B, MAE plus cross-level iBOT, 1 B samples | about 460 |  |  |
| Scale 2 | ViT-L, same recipe, 1 B samples | about 1,100 |  |  |
| Scale 3 | ViT-S browser student distilled from ViT-L, 200 M samples | about 150 |  |  |
| Scale 4 | segmentation heads, label-efficiency curves, batch segmentation of the evaluation specimens |  | about 300 |  |
| Scale-up total, with 1.5x margin |  | about 2,600 | about 450 | 3 to 5 weeks on 8 H100s, with preemption |

For comparison, the 2026 radiology foundation models used far more compute: about 12,500 A100 GPU-hours for the nnFoundation ViT and 13,800 H200 GPU-hours for VoxForge (Appendix B).

**Cost.** Owned partitions carry no charge per GPU-hour that was visible from here, and `mit_preemptable` is open to all; the cost on ORCD is queue time and the group’s shared GPU ceiling. For comparison only, at assumed cloud rates of $3 per H100 GPU-hour and $1.2 per L40S GPU-hour, the pilot corresponds to about $700 to $1,400 and the scale-up to about $8,300. Reads from the DANDI bucket are free to the reader under AWS Open Data. Storage: a 2 TB rolling pool on group flash scratch and about 1 TB of checkpoints and logs.

## Evaluation

Each pretrained encoder is judged by label-efficiency curves on held-out known-truth sets, split by specimen, next to the same architecture trained from scratch. Every known-truth set found so far has one to a few specimens per class, so most sets can serve only as external tests, and new annotations on DANDI:000108 are needed for a curve with specimen-grouped splits. Transfer to a new donor, instrument or beamline is the main risk: in the SenNet and Human Organ Atlas kidney HiP-CT challenge (1,149 teams), public and private leaderboard rankings were almost uncorrelated when the private kidney came from a new donor, voxel size and beamline.

### Known-truth sets for the pilot

| Set | Structures | Specimens | License | Role |
| --- | --- | --- | --- | --- |
| [CellSeg3D mesoSPIM](https://zenodo.org/records/11095111) | about 2,600 neuron nuclei, light-sheet, mouse cortex | 1 mouse, 6 volumes | not shown on the record | external test |
| [SELMA3D 2024](https://huggingface.co/papers/2501.03880) annotated patches | c-Fos cells, vessels, nuclei (human), plaques; microglia as test only | per class not stated | CC-BY-NC | external test only; NC, so no weights trained on it are released |
| SELMA3D 2026 annotated patches | isolated and contiguous structures, axons (BRAIN CONNECTS axon data) | not stated | not stated | external test, once a license for the image data is found |
| DANDI:001278 white-matter fibres | HiP-CT fibre segmentation at 0.857 um | 1 (Hb1) | CC-BY-4.0 | external test; Hb1 is held out from pretraining |
| DANDI:001278 SuperSynth and subcortical labels | MRI segmentation at 500 um | Ha1, Hb1 | CC-BY-4.0 | external test |
| DANDI:001372 template labels | macaque regions, white-matter mask | template | CC-BY-4.0 | external test |
| DANDI:000722 | serial OCT vessels | 1 | CC-BY-4.0 | external test |
| [Multiscale HiP-CT labels](https://doi.org/10.5281/zenodo.15397768) (PLOS Comput Biol 2026) | nnU-Net labels moved from 2.6 to 5.2 um to 12.1 and 25 um by registration and pseudo-labels | not stated | code MIT | cross-level known truth |
| New annotations on DANDI:000108 (allineate annotation, gold set in `docs/labels/QA.md`) | tissue, cortex and white matter, laminae, nuclei, vessels, across levels 0 to 6 | at least 3 donors needed; SChmi53 held out | CC-BY-4.0 | the main specimen-grouped curve |

The repository’s notes describe MNI-space regions of four auditory nuclei for DANDI:000243, but the draft dandiset read here holds only the T2w image. Where those labels live needs checking.

For later stages, the imaging review adds BigBrain 1 um cell segmentations, the Allen Human Reference Atlas annotations, DHARANI annotated sections, ExLLSM synapse ground truth, HiP-CT kidney vessels and the EM connectomes. Subject groups stay few: one brain each for the 100 um ex vivo MRI, BigBrain and the Allen human atlas; five subjects in DANDI 000108; essentially one human EM volume (H01).

### Physically acquired cross-scale pairs

A computed pyramid shares noise and point-spread function across levels, whereas real instruments do not. These datasets image the same tissue at several resolutions and test whether a model pretrained on computed pyramids transfers to physically different zooms. Cross-level consistency losses and checks should tolerate several voxels of misalignment, since HiP-CT zoom registration (a 5-parameter similarity transform in LINC, not designed for pixel-perfect registration) and landmark warps are approximate.

| Dataset | Levels | Modalities |
| --- | --- | --- |
| LINC hemisphere | 400 um to 4 nm | 7T MRI, dMRI, HiP-CT, osmium micro-CT, EM |
| Same-donor HiP-CT and dMRI (bioRxiv 2026) | 800 um to 6 um | HiP-CT at 15 and 6 um, dMRI at 800 um |
| HiP-CT Human Organ Atlas brains | 25 um to 0.65 um | Nested X-ray scans |
| BigBrain | 20 um to 1 um | Silver-stained histology |
| Allen Human Reference Atlas | MRI to 1 um | MRI, DWI, Nissl, IHC |
| Duke mouse | 15 um MRI to light-sheet | In-skull MRI, cleared light-sheet |
| X-ray-guided EM (Bosch 2022) | 325 nm to 10 nm | Synchrotron micro-CT, SBEM, in vivo two-photon |
| XNH with ssTEM (Kuan 2020) | 120 nm to 4 nm | X-ray nanotomography, EM |
| Synchrotron and laboratory CT (cerebellum punches) | Sub-um to several um | Two X-ray instruments |

### Protocol

1. **Label fractions.** 1, 5, 10, 25 and 100 % of the training specimens’ labelled volumes, three seeds each.
2. **Probes.** A frozen encoder with the query-based decoder, then full fine-tuning. The frozen result shows what pretraining learned; fine-tuning shows the end use.
3. **Splits.** By specimen (donor, animal or hemisphere) and, for X-ray, by scan and beamline; never by crop or view. Leave-one-specimen-out where a set has three or more specimens; external test only otherwise.
4. **Metrics.** Through the existing harness (`docs/models/EVALUATION.md`): Dice and IoU per class with prevalence floors; instance F1 at IoU 0.5 for nuclei and cells; density error at levels where cells are below about three voxels; 95 % intervals from a bootstrap over specimens.
5. **Label-free checks.** The harness’s scale, contrast and empty-view families, applied to the same views: the same region at levels L and L+1 should agree, and outputs should be stable under monotone intensity maps. REFORM-3D’s acquisition-robustness probe (2026) is a further test of whether features stay stable across levels.
6. **Resolvability.** For each class, the predicted “not resolvable” region is compared with the class’s size range against the view’s voxel size, so the model is checked for segmenting only what a view can show.
7. **Browser parity.** The distilled students are compared with their teachers on the same views, and with PyTorch through the existing ONNX parity test.
8. **In-context readout (secondary).** Each frozen encoder is also evaluated without training a decoder: the labels of 1, 2, 4 or 8 example views are transferred to a target view by feature similarity. References are the released Segmento model and the same encoder with random weights. Example views come from training acquisitions and target views from test acquisitions, with the splits used for the label-efficiency curves. A second comparison takes the example views from a neighboring pyramid level, which measures dependence on scale. These results do not enter the decision rule. The cost is about 10 to 20 L40S GPU-hours (estimate), within the pilot’s evaluation budget.

**Decision rule.** A pretrained encoder counts as better when it beats its from-scratch counterpart at 10 % labels or fewer on at least two task sets, with a specimen-bootstrap interval that excludes zero.

## Staged plan

The pilot answers three questions before any large run: whether the streamed block pool keeps GPUs busy, whether voxel-size conditioning and 2-D plus 3-D training help, and whether pretraining beats training from scratch when labels are scarce. Scale-up starts only if gate A passes.

![Staged plan with four phases and two gates. Data path, week 1: reader, block pool, loader benchmark, CPU only. Pilot training, weeks 2 to 4: ViT-S and ViT-B with MAE, ResEnc-L and hier1-style, label-efficiency runs, 150 to 300 H100 GPU-hours. Gate A: the loader keeps GPUs over 80 % busy, and pretrained beats scratch at 10 % labels on 2 task sets. Scale-up, weeks 5 to 9: ViT-B, then ViT-L, MAE plus cross-level self-distillation, most of 2,600 GPU-hours. Gate B: the ViT-L gain over ViT-B justifies the cost, or ViT-B is the teacher. Students and heads, weeks 9 to 10: ViT-S distilled, WebGPU parity tests, segmentation heads.](figures/staged-plan.svg)

*Figure. Scale-up starts only after the pilot passes gate A.*

Weeks are counted from the start of the data path and assume the owned partitions are available for the pilot; GPU-hours per stage are in the cost table.

**Pilot deliverables.**

1. A loader benchmark: blocks per second from S3 and from the pool, crops per second per worker, GPU use, for each source.
2. Pretraining curves and label-efficiency curves for ViT-S, ViT-B, ResEnc-L and the `hier1`-style encoder, with and without conditioning, with and without OpenMind initialisation.
3. Measured samples per second on L40S, H100 and H200, which replace the estimates in this plan and reprice the scale-up.
4. A first ViT-S export to ONNX with a timing on WebGPU, to confirm the browser path early.

**Scale-up deliverables.** Pretrained ViT-B and ViT-L encoders with model cards; a distilled ViT-S student in the viewer’s registry as experimental; segmentation heads for tissue, cortex and white matter, laminae, nuclei and vessels with the resolvability output; label-efficiency curves on every known-truth set. Weights go to the Hugging Face repository `sensein/allineate`, pinned by commit, as the U-Net weights are.

## Open questions and unverified items

Items that affect the plan are listed here; items that affect only a review are listed at the end of Appendices B and C.

- [ ] Read issues #199, #13 and #14 on GitHub and reconcile this plan with their acceptance criteria; the pages were not readable here.
- [ ] Run `orcd_resources.py --gpus --idle` and `orcd_submit.py --plan` to see the GPU models and group ceilings on the owned partitions.
- [ ] Check whether `/orcd/data/dandi` mirrors DANDI:000108 and 001278, and the group’s flash scratch quota for a 2 TB pool.
- [ ] Find the DANDI:000243 auditory-nucleus regions named in `docs/models/USE-CASES.md`; the draft dandiset holds only the T2w image. Confirm its acquisition protocol and published size.
- [ ] Confirm the licenses not verified here: the Swin UNETR self-supervised checkpoint; code licenses of SAM, DINOv2, DINOv3, 3DINO, SAM-Med3D, MedSAM2 and CT-FM; the SELMA3D 2025 and 2026 image data, for which no license was found; the CellSeg3D mesoSPIM data and its voxel size.
- [ ] Ask the LINC team whether DANDI:001412 and 001769 may be used for pretraining.
- [ ] Choose donors and slabs of DANDI:000108 for new annotations (at least three donors) so the main label-efficiency curve can be split by specimen.
- [ ] Test whether ONNX Runtime Web runs 4-bit `MatMulNBits` on WebGPU for a ViT-B graph.
- [ ] Before adding later-stage sources, confirm per-dataset licenses for H01, MICrONS, XNH, the 7.7 um HiP-CT brain and each Human Organ Atlas dataset (Appendix C).
- [ ] Decide whether weights with a permissive license but NC training data (Segmento, and possibly other models in the license table) may be used for initialisation or distillation. The use of Segmento for candidate labels, and of its architecture, was approved on 22 December 2026 ([issue 56](https://github.com/sensein/anyzoom/issues/56)).
- [ ] After gate A, decide whether to train an in-context head on the backbone (Appendix B.5). The estimate is up to 100 H100 GPU-hours, which the scale-up total does not include.

## Sources for the plan

- allineate repository, commit `12c244c` (20 December 2026): `train/README.md`, `docs/survey/ZOOM-SURVEY.md`, `docs/hierarchical/SPEC.md`, `docs/models/STATUS.md`, `docs/models/USE-CASES.md`, `docs/models/EVALUATION.md`, `docs/dev/ONNX-BROWSER.md`, `docs/dev/RUNTIME-BENCHMARKS.md`.
- orcd-remote skill: partition classes, storage throughput, preemption behaviour.
- DANDI metadata read anonymously from the `dandiarchive` S3 bucket (`dandiset.jsonld`, `assets.jsonld`, NGFF `.zattrs` and `zarr.json`) for 000108, 000243, 001278 and 001372, and the dandiset summaries of all 1,318 dandisets; [LINC gallery](https://gallery.lincbrain.org).
- Model cards, papers and repositories are linked in the tables of Appendices A and B; imaging techniques and datasets are referenced in Appendix C.

## Appendix A. Multi-scale architectures and foundation models

This appendix holds the evidence behind the shortlist in Backbone choice; the architecture choices, pretraining recipe and license grouping drawn from it are stated there. Licenses were read from repository pages, Hugging Face cards or papers; “not verified” marks the rest. Models released in 2026 (nnFoundation, the multimodal light-sheet model, MuViT, Horus and others) are in Appendix B.

### A.1 Multi-scale and resolution-conditioned 3-D architectures

No published 3-D architecture takes voxel size and pyramid level as inputs across a range like this one; every model below either resamples to a fixed grid or accepts any grid without knowing its spacing. The closest building blocks are 3-D rotary position encoding (Primus), spacing-adaptive patch embedding (SPAD-Nets), spacing-conditioned weights (HyperSpace) and variable-resolution token packing (NaViT, FlexiViT).

**Table A1. Architectures**

| Model | Year | Resolution handling | Dims | Params | Public 3-D weights | Weights license | Code license |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [UNETR](https://ar5iv.labs.arxiv.org/html/2103.10504) | 2021 | fixed 16^3 patches, resampled to 1 mm, 96^3 crops | 3-D | 93 M | none (pretrained) | n/a | Apache-2.0 (MONAI) |
| [Swin-UNETR](https://arxiv.org/pdf/2111.14791v2) | 2022 | 2^3 patches, windowed attention, resampled per task | 3-D | 62 M | BTCV bundle; CT self-supervised checkpoint | bundle Apache-2.0; SSL checkpoint not verified | Apache-2.0 |
| SwinUNETR-v2 | 2023 | as Swin-UNETR, adds convolution blocks | 3-D | about 62 M | none found | n/a | Apache-2.0 (MONAI) |
| [SegFormer3D](https://github.com/OSUPCVLab/SegFormer3D) | 2024 | overlapped patch merging, no position embedding, any input size, no spacing input | 3-D | 4.5 M | BraTS checkpoint | GPL-3.0 | GPL-3.0 |
| [Hiera](https://pypi.org/project/hiera-transformer) (MAE) | 2023 | hierarchical ViT; mask units need a fixed token grid | 2-D, video | 51.5 M (B) | image and video only | CC-BY-NC-4.0 | Apache-2.0 |
| [MedNeXt](https://github.com/MIC-DKFZ/MedNeXt) v1 and v2 | 2023, 2025 | 3-D ConvNeXt, trained at 1 mm isotropic | 3-D | 5.6 to 247 M | v2 location not verified | not stated | Apache-2.0 |
| [nnU-Net ResEnc](https://github.com/MIC-DKFZ/nnUNet) M, L, XL | 2024 | per-dataset spacing and patch plans | 2-D, 3-D | about 102 M (L) | [OpenMind ResEnc-L](https://huggingface.co/MIC-DKFZ/ResEncL-OpenMind-MAE), [nnFoundationCNN](https://huggingface.co/MIC-DKFZ/nnFoundationCNN) | CC-BY-4.0; CC-BY-SA-4.0 | Apache-2.0 |
| [Primus](https://arxiv.org/pdf/2503.01835) | 2025 | plain ViT, 8^3 tokens, 3-D RoPE, light decoder; nnU-Net resampling | 3-D | 24 to 326 M | [Primus-M OpenMind](https://huggingface.co/MIC-DKFZ/PrimusM-OpenMind-MAE), [SSL3D checkpoints](https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints) | CC-BY-4.0 | CC-BY-SA-4.0 (nnssl) |
| [Scale-equivariant 3-D CNN](https://github.com/wimmerth/scale-equivariant-3d-convnet) (after SESN, DISCO) | 2020 to 2023 | steerable scale bases over about 1.4x | 2-D, 3-D | small | none | n/a | not verified |
| FlexiViT, NaViT (timm) | 2022, 2023 | random patch size; packed variable-resolution sequences | 2-D | 86 M (B) | 2-D only (timm) | Apache-2.0 | Apache-2.0 |
| [ViTAR](https://arxiv.org/html/2403.18361v2) | 2024 | adaptive token merger, fuzzy position encoding | 2-D | 51 to 128 M | none | n/a | no repository |
| [SPAD-Nets / PUMIT](https://github.com/function2-llx/PUMIT) | 2023 to 2024 | spacing-adaptive patch embedding, 3-D RoPE, 2-D as one-slice 3-D | 2-D, 3-D | ViT-B | release page not opened | not stated | not stated |
| [HyperSpace](https://github.com/ImFusionGmbH/HyperSpace) | 2024 | hypernetwork maps voxel spacing to U-Net weights | 3-D | not reported | none | n/a | MIT |
| [Physical-coordinate position encoding](https://pmc.ncbi.nlm.nih.gov/articles/PMC11039716) | 2024 | scanner coordinates added before patching; +6.5 to +7.6 Dice on stroke MRI | 3-D | n/a | none | n/a | not released |

### A.2 Medical and microscopy foundation models

None of the reviewed foundation models takes voxel size or level as an input, and none was pretrained on both microscopy and MRI. MAE is the most robust 3-D recipe for brain MRI (OpenMind, nnFoundation), and 3-D DINOv2-style self-distillation has been shown on light-sheet crops (SELMA3D 2024, second place on c-Fos) and on mixed MRI and CT (3DINO). Most SELMA3D 2024 teams reported that self-supervised pretraining on the unlabelled volumes improved segmentation, the closest existing test of the planned approach. SAM-family models are 2-D or slice-wise at fixed 1024^2 inputs and are better used as annotation tools than as backbones.

**Table A2. Foundation models**

| Model | Year | Pretraining data | Objective | Dims | Resolution handling | Params | Weights license |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Swin UNETR SSL](https://arxiv.org/pdf/2111.14791v2) (Tang et al.) | 2022 | 5,050 CT | inpainting, rotation, contrastive | 3-D | resampled, 96^3 | 62 M | not verified |
| [OpenMind / nnssl](https://huggingface.co/datasets/MIC-DKFZ/OpenMind) | 2024 to 2025 | 114 k head and neck MRI from 800 OpenNeuro datasets | MAE, SimMIM, VoCo and others compared | 3-D | nnU-Net plans | ResEnc-L, Primus-M | CC-BY-4.0 |
| [DINOv2](https://huggingface.co/facebook/dinov2-large) | 2023 | 142 M natural images | self-distillation and iBOT | 2-D | any size, patch 14 | 304 M (L) | Apache-2.0 |
| [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-license) | 2025 | 1.7 B images | DINO, iBOT, Gram anchoring | 2-D | any size, patch 16 | 303 M (L) | custom; derivatives under the same license |
| [3DINO-ViT](https://huggingface.co/papers/2501.11755) | 2025 | about 100 k MRI and CT scans | 3-D DINOv2 and iBOT | 3-D | resized to 112^3 | 307 M | CC-BY-NC-ND-4.0 (no derivatives) |
| [VoCo](https://huggingface.co/Luffy503/VoCo) | 2024 to 2025 | 160 k CT | contrast of crop positions (geometric context) | 3-D | resampled | 31 M to 1.2 B | Apache-2.0 |
| [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large) | 2024 | SA-V video, SA-1B | promptable masks with memory | 2-D and time | 1024^2 | 224 M (L) | Apache-2.0 |
| [MedSAM](https://huggingface.co/wanglab/medsam-vit-base) | 2024 | medical image and mask pairs | SAM fine-tune, box prompts | 2-D | 1024^2 | 94 M | Apache-2.0 |
| [MedSAM2](https://huggingface.co/wanglab/MedSAM2) | 2025 | 3-D CT, MRI, PET and video | SAM 2.1 fine-tune | slice sequence | 512^2 | about 39 M (Hiera-T) | CC-BY-SA-4.0 |
| [SAM-Med3D](https://huggingface.co/blueyo0/SAM-Med3D) | 2023 to 2024 | SA-Med3D-140K | 3-D promptable | 3-D | resampled, 128^3 | about 100 M | Apache-2.0 (card text) |
| [VISTA3D](https://huggingface.co/MONAI/VISTA3D-HF) | 2024 to 2025 | 11 k+ CT and MR | supervised and interactive | 3-D | resampled | 218 M | NVIDIA non-commercial |
| [CT-FM](https://huggingface.co/project-lighter/ct_fm_feature_extractor) | 2025 | 148 k CT | intra-sample contrastive | 3-D | HU windowing | 78 M | Apache-2.0 |
| [BrainSegFounder](https://huggingface.co/smilelab/BrainSegFounder) | 2024 | 41 k UK Biobank T1 and T2 | Tang SSL, two stages | 3-D | 96^3 | 62 M | UK Biobank access terms |
| [micro-sam](https://github.com/computational-cell-analytics/micro-sam) | 2024 to 2026 | light and electron microscopy | SAM fine-tune | 2-D, 3-D by slices | 1024^2 | SAM sizes | not verified (code MIT); 2026 version in Appendix B |
| CellSAM ([card](https://huggingface.co/vanvalenlab/cellsam)) | 2023 to 2026 | about 14 GB of cell images | detector prompts SAM | 2-D | resized | not verified | non-commercial academic |
| [Cellpose-SAM](https://huggingface.co/mouseland/cellpose-sam) | 2025 | cell datasets | flows on a SAM ViT-L encoder | 2-D, 3-D by stitching | size invariant | about 300 M | BSD-3 |
| [CellSeg3D / WNet3D](https://github.com/AdaptiveMotorControlLab/CellSeg3D) | 2024 to 2025 | mesoSPIM light-sheet | unsupervised normalised cut and reconstruction | 3-D | fixed patches | small | not stated (code MIT) |
| [SELMA3D 2024 entries](https://huggingface.co/papers/2501.03880) | 2024 | 35 light-sheet volumes, mouse and human | BYOL with a 3-D U-Net (first); 3-D DINOv2 and iBOT ViT on 300 k 128^3 crops (second, c-Fos); Tang SSL; masked inpainting | 3-D | downsampled or cropped, no spacing input | n/a | none released |
| [SELMA3D 2026 entry (nnU-Net SSL)](https://huggingface.co/abdulimperial/SELMA3D-2026-SSL) | 2026 | SELMA3D 2026 patches | nnU-Net SSL | 3-D | n/a | n/a | not stated |

BrainIAC (research only) and the 2026 brain MRI models are in Appendix B, Table B2.

## Appendix B. 2026 papers and repositories

No 2026 model takes physical voxel size and pyramid level as inputs for microscopy or for promptable segmentation. The 2026 findings that change the plan (MuViT as design reference, continuous scale sampling, nnFoundation and SSL3D as warm starts, Horus and LAD as design references, the light-sheet recipes, UnSAMv2’s granularity input, the label-tree losses, the CellMap browser path and the miao loader) are applied in the plan sections; this appendix keeps the full survey.

**Scope and method.** The review covers work dated 2026: MICCAI, ICLR, ICML, NeurIPS, CVPR and MIDL 2026 papers, 2026 arXiv and bioRxiv preprints, and repositories or model releases from 2026. Relevance is set by the target: a view-based backbone for brain images from any instrument that takes a viewer crop conditioned on voxel size and pyramid level and segments whatever structure is visible at that scale. Facts come from primary pages opened on 2026-12-21: arXiv abstract or HTML pages, conference proceedings pages, PubMed Central, Hugging Face model cards and repository LICENSE files read from raw.githubusercontent.com. Each table gives code and weights locations, the license as named in the LICENSE file or model card, and a browser (WebGPU) judgment based on parameter count and operator support. Parameter counts are the authors’ unless marked as estimates. 2025 work appears only where a 2026 entry depends on it.

License terms used below: **permissive** (MIT, BSD, Apache-2.0, CC BY 4.0), **share-alike** (CC BY-SA 4.0), **copyleft** (AGPL-3.0), **non-commercial** (CC BY-NC, CC BY-NC-SA, CC BY-NC-ND, RAIL research-only, institutional academic licenses), and **SAM License** (Meta’s royalty-free license with use restrictions, which carries over to derived weights).

### B.1 Multi-scale and resolution-conditioned transformers

In 2026, physical-scale conditioning mostly means feeding coordinates in physical units to rotary position embeddings, not adding a scale token. MuViT and Horus are the two designs closest to the target; neither is a reusable 3-D microscopy model.

**Table B1. Multi-scale and resolution-conditioned transformers**

| Entry | Venue, date | What it adds for the backbone | Code and weights | License | Browser |
| --- | --- | --- | --- | --- | --- |
| [MuViT](https://arxiv.org/abs/2602.24222) | CVPR 2026 | Several pyramid levels in one world frame, 2-D RoPE on world coordinates, multi-level MAE with Dirichlet allocation of visible tokens per level; tested on mouse-brain DAPI sections | [weigertlab/muvit](https://github.com/weigertlab/muvit); no weights | Code BSD-3-Clause | 25M, 2-D; feasible after ONNX export |
| [Horus](https://arxiv.org/abs/2612.04594) | arXiv, Dec 2026 | Tokens are fixed-size physical cells (2 to 16 mm) integrating native voxels; multi-grain LeJEPA; selective fine re-reading; 978K brain MRI volumes | [miccunifi/Horus](https://github.com/miccunifi/Horus); weights on Hugging Face (121M to 464M) | Code Apache-2.0; weights CC BY-NC-SA 4.0; kernel dependency NVIDIA-NC | Cluster only (Triton kernels) |
| [epsilon-SegFormer](https://arxiv.org/abs/2611.27796) | arXiv, Nov 2026 | MuViT-style multi-resolution tokens for segmentation from about 10,000 labeled pixels in FIB-SEM (Dice 0.89 on an unseen cell) | None found | Not found | Unknown |
| [LAD](https://papers.miccai.org/miccai-2026/0541-Paper0291.html) | MICCAI 2026 | Learned per-axis scale factors drive an anisotropic 3-D RoPE; plugs into UNETR, SwinUNETR, Primus; does not use spacing metadata | [chengcailiu/LAD](https://github.com/chengcailiu/LAD); no weights | No license file | Adds about 5% FLOPs to host |
| [Metric positional encoding study](https://www.mdpi.com/2313-433x/12/11/562) | J. Imaging, Nov 2026 | Factorial test of mm versus index coordinates and Fourier versus RoPE under spacing change; metric encoding gave no average robustness gain | [code](https://github.com/sanchezgt/metric-position-encoding-3d) | MIT | Not a model |
| [REFORM-3D](https://arxiv.org/abs/2611.10062) | arXiv, Nov 2026 | Compares isotropic, voxel-relative and spacing-aware sampling in DINO-style 3-D pretraining; defines an acquisition-robustness probe | Project page only | Not found | Not stated |
| [GRAFF](https://arxiv.org/abs/2612.25821) | arXiv, Dec 2026 | Decoder for frozen plain ViTs that takes tokens of any size; closes 47 to 71% of the gap to nnU-Net on ten MRI tasks | None | Not found | Decoder-sized |
| [GeoRoPE](https://arxiv.org/html/2606.14760) | arXiv, Jun 2026 | Scales RoPE offsets by (ground distance / reference)^(1 - gamma); gamma = 0.5 best; a testable middle ground between grid and physical coordinates | Code promised | Not found | Adapter only |
| [RAMEN](https://arxiv.org/pdf/2512.05025) | CVPR 2026 | User picks working resolution at inference; experts weighted by log(input / target sampling distance); target scale sampled during MAE | [code](https://github.com/nicolashoudre/RAMEN), [weights](https://huggingface.co/nicolashoudre/RAMEN) | MIT (code and weights) | 98.5M; borderline |
| [BATS](https://www.alphaxiv.org/abs/2607.26829) | arXiv, Jul 2026 | Splits 16^3 tokens down to 2^3 only near predicted boundaries; peak memory below half of MedNeXt-L for 0.4 Dice loss | None | Not found | 53M; sparse ops, cluster first |
| [D-RoPE](https://arxiv.org/abs/2603.25977) | CVPR 2026 | dMRI ViT whose RoPE encodes gradient direction, so any number of directions and protocols is accepted; conditioning on acquisition beyond voxel size | [code](https://github.com/gustavochau/D-RoPE), [weights](https://huggingface.co/gchau1/Drope) | Weights MIT; no code license file | About 20M (estimate); feasible |
| [MedSliM](https://arxiv.org/abs/2612.14169) | arXiv, Dec 2026 | Frozen 2-D foundation encoders per slice, a soft router and a Mamba-2 slice model; one route from 2-D planes to thick slabs | None found | Not found | Depends on 2-D encoders |

### B.2 Medical and MRI foundation models and pretraining recipes

The 2026 radiology models train at native spacing rather than resampling, and the challenge results favour MAE-type objectives for segmentation. Most brain MRI foundation models register to MNI space at 1 mm and use fixed crops, which does not fit multi-resolution viewer crops.

**Table B2. Medical and MRI foundation models**

| Entry | Venue, date | What it adds for the backbone | Code and weights | License | Browser |
| --- | --- | --- | --- | --- | --- |
| [nnFoundation](https://arxiv.org/abs/2609.26924) | arXiv, Sep 2026 (DKFZ) | MAE on 2.16M CT, MRI and PET volumes, no resampling (axes above 8 mm dropped); a 674M Primus-L-like ViT and a 102M ResEnc-L CNN; weight remapping to each nnU-Net plan; CNN best on local tasks, ViT on global and frozen-feature tasks; about 12,500 A100 GPU-hours for the ViT | [nnssl](https://github.com/MIC-DKFZ/nnssl); [ViT 674M](https://huggingface.co/MIC-DKFZ/nnFoundationViT), [CNN 102M](https://huggingface.co/MIC-DKFZ/nnFoundationCNN) | CC BY-SA 4.0 (code and weights) | ViT cluster only; CNN needs distillation |
| [VoxForge](https://arxiv.org/abs/2611.25309) | arXiv, Nov 2026 | DINOv3 recipe (DINO, iBOT, KoLeo, Gram anchoring) on a Primus-L ViT with axial 3-D RoPE; native MRI spacing in set ranges; 235K permissively licensed volumes; 13,800 H200 GPU-hours | None released | Not stated | 388M; cluster only |
| [SSL3D checkpoints and challenge winner](https://arxiv.org/abs/2601.13166) | arXiv, Jan 2026 | 17 OpenMind-pretrained brain MRI encoders (ResEnc-L and Primus-M, nine recipes); the winning CNN with anatomy priors was 10x smaller than transformer entries | [checkpoints](https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints); [code](https://github.com/jbanusco/BrainFM4Challenges) | Checkpoints CC BY 4.0; code Apache-2.0 | CNNs are distillation candidates |
| [FOMO25 findings](https://arxiv.org/abs/2604.11679) | arXiv, Apr 2026 | 19 brain MRI foundation models on clinical tasks; no single objective helps all tasks; MAE favours segmentation; scaling size did not reliably help | Benchmark | n/a | n/a |
| [Masked and predictive SSL for 3-D brain MRI](https://arxiv.org/abs/2606.13315) | arXiv, Jun 2026 | Controlled MAE versus JEPA comparison; MAE with a spectral loss was best, helping high-frequency anatomy | [ituvisionlab/mjepa](https://github.com/ituvisionlab/mjepa) | CC BY-NC 4.0 | Not stated |
| [Neuro-JEPA](https://huggingface.co/NYUMedML/Neuro-JEPA) | arXiv, Jun 2026 | V-JEPA-style MoE ViT-B on 1.55M scans; reports inconsistent gains of brain foundation models over a simple CNN; MNI 1 mm input | Gated weights (122M); no code | CC BY-NC-ND 4.0 | Cluster only |
| [BrainIAC](https://github.com/AIM-KannLab/BrainIAC) | Nature Neuroscience 2026 | SimCLR 3-D ViT-B (88M) on 96^3 crops of structural MRI in a 1 mm template | Code and weights on the repository | MGB non-commercial (research only) | Size feasible; license blocks public use |
| [Brain2Vec](https://huggingface.co/cbica/Brain2Vec) | arXiv, Oct 2026 | MAE ViT-B on 74K T1w scans, 128^3 template space | [code](https://github.com/CBICA/Brain2Vec); gated weights | Weights CC BY-NC-ND 4.0 | Borderline |
| [Curia-2](https://papers.miccai.org/miccai-2026/0234-Paper6594.html) | MICCAI 2026 | 2-D DINOv2 on CT and MRI slices up to ViT-g; pretrain at 256, fine-tune at 512 | [gated weights](https://huggingface.co/raidium/curia-2) | Research-only RAIL-M | Public repo 86M |
| [SPECTRE](https://github.com/cclaess/SPECTRE) | CVPR 2026 | Local ViT-L on 128-voxel crops plus a global aggregator; a template for viewer crop plus coarse context | [weights](https://huggingface.co/cclaess/SPECTRE-Large) | Code MIT; weights CC BY-NC-SA 4.0 | 397M; cluster only |
| [MASS](https://github.com/Stanford-AIMI/MASS) | arXiv, Mar 2026 | Pretext task is in-context segmentation of SAM2 mask proposals; the same idea fits Cellpose or SAM proposals on light-sheet crops | [weights](https://huggingface.co/StanfordAIMI/MASS) | Code MIT | Not stated |
| [MedGMAE](https://openreview.net/forum?id=Z2XIRLv535) | ICLR 2026 | MAE that predicts 3-D Gaussian primitives; a resolution-independent reconstruction target | [code](https://github.com/windrise/MedGMAE) (partial); no weights | MIT | Not stated |
| [Domain-specialized DINO for registration](https://arxiv.org/abs/2603.14086) | arXiv, Mar 2026 | Light 3-D Primus with 4^3 tokens best for dense correspondence; about 5 GB inference memory | [code](https://github.com/EytanKats/med_ssl_3d) | No license file | Small; distillation candidate |
| [Knowledge transfer scaling laws](https://arxiv.org/abs/2605.06859) | arXiv, May 2026 | 3-D MAE loss follows a power law in sampled volumes; transfer between domains is asymmetric | None | n/a | n/a |
| [Ex vivo sparse 2-D to dense 3-D](https://arxiv.org/abs/2605.12753) | arXiv, May 2026 | 9.4T ex vivo cord at 75 um; 2-D teacher pseudo-labels train a 3-D student; matches sparse labels on dandiset 000243 | Not checked | Not stated | n/a |

Promptable 3-D segmenters were also benchmarked in 2026: in a [tumor delineation study](https://arxiv.org/abs/2612.19190), nnInteractive (2025; weights CC BY-NC-SA 4.0) beat SAM2, SAM3 and MedSAM2 on Dice but was at least 23x slower per prompt.

### B.3 Microscopy, light-sheet and HiP-CT models

Current microscopy models resize inputs, train at one voxel size, or tune crop size to the target cells; none takes voxel size or level as an input. The 2026 light-sheet evidence favours DINOv2/iBOT or low-ratio MAE on 3-D tokens with display-window intensity normalisation.

**Table B3. Microscopy, light-sheet and HiP-CT models**

| Entry | Venue, date | What it adds for the backbone | Code and weights | License | Browser |
| --- | --- | --- | --- | --- | --- |
| [Multimodal 3-D LSM foundation model](https://papers.miccai.org/miccai-2026/0014-Paper4243.html) (Scheinfeld et al., [arXiv](https://arxiv.org/html/2605.26026)) | MICCAI 2026 | UNet and SwinUNETR student-teacher with masked L1 reconstruction, EMA distillation and image-text alignment; small corpus (1,023 captioned 96^3 patches) incl. SELMA3D; single scale, no spacing input | [code](https://github.com/AdinaScheinfeld/lsm_fm_public_repo); [weights](https://zenodo.org/records/20146516) | Weights CC BY 4.0; no code license file | UNet variant plausible |
| [SELMA3D 2026 entry, DINOv2 + nnU-Net](https://papers.miccai.org/miccai-2026-sat/paper/BrainWorks_031.pdf) | MICCAI 2026 satellite | DINOv2, iBOT and KoLeo on Primus-M with 128^3/64^3 multi-crop, then nnU-Net; percentile clipping raised Dice from 78.4 to 83.0 (range tuned with validation labels) | No code found | n/a | Primus-M borderline |
| [CANVAS](https://arxiv.org/abs/2603.29842) | CVPR 2026 | Whole mouse brain SmartSPIM at 1.8x1.8x4 um, six markers, leaderboard; 12.65M MAE baseline; mask ratio 0.15 to 0.55 beat 0.75; anisotropic 4x8x8 patches best | Dataset site only | Not found | 12.65M; feasible |
| [micro-sam 2 (muSAM2)](https://www.biorxiv.org/content/10.64898/2026.11.12.766082v1) | bioRxiv, Nov 2026 | SAM2 for joint 2-D and 3-D microscopy on 23M annotated objects incl. light-sheet; depth as video axis for interactive 3-D; resizes to 1024^2 | [micro-sam](https://github.com/computational-cell-analytics/micro-sam); weights on GWDG ownCloud | Code MIT; weights no stated license | Hiera-T/S (39M, 46M) feasible |
| [Revisiting cell foundation models (APG)](https://proceedings.mlr.press/v315/archit26a.html) | MIDL 2026 | Benchmark of CellPoseSAM, CellSAM and muSAM against SAM, SAM2, SAM3 on 2-D cells; automatic prompt generation makes muSAM competitive | In micro-sam | MIT | As muSAM |
| [Cellpose 4.1 and 4.2](https://github.com/MouseLand/cellpose/releases) | Releases Mar to Jun 2026 | cpsam\_v2 with fewer spurious masks, DINOv3-based models, 3-D fixes; size and display augmentations are a reference | [code](https://github.com/MouseLand/cellpose) | Code BSD-3-style; models trained on CC BY-NC data | ViT-L class; distill |
| [AxonSynth](https://arxiv.org/abs/2609.31431) | arXiv, Sep 2026 (LINC) | 3-D U-Net trained only on domain-randomized synthetic axons at 0.8 um; zero-shot on human and macaque light-sheet; Slurm scripts with resume | [lincbrain/axonsynth](https://github.com/lincbrain/axonsynth); weights not released | AGPL-3.0 | Small U-Net; feasible |
| [Multiscale HiP-CT segmentation](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1013923) | PLOS Comput Biol, Feb 2026 | Moves nnU-Net labels from 2.6 to 5.2 um to 12.1 and 25 um by registration and pseudo-labels; a way to build known truth across levels | [code](https://github.com/UCL-MXI-Bio/2025-zhou-hipct-hierarchical-segmentation); [labels](https://doi.org/10.5281/zenodo.15397768) | MIT | n/a |
| [HiP-CT as a reference for dMRI](https://www.biorxiv.org/content/10.64898/2026.04.02.715729v1.full) | bioRxiv, Apr 2026 | Same-donor HiP-CT at 15 and 6 um with 800 um dMRI; overlaps LINC; a subject-grouped cross-modality evaluation set | Data on Human Organ Atlas Hub | Not stated | n/a |
| [Interactive cytoarchitectonic parcellation](https://arxiv.org/html/2601.10412) | arXiv, Jan 2026 | Frozen DINOv3-B plus a light decoder segments eight laminae in macaque V1 Nissl at 1 and 4 um | [code](https://github.com/Confetti22/cytoarch_brain_parcellation_dino) | No license file | 86M; quantizable for 2-D tiles |
| [CytoNet v2](https://arxiv.org/abs/2511.01870v2) and [Cytoarchitecture in Words](https://arxiv.org/html/2602.23088) | arXiv, Mar and Feb 2026 | Self-supervised BigBrain features at 2 um; text descriptions of cytoarchitecture | Not checked | Not checked | n/a |
| [LightSuite](https://www.biorxiv.org/content/10.64898/2026.10.13.757638v1.full) | bioRxiv, Oct 2026 | Whole-CNS cell detection; a tiny 2-D CNN on three orthogonal projections rejects false positives at 98.7% accuracy | MATLAB; repository not located | Not found | Tiny |
| [miao](https://github.com/AI-HHMI/miao) | PyPI, Apr 2026 | OME-NGFF PyTorch loader: picks the coarsest level meeting a target voxel size, log-uniform resolution sampling, zarr v2/v3 via TensorStore | Tool | No license file | n/a |
| [SELMA3D 2026 challenge](https://zenodo.org/records/19733195) | MICCAI 2026 | Light-sheet SSL segmentation with BRAIN CONNECTS axon data; open-data track tests pretraining scale | Challenge data | Zenodo CC BY 4.0 covers the design PDF; no license found for the image data | n/a |

Narrower 2026 entries: [muMatch](https://arxiv.org/html/2606.21605) for EM domain adaptation, [Channel-Adaptive DINO](https://arxiv.org/pdf/2611.18849) for multi-channel fluorescence (code CC BY-NC, weights FAIR non-commercial) and STED-FM in Nature Methods (code CC BY-NC 4.0).

### B.4 Cross-scale self-supervised learning

The most transferable 2026 cross-scale recipes come from computational pathology and remote sensing, where gigapixel pyramids and ground-sample distance play the role of OME-Zarr levels and voxel size.

**Table B4. Cross-scale self-supervised learning**

| Entry | Venue, date | What it adds for the backbone | Code and weights | License | Browser |
| --- | --- | --- | --- | --- | --- |
| [Continuous magnification sampling](https://arxiv.org/pdf/2601.02198) | arXiv, Jan 2026 | Crop-and-resize to a scale drawn from a continuous distribution; closes 3.5 to 4.4 point gaps of discrete-level training; architecture-neutral (tested with DINOv2 ViT-S) | [repository](https://github.com/bifold-pathomics/continuous-magnification-sampling); weights promised | No license file found | ViT-S 22M; feasible |
| [DaX](https://arxiv.org/abs/2606.06983) | arXiv, Jun 2026 | DINOv3 adapted to slides: continuous magnification, cross-scale views, multi-input-size training, Gram-anchored dense consistency across scales | None found | Derivatives fall under the DINOv3 license | Recipe only |
| [V-JEPA 2.1](https://arxiv.org/html/2603.14482v1) | arXiv, Mar 2026 | Dense features improve when the loss covers visible context tokens and several encoder depths; a 3-D slab resembles a short clip | [vjepa2](https://github.com/facebookresearch/vjepa2); distilled ViT-B and ViT-L | Not read | ViT-B 80M borderline |
| [Mixed magnification aggregation](https://arxiv.org/pdf/2602.22176) | arXiv, Feb 2026 | Cheap second-stage masked embedding modeling over frozen 5x, 10x and 20x tile embeddings fuses levels | None | n/a | Small aggregator |
| [NeurINO](https://arxiv.org/html/2603.23104v1) | CVPR 2026 | Inflates 2-D DINOv3 ConvNeXt into 3-D for light-microscopy neurons (VISoR, fMOST); beats nnU-Net and MedNeXt; evidence that 2-D SSL priors help 3-D axon segmentation | [yy0007/NeurINO](https://github.com/yy0007/NeurINO); no weights | Code MIT; DINOv3 license on initialization | 39M; needs Conv3d rewrite |
| [DINO-Med3D](https://arxiv.org/pdf/2606.18886) | MICCAI 2026 | Inter-slice embedding turns a 2-D DINOv3 ViT into a thin-slab model, then LoRA and 3-D adapters; a template for planes and slabs in one encoder | [code](https://github.com/HaoyuHu1/DINO-Med3D/); uses Meta weights | No license file; DINOv3 license | 47M (S) borderline |
| [Clay v1.5](https://arxiv.org/html/2611.35966) | arXiv, Dec 2026 | MAE conditioned on band wavelength (hypernetwork patch embedding) and sampling distance from 0.1 to 300 m; a model for one embedding across stains or contrasts | [code](https://github.com/Clay-foundation/model), [weights](https://huggingface.co/made-with-clay/Clay) | Apache-2.0 | 311M; cluster only |
| [MRPT](https://arxiv.org/pdf/2608.03508) | arXiv, Aug 2026 | Cross-attention only between consecutive magnifications; under 12M parameters | Placeholder link | Not found | Feasible |

Two further 2026 preprints appeared in search but could not be opened: one conditions normalisation layers on continuous magnification (arXiv 2608.09403), and one adapts remote sensing models with continuous sampling-distance conditioning (arXiv 2605.07562).

### B.5 Cross-instrument and promptable segmentation

No 2026 promptable or universal segmenter takes physical scale as an input; ESICA resamples to 1.5 mm and leaves microscopy unresampled, and UniMedSeg and Segmento resample to 128^3. The pieces needed to segment whatever is visible at a given zoom exist separately: a granularity input, label hierarchies, learned concept embeddings and synthetic training at both ends of the scale range.

**Table B5. Cross-instrument and promptable segmentation**

| Entry | Venue, date | What it adds for the backbone | Code and weights | License | Browser |
| --- | --- | --- | --- | --- | --- |
| [UnSAMv2](https://yujunwei04.github.io/UnSAMv2-Project-Page) | TMLR 2026 | A Fourier-encoded scalar sets mask granularity, read by a dedicated mask token, trained self-supervised; the slot could carry log voxel size and level | [code](https://github.com/yujunwei04/UnSAMv2), [weights](https://huggingface.co/yujunwei04/UnSAMv2) | Apache-2.0 (code and weights) | SAM2.1-S base, about 46M; feasible |
| [SAM 3](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html) | ICLR 2026 | Concept prompts return all matching instances; a presence head separates whether a concept is present from where, useful when a structure is not resolvable at the current zoom | [weights](https://huggingface.co/facebook/sam3) (gated) | SAM License | 860M; teacher only |
| [Is SAM3 ready for pathology?](https://arxiv.org/html/2604.18225) | arXiv, Apr 2026 | Text prompts fail on nuclei (mIoU under 10%) and specialized concepts; visual prompts work much better | None | n/a | n/a |
| [Mask to Concept](https://arxiv.org/abs/2606.26711) | arXiv, Jun 2026 | Learns a concept embedding for frozen SAM 3 from a few masks; attaches labels with no good text name, e.g. a lamina or an Allen CCF region | [code](https://github.com/Huster-Hq/M2C) | SAM License | Base model 860M |
| [Medical SAM3](https://arxiv.org/abs/2601.10880) | arXiv, Jan 2026 | Full fine-tune of SAM 3 on 33 datasets; vanilla SAM 3 performs poorly on medical images | [code](https://github.com/AIM-Research-Lab/Medical-SAM3), [weights](https://huggingface.co/ChongCong/Medical-SAM3) | SAM License in repository (model card says MIT; assume SAM License) | Not feasible |
| [VoxTell](https://arxiv.org/abs/2511.11450) | CVPR 2026 | Free-text 3-D segmentation on 62K CT, MRI and PET volumes and 1,087 concepts; text fused at several decoder stages; no microscopy | [code](https://github.com/MIC-DKFZ/VoxTell), [weights](https://huggingface.co/mrokuss/VoxTell) | Code Apache-2.0; weights CC BY-NC-SA 4.0 | Image network only, with cached text embeddings |
| [UniMedSeg](https://arxiv.org/pdf/2607.12896) | arXiv, Jul 2026 | One 2-D/3-D model takes in-context examples, clicks, scribbles and text as one token sequence; includes brain MRI | [code](https://github.com/Lii1228/UniMedSeg) | No license file found | 28M (S) feasible |
| [ESICA](https://arxiv.org/abs/2604.24876) | arXiv, Apr 2026 | Text-guided 3-D segmentation across CT, MRI, PET, ultrasound and 3-D microscopy | Code promised | Not stated | 131M (Lite) borderline |
| [UniMedMICS](https://arxiv.org/abs/2612.01001) | arXiv, Dec 2026 | Training-free in-context segmentation via registration and feature matching, converted to nnInteractive prompts; CT to MRI transfer | [code](https://github.com/ucsdbiag/UniMedMICS) | MIT (nnInteractive weights CC BY-NC-SA) | Test-time optimization; not feasible |
| [Segmento](https://arxiv.org/abs/2612.18696) | arXiv, Dec 2026 | In-context segmentation of several labels in one pass: a 3-D U-Net gives voxel features, and a cross-attention head compares target voxels with labeled example voxels. Trained on 159 datasets, mostly clinical CT and MRI | [code](https://github.com/halleewong/Segmento), [weights](https://huggingface.co/halleewong/segmento) | Apache-2.0 (code and weights); training data include NC sets | 94.6M; runs on WebGPU in the authors’ demo, latency not reported |
| [Cross-species gray-matter hierarchy](https://pmc.ncbi.nlm.nih.gov/articles/PMC13503721/) | Nature Communications, Jul 2026 | Three-level homologous labels for mouse, rat, marmoset, macaque and human; a ready label tree for the coarse end and macaque LINC data | Atlas and tool stated as free | Not verified | n/a |
| [Label-tree semantic losses](https://pmc.ncbi.nlm.nih.gov/articles/PMC13315184/) | Front. AI, Jun 2026 | Tree-distance and tree-weighted losses with sparse labels; datasets labeled at different depths share one head; tested on whole-brain parcellation | [code](https://github.com/cai4cai/nnunet-tree-semantic-extension) | Not verified | Training-time only |
| [SIAM](https://arxiv.org/html/2605.02737v1) | arXiv, May 2026 | SynthSeg-style training from six annotated templates; 16 head structures across T1, T2 and CT | [code](https://github.com/romainVala/SIAM) | Code Apache-2.0 | One fold borderline |
| [Histology-to-MRI global registration](https://arxiv.org/html/2611.36553) | arXiv, Nov 2026 | Contrastive shared descriptors for histology tiles and MRI voxels recover section pose without initialization; a cross-instrument pairing signal for pretraining | Promised | Not stated | Lightweight encoders |
| [MicroAtlas](https://arxiv.org/abs/2612.19181) | arXiv, Dec 2026 | Semi-supervised cell segmentation on 5M images from 45 sources across microscopy modalities; appears 2-D; no light-sheet or EM | None linked | Not found | Not reported |

Also relevant: synthetic-image histology registration in mouse and marmoset ([Fang and Tward, bioRxiv 2026](https://doi.org/10.64898/2026.07.17.738987)) and BiomedParse v2 code updates (weights CC BY-NC-SA 4.0, gated). No 2026 network was found that segments EM, light microscopy and MRI together, and no 2026 successor to Neuralizer or Tyche was found.

**Segmento in detail.** Sources, read on 21 December 2026: arXiv version 1, code at commit `55560f6`, weights release `v0.1`, and the demo source at commit `4c864eb`. No experiment was run. The last item is our assessment; the others state what the authors report or what the code does.

- **Method.** A 3-D U-Net (94.4 M parameters, initialized from the synthetic-data model anatomix) gives 32 features per voxel. One cross-attention block (0.2 M parameters) compares each target voxel with labeled example voxels, 2,048 per label by default, and gives one score per label. The numbers of example volumes and labels are free, and examples can be dense masks or scribbles. The head has no positional encoding. The term “training-free” refers to use on a new dataset; the model itself was trained for about 3.5 days on one H200.
- **Input.** Every volume is resampled to isotropic voxels with its longest side at 128 voxels, padded to 128^3 and scaled to [0, 1]. The network does not receive the voxel size. Scale augmentation covers 0.8 to 1.2 per axis and is the same for target and examples, so training does not teach the model to match a structure across zoom levels.
- **Training data.** About 126,000 image examples from 159 datasets and 19,000 synthetic examples. Three datasets are microscopy: synthetic nuclei (BBBC024), cultured A549 cells, and one zebrafish brain volume (NucMM). Ex vivo brain data are labeled for vessels only (7 T cortex, infant brainstem, synthetic images). No training dataset is described as light-sheet.
- **Reported accuracy.** With eight examples, mean Dice over 13 unseen datasets is 70.0, against 63.4 for UniMedSeg and 85.4 for nnU-Net models trained on the same number of examples. The only light-sheet set holds hair cells in cleared cochlea (15 test crops): Dice is about 60 with one example and just under 80 with eight or more, similar to UniMedSeg (read from Figure 11 of the paper). No result covers cortical layers, white matter or nuclei in brain tissue. The authors report lower accuracy for very thin structures and for targets that depend on absolute position.
- **Cost.** With eight examples and up to 8,192 points per label, a prediction takes 1.05 to 1.73 s and 9.2 GiB of memory on an A100.
- **Licenses.** The code and weights are Apache-2.0. The paper does not list the licenses of the training data. Two were checked at their sources: [KiTS23](https://github.com/neheller/kits23) (CC BY-NC-SA) and [TotalSegmentator MRI](https://zenodo.org/records/11367005) (CC BY-NC-SA 2.0).
- **Use for this plan.** Segmento is a baseline for few-example evaluation and may make candidate labels, tagged with their origin ([issue 56](https://github.com/sensein/anyzoom/issues/56)). The head design and the synthetic tasks are candidates for a later head on the backbone. That head needs what Segmento lacks: voxel-size conditioning, examples at a different zoom than the target, and position for cortical layers. If manual annotation resumes, predictions from a few labeled views could be corrected instead of drawing each view from scratch; gold-set views should stay free of model proposals, and nnInteractive, which the authors use for click corrections, has NC weights.

### B.6 Efficient, distilled and browser-deployable models

The two working 3-D browser deployments rewrite 3-D convolution as depth-folded 2-D convolution (see Browser and cluster for how this shapes the student).

**Table B6. Efficient, distilled and browser-deployable models**

| Entry | Venue, date | What it shows | Code and weights | License | Measured browser result |
| --- | --- | --- | --- | --- | --- |
| [CellMap ONNX web models](https://huggingface.co/cellmap/onnx-web-models) and [cellmap-flow PR #117](https://github.com/janelia-cellmap/cellmap-flow/pull/117) | Merged Oct 2026 | 3-D U-Nets (5.6M, 10.7M) in onnxruntime-web on WebGPU inside a Neuroglancer fork reading OME-Zarr; Conv3d rewritten as Conv2d over depth (about 16x faster); 3-D transposed conv as 1x1x1 conv plus depth-to-space | ONNX weights fp32, fp16, int8 | cellmap-flow BSD-3-Clause; model card states no license | 0.74 to 0.9 s per 148^3 to 172^3 block in fp16 on an Apple M-series GPU; about 259 MB activations |
| [TotalSegmentator WebGPU port](https://huggingface.co/UgurcanDogan/nmexplained-totalseg-webgpu) | Nov 2026 | Full nnU-Net organ models in the browser with the same rewrites; 99.999% voxel agreement with the WASM path | Two ONNX files | Apache-2.0 | Latency not reported |
| [BrainChop Core](https://raw.githubusercontent.com/neuroneural/brainchop-core/main/README.md) | 2026 | Zero-dependency WebGPU engine for MeshNet brain MRI models (skull stripping, 18 to 104 classes), with WebGL2 and WASM fallbacks | Weights embedded | MIT | Not reported |
| [EfficientSAM3](https://github.com/SimonZeng7108/efficientsam3) | 2026 releases on a 2025 paper | SAM1/2/3 distilled into RepViT, TinyViT and EfficientViT encoders; ONNX export done | [weights](https://huggingface.co/Simon7108528/EfficientSAM3) | Repository Apache-2.0; whether the SAM License covers distilled weights is unresolved | 22M vision encoder feasible; full model 89M |
| [TinyUNet3D distillation](https://arxiv.org/abs/2611.10033) | arXiv, Nov 2026 | SegMamba-V2 (139M) distilled into a 0.96M student keeping 99 to 100% of teacher Dice; largest gains at 5 to 10% labels | [code](https://github.com/2802990u/tinyunet3d-dist-kd) | MIT | Very likely feasible with Conv3d rewrite |
| [ReCo-KD](https://arxiv.org/html/2601.08301) | arXiv, Jan 2026 | nnU-Net teacher distilled into 1.6M to 8.9M nnU-Net students; about 98% of teacher Dice on 110 brain structures | None | n/a | Within the CellMap budget |
| [Single-channel distillation from SAM and CellSAM](https://arxiv.org/html/2606.00928v1) | arXiv, Jun 2026 | Multi-channel teachers distilled into 1.5M to 27M single-channel students (+7 to 12 Dice); analog of distilling a multi-marker light-sheet teacher into a DAPI-only student | None | n/a | Feasible (2-D ops) |
| [GMD-Mamba](https://arxiv.org/html/2611.10032) | arXiv, Nov 2026 | 19M Mamba model matches a 139M SegMamba-V2 on BraTS | [code](https://github.com/2802990u/GMD-Mamba) | Not read | Selective-scan kernels have no WebGPU path |
| [RefineFormer3D](https://arxiv.org/html/2602.16320) | arXiv, Feb 2026 | 2.94M hierarchical 3-D transformer; a size reference for a browser student | None found | n/a | Small; operator support unknown |

Runtime notes: [Transformers.js v4](https://huggingface.co/blog/transformersjs-v4) (February 2026) rebuilt its WebGPU runtime with the ONNX Runtime team, and a 2026 study of in-browser LLMs ([LlamaWeb](https://arxiv.org/html/2605.20706)) reports 1 to 5 s of first-run shader compilation and tab crashes near 10 GB on Safari.

Browser versus cluster for the 2026 candidates:

- **Feasible in the browser:** MuViT-scale ViTs (about 25M), a ViT-S trained with continuous scale sampling, UnSAMv2 on SAM2.1-S, UniMedSeg-S (28M), muSAM2 Hiera-T/S, AxonSynth-scale U-Nets, and distilled students of 1M to 25M.
- **Borderline:** RAMEN (98.5M), DINO-Med3D-S, NeurINO-T and the nnFoundation CNN after quantization; 3-D convolution must be rewritten.
- **Cluster only, usable as teachers:** nnFoundation ViT, VoxForge, Horus, SPECTRE, SAM 3 and its derivatives, Clay, and the large V-JEPA and DINOv3 models.

### B.7 Not verified and where we looked

The fetch service rate-limited arxiv.org and github.com pages during the review, so some facts rest on mirrors or are missing. License files that could not be read on the first pass were rechecked directly at raw.githubusercontent.com (main and master branches); “no license file” in the tables means none was found there.

- **Weights not released or not found:** MuViT, VoxForge, DaX, GeoRoPE, BATS, REFORM-3D (Med3DINO), epsilon-SegFormer, GRAFF, AxonSynth. Searched the papers, repositories and Hugging Face.
- **Licenses not confirmed:** micro-sam 2 fine-tuned weights (no stated license), Brain2Vec code, V-JEPA 2.1 code and weights, GMD-Mamba, the cross-species hierarchy atlas and tool, the label-tree loss repository.
- **Read through mirrors only:** BATS (alphaXiv), LoRCA, a 2026 DINOv3 method for histology-to-HiP-CT translation at 0.8 to 20 um (arXiv 2608.10002, secondary summary only, no code found).
- **Found in search, not opened:** BrainNext (arXiv 2607.17782), a continually expandable brain MRI model (2608.08319), a federated structural brain MRI model (2609.27611), continuous-magnification conditional normalisation (2608.09403), sampling-distance-conditioned adapters (2605.07562), VitaminP (2604.23799), BiomedParse-V on OpenReview.
- **Venues or dates inferred:** CANVAS venue from the CVPR virtual page and arXiv comments; HiP-CT and dMRI bioRxiv date from the DOI; the masked and predictive brain MRI comparison lists Medical Image Analysis without a confirmed acceptance.
- **Not found in 2026:** a 3-D Hiera, SegFormer3D successor or 3-D NaViT/FlexiViT with spacing conditioning; a SAM3 paper for 3-D microscopy; successors to CellFinder, DELiVR or ClearMap beyond CANVAS and LightSuite; a SELMA3D 2026 leaderboard; any ViT or SAM-class model running inside Neuroglancer or niivue. These are search results, not proof of absence. MICCAI 2026 was searched by keyword, not scanned in full.
- **Parameter counts marked as estimates:** D-RoPE, AxonSynth and UnSAMv2’s base.

## Appendix C. Multi-scale anatomical imaging techniques

Anatomical imaging of the brain now spans about seven orders of magnitude in voxel size, from millimetre MRI of the whole head to nanometre electron and expansion microscopy of synapses, and no single instrument covers more than three or four of them. This appendix describes each technique by what it shows, its resolution and field of view, the sample and species it applies to, its throughput, and the formats and public datasets available. Emphasis falls on recent expansion, molecular and X-ray methods, and on extensions of MRI, light-sheet, serial-section optical, electron microscopy, histology and optical coherence tomography. What these techniques imply for the model is consolidated in the plan under Requirements for instruments beyond the pilot data and Evaluation. References, grouped by technique, are listed at the end of this appendix; links in the tables point to the same sources.

### C.1 Cross-technique comparison

Voxel size, more than instrument, sets which structures are visible: tissue classes and tracts at 0.1 to 1 mm, laminae at about 2 to 20 um, cell bodies at about 1 to 2 um, single myelinated or labelled axons near 0.3 to 1 um, dense neurites near 100 nm, and synapses at 4 to 40 nm. Each technique covers two to four of these bands, so a model that spans all of them must learn from several instruments with different contrast for the same structure.

**Table C1. Voxel size at which each structure class becomes visible**

| Structure class | Approximate voxel size | Evidence | Label sources |
| --- | --- | --- | --- |
| Tissue classes, ventricles, major tracts | 0.25 to 1 mm | In vivo MRI at 0.7 to 1 mm; HiP-CT overview at 20 to 25 µm | MRI parcellations; CCF and Julich atlases |
| Subcortical and brainstem nuclei | 100 to 250 µm | 7T in vivo at 250 µm; ex vivo MRI at 100 µm | Allen Human Reference Atlas; MRI atlases |
| Cortical laminae and areal boundaries | 2 to 20 µm by cell density; 25 to 100 µm by expression | BigBrain at 20 µm; HiP-CT zooms at 2 to 6 µm; Visium layers at 55 µm spots; not resolved in vivo at 250 µm | BigBrain layer model; Julich maps; spatialLIBD; MERFISH and STARmap regions |
| Vessels, fiber bundles and orientation | 5 to 20 µm | PS-OCT at 5 to 10 µm; HiP-CT at 7.7 µm; 3D-PLI | Vessel segmentations; dMRI and PLI orientation maps |
| Cell bodies and nuclei | 0.5 to 2.5 µm | Purkinje cells in HiP-CT at 2.45 µm; light-sheet at 1 to 4 µm; synchrotron micro-CT at 0.65 µm | SELMA3D; MERFISH and Xenium nuclei; BigBrain 1 µm cell segmentations |
| Single axons (myelinated or labeled) | 0.3 to 1 µm | HiP-CT at 0.86 µm; fMOST at 0.32 µm; ExA-SPIM at 0.375 µm effective | Sparse tracing datasets (fMOST, ExA-SPIM, VISoR) |
| All neurites, spines | 10 to 100 nm | XNH resolves neurites above 200 nm at 30 to 120 nm voxels; LICONN at 10 x 10 x 26 nm | EM connectomes; LICONN; PRISM |
| Synapses, vesicles | 4 to 40 nm | EM at 4 nm; ptychographic tomography at 38 nm; ExR near 20 nm | EM synapse tables |
| Molecules | 100 to 200 nm pixels with single-molecule optics | MERFISH, Xenium, STARmap | Spatial omics cell and transcript tables |

**Table C2. What each technique shows in each voxel-size band**

| Technique | 100 µm and above | 10 to 100 µm | 1 to 10 µm | 0.1 to 1 µm | 10 to 100 nm | Below 10 nm |
| --- | --- | --- | --- | --- | --- | --- |
| In vivo MRI (3T to 11.7T) | Tissue classes, nuclei, tracts |  |  |  |  |  |
| Ex vivo MRI and dMRI | Nuclei, tracts, fiber orientation | Coarse layers (mouse, 15 to 45 µm) |  |  |  |  |
| HiP-CT, synchrotron micro-CT | Gyri, tracts, vessels | Microvessels, sub-nuclei, layers | Laminae, large cells | Myelinated axons, nuclei |  |  |
| XNH, ptychographic tomography |  |  |  | Cell bodies, myelinated axons | Neurites, mitochondria, synapses |  |
| Laboratory micro-CT (stained) | Gray and white matter | Layers, tracts, vessels | Layers | Myelin sheaths (osmium) |  |  |
| Serial PS-OCT, 3D-PLI |  | Myelin, fiber orientation, layers | Capillaries, lipofuscin-filled cells |  |  |  |
| Histology (Nissl, myelin, IHC) | Areas (3-D reconstructions) | Laminae | Cell bodies | Nuclei |  |  |
| Cleared-tissue light-sheet | Regions (overview) | Regions, vessels | Cells by type | Dendrites, axons |  |  |
| Serial optical (STPT, fMOST, VISoR) | Projection density |  | Somata | Single axons |  |  |
| Expansion light-sheet (ExA-SPIM, ExLLSM) |  |  | Regions (overview) | Single axons, boutons | Spines, synaptic proteins |  |
| Dense expansion (LICONN, pan-ExM-t, PRISM) |  |  |  |  | All neurites, synapses |  |
| Imaging spatial omics (MERFISH, Xenium, STARmap) | Areas, CCF regions | Laminae from cell types | Cells and cell types | Nuclei, transcripts |  |  |
| Capture spatial omics (Visium, Slide-seq, Stereo-seq) | Areas | Laminae, white matter | Near-cellular bins |  |  |  |
| Volume EM |  |  | Cell bodies, vessels (downsampled) | Myelinated axons | Neurites | Synapses, vesicles |

### C.2 Magnetic resonance imaging

MRI covers the whole brain from 1 mm in vivo down to 100 µm ex vivo in humans and 15 µm in mouse, but it does not resolve cortical layers in vivo even at 250 µm isotropic. Its role in a multi-scale corpus is the coarsest levels and the geometric reference for registering other modalities of the same specimen.

**Table C3. MRI**

| Technique | Best voxel size | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| [In vivo 3T and 7T structural](https://doi.org/10.1038/sdata.2017.32) | 0.7 mm (3T, HCP); 250 µm isotropic (7T, eight averages) | Whole head | Human | Tissue classes, nuclei, cerebellar folia; no laminae | Minutes; 8 h total for the 250 µm set | [HCP](https://doi.org/10.1016/j.neuroimage.2013.04.127), OpenNeuro, Dryad |
| [11.7T Iseult](https://doi.org/10.1038/s41592-024-02472-7) | 0.19 x 0.19 x 1 mm | Whole head | Human | Detail within the cortical ribbon and cerebellum | About 5 min per 2-D stack | None public |
| [Quantitative MRI](https://doi.org/10.1038/s42254-021-00326-1) (R1, R2\*, MT, QSM) | Sub-millimeter at 7T | Whole head or brain | Human, rodent | Myelin and iron gradients, iron-rich nuclei | Minutes to hours | NIfTI parameter maps, various |
| [Ex vivo whole brain](https://doi.org/10.1038/s41597-019-0254-8) | 100 µm isotropic (7T) | Whole fixed brain | Human, one donor | Brainstem nuclei, thalamic and basal ganglia subdivisions | About 100 h, 8 TB | OpenNeuro ds002179; Dryad |
| [LINC hemisphere](https://doi.org/10.64898/2026.04.02.716198) | 120 µm structural, 400 µm dMRI, plus HiP-CT | Hemisphere | Human | Tracts, nuclei, co-registered X-ray | Not stated | [DANDI 001278](https://dandiarchive.org/dandiset/001278) (6.9 TB, CC BY 4.0) |
| [Ex vivo brainstem](https://dandiarchive.org/dandiset/000243) | 50 µm finest pyramid level (protocol not confirmed) | Brainstem | Human | Brainstem nuclei and tracts | Not stated | DANDI 000243 |
| [Connectome 2.0 dMRI](https://doi.org/10.1038/s41551-025-01457-x) | 1 mm in vivo; [92 to 400 µm ex vivo](https://doi.org/10.1002/nbm.3941) | Whole head; blocks or brain | Human, macaque | Fiber bundles and orientation; axon diameter as a model parameter | One session in vivo; up to 270 h ex vivo | OpenNeuro ds006181; [DANDI 001372](https://doi.org/10.48324/dandi.001372/0.261124.1639); [BigMac](https://doi.org/10.1038/s41467-023-39916-1) |
| [Mouse MR microscopy](https://doi.org/10.1073/pnas.2218617120) | 15 µm isotropic | Whole brain in skull | Mouse | Tracts, coarse layers, nuclei | About 20 h at 25 µm | Duke CIVM (CC BY-NC-SA) |

Fixation shortens T1 and T2\*, so ex vivo contrast differs from in vivo contrast for the same tissue, and the 100 µm ex vivo volumes show B1 signal falloff toward the specimen edges. The Duke CIVM mouse MRI and light-sheet data are CC BY-NC-SA, which restricts commercial reuse of weights trained on them.

### C.3 Optical imaging: clearing, light-sheet, serial-section optics, OCT and histology

Optical methods now reach whole human hemispheres at cellular resolution (about 100 h per hemisphere) and whole mouse brains at single-axon resolution, but their voxels are usually anisotropic and their tissue scale is changed by clearing. They supply most of the planned pretraining volume.

**Table C4. Clearing and light-sheet**

| Technique | Best voxel size | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| [Clearing chemistries](https://doi.org/10.1038/s43586-021-00080-9) (CLARITY, SHIELD, iDISCO+, vDISCO, CUBIC, SHANEL, ELAST) | Set by the microscope | Whole mouse body to whole human organs | Mouse, marmoset, macaque, human | Labeled cells, vessels, nuclei | Days to weeks of processing | Per study |
| [Human hemisphere platform](https://doi.org/10.1126/science.adh9979) (MEGAtome, mELAST, MegaSPIM, UNSLICE) | Subcellular; up to 4.5x expansion | Hemisphere in 40 slabs of 4 mm | Human, marmoset, mouse | Layers by cell density, vessels, neuron types, glia, plaques, tangles, synapses after expansion | 4 mm slab in about 6 h; hemisphere in about 100 h | [DANDI 000108](https://dandiarchive.org/dandiset/000108) |
| [mesoSPIM](https://doi.org/10.1038/s41467-024-46770-2) | 1.5 to 2.6 µm lateral, 3.3 µm axial | Up to several cm | Mouse and others | Cells, vessels | 1 cm³ in 13 min | Lab-specific (BigDataViewer HDF5, TIFF) |
| [ctASLM](https://doi.org/10.1038/s41592-019-0615-4) | 260 nm axial | mm-scale | Mouse | Cells, spines | Not stated | Not confirmed |
| [VISoR2](https://doi.org/10.1038/s41587-021-00986-5) | 1 x 1 x 2.5 µm | Whole macaque brain in 0.3 mm slices | Macaque | Single long-range axons | About 100 h per brain; over 1 PB for two brains | Not confirmed |
| [SELMA3D benchmark](https://arxiv.org/abs/2501.03880) | Not stated | 35 to 58 large volumes plus annotated patches | Mouse, human | Vessels, nuclei, c-Fos+ cells, plaques, microglia, neurons | Benchmark | [Zenodo](https://zenodo.org/records/10991463); 2024 data CC BY-NC (NC, excluded from pre-training); no license found for the 2025 and 2026 image data |

**Table C5. Serial-section optical methods, OCT and polarized light imaging**

| Technique | Best voxel size | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| [Serial two-photon tomography](https://doi.org/10.1038/nature13186) | 0.35 µm in-plane, 100 µm between sections | Whole brain | Mouse | Axons in-plane; projection density in 3-D | About 18.5 h, 750 GB per brain | Allen Brain Map; [CCFv3](https://doi.org/10.1016/j.cell.2020.04.007) at 10 µm |
| [fMOST](https://doi.org/10.1038/ncomms12142) | 0.32 x 0.32 x 2 µm | Whole brain | Mouse | Single neurons with full axon arbors; cell bodies from counterstain | 3 days per brain | [Brain Image Library](https://doi.org/10.1101/2023.12.22.573024) (holdings not confirmed) |
| [3D-PLI](https://doi.org/10.3389/fninf.2011.00034) | 1.6 µm in-plane; 100 µm sections | Whole-brain sections | Human, macaque | Fiber orientation and inclination, myelin density | Not stated | EBRAINS; BigMac |
| [Serial PS-OCT with two-photon](https://doi.org/10.1002/advs.202303381) | 5 µm (OCT), 2 µm (2PM); [10 µm 3-D orientation](https://doi.org/10.1038/s44303-025-00074-2) | 4 x 4 x 2 cm³ blocks; whole coronal sections | Human | Myelin, fiber orientation, layer IV/V boundary, capillaries, lipofuscin-filled cells | About 6 days per block | DANDI 001278 (LINC) |

**Table C6. Histology**

| Technique | Best voxel size | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| Whole-slide Nissl, myelin and IHC | 0.25 to 1 µm in-plane; 20 to 100 µm sections | Sections | All | Areas, laminae, somata, fiber patterns, vessels | Slide-scanner rates | Per study |
| [BigBrain](https://doi.org/10.1126/science.1235381) | 20 µm 3-D; 1 µm on 145 sections | Whole brain | Human, one donor | Layers and nuclei at 20 µm; cell bodies at 1 µm | Not stated | [EBRAINS, siibra](https://ebrains.eu/impact/ebrains-in-use/explorations/explore-cellular-architecture) |
| [Julich-Brain](https://doi.org/10.1126/science.abb4588) | Probabilistic maps in MNI and BigBrain space | Whole brain, multiple donors | Human | Cytoarchitectonic areas, nuclei | Not applicable | EBRAINS |
| [Allen Human Reference Atlas](https://doi.org/10.1002/cne.24080) | 1 µm per pixel | 1,356 plates, one brain with MRI | Human | 862 annotated structures, cells | Not stated | Allen Brain Map |
| [DHARANI](https://doi.org/10.1002/cne.70006) | 0.5 µm raw; 16 x 16 x 60 µm 3-D | Five whole fetal brains | Human (14 to 24 weeks) | About 500 structures, layers, cells | Not stated | [AWS Open Data](https://registry.opendata.aws/dharani-brain-dataset/) (CC BY 4.0) |

[CytoNet](https://arxiv.org/abs/2511.01870), trained on 4,654 cell-body-stained sections from ten brains at 1 µm per pixel, is an existing foundation model for this histology domain (its 2026 version is in Appendix B). Clearing changes tissue scale: solvent methods shrink tissue by up to 60 %, SHIELD swelled mouse brains by more than 60 %, and mELAST expands 3 to 4.5-fold. Optical artifacts (stripes along the illumination axis, depth attenuation, tile vignetting, stitching seams, slab and section faces, OCT speckle, stain drift, tears and folds) and polarity differences between OCT scattering and Gallyas myelin stain are handled as described in the plan.

### C.4 Expansion microscopy

Expansion microscopy brings light microscopy to 10 to 70 nm effective resolution by swelling tissue in a hydrogel 4 to 20-fold, and since 2025 [LICONN](https://doi.org/10.1038/s41586-025-08985-1) has traced dense mouse neuropil at about 10 x 10 x 26 nm tissue-referred voxels. Every expanded dataset has two voxel sizes, the microscope voxel and the tissue voxel.

**Table C7. Expansion microscopy**

| Technique | Effective resolution or voxel | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| [ExM](https://doi.org/10.1126/science.1260088), [proExM](https://doi.org/10.1038/nbt.3625) (about 4.5x) | About 70 nm | About 10⁷ µm³ sections | Mouse | Synaptic protein pairs, labeled neurites | Not reported | None identified |
| [iExM](https://doi.org/10.1038/nmeth.4261) (about 20x, two steps) | About 25 nm | Small sections | Mouse | Spine architecture, synaptic proteins | Not reported | None identified |
| [X10](https://doi.org/10.15252/embr.201845836), [TREx](https://doi.org/10.7554/eLife.73775) (about 10x) | 25 to 30 nm | Thick brain sections | Rat, mouse | Synaptic proteins; organelles with total-protein stains | Not reported | None identified |
| [20ExM](https://doi.org/10.1038/s41592-024-02454-9) | Below 20 nm | Brain sections | Mouse | Synaptic nanostructure | Not reported | None identified |
| [ExR](https://doi.org/10.1038/s41551-022-00912-3) | About 20 nm | Brain sections | Mouse | Channel and scaffold alignment, amyloid nanoclusters | Not reported | None identified |
| [pan-ExM-t](https://doi.org/10.1038/s41587-025-02905-4) (16 to 24x) | About 15 nm (preprint claim) | 70 µm sections | Mouse | Postsynaptic densities, cristae, ER, myelin, neurites | Not reported | None identified |
| [umExM](https://doi.org/10.1038/s41467-025-56641-z) | About 60 nm (35 nm iterated) | Brain slices | Mouse | All membranes, traced axons | Not reported | None identified |
| [Magnify](https://doi.org/10.1038/s41587-022-01546-1) (up to 11x) | About 25 nm | Cells, FFPE tissue | Mouse, human | Synaptic proteins | Not reported | None identified |
| [LICONN](https://doi.org/10.1038/s41586-025-08985-1) (about 16x) | 9.7 x 9.7 x 13 to 26 nm | About 10⁶ µm³; 205 µm deep by serial gel cutting | Mouse | Dense neurites, spines, synapses, molecular identity | 10⁶ µm³ in 6.5 h | Neuroglancer links; zarr, n5, webKnossos |
| [PRISM](https://doi.org/10.1101/2025.09.26.678648) (5x, protein barcodes) | About 35 x 35 x 80 nm | About 10⁷ µm³ | Mouse | Barcoded neurons, about 9 million synapses | Not reported | AWS Open Data (e11bio-prism, precomputed) |
| [ExLLSM](https://doi.org/10.1126/science.aau8302) (4 to 8x) | About 30 x 30 x 100 nm | Whole fly brain; mm-scale cortex slab | Fly, mouse | Labeled neurons, presynaptic sites | Whole fly brain in 62.5 h | On request; [Dryad ground truth](https://doi.org/10.7554/eLife.81248) |
| [ExA-SPIM](https://doi.org/10.7554/eLife.91979) (3 to 4x) | 375 nm lateral, 750 nm axial | Whole mouse brain; 1 x 1 x 1.5 cm macaque block | Mouse, macaque, human | Single axons, boutons, somata | Up to 946 megavoxels per s; mouse brain in about 24 h | AWS aind-open-data and [s3://haisslab](https://registry.opendata.aws/interhemispheric-cortex-connectivity/) (OME-Zarr) |
| [ExSeq](https://doi.org/10.1126/science.aax2656) (about 4x) | Not stated | mm x mm x 20 µm | Mouse, human | RNA puncta, cell types | Not reported | SRA, Zenodo |
| [ONE microscopy](https://doi.org/10.1038/s41587-024-02431-9) | About 1 nm | Molecules, cells | Human samples | Single protein shapes | Slow (fluctuation series) | None identified |

Expansion factors vary by about 10 % between gels (X10 9.4 to 11.5x; LICONN 15.44 ± 1.68x). Staining before or after expansion changes label density for the same structure. Large tiled acquisitions (up to 25,000 tiles per colour in ExLLSM) and serial gel cuts produce seams, and expanded light-sheet signal falls with depth.

### C.5 Molecular spatial methods

Spatial transcriptomics and multiplexed protein imaging now cover whole mouse brains (about 10 million cells with CCF coordinates) and whole primate coronal sections, and they produce two linked products: a nuclear or cell-boundary image that resembles a viewer crop, and a table of cells with types, laminae and regions that can serve as labels at several scales. Most data are thin 2-D sections spaced 200 to 500 µm apart, and raw images are often missing from the main atlas releases.

**Table C8. Molecular spatial methods**

| Technique | Best resolution | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| [MERFISH](https://doi.org/10.1126/science.aaa6090) and [whole-brain atlases](https://doi.org/10.1038/s41586-023-06812-z) | About 100 nm, single molecule; 500 to 1,100 genes in atlases | Whole coronal section; 1 cm² per run | Mouse; human adult, [fetal](https://doi.org/10.1038/s41586-025-09010-1), AD | Nuclei, cell types (34 classes to 5,322 clusters), laminae, areas, CCF regions | About 30 h per 500 genes per cm² (vendor) | [ABC Atlas](https://alleninstitute.github.io/abc_atlas_access/intro.html) S3; [BIL](https://doi.brainimagelibrary.org/doi/10.35077/g.21); Dryad |
| [STARmap PLUS](https://doi.org/10.1038/s41586-023-06569-5), [Deep-STARmap](https://doi.org/10.1038/s41592-025-02867-0) | 194 x 194 x 345 nm voxels | Whole sections; 60 to 200 µm blocks | Mouse | 230 cell types, 106 molecular tissue regions, 3-D morphology | 1.09 million cells per atlas | Not checked |
| [EASI-FISH](https://doi.org/10.1016/j.cell.2021.11.024), [3D MERFISH](https://doi.org/10.7554/eLife.90029), [TRISCO](https://doi.org/10.1126/science.adn9947) | Single molecule to cellular | 200 to 300 µm sections; whole brain (TRISCO) | Mouse and others | 3-D cell types, whole-brain RNA maps | Not reported | Not checked |
| [Xenium](https://doi.org/10.1038/s41467-023-43458-x) | About 200 nm pixels; 0.75 µm z steps | About 12 x 24 mm per slide | Human, mouse | Nuclei, boundary stains, cell types | Two slides per run | 10x datasets (OME-TIFF morphology) |
| [CosMx](https://doi.org/10.1038/s41587-022-01483-z) | Subcellular, 3-D | About 2 million cells per sample | Human | Nuclei, membranes, cell types, RNA and protein | Not stated | Vendor sets incl. human frontal cortex |
| [Visium](https://doi.org/10.1038/s41593-020-00787-0), Visium HD | 55 µm spots at 100 µm pitch; HD 2 µm squares in 8 or 16 µm bins | 6.5 x 6.5 mm | Human, mouse | Laminae and white matter (Visium); near-cellular domains (HD) | About 5,000 spots per area | spatialLIBD; [CELLxGENE](https://chanzuckerberg.github.io/cellxgene-census/notebooks/api_demo/census_spatial.html) |
| [Slide-seqV2](https://doi.org/10.1038/s41587-020-0739-1) | 10 µm beads | 3 x 3 mm | Mouse | Hippocampal and cortical layers | Not compared | CELLxGENE |
| [Stereo-seq](https://doi.org/10.1016/j.cell.2022.04.003) | About 220 nm spots at 500 nm pitch; often 25 µm bins | Up to 13.2 x 13.2 cm | Mouse, [macaque](https://doi.org/10.1016/j.cell.2023.06.009), human | Layers, areas, nuclei, cell types | Over 3 million cells per macaque series | [STOmicsDB](https://doi.org/10.1093/nar/gkad933) |
| [BARseq](https://doi.org/10.1038/s41586-024-07221-6), [MAPseq](https://doi.org/10.1016/j.neuron.2016.07.036) | Cellular somata; dissection-level targets | Nine forebrain hemispheres | Mouse | Somata with projection identity, cell types, area identity | 10.3 million cells | Not checked |
| Multiplexed protein ([CODEX](https://doi.org/10.1016/j.cell.2018.07.010), [IMC](https://doi.org/10.1038/nmeth.2869), [MIBI-TOF](https://doi.org/10.1126/sciadv.aax5851), [CycIF](https://doi.org/10.7554/eLife.31657), [IBEX](https://doi.org/10.1038/s41596-021-00644-9)) | 260 nm (MIBI) to about 1 µm | 800 µm fields to whole slides | Mostly human | Nuclei, membranes, glia, vessels | IBEX 2 to 5 days | Mostly non-brain |
| Cleared-tissue protein ([SWITCH](https://doi.org/10.1016/j.cell.2015.11.025), [CuRVE](https://doi.org/10.1038/s41587-024-02533-4)) | Cellular to subcellular | Whole rodent brain; human slabs | Mouse, rat, marmoset, human | Marker-defined cell classes, vessels, layers | About one day per organ for labeling | See light-sheet |
| [Brainbow](https://doi.org/10.1038/nature06293), [Tetbow](https://doi.org/10.7554/eLife.40350) | Light microscopy | Small volumes to mm-long axons | Mouse | Individual axons, neurons, glia | Not reported | Not checked |

Cell segmentation in these data is unsettled: [Baysor](https://doi.org/10.1038/s41587-021-01044-w) can nearly double cell counts relative to nuclear-stain methods, [Proseg](https://doi.org/10.1038/s41592-025-02697-0) outperformed others on three commercial platforms, and the Xenium default changed from 15 µm to 5 µm nuclear expansion. [SpatialData](https://doi.org/10.1038/s41592-024-02212-x) stores images, points, shapes and tables in OME-NGFF Zarr, close to the streaming design planned for pretraining.

### C.6 X-ray imaging

X-ray phase-contrast tomography images unsectioned tissue from a whole human brain at 7.7 to 25 µm down to stained cortex at about 38 nm, about five orders of magnitude, and HiP-CT already acquires nested overview and zoom scans of the same organ. Each zoom is a separate acquisition with its own contrast and noise, and gray values are not calibrated across scans or beamlines.

**Table C9. X-ray imaging**

| Technique | Best voxel size | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| [HiP-CT](https://doi.org/10.1038/s41592-021-01317-x) (ESRF BM05, BM18) | 7.7 to 25 µm whole brain; zooms at 6, 2.5 and 0.65 to 1 µm | Whole human brain (about 15 cm) | Human | Gyri, tracts, vessels, nuclei at 20 µm; laminae at 2 to 6 µm; Purkinje cells at 2.45 µm; myelinated axons at 0.86 µm | Whole brain in 3 to 23 h; 1 to 14 TB per brain | [Human Organ Atlas](https://doi.org/10.1126/sciadv.adz2240) (JPEG2000, OME-Zarr, CC BY 4.0); [7.7 µm brain](https://doi.org/10.64898/2026.01.27.702076) (BioImage Archive S-BIAD1939); [LINC](https://docs.lincbrain.org/data/hipct/) (OME-Zarr) |
| Synchrotron micro-CT of rodent brain ([X-BRAIN](https://doi.org/10.1523/ENEURO.0195-17.2017), [whole mouse brain](https://doi.org/10.1002/advs.202416879)) | 0.65 µm (1.2 to 1.7 µm effective) | 1.5 mm³ to whole mouse brain (3.3 teravoxels) | Mouse, rat | Cells, nuclei, vessels, myelinated axons, tracts, layers | 6 min per mm³; whole mouse brain in 8 h, 6.6 TB | X-BRAIN HDF5; EBRAINS precomputed pyramid registered to CCFv3 |
| Phase-contrast virtual histology of human blocks ([cerebellum](https://doi.org/10.1073/pnas.1801678115), [cortex](https://doi.org/10.1364/BOE.434885)) | About 0.05 to 1 µm | 1 mm punches to 3 cm FFPE blocks | Human, mouse | Layers, nuclei, neurons, vessels, neuromelanin, myelin | Minutes to hours | Zenodo (cerebellum) |
| Grating interferometry and [speckle imaging](https://doi.org/10.1364/BOE.502664) | 2.3 µm (speckle); 0.5 mm ([dark-field](https://doi.org/10.1038/s41598-018-32023-y)) | cm-scale blocks | Human | Layers, cell types; fiber orientation from dark-field | Long; proof of principle | None found |
| [XNH](https://doi.org/10.1038/s41593-020-0704-9) (ESRF ID16A) | 30 to 120 nm (87 to 222 nm effective) | 0.1 to 1.4 mm stitched | Fly, mouse | Cell bodies, neurites above 200 nm, myelinated axons, mitochondria; synapses after [restoration](https://doi.org/10.1101/2025.02.10.633538) | About 4 h per scan | BossDB (kuan\_phelps2020), webKnossos, ESRF portal |
| [Ptychographic tomography](https://doi.org/10.1038/s41592-025-02891-0) | 38 nm resolution | 10 to 30 µm pillars | Mouse | Synapses (70% recovered against FIB-SEM), vesicle clusters, dendrites, axons | Small volumes per scan | Zenodo, GitHub |
| Laboratory micro-CT of stained brains ([contrast agents](https://doi.org/10.3389/fnins.2023.1141615), [osmium](https://doi.org/10.7554/eLife.72147)) | 0.36 to 15 µm | Whole mouse brain to cm human blocks | Mouse, human | Gray and white matter, layers, tracts, vessels; myelin sheaths at sub-µm with osmium | Hours per scan; days to weeks of staining | [Zenodo](https://doi.org/10.1016/j.jneumeth.2021.109354) (preparation series) |
| [X-ray-guided EM](https://doi.org/10.1038/s41467-022-30199-6) | 325 nm X-ray; 10 to 50 nm EM | 1 to 10 mm³ | Mouse | Glomeruli, cell bodies, dendrites; spines in EM | About 20 min per tomogram | webKnossos, GitHub |

Sample preparation dominates contrast. Ethanol dehydration makes myelinated tracts bright where formalin alone leaves them faintly dark, and dehydration or paraffin shrinks mouse brain by 40 to 60 % in volume. Common artifacts are rings, phase fringes at edges, radiation bubbles with streaks, collapsed vessels and stitching seams.

### C.7 Electron microscopy

Volume EM resolves every neurite and synapse at 4 to 8 nm and has produced complete fly connectomes and cubic-millimetre volumes of mouse and human cortex, each 1 to 2 PB. It is the finest level of the corpus and the only source of dense instance labels, but nearly all of it is mouse and fly, and serial-section data are about 10:1 anisotropic.

**Table C10. Electron microscopy**

| Technique | Best voxel size | Sample extent | Species | Visible structures | Throughput | Public data |
| --- | --- | --- | --- | --- | --- | --- |
| Serial-section TEM ([FAFB](https://doi.org/10.1016/j.cell.2018.06.019), [piTEAM](https://doi.org/10.1038/s41467-020-18659-3)) | 4 x 4 x 40 nm | Whole fly brain; over 1 mm³ mouse cortex | Fly, mouse | Vesicles, synapses, all neurites | 600 megapixels per s on six microscopes | [FlyWire](https://doi.org/10.1038/s41586-024-07558-y); [MICrONS](https://doi.org/10.1038/s41586-025-08790-w) on BossDB (precomputed), CAVE |
| ATUM with multibeam SEM ([H01](https://doi.org/10.1126/science.adk4858), [mouse CA1](https://doi.org/10.1101/2025.04.04.647285)) | 4 x 4 x 30 to 35 nm | About 1 mm³ | Human, mouse | About 57,000 cells and 150 million synapses in H01 | 1.05 mm³ imaged in 326 days | H01 on Google Cloud; CA1 on webKnossos |
| [SBF-SEM](https://doi.org/10.1371/journal.pbio.0020329) | 7 to 27 nm lateral, about 50 nm sections | Hundreds of µm | Rat, mouse, fish, fly | Thin axons, synapses | About 5 x 10⁴ voxels per s (2004 estimate) | [EMPIAR](https://doi.org/10.1038/s43586-022-00131-9), various |
| [FIB-SEM](https://doi.org/10.7554/eLife.25916) | 4 to 8 nm isotropic | Up to about 250 µm cubes via hot-knife slabs | Fly, mouse, cells | Synapses, organelles | About 9,000 µm³ per day at 8 nm per machine | [Hemibrain](https://doi.org/10.7554/eLife.57443), [MANC](https://www.janelia.org/manc-connectome) in neuPrint; [OpenOrganelle](https://doi.org/10.1038/s41586-021-03992-4) (N5) |
| [GCIB-SEM](https://doi.org/10.1038/s41592-019-0641-2) | Below 10 nm isotropic | Thick-section stacks | Fly, mouse | As FIB-SEM | Projected about 1 mm³ per month | None identified |
| [Whole mouse brain EM](https://www.brain-connects.org/projects/um1-lichtman-em) (BRAIN CONNECTS) | Not stated | About 10 mm³ hippocampal formation first | Mouse | As other volume EM | Tens of petabytes expected | Not yet public |
| CLEM (MICrONS functional data, X-ray-guided EM) | Set by each modality | Up to about 1 mm³ | Mouse | Cell identity and function from light; morphology from EM | Set by the EM step | MICrONS functional NWB on DANDI 000402 |

Artifacts include missing or reimaged sections (12 of 7,062 in FAFB; about 10 % of montages reimaged in piTEAM), 28 % sectioning compression in H01 that changed the effective pixel size, slab seams that lose about 30 nm in FIB-SEM, milling streaks, folds and charging.

### C.8 Public datasets and formats

Most large anatomical datasets can be streamed as crops by pyramid level without full download, but they use at least six container formats, and the largest (DANDI 000108 at 376.7 TB, H01 at about 1.4 PB) are several hundred times the smallest. The DANDI sources that the plan uses, and the SELMA3D data it excludes, are in Data: sources, streaming and sampling; the table lists the other sources that fit a crop-streaming pretraining corpus.

**Table C11. Further streamable datasets**

| Dataset | Modality | Voxel size | Size | Format | License | Location |
| --- | --- | --- | --- | --- | --- | --- |
| [Human Organ Atlas](https://doi.org/10.1126/sciadv.adz2240) | HiP-CT, 56 organs, 307 datasets | 0.65 to 25 µm | 100 GB to 1 TB per dataset | JPEG2000; OME-Zarr for viewing | CC BY 4.0 (check per dataset) | ESRF portal |
| [7.7 µm whole brain](https://doi.org/10.64898/2026.01.27.702076) | HiP-CT with 3T MRI | 7.72 µm isotropic | 13.7 TiB | OME-Zarr, JPEG2000 | Not confirmed | BioImage Archive S-BIAD1939, EBRAINS |
| [Whole mouse brain micro-CT](https://doi.org/10.1002/advs.202416879) | Synchrotron phase contrast | 0.65 to 20.8 µm (six levels) | 6.6 TB | Neuroglancer precomputed | Not confirmed | EBRAINS |
| [ExA-SPIM data](https://doi.org/10.7554/eLife.91979) | Expanded light-sheet | 0.375 µm effective | Hundreds of TB per dataset | OME-Zarr | CC BY 4.0 (Pasteur set) | AWS aind-open-data, s3://haisslab |
| [BigBrain](https://doi.org/10.1126/science.1235381) | Silver-stained histology | 20 µm 3-D; 1 µm sections | One brain | Streamed via siibra | Not confirmed | EBRAINS |
| [DHARANI](https://registry.opendata.aws/dharani-brain-dataset/) | Fetal Nissl and H&E with MRI | 0.5 to 4 µm in-plane | Over 650,000 images | TIFF, NIfTI, deep-zoom | CC BY 4.0 | AWS Open Data |
| [Allen CCFv3](https://doi.org/10.1016/j.cell.2020.04.007) and STPT | Mouse two-photon tomography | 10 µm template; 0.35 µm in-plane raw | 1,675 brains averaged | Allen API | Allen terms | Allen Brain Map |
| [ABC Atlas](https://alleninstitute.github.io/abc_atlas_access/intro.html) | MERFISH, Xenium, MERSCOPE | Cell tables with CCF coordinates | About 10 million cells (Zhuang) | h5ad, CSV | Allen terms | AWS S3 |
| [MICrONS](https://allenswdb.github.io/anatomy/microns-em/em-volume-data.html) | ssTEM with functional imaging | 4 x 4 x 40 nm | About 1 mm³, over 2 PB | Precomputed, CAVE; NWB on DANDI 000402 | Not confirmed | BossDB |
| [H01](https://doi.org/10.1126/science.adk4858) | ATUM multibeam SEM, human | 4 x 4 x 33.9 nm | About 1.4 PB aligned | Neuroglancer, CAVE | Not confirmed | Google Cloud |
| [OpenOrganelle](https://registry.opendata.aws/janelia-cosem/) | FIB-SEM | 4 nm isotropic | Many cells and tissues | N5 moving to Zarr | CC BY 4.0 | AWS |
| [XNH](https://doi.org/10.1038/s41593-020-0704-9) | X-ray nanotomography | 30 to 120 nm | Teravoxels | BossDB, webKnossos | Not confirmed | BossDB, ESRF |
| [PRISM](https://doi.org/10.1101/2025.09.26.678648) | Expanded protein barcodes | About 35 x 35 x 80 nm | 10⁷ µm³ | Precomputed | Not confirmed | AWS e11bio-prism |

### C.9 Limitations of this review

Numbers come from primary papers, protocol papers, data portals and a few vendor documents opened on December 21, 2026; vendor and preprint figures are marked as such. The visibility thresholds for downsampled EM are estimates from resolution arithmetic and the XNH and synchrotron data, not a published study. The following could not be confirmed:

- The acquisition protocol of the DANDI 000243 brainstem MRI (its voxel sizes were read from the NGFF metadata for the plan), and the exact MegaSPIM voxel sizes behind DANDI 000108 (in the supplement of the platform paper).
- Contents of the LINC Gallery web page, which did not load, and whether gallery layers download without sign-in. The HiP-CT assets of DANDI 001278 were read directly from S3 for the plan.
- Hosting paths and formats for ExA-SPIM, VISoR, fMOST and STPT raw data beyond the bucket names given; SELMA3D voxel sizes and file formats.
- Licenses for several large datasets (H01, MICrONS, XNH, the 7.7 µm HiP-CT brain); the Human Organ Atlas text says CC BY 4.0 while its preprint is listed as CC BY-NC, so licenses should be checked per dataset.
- Expansion distortion magnitudes for LICONN, TREx, ExA-SPIM and 20ExM; the expansion factor of ExR.
- Primary specifications of Visium HD (taken from the Bioconductor OSTA book), CosMx and Xenium run times, and IMC resolution.
- A method named ConnectID: no primary source was found; related synaptic barcoding methods are described instead. Author lists for two Stereo-seq preprints (macaque hemisphere, human basal ganglia).
- Adult human whole-brain cellular-resolution histology from BICAN or the China Brain Project (2024 to 2026): no primary paper was found in this pass.
- Throughput of modern SBF-SEM systems (only the 2004 estimate was checked) and registration error for CLEM and X-ray-guided EM.

### C.10 References

**Magnetic resonance, optical imaging and histology**

- Boulant N, et al. 2024. In vivo imaging of the human brain with the Iseult 11.7-T MRI scanner. Nature Methods. [doi:10.1038/s41592-024-02472-7](https://doi.org/10.1038/s41592-024-02472-7)
- Lüsebrink F, et al. 2017. T1-weighted in vivo human whole brain MRI dataset with an ultrahigh isotropic resolution of 250 μm. Scientific Data 4:170032. [doi:10.1038/sdata.2017.32](https://doi.org/10.1038/sdata.2017.32)
- Glasser MF, et al. 2013. The minimal preprocessing pipelines for the Human Connectome Project. NeuroImage 80:105–124. [doi:10.1016/j.neuroimage.2013.04.127](https://doi.org/10.1016/j.neuroimage.2013.04.127)
- Trampel R, et al. 2019. In-vivo magnetic resonance imaging (MRI) of laminae in the human cortex. NeuroImage 197:707–715. [doi:10.1016/j.neuroimage.2017.09.037](https://doi.org/10.1016/j.neuroimage.2017.09.037)
- Weiskopf N, et al. 2021. Quantitative magnetic resonance imaging of brain anatomy and in vivo histology. Nature Reviews Physics 3:570–588. [doi:10.1038/s42254-021-00326-1](https://doi.org/10.1038/s42254-021-00326-1)
- Balasubramanian M, et al. 2022. In vivo R2 and R2′ transverse relaxation rates across human cortex using 7T line scans at 250 μm resolution. Magnetic Resonance Imaging 90:44–52. [doi:10.1016/j.mri.2022.04.001](https://doi.org/10.1016/j.mri.2022.04.001)
- Edlow BL, et al. 2019. 7 Tesla MRI of the ex vivo human brain at 100 micron resolution. Scientific Data 6:244. [doi:10.1038/s41597-019-0254-8](https://doi.org/10.1038/s41597-019-0254-8)
- Roebroeck A, et al. 2019. Ex vivo diffusion MRI of the human brain: technical challenges and recent advances. NMR in Biomedicine 32:e3941. [doi:10.1002/nbm.3941](https://doi.org/10.1002/nbm.3941)
- Chourrout M, et al. 2026. Hierarchical X-ray microscopy and mesoscopic diffusion MRI in the same brain reveal the human connectome across scales. bioRxiv. [doi:10.64898/2026.04.02.716198](https://doi.org/10.64898/2026.04.02.716198)
- Ramos-Llordén G, et al. 2025. Ultra-high gradient connectomics and microstructure MRI scanner for imaging of human brain circuits across scales. Nature Biomedical Engineering 10:309–324. [doi:10.1038/s41551-025-01457-x](https://doi.org/10.1038/s41551-025-01457-x)
- Calabrese E, et al. 2015. Postmortem diffusion MRI of the human brainstem and thalamus for deep brain stimulator electrode localization. Human Brain Mapping 36:3167–3178. [doi:10.1002/hbm.22836](https://doi.org/10.1002/hbm.22836)
- Hanalioglu S, et al. 2024. Ultrahigh-resolution 7-Tesla anatomic MRI and DTI of ex vivo formalin-fixed human brainstem-cerebellum complex. Frontiers in Human Neuroscience 18:1484431. [doi:10.3389/fnhum.2024.1484431](https://doi.org/10.3389/fnhum.2024.1484431)
- Johnson GA, et al. 2023. Merged magnetic resonance and light sheet microscopy of the whole mouse brain. PNAS 120:e2218617120. [doi:10.1073/pnas.2218617120](https://doi.org/10.1073/pnas.2218617120)
- Howard AFD, et al. 2023. An open resource combining multi-contrast MRI and microscopy in the macaque brain. Nature Communications 14:4320. [doi:10.1038/s41467-023-39916-1](https://doi.org/10.1038/s41467-023-39916-1)
- Richardson DS, et al. 2021. Tissue clearing. Nature Reviews Methods Primers 1:84. [doi:10.1038/s43586-021-00080-9](https://doi.org/10.1038/s43586-021-00080-9)
- Chung K, et al. 2013. Structural and molecular interrogation of intact biological systems. Nature 497:332–337. [doi:10.1038/nature12107](https://doi.org/10.1038/nature12107)
- Park YG, et al. 2019. Protection of tissue physicochemical properties using polyfunctional crosslinkers. Nature Biotechnology 37:73–83. [doi:10.1038/nbt.4281](https://doi.org/10.1038/nbt.4281)
- Renier N, et al. 2016. Mapping of brain activity by automated volume analysis of immediate early genes. Cell 165:1789–1802. [doi:10.1016/j.cell.2016.05.007](https://doi.org/10.1016/j.cell.2016.05.007)
- Cai R, et al. 2019. Panoptic imaging of transparent mice reveals whole-body neuronal projections and skull-meninges connections. Nature Neuroscience 22:317–327. [doi:10.1038/s41593-018-0301-3](https://doi.org/10.1038/s41593-018-0301-3)
- Susaki EA, et al. 2014. Whole-brain imaging with single-cell resolution using chemical cocktails and computational analysis. Cell 157:726–739. [doi:10.1016/j.cell.2014.03.042](https://doi.org/10.1016/j.cell.2014.03.042)
- Zhao S, et al. 2020. Cellular and molecular probing of intact human organs. Cell 180:796–812. [doi:10.1016/j.cell.2020.01.030](https://doi.org/10.1016/j.cell.2020.01.030)
- Ku T, et al. 2020. Elasticizing tissues for reversible shape transformation and accelerated molecular labeling. Nature Methods 17:609–613. [doi:10.1038/s41592-020-0823-y](https://doi.org/10.1038/s41592-020-0823-y)
- Park J, et al. 2024. Integrated platform for multiscale molecular imaging and phenotyping of the human brain. Science 384:eadh9979. [doi:10.1126/science.adh9979](https://doi.org/10.1126/science.adh9979)
- Vladimirov N, et al. 2024. Benchtop mesoSPIM: a next-generation open-source light-sheet microscope for cleared samples. Nature Communications 15:2679. [doi:10.1038/s41467-024-46770-2](https://doi.org/10.1038/s41467-024-46770-2)
- Chakraborty T, et al. 2019. Light-sheet microscopy of cleared tissues with isotropic, subcellular resolution. Nature Methods 16:1109–1113. [doi:10.1038/s41592-019-0615-4](https://doi.org/10.1038/s41592-019-0615-4)
- Migliori B, et al. 2018. Light sheet theta microscopy for rapid high-resolution imaging of large biological samples. BMC Biology 16:57. [doi:10.1186/s12915-018-0521-8](https://doi.org/10.1186/s12915-018-0521-8)
- Glaser A, Chandrashekar J, et al. 2025. Expansion-assisted selective plane illumination microscopy for nanoscale imaging of centimeter-scale tissues. eLife 12:RP91979. [doi:10.7554/eLife.91979](https://doi.org/10.7554/eLife.91979)
- SELMA3D organizers. 2025. SELMA3D challenge: self-supervised learning for 3D light-sheet microscopy image segmentation. arXiv:2501.03880. [link](https://arxiv.org/abs/2501.03880)
- Xu F, et al. 2021. High-throughput mapping of a whole rhesus monkey brain at micrometer resolution. Nature Biotechnology. [doi:10.1038/s41587-021-00986-5](https://doi.org/10.1038/s41587-021-00986-5)
- Wei Z, et al. 2022. Elimination of stripe artifacts in light sheet fluorescence microscopy using an attention-based residual neural network. Biomedical Optics Express. [doi:10.1364/BOE.448838](https://doi.org/10.1364/BOE.448838)
- Ragan T, et al. 2012. Serial two-photon tomography for automated ex vivo mouse brain imaging. Nature Methods 9:255–258. [doi:10.1038/nmeth.1854](https://doi.org/10.1038/nmeth.1854)
- Oh SW, et al. 2014. A mesoscale connectome of the mouse brain. Nature 508:207–214. [doi:10.1038/nature13186](https://doi.org/10.1038/nature13186)
- Wang Q, et al. 2020. The Allen Mouse Brain Common Coordinate Framework: a 3D reference atlas. Cell 181:936–953. [doi:10.1016/j.cell.2020.04.007](https://doi.org/10.1016/j.cell.2020.04.007)
- Gong H, et al. 2016. High-throughput dual-colour precision imaging for brain-wide connectome with cytoarchitectonic landmarks at the cellular level. Nature Communications 7:12142. [doi:10.1038/ncomms12142](https://doi.org/10.1038/ncomms12142)
- Axer M, et al. 2011. High-resolution fiber tract reconstruction in the human brain by means of three-dimensional polarized light imaging. Frontiers in Neuroinformatics 5:34. [doi:10.3389/fninf.2011.00034](https://doi.org/10.3389/fninf.2011.00034)
- Chang S, et al. 2023. Multi-scale label-free human brain imaging with integrated serial sectioning polarization sensitive optical coherence tomography and two-photon microscopy. Advanced Science 10:e2303381. [doi:10.1002/advs.202303381](https://doi.org/10.1002/advs.202303381)
- Liu CJ, et al. 2025. Three-dimensional fiber orientation mapping of ex vivo human brain at micrometer resolution. npj Imaging 3:13. [doi:10.1038/s44303-025-00074-2](https://doi.org/10.1038/s44303-025-00074-2)
- Cheng S, et al. 2025. Enhanced multiscale human brain imaging by semi-supervised digital staining and serial sectioning optical coherence tomography. Light: Science & Applications 14:57. [doi:10.1038/s41377-024-01658-0](https://doi.org/10.1038/s41377-024-01658-0)
- Amunts K, et al. 2013. BigBrain: an ultrahigh-resolution 3D human brain model. Science 340:1472–1475. [doi:10.1126/science.1235381](https://doi.org/10.1126/science.1235381)
- Amunts K, et al. 2020. Julich-Brain: a 3D probabilistic atlas of the human brain’s cytoarchitecture. Science 369:988–992. [doi:10.1126/science.abb4588](https://doi.org/10.1126/science.abb4588)
- Schiffer C, et al. 2025. CytoNet: a foundation model for the human cerebral cortex. arXiv:2511.01870. [link](https://arxiv.org/abs/2511.01870)
- EBRAINS. From a probabilistic brain map to individual cell bodies in the BigBrain. [link](https://ebrains.eu/impact/ebrains-in-use/explorations/explore-cellular-architecture)
- Ding SL, et al. 2016. Comprehensive cellular-resolution atlas of the adult human brain. Journal of Comparative Neurology 524:3127–3481. [doi:10.1002/cne.24080](https://doi.org/10.1002/cne.24080)
- Verma R, et al. 2025. DHARANI: a 3D developing human-brain atlas resource to advance neuroscience internationally. Journal of Comparative Neurology 533:e70006. [doi:10.1002/cne.70006](https://doi.org/10.1002/cne.70006)
- Registry of Open Data on AWS. DHARANI Developing Human-Brain Atlas. [link](https://registry.opendata.aws/dharani-brain-dataset/)
- Kenney M, Ropelewski AJ, et al. 2024. The Brain Image Library: a community-contributed microscopy resource for neuroscientists. bioRxiv. [doi:10.1101/2023.12.22.573024](https://doi.org/10.1101/2023.12.22.573024)
- DANDI Archive. Dandiset 000108: Light sheet imaging of the human brain. [link](https://dandiarchive.org/dandiset/000108)
- DANDI Archive. Dandiset 000243: MRI of human ex vivo brainstem. [link](https://dandiarchive.org/dandiset/000243)
- DANDI Archive. Dandiset 001278: NIH BRAIN CONNECTS LINC UM1 Human Data. [link](https://dandiarchive.org/dandiset/001278)
- DANDI Archive. Dandiset 001372: NIH BRAIN CONNECTS LINC UM1 Macaque Data. [doi:10.48324/dandi.001372/0.261124.1639](https://doi.org/10.48324/dandi.001372/0.261124.1639)
- OpenNeuro ds002179 (Edlow et al. 100 µm ex vivo brain). [doi:10.18112/openneuro.ds002179.v1.1.0](https://doi.org/10.18112/openneuro.ds002179.v1.1.0)
- OpenNeuro ds006181 (Connectome 2.0 axon diameter data), as cited by Ramos-Llordén et al. 2025.

**Expansion and electron microscopy**

- Chen F et al. 2015. Expansion microscopy. Science 347:543-548. [doi:10.1126/science.1260088](https://doi.org/10.1126/science.1260088)
- Tillberg PW et al. 2016. Protein-retention expansion microscopy of cells and tissues labeled using standard fluorescent proteins and antibodies. Nat Biotechnol. [doi:10.1038/nbt.3625](https://doi.org/10.1038/nbt.3625)
- Chang JB et al. 2017. Iterative expansion microscopy. Nat Methods. [doi:10.1038/nmeth.4261](https://doi.org/10.1038/nmeth.4261)
- Truckenbrodt S et al. 2018. X10 expansion microscopy enables 25-nm resolution on conventional microscopes. EMBO Rep 19:e45836. [doi:10.15252/embr.201845836](https://doi.org/10.15252/embr.201845836)
- Damstra HGJ et al. 2022. Visualizing cellular and tissue ultrastructure using Ten-fold Robust Expansion Microscopy (TREx). eLife 11:e73775. [doi:10.7554/eLife.73775](https://doi.org/10.7554/eLife.73775)
- Mitchell-Wang et al. 2024. Single-shot 20-fold expansion microscopy. Nat Methods. [doi:10.1038/s41592-024-02454-9](https://doi.org/10.1038/s41592-024-02454-9)
- Sarkar D et al. 2022. Revealing nanostructures in brain tissue via protein decrowding by iterative expansion microscopy. Nat Biomed Eng. [doi:10.1038/s41551-022-00912-3](https://doi.org/10.1038/s41551-022-00912-3)
- M’Saad O, Bewersdorf J. 2020. Light microscopy of proteins in their ultrastructural context. Nat Commun 11:3850. [doi:10.1038/s41467-020-17523-8](https://doi.org/10.1038/s41467-020-17523-8)
- M’Saad O et al. 2025. All-optical visualization of specific molecules in the ultrastructural context of brain tissue. Nat Biotechnol. [doi:10.1038/s41587-025-02905-4](https://doi.org/10.1038/s41587-025-02905-4)
- M’Saad O et al. 2022. All-optical visualization of specific molecules in the ultrastructural context of brain tissue (preprint v2). bioRxiv. [doi:10.1101/2022.04.04.486901](https://doi.org/10.1101/2022.04.04.486901)
- Shin TW et al. 2025. Dense, continuous membrane labeling and expansion microscopy visualization of ultrastructure in tissues. Nat Commun 16:1579. [doi:10.1038/s41467-025-56641-z](https://doi.org/10.1038/s41467-025-56641-z)
- Gambarotto D et al. 2019. Imaging cellular ultrastructures using expansion microscopy (U-ExM). Nat Methods 16:71-74. [doi:10.1038/s41592-018-0238-1](https://doi.org/10.1038/s41592-018-0238-1)
- Shaib AH et al. 2024. One-step nanoscale expansion microscopy reveals individual protein shapes. Nat Biotechnol. [doi:10.1038/s41587-024-02431-9](https://doi.org/10.1038/s41587-024-02431-9)
- Shaib AH et al. 2026. ONE microscopy. Nat Protoc. [doi:10.1038/s41596-026-01399-x](https://doi.org/10.1038/s41596-026-01399-x)
- Klimas A et al. 2023. Magnify is a universal molecular anchoring strategy for expansion microscopy. Nat Biotechnol. [doi:10.1038/s41587-022-01546-1](https://doi.org/10.1038/s41587-022-01546-1)
- Tavakoli MR et al. 2025. Light-microscopy-based connectomic reconstruction of mammalian brain tissue. Nature 642:398-410. [doi:10.1038/s41586-025-08985-1](https://doi.org/10.1038/s41586-025-08985-1)
- Park et al. 2025. Combinatorial protein barcodes enable self-correcting neuron tracing with nanoscale molecular context (PRISM). bioRxiv. [doi:10.1101/2025.09.26.678648](https://doi.org/10.1101/2025.09.26.678648)
- Gao R et al. 2019. Cortical column and whole-brain imaging with molecular contrast and nanoscale resolution. Science 363:eaau8302. [doi:10.1126/science.aau8302](https://doi.org/10.1126/science.aau8302)
- Lillvis JL et al. 2022. Rapid reconstruction of neural circuits using tissue expansion and light sheet microscopy. eLife 11:e81248. [doi:10.7554/eLife.81248](https://doi.org/10.7554/eLife.81248)
- Institut Pasteur. Interhemispheric Cortex Connectivity Microscopy Dataset. Registry of Open Data on AWS. [link](https://registry.opendata.aws/interhemispheric-cortex-connectivity/)
- Alon S et al. 2021. Expansion sequencing: spatially precise in situ transcriptomics in intact biological systems. Science 371:eaax2656. [doi:10.1126/science.aax2656](https://doi.org/10.1126/science.aax2656)
- Labade et al. 2025. Expansion in situ genome sequencing links nuclear abnormalities to aberrant chromatin regulation. Science. [doi:10.1126/science.adt2781](https://doi.org/10.1126/science.adt2781)
- Yu CJ et al. 2020. Expansion microscopy of C. elegans. eLife 9:e46249. [doi:10.7554/eLife.46249](https://doi.org/10.7554/eLife.46249)
- Liu et al. 2026. Network fixation expansion microscopy. bioRxiv. [doi:10.64898/2026.10.07.756227](https://doi.org/10.64898/2026.10.07.756227)
- Zheng Z et al. 2018. A complete electron microscopy volume of the brain of adult Drosophila melanogaster. Cell 174:730-743. [doi:10.1016/j.cell.2018.06.019](https://doi.org/10.1016/j.cell.2018.06.019)
- Yin W et al. 2020. A petascale automated imaging pipeline for mapping neuronal circuits with high-throughput transmission electron microscopy. Nat Commun 11:4949. [doi:10.1038/s41467-020-18659-3](https://doi.org/10.1038/s41467-020-18659-3)
- MICrONS Consortium. 2025. Functional connectomics spanning multiple areas of mouse visual cortex. Nature. [doi:10.1038/s41586-025-08790-w](https://doi.org/10.1038/s41586-025-08790-w)
- Phelps JS et al. 2021. Reconstruction of motor control circuits in adult Drosophila using automated transmission electron microscopy. Cell 184:759-774. [doi:10.1016/j.cell.2020.12.013](https://doi.org/10.1016/j.cell.2020.12.013)
- Dorkenwald S et al. 2024. Neuronal wiring diagram of an adult brain. Nature 634:124-138. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
- Allen Institute. MICrONS EM imagery and segmentation (documentation). [link](https://allenswdb.github.io/anatomy/microns-em/em-volume-data.html)
- Hayworth KJ et al. 2014. Imaging ATUM ultrathin section libraries with WaferMapper: a multi-scale approach to EM reconstruction of neural circuits. Front Neural Circuits 8:68. [doi:10.3389/fncir.2014.00068](https://doi.org/10.3389/fncir.2014.00068)
- Eberle AL et al. 2015. High-resolution, high-throughput imaging with a multibeam scanning electron microscope. J Microsc 259:114-120. [doi:10.1111/jmi.12224](https://doi.org/10.1111/jmi.12224)
- Shapson-Coe A et al. 2024. A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution. Science 384:eadk4858. [doi:10.1126/science.adk4858](https://doi.org/10.1126/science.adk4858)
- Corteze M et al. 2025. Large-scale 3D EM connectomics dataset of mouse hippocampal area CA1. bioRxiv. [doi:10.1101/2025.04.04.647285](https://doi.org/10.1101/2025.04.04.647285)
- Kasthuri N et al. 2015. Saturated reconstruction of a volume of neocortex. Cell 162:648-661. [doi:10.1016/j.cell.2015.06.054](https://doi.org/10.1016/j.cell.2015.06.054)
- Denk W, Horstmann H. 2004. Serial block-face scanning electron microscopy to reconstruct three-dimensional tissue nanostructure. PLoS Biol 2:e329. [doi:10.1371/journal.pbio.0020329](https://doi.org/10.1371/journal.pbio.0020329)
- Peddie CJ et al. 2022. Volume electron microscopy. Nat Rev Methods Primers 2:51. [doi:10.1038/s43586-022-00131-9](https://doi.org/10.1038/s43586-022-00131-9)
- Mikula S, Denk W. 2015. High-resolution whole-brain staining for electron microscopic circuit reconstruction. Nat Methods 12:541-546. [doi:10.1038/nmeth.3361](https://doi.org/10.1038/nmeth.3361)
- Xu CS et al. 2017. Enhanced FIB-SEM systems for large-volume 3D imaging. eLife 6:e25916. [doi:10.7554/eLife.25916](https://doi.org/10.7554/eLife.25916)
- Xu CS et al. 2021. An open-access volume electron microscopy atlas of whole cells and tissues. Nature 599:147-151. [doi:10.1038/s41586-021-03992-4](https://doi.org/10.1038/s41586-021-03992-4)
- Scheffer LK et al. 2020. A connectome and analysis of the adult Drosophila central brain. eLife 9:e57443. [doi:10.7554/eLife.57443](https://doi.org/10.7554/eLife.57443)
- Takemura S et al. 2024. A connectome of the male Drosophila ventral nerve cord. bioRxiv. [doi:10.1101/2023.06.05.543757](https://doi.org/10.1101/2023.06.05.543757)
- Janelia Research Campus. MANC connectome data access page. [link](https://www.janelia.org/manc-connectome)
- Registry of Open Data on AWS. Cell Organelle Segmentation in Electron Microscopy (COSEM). [link](https://registry.opendata.aws/janelia-cosem/)
- Janelia CellMap. Cloud storage conventions. [link](https://janelia-cellmap.github.io/cellmap-schemas/cellmap-conventions/s3-overview)
- Hayworth KJ et al. 2020. Gas cluster ion beam SEM for imaging of large tissue samples with 10 nm isotropic resolution. Nat Methods 17:68-71. [doi:10.1038/s41592-019-0641-2](https://doi.org/10.1038/s41592-019-0641-2)
- Hayworth KJ et al. 2019. Gas cluster ion beam SEM (preprint). bioRxiv. [doi:10.1101/563239](https://doi.org/10.1101/563239)
- BRAIN CONNECTS. UM1 Lichtman EM project page (award 1UM1NS132250). [link](https://www.brain-connects.org/projects/um1-lichtman-em)
- Zanichelli N et al. 2025. State of Brain Emulation Report 2025. arXiv:2510.15745. [link](https://arxiv.org/abs/2510.15745)
- Bosch C et al. 2022. Functional and multiscale 3D structural investigation of brain tissue through correlative in vivo physiology, synchrotron microtomography and volume electron microscopy. Nat Commun 13:2923. [doi:10.1038/s41467-022-30199-6](https://doi.org/10.1038/s41467-022-30199-6)
- Kuan AT et al. 2020. Dense neuronal reconstruction through X-ray holographic nano-tomography. Nat Neurosci 23:1637-1643. [doi:10.1038/s41593-020-0704-9](https://doi.org/10.1038/s41593-020-0704-9)

**Molecular spatial methods**

- Moses L et al. 2022. Museum of spatial transcriptomics. Nature Methods. [doi:10.1038/s41592-022-01409-2](https://doi.org/10.1038/s41592-022-01409-2)
- Chen KH et al. 2015. Spatially resolved, highly multiplexed RNA profiling in single cells. Science. [doi:10.1126/science.aaa6090](https://doi.org/10.1126/science.aaa6090)
- Zhang M et al. 2021. Spatially resolved cell atlas of the mouse primary motor cortex by MERFISH. Nature. [doi:10.1038/s41586-021-03705-x](https://doi.org/10.1038/s41586-021-03705-x)
- Zhang M et al. 2023. Molecularly defined and spatially resolved cell atlas of the whole mouse brain. Nature. [doi:10.1038/s41586-023-06808-9](https://doi.org/10.1038/s41586-023-06808-9)
- Yao Z et al. 2023. A high-resolution transcriptomic and spatial atlas of cell types in the whole mouse brain. Nature. [doi:10.1038/s41586-023-06812-z](https://doi.org/10.1038/s41586-023-06812-z)
- Fang R et al. 2022. Conservation and divergence of cortical cell organization in human and mouse revealed by MERFISH. Science. [doi:10.1126/science.abm1741](https://doi.org/10.1126/science.abm1741)
- Fang R et al. 2024. Three-dimensional single-cell transcriptome imaging of thick tissues. eLife. [doi:10.7554/eLife.90029](https://doi.org/10.7554/eLife.90029)
- Qian X et al. 2025. Spatial transcriptomics reveals human cortical layer and area specification. Nature. [doi:10.1038/s41586-025-09010-1](https://doi.org/10.1038/s41586-025-09010-1)
- Gabitto MI et al. 2024. Integrated multimodal cell atlas of Alzheimer’s disease. Nature Neuroscience. [doi:10.1038/s41593-024-01774-5](https://doi.org/10.1038/s41593-024-01774-5)
- Eng CL et al. 2019. Transcriptome-scale super-resolved imaging in tissues by RNA seqFISH+. Nature. [doi:10.1038/s41586-019-1049-y](https://doi.org/10.1038/s41586-019-1049-y)
- Codeluppi S et al. 2018. Spatial organization of the somatosensory cortex revealed by osmFISH. Nature Methods. [doi:10.1038/s41592-018-0175-z](https://doi.org/10.1038/s41592-018-0175-z)
- Wang X et al. 2018. Three-dimensional intact-tissue sequencing of single-cell transcriptional states. Science. [doi:10.1126/science.aat5691](https://doi.org/10.1126/science.aat5691)
- Shi H et al. 2023. Spatial atlas of the mouse central nervous system at molecular resolution. Nature. [doi:10.1038/s41586-023-06569-5](https://doi.org/10.1038/s41586-023-06569-5)
- Sui X et al. 2025. Scalable spatial single-cell transcriptomics and translatomics in 3D thick tissue blocks. Nature Methods. [doi:10.1038/s41592-025-02867-0](https://doi.org/10.1038/s41592-025-02867-0)
- Wang Y et al. 2021. EASI-FISH for thick tissue defines lateral hypothalamus spatio-molecular organization. Cell. [doi:10.1016/j.cell.2021.11.024](https://doi.org/10.1016/j.cell.2021.11.024)
- Janesick A et al. 2023. High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis. Nature Communications. [doi:10.1038/s41467-023-43458-x](https://doi.org/10.1038/s41467-023-43458-x)
- 10x Genomics. 2025. Xenium In Situ cell segmentation technical note CG000750 Rev B. [link](https://cdn.10xgenomics.com/image/upload/v1754601291/support-documents/CG000750_XeniumInSitu_CellSegmentation_TechNote_RevB.pdf)
- He S et al. 2022. High-plex imaging of RNA and proteins at subcellular resolution in fixed tissue by spatial molecular imaging. Nature Biotechnology. [doi:10.1038/s41587-022-01483-z](https://doi.org/10.1038/s41587-022-01483-z)
- Bruker Spatial Biology. 2025. CosMx Human Whole Transcriptome product bulletin. [link](https://www.brukerspatialbiology.com/wp-content/uploads/2025/04/CosMx_Human_Whole_Transcriptome_Product_Bulletin.pdf)
- Vizgen. 2023. MERSCOPE platform grant application resource, Rev B. [link](https://vizgen.com/wp-content/uploads/2023/01/90000111_MERSCOPE-Platform-Grant-Application-Resource_Rev-B.pdf)
- Maynard KR et al. 2021. Transcriptome-scale spatial gene expression in the human dorsolateral prefrontal cortex. Nature Neuroscience. [doi:10.1038/s41593-020-00787-0](https://doi.org/10.1038/s41593-020-00787-0)
- Oliveira MF et al. 2025. High-definition spatial transcriptomic profiling of immune cell populations in colorectal cancer. Nature Genetics. [doi:10.1038/s41588-025-02193-3](https://doi.org/10.1038/s41588-025-02193-3)
- Bioconductor OSTA book. Orchestrating Spatial Transcriptomics Analysis: sequencing-based platforms, introduction. [link](https://bioconductor.org/books/release/OSTA/pages/seq-introduction.html)
- Stickels RR et al. 2021. Highly sensitive spatial transcriptomics at near-cellular resolution with Slide-seqV2. Nature Biotechnology. [doi:10.1038/s41587-020-0739-1](https://doi.org/10.1038/s41587-020-0739-1)
- Chen A et al. 2022. Spatiotemporal transcriptomic atlas of mouse organogenesis using DNA nanoball-patterned arrays. Cell. [doi:10.1016/j.cell.2022.04.003](https://doi.org/10.1016/j.cell.2022.04.003)
- Chen A et al. 2023. Single-cell spatial transcriptome reveals cell-type organization in the macaque cortex. Cell. [doi:10.1016/j.cell.2023.06.009](https://doi.org/10.1016/j.cell.2023.06.009)
- Authors not confirmed. 2022. Global spatial transcriptome of macaque brain at single-cell resolution. bioRxiv. [doi:10.1101/2022.03.23.485448](https://doi.org/10.1101/2022.03.23.485448)
- Lei Y et al. 2025. Single-cell spatial transcriptome atlas and whole-brain connectivity of the macaque claustrum. Cell. [doi:10.1016/j.cell.2025.02.037](https://doi.org/10.1016/j.cell.2025.02.037)
- Authors not confirmed. 2025. Multiscale spatial transcriptomic atlas of human basal ganglia cell-type and cellular community organization. bioRxiv. [doi:10.64898/2025.12.02.691876](https://doi.org/10.64898/2025.12.02.691876)
- Schott M et al. 2024. Open-ST: high-resolution spatial transcriptomics in 3D. Cell. [doi:10.1016/j.cell.2024.05.055](https://doi.org/10.1016/j.cell.2024.05.055)
- Ke R et al. 2013. In situ sequencing for RNA analysis in preserved tissue and cells. Nature Methods. [doi:10.1038/nmeth.2563](https://doi.org/10.1038/nmeth.2563)
- Kebschull JM et al. 2016. High-throughput mapping of single-neuron projections by sequencing of barcoded RNA. Neuron. [doi:10.1016/j.neuron.2016.07.036](https://doi.org/10.1016/j.neuron.2016.07.036)
- Huang L et al. 2020. BRICseq bridges brain-wide interregional connectivity to neural activity and gene expression in single animals. Cell. [doi:10.1016/j.cell.2020.05.029](https://doi.org/10.1016/j.cell.2020.05.029)
- Chen X et al. 2019. High-throughput mapping of long-range neuronal projection using in situ sequencing. Cell. [doi:10.1016/j.cell.2019.09.023](https://doi.org/10.1016/j.cell.2019.09.023)
- Sun YC et al. 2021. Integrating barcoded neuroanatomy with spatial transcriptional profiling enables identification of gene correlates of projections. Nature Neuroscience. [doi:10.1038/s41593-021-00842-4](https://doi.org/10.1038/s41593-021-00842-4)
- Chen X et al. 2024. Whole-cortex in situ sequencing reveals input-dependent area identity. Nature. [doi:10.1038/s41586-024-07221-6](https://doi.org/10.1038/s41586-024-07221-6)
- Zhang A et al. 2024. Rabies virus-based barcoded neuroanatomy resolved by single-cell RNA and in situ sequencing. eLife. [doi:10.7554/eLife.87866](https://doi.org/10.7554/eLife.87866)
- Authors not confirmed (lead contact Zhao B). 2025. Connectome-seq: high-throughput mapping of neuronal connectivity at single-synapse resolution via barcode sequencing. bioRxiv. [doi:10.1101/2025.02.13.638129](https://doi.org/10.1101/2025.02.13.638129)
- Livet J et al. 2007. Transgenic strategies for combinatorial expression of fluorescent proteins in the nervous system. Nature. [doi:10.1038/nature06293](https://doi.org/10.1038/nature06293)
- Sakaguchi R et al. 2018. Bright multicolor labeling of neuronal circuits with fluorescent proteins and chemical tags. eLife. [doi:10.7554/eLife.40350](https://doi.org/10.7554/eLife.40350)
- Veling MW et al. 2019. Identification of neuronal lineages in the Drosophila peripheral nervous system with a “digital” multi-spectral lineage tracing system. Cell Reports. [doi:10.1016/j.celrep.2019.10.124](https://doi.org/10.1016/j.celrep.2019.10.124)
- Goltsev Y et al. 2018. Deep profiling of mouse splenic architecture with CODEX multiplexed imaging. Cell. [doi:10.1016/j.cell.2018.07.010](https://doi.org/10.1016/j.cell.2018.07.010)
- Giesen C et al. 2014. Highly multiplexed imaging of tumor tissues with subcellular resolution by mass cytometry. Nature Methods. [doi:10.1038/nmeth.2869](https://doi.org/10.1038/nmeth.2869)
- Keren L et al. 2019. MIBI-TOF: a multiplexed imaging platform relates cellular phenotypes and tissue structure. Science Advances. [doi:10.1126/sciadv.aax5851](https://doi.org/10.1126/sciadv.aax5851)
- Lin JR et al. 2018. Highly multiplexed immunofluorescence imaging of human tissues and tumors using t-CyCIF and conventional optical microscopes. eLife. [doi:10.7554/eLife.31657](https://doi.org/10.7554/eLife.31657)
- Radtke AJ et al. 2022. IBEX: an iterative immunolabeling and chemical bleaching method for high-content imaging of diverse tissues. Nature Protocols. [doi:10.1038/s41596-021-00644-9](https://doi.org/10.1038/s41596-021-00644-9)
- Murray E et al. 2015. Simple, scalable proteomic imaging for high-dimensional profiling of intact systems. Cell. [doi:10.1016/j.cell.2015.11.025](https://doi.org/10.1016/j.cell.2015.11.025)
- Yun DH et al. 2025. Uniform volumetric single-cell processing for organ-scale molecular phenotyping. Nature Biotechnology. [doi:10.1038/s41587-024-02533-4](https://doi.org/10.1038/s41587-024-02533-4)
- Yun DH et al. 2019. Ultrafast immunostaining of organ-scale tissues for scalable proteomic phenotyping (eFLASH). bioRxiv. [doi:10.1101/660373](https://doi.org/10.1101/660373)
- Kanatani S et al. 2024. Whole-brain spatial transcriptional analysis at cellular resolution. Science. [doi:10.1126/science.adn9947](https://doi.org/10.1126/science.adn9947)
- Petukhov V et al. 2022. Cell segmentation in imaging-based spatial transcriptomics. Nature Biotechnology. [doi:10.1038/s41587-021-01044-w](https://doi.org/10.1038/s41587-021-01044-w)
- Jones DC et al. 2025. Cell simulation as cell segmentation. Nature Methods. [doi:10.1038/s41592-025-02697-0](https://doi.org/10.1038/s41592-025-02697-0)
- Marconato L et al. 2024. SpatialData: an open and universal data framework for spatial omics. Nature Methods. [doi:10.1038/s41592-024-02212-x](https://doi.org/10.1038/s41592-024-02212-x)
- Xu Z et al. 2024. STOmicsDB: a comprehensive database for spatial transcriptomics data sharing, analysis and visualization. Nucleic Acids Research. [doi:10.1093/nar/gkad933](https://doi.org/10.1093/nar/gkad933)
- Allen Institute. Allen Brain Cell Atlas data access documentation. [link](https://alleninstitute.github.io/abc_atlas_access/intro.html)
- Allen Institute. MERFISH whole mouse brain spatial transcriptomics (Zhuang) tutorial, ABC Atlas. [link](https://alleninstitute.github.io/abc_atlas_access/notebooks/zhuang_merfish_tutorial.html)
- Chan Zuckerberg Initiative. Accessing spatial data in CELLxGENE Census. [link](https://chanzuckerberg.github.io/cellxgene-census/notebooks/api_demo/census_spatial.html)
- Brain Image Library. A molecularly defined and spatially resolved cell atlas of the mouse primary motor cortex (MERFISH dataset). [link](https://doi.brainimagelibrary.org/doi/10.35077/g.21)

**X-ray imaging**

- Walsh CL et al. 2021. Imaging intact human organs with local resolution of cellular structures using hierarchical phase-contrast tomography. Nature Methods. [doi:10.1038/s41592-021-01317-x](https://doi.org/10.1038/s41592-021-01317-x)
- Brunet J et al. 2023. Preparation of large biological samples for high-resolution, hierarchical, synchrotron phase-contrast tomography with multimodal imaging compatibility. Nature Protocols. [doi:10.1038/s41596-023-00804-z](https://doi.org/10.1038/s41596-023-00804-z)
- Walsh CL et al. 2025. The Human Organ Atlas. Science Advances. [doi:10.1126/sciadv.adz2240](https://doi.org/10.1126/sciadv.adz2240)
- Dejea H et al. 2026. Evolution of hierarchical phase-contrast tomography on the European Synchrotron beamlines BM05 and BM18: a whole adult human brain imaging case study. Journal of Synchrotron Radiation. [doi:10.1107/S1600577526005503](https://doi.org/10.1107/S1600577526005503)
- Chourrout M et al. 2026. The Extremely Brilliant Brain: an isotropic microscale human brain dataset. bioRxiv. [doi:10.64898/2026.01.27.702076](https://doi.org/10.64898/2026.01.27.702076)
- LINC project. HiP-CT data documentation. [link](https://docs.lincbrain.org/data/hipct/)
- ESRF. BM18 beamline overview. [link](https://www.esrf.fr/home/UsersAndScience/Experiments/BM18/over.html)
- Yagis E et al. 2024. Deep learning for 3D vascular segmentation in hierarchical phase contrast tomography: a case study on kidney. Scientific Reports. [doi:10.1038/s41598-024-77582-5](https://doi.org/10.1038/s41598-024-77582-5)
- Jain Y et al. 2024. Vasculature segmentation in 3D hierarchical phase-contrast tomography images of human kidneys. bioRxiv. [doi:10.1101/2024.08.25.609595](https://doi.org/10.1101/2024.08.25.609595)
- Dyer EL et al. 2017. Quantifying mesoscale neuroanatomy using X-ray microtomography. eNeuro. [doi:10.1523/ENEURO.0195-17.2017](https://doi.org/10.1523/ENEURO.0195-17.2017)
- Humbel M et al. 2025. Synchrotron radiation-based tomography of an entire mouse brain with sub-micron voxels: augmenting interactive brain atlases with terabyte data. Advanced Science. [doi:10.1002/advs.202416879](https://doi.org/10.1002/advs.202416879)
- Rodgers G et al. 2021. Virtual histology of an entire mouse brain from formalin fixation to paraffin embedding. Part 1. Journal of Neuroscience Methods. [doi:10.1016/j.jneumeth.2021.109354](https://doi.org/10.1016/j.jneumeth.2021.109354)
- Chourrout M et al. 2022. Brain virtual histology with X-ray phase-contrast tomography Part I: whole-brain myelin mapping in white-matter injury models. Biomedical Optics Express. [doi:10.1364/BOE.438832](https://doi.org/10.1364/BOE.438832)
- Töpperwien M et al. 2018. Three-dimensional virtual histology of human cerebellum by X-ray phase-contrast tomography. PNAS. [doi:10.1073/pnas.1801678115](https://doi.org/10.1073/pnas.1801678115)
- Eckermann M et al. 2021. Three-dimensional virtual histology of the cerebral cortex based on phase-contrast X-ray tomography. Biomedical Optics Express. [doi:10.1364/BOE.434885](https://doi.org/10.1364/BOE.434885)
- Lee JY et al. 2024. Protocol for 3D virtual histology of unstained human brain tissue using synchrotron radiation phase-contrast microtomography. Frontiers in Physics. [doi:10.3389/fphy.2023.1335285](https://doi.org/10.3389/fphy.2023.1335285)
- Schulz G et al. 2010. High-resolution tomographic imaging of a human cerebellum: comparison of absorption and grating-based phase contrast. Journal of the Royal Society Interface. [doi:10.1098/rsif.2010.0281](https://doi.org/10.1098/rsif.2010.0281)
- Wieczorek M et al. 2018. Brain connectivity exposed by anisotropic X-ray dark-field tomography. Scientific Reports. [doi:10.1038/s41598-018-32023-y](https://doi.org/10.1038/s41598-018-32023-y)
- Savatović S et al. 2024. Multi-resolution X-ray phase-contrast and dark-field tomography of human cerebellum with near-field speckles. Biomedical Optics Express. [doi:10.1364/BOE.502664](https://doi.org/10.1364/BOE.502664)
- Laugros A et al. 2025. Self-supervised image restoration in coherent X-ray neuronal microscopy. bioRxiv. [doi:10.1101/2025.02.10.633538](https://doi.org/10.1101/2025.02.10.633538)
- Khan S et al. 2025. Critical point drying of brain tissue for X-ray phase contrast imaging. bioRxiv; Journal of Synchrotron Radiation 2026. [doi:10.1101/2025.09.02.673701](https://doi.org/10.1101/2025.09.02.673701)
- Shahmoradian SH et al. 2017. Three-dimensional imaging of biological tissue by cryo X-ray ptychography. Scientific Reports. [doi:10.1038/s41598-017-05587-4](https://doi.org/10.1038/s41598-017-05587-4)
- Bosch C et al. 2025. Nondestructive X-ray tomography of brain tissue ultrastructure. Nature Methods. [doi:10.1038/s41592-025-02891-0](https://doi.org/10.1038/s41592-025-02891-0)
- Ströh S et al. 2022. In situ X-ray-assisted electron microscopy staining for large biological samples. eLife. [doi:10.7554/eLife.72147](https://doi.org/10.7554/eLife.72147)
- Lu X et al. 2023. A scalable staining strategy for whole-brain connectomics. bioRxiv. [doi:10.1101/2023.09.26.558265](https://doi.org/10.1101/2023.09.26.558265)
- de Crespigny A et al. 2008. 3D micro-CT imaging of the postmortem brain. Journal of Neuroscience Methods. [doi:10.1016/j.jneumeth.2008.03.006](https://doi.org/10.1016/j.jneumeth.2008.03.006)
- Balcaen T et al. 2023. Revealing the three-dimensional murine brain microstructure by contrast-enhanced computed tomography. Frontiers in Neuroscience. [doi:10.3389/fnins.2023.1141615](https://doi.org/10.3389/fnins.2023.1141615)
- Albers J et al. 2024. Synchrotron X-ray imaging of soft biological tissues: principles, applications and future prospects. Journal of Cell Science. [doi:10.1242/jcs.261953](https://doi.org/10.1242/jcs.261953)
- Francis Crick Institute. 2026. Can X-rays reveal how the brain is wired? (news, March 18, 2026). [link](https://www.crick.ac.uk/news/2026-03-18_can-x-rays-reveal-how-the-brain-is-wired)
- ESRF. 2026. 3D atlas of human organs made available online (news, March 11, 2026). [link](https://www.esrf.fr/home/news/general/content-news/general/3d-atlas-of-human-organs-made-available-online.html)
