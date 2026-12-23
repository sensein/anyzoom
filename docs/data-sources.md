# Data for the scale-up

Sources for training beyond the pilot, inspected on 22 December 2026 (issue 30). `configs/scaleup.yaml` configures them;
`anyzoom assets -c configs/scaleup.yaml` lists the selection with the license and the share of the reads of each source. No training
on them starts before gate A.

All sources in the configuration are CC-BY-4.0, as read from the dandiset's or dataset's own metadata, or from the publication of
the Human Organ Atlas ([preprint](https://www.biorxiv.org/content/10.1101/2025.07.31.667856.full.pdf)).

## Included

Voxel sizes are those of the finest level along z, y, x, in micrometers. "Share" is the share of the reads. All images hold 16-bit
integers, except OCT and some MRI (32-bit floating point).

| Source | Specimens | Modality | Finest voxel | Levels | Channels | Chunks (shards) | Images | Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DANDI:000108 (pilot) | human MITU01, mEhm | light-sheet, 15 stains | 2.56 x 3.63 x 2.56; 0.34 x 0.48 x 0.34 in `sub-U01hm15x` | 7 | 1 per image | 128^3 | 606 slabs and strips, 360 TB | 24.5 % |
| DANDI:000026 SPIM | human I45, I57, Broca's area | light-sheet; NeuN, Calretinin, Somatostatin | 3.6 | 5 | 1 per image | 128^3 | 276, 6.5 TB | 3.3 % |
| DANDI:001769 | human I65, I80 | light-sheet, 4 wavelengths | 1.43 x 1.16 x 1.0; I80 1.09 x 1.0 x 0.77 | 9 to 11 | 1 per image | 16 x 256 x 256 (16 x 2048 x 2048); I80 128^3 (2048^3) | 25 slices, 15 TB | 5.0 % |
| DANDI:001412 macaque | MF283, MF284 | light-sheet, 4 wavelengths | 1.43 x 1.16 x 1.0 | 10 to 11 | 1 per image | 128^3 (2048^3) | 1,071 slices, 296 TB | 22.2 % |
| DANDI:001412 macaque, fine | MF282 | light-sheet, 4 channels | 0.26 x 0.36 x 0.40 | 11 | 1 per image | 128^3 (2048^3) | 4, 15 TB | 5.0 % |
| DANDI:001412 mouse | mouse 2025, mouse 2026 | light-sheet, 4 wavelengths | 1.0 to 1.43 x 1.16 x 1.0 | 7 to 8 | 1 per image | 16 x 256 x 256 or 128^3 (up to 2048^2) | 108, 3.3 TB | 2.4 % |
| DANDI:002051 | mouse 02, mouse 03 | light-sheet, 30 proteins, each with a nuclear stain | 1.24 x 1.76 x 1.76; 1.27 x 1.8 x 1.8 | 6 | 2 | 128 x 256 x 256 | 39, 3.7 TB | 2.5 % |
| ExA-SPIM, Allen Institute for Neural Dynamics | 8 mice | light-sheet, expanded 3 times | 1.0 x 0.75 x 0.75, or 0.33 x 0.25 x 0.25 in the original tissue | 8 | 1 | 128 x 256 x 256 | 8 whole brains, about 100 TB (estimate) | 12.9 % |
| Human Organ Atlas | human LADAF-2021-17, LADAF-2021-64, S-20-29, S-21-33, S-22-16, I74 | HiP-CT | 0.86 to 42.3, isotropic | 6 to 9 | 1 | 128^3, or shards of whole planes by 64 | 16 scans, about 15 TB (estimate) | 10.0 % |
| DANDI:001278 (pilot) | human Hb2 | HiP-CT | 0.86 to 23.6, isotropic | 4 to 8 | 1 | 128^3 | 9 scans, 3.0 TB | 2.2 % |
| DANDI:000243 (pilot) | human S01, brainstem | T2-weighted MRI | 50, isotropic | 6 | 1 | see the pilot | 1, 3 GB | 1.0 % |
| DANDI:000026 MRI | human I45, I56, I57, KC001; until 23 December 2026 also I55, I63, I64, EXC022 | FLASH MRI at two flip angles | 120 to 150, isotropic | made by `anyzoom convert` | 1 per image | 128^3 (512^3) after conversion | 14 NIfTI files, 52 GB | 4.0 % |
| DANDI:000874 | human infant SP002, brainstem | OCT | 10, isotropic | 6 to 7 | 1 | 64^3 | 4, 66 GB | 5.0 % |

By modality: light-sheet 78 %, X-ray 12 %, MRI 5 %, OCT 5 %. MRI and OCT are at the lower limit, `pool.min_share`. The Human
Organ Atlas has twice the weight that follows from its size, because the other X-ray source is one hemisphere.

![Twenty blocks of each source](figures/scaleup-sources.jpg)

Twenty random blocks of each new source, and of DANDI:001278 and 000026 MRI, as the filler draws them: 85 % aimed at tissue, one
plane of 256 x 256 voxels, shown between its 1st and 99.5th percentile. The text gives the level, the largest voxel side, the thin
axis, and the share of tissue. Blocks without tissue show the noise of the background.

### What they add
- **Voxels below 1 um.** About 8 % of the reads (estimate from the 20 blocks of each source), against about 1 % in the pilot. In
  DANDI:000108, only `sub-U01hm15x` has them. It holds 5 % of the bytes, and about one read in six of an image with seven levels
  goes to the finest, so 0.8 % of the reads of that dataset show voxels of 0.48 um (calculated, not counted).
- **Species.** Mouse and macaque. The pilot is human only.
- **Donors.** 4 human hemispheres in MRI against 1, and 7 human donors in HiP-CT against 1.
- **Stains.** 30 proteins in DANDI:002051, and sparse fluorescent neurons in the ExA-SPIM brains.
- **An instrument.** OCT. The evaluation set `oct_vessels` then no longer tests transfer to an unseen instrument, but still to an
  unseen donor and scanner. The encoders of the pilot keep that test.

### Limits
- **DANDI:001412 and 001769 hold working data.** Their descriptions say that finished data move to 001372 and 001278, so paths can
  change or vanish. Blocks already in the pool are not affected. Paths with `tests`, `projections`, `old`, or `strips` are not
  selected.
- **Names of channels.** The LINC images name the wavelength and not the stain, so they carry no marker.
- **Specimens in more than one source:** I45 and I57 (light-sheet and MRI in DANDI:000026), KC001 (MRI), who is MITU01 of
  DANDI:000108, and I74 and I80, who also appear in DANDI:001513. A new held-out donor has to be checked in all of them.
- **Expansion.** The factor of 3 for ExA-SPIM is that of the [publication](https://elifesciences.org/articles/91979). Training
  varies the stated voxel size by 10 %. The donor mEhm of DANDI:000108 needs a factor for each acquisition before use (#10).
- **Overlap within a source.** Some scans of the Human Organ Atlas show the same brain at several voxel sizes.

## Evaluation only
- **DANDI:001372**, macaque MRI and diffusion MRI: the template of the same animals is an evaluation set.
- **DANDI:000722**, OCT of I46, and sixteen donors of DANDI:000026 in `configs/heldout.yaml`: twelve for the evaluation, and the
  development donors I55, I63, I64 and EXC022, on which settings are chosen. The filler leaves all of them out. The number of files,
  their size, and the shares in the table above were counted before the four were set aside. In the Human Organ Atlas, donor I58 is
  one of the twelve; a URL with the name of a held-out donor is an error.

## Not used
| Source | Reason |
| --- | --- |
| DANDI:001513 | The light-sheet images show I58, who is held out. Two OCT volumes (I74, I80) as NIfTI remain |
| DANDI:001278 diffusion MRI | Only two small derived maps are not from held-out specimens |
| DANDI:001412 and 001769, raw strips and OCT files | The stitched images hold the same tissue. OCT: 22,669 and 48,362 NIfTI tiles without a common volume |
| DANDI:001412 OCT volumes of MF283 | Slices 200 um apart with pixels of 5 um. They fit planes only, and a dataset cannot be limited to one geometry yet |
| DANDI:002051 confocal | OME-TIFF, 117 GB; no reader |
| DANDI:000026, T1, T2* and proton density maps | Their values outside the tissue are random and as large as inside, so the tissue mask fails |
| ExA-SPIM, further brains | 65 mouse brains have fused images. Eight were taken whose coarsest level is small enough for a tissue mask |
| Human Organ Atlas, LADAF-2020-31 and S-21-46 | No OME-Zarr |
| NWB dandisets | Mean images only |
| SELMA3D 2024, Duke CIVM | Non-commercial licenses |

## Storage
The cache and the pool keep the limits of the pilot, together below 2 TB. The converted MRI volumes count toward
`storage.runs_reserve_bytes`. The largest of them need about 25 GB of memory to convert (estimate; one of 5.7 GB took less than 15 GB).
