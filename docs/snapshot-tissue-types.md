# The snapshot bank's cortex and white matter, against the MRI

> This page comes from sensein/allineate, where this work was done until December 2026. Issue numbers without a repository are
> numbers of sensein/allineate, and so are paths that are not found here.

> The pictures this page speaks of are no longer in the repository (#646, December 2026).

**Do not rely on the `cortex` and `white_matter` strata of the snapshot bank.** The bank calls the brighter tissue of a slab cortex (`tissue_masks` in `src/anyzoom/checks/snapshot.py`). Against the MRI of the same brain, that is close to chance in more than half of the images we checked, and swapped in some (issue [#80](https://github.com/sensein/allineate/issues/80)).

We placed the MRI ([DANDI:000026](https://dandiarchive.org/dandiset/000026)) in each slab by software (`packages/app/site/slab-places.json`). In that MRI gray matter is bright and white matter dark, so the comparison does not depend on how bright the slab is.

## Results

28 images of 10 slabs of MITU01. Each cell: chance that white matter is brighter than cortex / agreement of the bank with the MRI / agreement of the rules we tried (below). For the first number, 0.5 means no contrast, and less means that white matter is darker. For agreement, 1 is perfect, 0.5 is chance, and less means swapped.

| Slab | NN | YO | LEC |
|---|---|---|---|
| 164 | 0.24 / 0.65 / 0.44 | 0.43 / 0.56 / 0.45 | 0.46 / 0.56 / 0.48 |
| 20 | 0.53 / 0.51 / 0.45 | 0.52 / 0.29 / 0.61 | 0.72 / 0.41 / 0.59 |
| 23 | 0.60 / 0.49 / 0.53 | left out | 0.60 / 0.42 / 0.64 |
| 24 | 0.68 / 0.57 / 0.57 | left out | 0.67 / 0.47 / 0.54 |
| 28 | 0.27 / 0.63 / 0.48 | 0.61 / 0.51 / 0.55 | 0.47 / 0.48 / 0.53 |
| 72 | 0.59 / 0.49 / 0.61 | 0.49 / 0.51 / 0.50 | 0.54 / 0.49 / 0.53 |
| 100 | 0.69 / 0.49 / 0.57 | 0.50 / 0.51 / 0.49 | 0.49 / 0.51 / 0.49 |
| 124 | 0.29 / 0.50 / 0.40 | 0.72 / 0.23 / 0.80 | 0.52 / 0.50 / 0.54 |
| 127 | 0.43 / 0.57 / 0.45 | 0.60 / 0.41 / 0.61 | 0.53 / 0.45 / 0.56 |
| 163 | 0.23 / 0.60 / 0.42 | 0.47 / 0.54 / 0.48 | 0.49 / 0.50 / 0.50 |

Agreement by group, median (lowest to highest):

| White matter is | Images | The bank | The rules we tried |
|---|---|---|---|
| darker (below 0.45) | 6, in 5 slabs | 0.59 (0.50 to 0.65) | 0.44 (0.40 to 0.48) |
| about as bright (0.45 to 0.55) | 12, in 8 slabs | 0.50 (0.29 to 0.56) | 0.50 (0.45 to 0.61) |
| brighter (above 0.55) | 10, in 8 slabs | 0.48 (0.23 to 0.57) | 0.58 (0.53 to 0.80) |

- **Brightness does not tell cortex from white matter.** The order differs between slabs, and between stains of one slab: in slab 124 white matter is darker in NN and brighter in YO.
- **The two strata are not simply swapped.** They are swapped in some images (0.23 in YO of slab 124), partly right in others (0.65 in NN of slab 164), and between 0.45 and 0.55, about chance, in 16 of 28.

## The rules we tried

Issue #80 suggested to take the class next to the outside of the tissue for cortex, whichever is brighter. These rules are not in the repository, because they are close to chance too. The last column is the record ([code](https://github.com/sensein/allineate/blob/113e3295e26706bf5315c2f6e5621ee3e50213ad/src/hwseg/train/context.py)).

They say "cortex is darker" in all 28 images, also in slab 164, where white matter is darker, and their own test passes every time. Tissue next to the outside is darker in every image, most likely from blur and haze. That drop is larger than the difference between cortex and white matter, so it decides the answer.

## Limits

- The MRI is split by software, and no person has checked it. Voxels less than 1 mm from the border between its two classes are left out.
- The places are off by 0.5 to 2 mm in most slabs, and by about 3 mm in slab 23. Slab 20 may be section 19.
- The slabs were read with their strips at the measured places ([STRIPS.md](https://github.com/sensein/allineate/blob/main/docs/models/STRIPS.md)). In slabs 23, 24, 28 and 72 the files state some strips 2 to 45 mm from there. The bank was made at the stated places, and holds three of these images: NN 23, NN 72 and YO 28. In LEC of slab 100 the file states strip 11 200 mm away; the bank holds this image without that strip.
- Voxels are about 0.08 mm in the plane, as in the bank. The five images NN, YO and LEC of slab 100, and NN and YO of slab 72, were read at 0.16 mm, because the whole slab is too large otherwise.
- YO of slabs 23 and 24 is left out: one and two of their nine strips cannot be read from the archive.
- Only MITU01 has an MRI. The other donors were not checked.

## Run the check

The program is in the history of sensein/allineate, at commit `0897a222`, because it reads the places of the MRI from there:

```
python scripts/check_strata_mri.py fetch --out slabs --key "MITU01|NN|164|20210702h17m19s06"
python scripts/check_strata_mri.py check --out slabs --figure slabs.jpg
```

`fetch` reads one coarse level of a slab from DANDI, in about a minute. `check` prints the first two numbers of the table. The first time it also reads one level of the MRI (466 MB) and keeps it in the folder.
