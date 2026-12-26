# Artifacts in HiP-CT: examples

Three views chosen by Satra for issue #131. The places are in [hipct-artifacts.json](hipct-artifacts.json), so they stay usable when links to a viewer change.

![Rings and streaks in the left hemisphere of Hb2](figures/hipct-artifacts-hb2.jpg)

*Top: the views. Bottom: close-ups, with more contrast. Derived from [DANDI:001278](https://dandiarchive.org/dandiset/001278/draft) (CC-BY-4.0), sub-Hb2, left hemisphere, 15.7 µm.*

| Artifact | Where (level 0 voxels) | What it looks like |
|---|---|---|
| Rings | around the line x = 4673, y = 3682, along z; seen at z = 5538 and z = 7262 | Circles around one center. From the side (B) they are stripes along z. |
| Streaks, ventricle | from x = 4059, y = 3231, z = 7262 | Bright and dark lines from a very bright spot in the choroid plexus, into the tissue around it |
| Streaks, sulcus | from x = 3132, y = 4928, z = 7262 | The same from a small bright spot in the cortex |

**What it may come from.** Rings that keep the same center along z are typical for detector elements that respond differently, turned around the axis of the scan. Streaks from very bright spots are typical for dense material. Both are inferred from the look of the images; the people who made the scan have not been asked.

**Rings and stripes are one artifact.** A method that works on slices across z sees rings; one that works on slices along z sees stripes.
