"""What a colleague would write beside each crop, before any tool: neuroscientist, image person, plan, and what went wrong.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""

A = '<a href="https://doi.org/10.1002/cne.24080">Ding and others, 2016</a>'
N = {
    "p1": dict(
        title="A column of cortex, nuclei at 5 µm",
        what="Slab 128, YOYO (all nuclei), light-sheet",
        v=[("p1", "")],
        neuro="The MRI puts this crop in superior parietal cortex, on the bank of a gyrus, with the surface on the left. YOYO shows the nuclei of all cells, so layers can only appear as changes of density. A layer with few cells must lie below the surface, and a denser band (granular layer IV) in the middle. Both are there. The deep end stops before white matter.",
        image="A nucleus of 8 to 12 µm is only 2 voxels across: it can be counted, but not outlined. A dim band runs across at y 1.7 to 2.2 mm. The 40 µm level shows the bands better than this one.",
        plan="Find nuclei, measure their density over the depth from the surface, and read the layers from that curve. II against III and V against VI are not attempted, because the curve has no step there.",
        failed="In the dim band the tool misses many nuclei. White matter: can’t tell if the right edge touches it, since the density stays the same.",
    ),
    "p2": dict(
        title="Cortex and white matter, nuclei at 40 µm",
        what="Slab 58, YOYO, light-sheet",
        v=[("p2", "")],
        neuro="The MRI gives the inferior frontal gyrus (pars opercularis), with precentral cortex near. The place of this slab is weak: 2.6 mm error. Expected: cortex along the free surface, white matter, perhaps a neighboring sulcus. Claustrum and putamen are more than 3 mm away in the MRI.",
        image="The cortex is 60 voxels thick, so its border is easy to resolve. White matter is brighter than the inner cortex here. The brightness jumps at y 5.5 mm along a straight line: that is the edge of a strip, not anatomy.",
        plan="Outline cortex by hand in allineate, then compare with the tool that uses graininess. Name the artifact, so that nobody takes it for a layer.",
        failed="The layers are faint and the strip edge cuts through them: not labeled. Beyond the tear at the lower right nothing is labeled. My first tool for strips marked half of all rows and was not used.",
    ),
    "p3": dict(
        title="Layers around a sulcus, neurons at 20 µm",
        what="Slab 165, NeuN (cell bodies of neurons), light-sheet",
        v=[("p3", "")],
        neuro="The back of the brain, lateral occipital or inferior temporal cortex by the MRI. NeuN shows only neurons: layer I must be almost empty and white matter too. Both are. Layer I gets thicker at the bottom of the sulcus and the deep layers thinner, as expected in a fold. There is no stripe that would say primary visual cortex.",
        image="A cell body is about one voxel, so cells show as grain. Layer I and white matter have clear edges. The bands inside are weak: 5 to 10 % in brightness.",
        plan="Draw three lines by hand in allineate (surface, layer I, white matter), divide the space between them by depth, and read the cuts from the curve of brightness and grain.",
        failed="Which band is layer IV can’t be told from this stain alone. The two inner cuts follow a fixed share of the depth, and layers do not do that in folds.",
    ),
    "p4": dict(
        title="Hippocampus, nuclei at 80 µm",
        what="Slab 105, YOYO, light-sheet",
        v=[("p4", "")],
        neuro="The MRI promises hippocampus and parahippocampal cortex, and the picture agrees at once: a bright toothed line, the granule cells of the dentate gyrus, inside a curled sheet next to the ventricle. Names of the parts follow the human atlas of "
        + A
        + ".",
        image="The granule layer is 0.15 mm thick, 2 voxels. I went to 12 µm in allineate to draw, and came back. The border between CA1 and the subiculum needs single cells or another stain.",
        plan="Draw all parts by hand in allineate. Compare the granule layer with a threshold, and the whole with the region carried over from the MRI.",
        failed="The region from the MRI lies 3.7 mm beside the real hippocampus, more than the 1.5 mm stated. The tool for cortex fails at this voxel size. A bright patch at x 7, y 14 mm is probably a fold of the granule layer cut flat, and is not labeled.",
    ),
    "p5": dict(
        title="Vessels in deep white matter, 20 µm and 5 µm",
        what="Slab 128, lectin (vessels), light-sheet. The second picture is a part of the first, 4 times finer",
        v=[("p5", "20 µm"), ("p5f", "5 µm")],
        neuro='Parietal white matter beside the lateral ventricle. Lectin binds to the walls of vessels. Expected: capillaries everywhere, and larger vessels that run toward the ventricle, where deep medullary veins collect (<a href="https://doi.org/10.1148/rg.2017160061">Taoka and others, 2017</a>). Lectin does not tell veins from arteries.',
        image="A capillary is about 1 voxel at 5 µm and less than that at 20 µm: there it shows only because it is bright. Large vessels glow into their surroundings.",
        plan="Find ridges at both levels and use the fine picture to check the coarse one. No comparison with VesSynth here.",
        failed="Thin vessels break into pieces, mostly along the depth. A large hollow vessel at the bottom of the fine picture comes out as two walls.",
    ),
    "p6": dict(
        title="Single neurons at 2.6 µm",
        what="Slab 165, NeuN, light-sheet",
        v=[("p6", "")],
        neuro="From the wider picture (crop 3) this is the right bank of the sulcus, about 60 % down from layer I to white matter: layer IV or V. NeuN shows cell bodies and few processes, so round spots of 10 to 20 µm are neurons.",
        image="A cell body is 4 to 6 voxels across, enough for a rough outline. Signal is low between bright and dim cells, and rows of dim lines run along x.",
        plan="Find cells with the blob detector and with Cellpose-SAM, and compare.",
        failed="Dim cells are missed and touching cells are joined or split. The layer of single cells is not named.",
    ),
    "p7": dict(
        title="A block of deep brain in X-ray",
        what="Donor Hb2, HiP-CT at 126 µm (DANDI:001278)",
        v=[("p7", "")],
        neuro='The file says "STN block" of the left hemisphere, nothing more. The order from the top gives the place: folded cortex, a bright layer, a thin gray line, a bright layer, a gray body with comb-like gray bridges, a very bright band, another gray body. That is insula, extreme capsule, claustrum, external capsule, putamen, internal capsule, thalamus. The subthalamic nucleus is not in this plane.',
        image="Brightness is density: fibers are brighter than gray matter by about 10 %. The claustrum is 4 voxels thick. The packing around the block has another density and is easy to leave out.",
        plan="Outline by eye with thresholds inside the outlines, and compare with a two-class tool.",
        failed="allineate can’t open this file, so nothing was drawn there. The two-class tool takes fiber-rich thalamus for white matter.",
    ),
    "p8": dict(
        title="Deep nuclei in MRI",
        what="MRI of donor MITU01 at 0.24 mm, a coronal plane, middle of the brain on the left",
        v=[("p8", "")],
        neuro='Thalamus at the third ventricle, lateral ventricle above it, insula on the right. Gray matter is bright and fibers are dark in this image. Two places are darker than fibers: under the thalamus, and beside the putamen. Iron does that in substantia nigra and globus pallidus. The subthalamic nucleus can be dark too, in its front half (<a href="https://doi.org/10.3174/ajnr.A0000">reference</a>).',
        image="All nuclei are more than 10 voxels across. The brightness falls from left to right because of the coil, so one threshold does not work for the whole plane.",
        plan="Outline by eye, look at the planes in front and behind, and compare with SynthSeg.",
        failed="SynthSeg has no globus pallidus in this plane and puts the small caudate nucleus elsewhere. Substantia nigra against subthalamic nucleus is a guess.",
    ),
}
N["p8"]["neuro"] = N["p8"]["neuro"].replace(
    '<a href="https://doi.org/10.3174/ajnr.A0000">reference</a>',
    '<a href="https://pubmed.ncbi.nlm.nih.gov/15502130/">Dormont and others, 2004</a>',
)
