"""anyzoom: toward a model that labels neuroanatomical structures in images from any sample and modality.

The current experiments pretrain a view-based, voxel-size-conditioned backbone on the multi-scale datasets at hand
(light-sheet, ex vivo MRI, HiP-CT) as steps toward that model.

The package has two halves. The data half (`anyzoom.sources`, `anyzoom.cache`, `anyzoom.pool`) needs no torch and runs
on ORCD's data transfer nodes: it reads OME-Zarr stores on DANDI and other HTTP(S) sources with range requests, keeps
what it reads in a size-capped cache on group flash scratch, and writes a rolling pool of sampled blocks. The training
half (`anyzoom.data`, `anyzoom.model`, `anyzoom.train`) needs the `train` extra and reads only the pool.
"""

__version__ = "0.1.0"
