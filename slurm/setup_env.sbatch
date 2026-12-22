#!/bin/bash
# Build the uv environment on a compute node (never on a login node). Run from the repository root:
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/setup_env.sbatch
# ANYZOOM_EXTRAS="references nifti" adds optional packages; name all that are needed, because the others are removed.
#SBATCH -J anyzoom-env
#SBATCH -p mit_quicktest
#SBATCH -t 00:15:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o %x-%j.out
set -eo pipefail
. "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
[ -x "$UV" ] || { echo "uv not found at $UV; install it with the orcd-remote skill's orcd_uv.py --install" >&2; exit 1; }
mkdir -p "$(dirname "$ANYZOOM_ENV")"
cd "$ANYZOOM_REPO"
EXTRAS=(--extra train)
for e in ${ANYZOOM_EXTRAS:-}; do EXTRAS+=(--extra "$e"); done
"$UV" sync --locked "${EXTRAS[@]}"
"$PY" -c "import anyzoom, torch, zarr; print('anyzoom', anyzoom.__version__, 'torch', torch.__version__, 'zarr', zarr.__version__)"
