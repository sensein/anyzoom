#!/bin/bash
# Compare the ORCD DANDI mirror (/orcd/data/dandi) with the bucket for every asset the config selects. Mirror copies
# found current are then read locally (sources.use_mirror: auto); the rest go through the fetch cache.
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/mirror_check.sbatch configs/pilot.yaml [--max-per-dataset 50]
#SBATCH -J anyzoom-mirror
#SBATCH -p mit_data_transfer
#SBATCH -t 04:00:00
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -o %x-%j.out
set -eo pipefail
. "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
CFG=${1:?usage: mirror_check.sbatch CONFIG [mirror-check options]}; shift
cd "$ANYZOOM_REPO"
"$PY" -m anyzoom.cli mirror-check -c "$CFG" --sample 200 --workers 8 "$@"
