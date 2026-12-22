#!/bin/bash
# Check, from a compute node, that the transfer-node job's channel is reachable and authenticates. Run it on the
# partition your trainers or fillers use; if it fails, those jobs fall back to the file queue on scratch.
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/channel_check.sbatch configs/pilot.yaml
#   sbatch -p mit_preemptable --gres=gpu:l40s:1 ... slurm/channel_check.sbatch configs/pilot.yaml --url https://dandiarchive.s3.amazonaws.com/zarr/7723d02f-1f71-4553-a7b0-47bda1ae8b42/zarr.json
#SBATCH -J anyzoom-channel-check
#SBATCH -p mit_quicktest
#SBATCH -t 00:05:00
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -o %x-%j.out
set -eo pipefail
# On a GPU partition (sbatch --gres=gpu:<model>:1 -p <partition> ...), run the allocation guard first (orcd-remote skill).
if [ -n "${SLURM_GPUS_ON_NODE:-}${SLURM_JOB_GPUS:-}" ]; then
    "$HOME/.local/bin/uv" run --quiet "${ANYZOOM_ALLOC_GUARD:-$HOME/.orcd-jobs/orcd_alloc_guard.py}" || exit 1
fi
. "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
CFG=${1:?usage: channel_check.sbatch CONFIG [--url URL]}; shift
cd "$ANYZOOM_REPO"
"$PY" -m anyzoom.cli channel-check -c "$CFG" "$@"
