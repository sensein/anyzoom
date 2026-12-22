#!/bin/bash
# Label a whole volume (README, "Labels") as an array; every task labels its share of the blocks and skips those that are done,
# so a preempted or failed task is simply submitted again. The task that finishes last writes the coarser levels.
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%A_%a.out" --array=0-7 slurm/segment.sbatch configs/pilot.yaml --encoder <run>/encoder.pt \
#       --decoder <directory>/NAME.pt --source dandi:000108/<path> --level 3 --out "$ANYZOOM_ROOT/runs/labels/NAME.ome.zarr"
#SBATCH -J anyzoom-segment
#SBATCH -p mit_preemptable,mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o %x-%A_%a.out

# Allocation guard first: never run on GPUs outside this job's allocation (orcd-remote skill).
GUARD=${ANYZOOM_ALLOC_GUARD:-$HOME/.orcd-jobs/orcd_alloc_guard.py}
[ -f "$GUARD" ] || { echo "allocation guard not found at $GUARD (set ANYZOOM_ALLOC_GUARD)" >&2; exit 1; }
"$HOME/.local/bin/uv" run --quiet "$GUARD" || exit 1

set -uo pipefail
. "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$ANYZOOM_REPO"
ARGS=()
while [ $# -gt 0 ]; do case "$1" in *.yaml|*.yml) ARGS+=(-c "$1"); shift ;; *) break ;; esac; done
[ ${#ARGS[@]} -gt 0 ] || { echo "usage: $(basename "$0") CONFIG [CONFIG2 ...] --encoder FILE --decoder FILE --source NAME --level N --out DIR [...]" >&2; exit 1; }
exec "$PY" -m anyzoom.cli segment "${ARGS[@]}" "$@" --task "${SLURM_ARRAY_TASK_ID:-0}" --of "${SLURM_ARRAY_TASK_COUNT:-1}"
