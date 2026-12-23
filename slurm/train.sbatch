#!/bin/bash
# Single-GPU pretraining from the block pool, preemption-safe. Adapted from allineate's train/slurm/train.sbatch
# (Apache-2.0). Plan placement first (orcd_submit.py --plan in the orcd-remote skill) and override on the command line:
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/train.sbatch configs/pilot.yaml configs/pilot1_vits_mae.yaml
#   sbatch -p <owned partition> --gres=gpu:h100:1 ... slurm/train.sbatch configs/pilot.yaml configs/pilot2_vitb_mae.yaml model.conditioning=false
# The first config is the shared one (sources, storage); the second, if given, is merged on top; key=value overrides follow.
#SBATCH -J anyzoom-train
#SBATCH -p mit_preemptable,mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --open-mode=append
#SBATCH -o %x-%j.out

# Allocation guard first: never run on GPUs outside this job's allocation (orcd-remote skill).
GUARD=${ANYZOOM_ALLOC_GUARD:-$HOME/.orcd-jobs/orcd_alloc_guard.py}
[ -f "$GUARD" ] || { echo "allocation guard not found at $GUARD (set ANYZOOM_ALLOC_GUARD)" >&2; exit 1; }
"$HOME/.local/bin/uv" run --quiet "$GUARD" || exit 1

set -uo pipefail
. "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$ANYZOOM_REPO"
# Arguments: one or more config files (merged in order), then key=value overrides.
ARGS=()
for a in "$@"; do case "$a" in *.yaml|*.yml) ARGS+=(-c "$a") ;; *) ARGS+=("$a") ;; esac; done
[ ${#ARGS[@]} -gt 0 ] || { echo "usage: $(basename "$0") CONFIG [CONFIG2 ...] [key=value ...]" >&2; exit 1; }
# Start the transfer-node job if none is running or queued (ORCD lets jobs submit jobs). ANYZOOM_AUTOSTART=0 skips it.
if [ "${ANYZOOM_AUTOSTART:-1}" != 0 ]; then
    "$PY" -m anyzoom.cli ensure-fetchd "${ARGS[@]}" || echo "warning: could not start the fetch daemon" >&2
fi
# The threads of the loader each get memory of their own from glibc and keep it, so every worker grows for hours (#26).
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export TMPDIR=${ANYZOOM_JOB_TMP:-/tmp}/anyzoom-${SLURM_JOB_ID:-$$}
mkdir -p "$TMPDIR"
RUN_DIR=$("$PY" -m anyzoom.cli train "${ARGS[@]}" --run-dir) || exit 1
mkdir -p "$RUN_DIR"
echo "run dir $RUN_DIR"

# The pre-timeout or preemption signal becomes a STOP file: the trainer checkpoints at the next step and exits 3.
# Only the time-limit signal (USR1) requeues; after scancel (TERM) the job stays cancelled.
SIG=
trap 'echo "USR1: time limit near, asking the trainer to checkpoint"; SIG=USR1; touch "$RUN_DIR/STOP"' USR1
trap 'echo "TERM: asking the trainer to checkpoint"; SIG=TERM; touch "$RUN_DIR/STOP"' TERM
"$PY" -m anyzoom.cli train "${ARGS[@]}" &
PID=$!
while true; do wait $PID; rc=$?; kill -0 $PID 2>/dev/null || break; done
echo "trainer exit $rc"
rm -rf "$TMPDIR"
if [ "$rc" -eq 3 ] && [ "$SIG" != TERM ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    scontrol requeue "$SLURM_JOB_ID" && echo "requeued $SLURM_JOB_ID"
fi
exit $rc
