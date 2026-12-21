#!/bin/bash
# The data-transfer-node job: owns the fetch cache on BCS scratch, answers fetch requests from compute jobs and, with
# --fill, keeps the block pool full. One per ANYZOOM_ROOT (it holds the cache's writer lock).
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/dtn_fetchd.sbatch configs/pilot.yaml --fill
# More pool throughput: a second filler in its own pool slot, sharing the pool cap (the cache stays with job 0):
#   sbatch ... slurm/dtn_fetchd.sbatch configs/pilot.yaml --fill --worker 0 --workers 2
#   sbatch ... slurm/fill.sbatch      configs/pilot.yaml        --worker 1 --workers 2
# Requeues itself before the time limit and resumes the same block sequence.
#SBATCH -J anyzoom-fetchd
#SBATCH -p mit_data_transfer
#SBATCH -t 24:00:00
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH -o %x-%j.out
set -uo pipefail
. "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
CFG=${1:?usage: dtn_fetchd.sbatch CONFIG [--fill] [--worker K --workers N]}; shift
cd "$ANYZOOM_REPO"
"$PY" -m anyzoom.cli storage -c "$CFG" || { echo "anyzoom root is over its budget; not fetching" >&2; exit 1; }

SIG=
trap 'SIG=USR1; kill -USR1 $PID 2>/dev/null' USR1
trap 'SIG=TERM; kill -TERM $PID 2>/dev/null' TERM
"$PY" -m anyzoom.cli fetchd -c "$CFG" "$@" &
PID=$!
while true; do wait $PID; rc=$?; kill -0 $PID 2>/dev/null || break; done
echo "fetchd exit $rc"
"$PY" -m anyzoom.cli storage -c "$CFG" || true
if [ "$SIG" = USR1 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    scontrol requeue "$SLURM_JOB_ID" && echo "requeued $SLURM_JOB_ID"
fi
exit $rc
