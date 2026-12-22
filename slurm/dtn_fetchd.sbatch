#!/bin/bash
# The data-transfer-node job: owns the fetch cache on BCS scratch, answers fetch requests from compute jobs and, with
# --fill, keeps the block pool full. One per ANYZOOM_ROOT (it holds the cache's writer lock).
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/dtn_fetchd.sbatch configs/pilot.yaml --fill
# More pool throughput: a second filler in its own pool slot, sharing the pool cap (the cache stays with job 0):
#   sbatch ... slurm/dtn_fetchd.sbatch configs/pilot.yaml --fill --worker 0 --workers 2
#   sbatch ... slurm/fill.sbatch      configs/pilot.yaml        --worker 1 --workers 2
# QOS limit: at most 8 CPUs per job on this partition (measured 2026-12-21, job 33988418 pended with QOSMaxCpuPerJobLimit at 16).
# Requeues itself before the time limit and resumes the same block sequence. Trainers and fillers submit it themselves
# (anyzoom ensure-fetchd) when none is running or queued, so starting it by hand is optional.
#SBATCH -J anyzoom-fetchd
#SBATCH -p mit_data_transfer
#SBATCH -t 24:00:00
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH -o %x-%j.out
set -uo pipefail
. "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
# Arguments: one or more config files (merged in order), then key=value overrides and fetchd options.
ARGS=()
for a in "$@"; do case "$a" in *.yaml|*.yml) ARGS+=(-c "$a") ;; *) ARGS+=("$a") ;; esac; done
[ ${#ARGS[@]} -gt 0 ] || { echo "usage: dtn_fetchd.sbatch CONFIG [CONFIG2 ...] [key=value ...] [--fill] [--worker K --workers N]" >&2; exit 1; }
cd "$ANYZOOM_REPO"
CFGS=(); for a in "$@"; do case "$a" in *.yaml|*.yml) CFGS+=(-c "$a") ;; *=*) CFGS+=("$a") ;; esac; done
"$PY" -m anyzoom.cli storage "${CFGS[@]}" || { echo "anyzoom root is over its budget; not fetching" >&2; exit 1; }

SIG=
trap 'SIG=USR1; kill -USR1 $PID 2>/dev/null' USR1
trap 'SIG=TERM; kill -TERM $PID 2>/dev/null' TERM
"$PY" -m anyzoom.cli fetchd "${ARGS[@]}" &
PID=$!
while true; do wait $PID; rc=$?; kill -0 $PID 2>/dev/null || break; done
echo "fetchd exit $rc"
"$PY" -m anyzoom.cli storage "${CFGS[@]}" || true
if [ "$SIG" = USR1 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    scontrol requeue "$SLURM_JOB_ID" && echo "requeued $SLURM_JOB_ID"
fi
exit $rc
