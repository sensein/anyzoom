#!/bin/bash
# An extra pool filler that reads through the fetch daemon's cache (sources.fetch_mode=client), so only the
# daemon talks to the network and writes the cache. Give each filler its own --worker and the same --workers.
# mit_data_transfer caps a job at 8 CPUs (measured in #10).
#   sbatch -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/fill.sbatch configs/pilot.yaml --worker 1 --workers 2
#SBATCH -J anyzoom-fill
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
CFG=${1:?usage: fill.sbatch CONFIG --worker K --workers N}; shift
cd "$ANYZOOM_REPO"
# this filler reads through the daemon, so make sure one is running or queued (ORCD lets jobs submit jobs)
"$PY" -m anyzoom.cli ensure-fetchd -c "$CFG" || echo "warning: could not start the fetch daemon" >&2
SIG=
trap 'SIG=USR1; kill -USR1 $PID 2>/dev/null' USR1
trap 'SIG=TERM; kill -TERM $PID 2>/dev/null' TERM
"$PY" -m anyzoom.cli fill -c "$CFG" sources.fetch_mode=client "$@" &
PID=$!
while true; do wait $PID; rc=$?; kill -0 $PID 2>/dev/null || break; done
echo "fill exit $rc"
if [ "$SIG" = USR1 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    scontrol requeue "$SLURM_JOB_ID" && echo "requeued $SLURM_JOB_ID"
fi
exit $rc
