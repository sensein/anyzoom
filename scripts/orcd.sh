#!/bin/bash
# Driver for the pilot on ORCD, run from the repository root on a login node. It only submits and reports; the work
# runs in Slurm jobs. Needs ANYZOOM_ROOT (BCS scratch) set, e.g. in ~/.config/anyzoom/env.sh.
#   scripts/orcd.sh env                 build the uv environment (mit_quicktest)
#   scripts/orcd.sh mirror [opts]       check the ORCD DANDI mirror for the pilot assets (mit_data_transfer)
#   scripts/orcd.sh fetch [opts]        start the transfer-node job: fetch cache owner and pool filler
#   scripts/orcd.sh status              storage against the 2 TB budget, pool contents, anyzoom jobs
#   scripts/orcd.sh train CONFIG [...]  1-GPU training; starts the fetch daemon if needed (sbatch flags via SBATCH_FLAGS)
#   scripts/orcd.sh stop                cancel the transfer-node job (it seals its last shard and exits)
set -euo pipefail
cd "$(dirname "$0")/.."
. slurm/env.sh >/dev/null
SHARED=configs/pilot.yaml
LOGS="$ANYZOOM_ROOT/logs"
cmd=${1:-status}; shift || true
case "$cmd" in
    env) sbatch -o "$LOGS/%x-%j.out" slurm/setup_env.sbatch ;;
    mirror) sbatch -o "$LOGS/%x-%j.out" slurm/mirror_check.sbatch "$SHARED" "$@" ;;
    fetch)
        if squeue -h -u "$USER" -n anyzoom-fetchd -o %i | grep -q .; then
            echo "a fetch job is already queued or running:"; squeue -u "$USER" -n anyzoom-fetchd; exit 1
        fi
        sbatch -o "$LOGS/%x-%j.out" slurm/dtn_fetchd.sbatch "$SHARED" --fill "$@" ;;
    status)
        "$PY" -m anyzoom.cli storage -c "$SHARED" || true
        "$PY" -m anyzoom.cli pool -c "$SHARED"
        squeue -u "$USER" -o "%.10i %.22j %.12P %.8T %.10M %.6D %R" | grep -E "JOBID|anyzoom" || true ;;
    train)
        "$PY" -m anyzoom.cli ensure-fetchd -c "$SHARED"   # the training job checks again when it starts
        shards=$("$PY" -c "from anyzoom.pool.shards import list_shards; print(len(list_shards('$ANYZOOM_ROOT/pool')))")
        if [ "$shards" -lt 4 ] && [ "${FORCE:-0}" != 1 ]; then
            echo "the pool has $shards shards; the fetch daemon is filling it. Submit later, or FORCE=1 to queue now"; exit 1
        fi
        # shellcheck disable=SC2086
        sbatch ${SBATCH_FLAGS:-} -o "$LOGS/%x-%j.out" slurm/train.sbatch "$SHARED" "$@" ;;
    stop) scancel -n anyzoom-fetchd -u "$USER" || true; scancel -n anyzoom-fill -u "$USER" || true ;;  # TERM: no requeue
    *) sed -n '2,10p' "$0"; exit 1 ;;
esac
