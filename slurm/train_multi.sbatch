#!/bin/bash
# Multi-GPU pretraining with DDP (torchrun), on one node or several. Same arguments as train.sbatch. train.global_batch
# and train.samples count over all GPUs, so a run can resume on any GPU count that divides the global batch.
# mit_normal_gpu is left out of the default: it caps a user at 2 GPUs, so 4 would queue forever there (orcd_submit.py --plan
#   reports it; measured 2026-12-21). For 2 GPUs add -p mit_normal_gpu,mit_preemptable --gres=gpu:l40s:2.
#   sbatch --gres=gpu:h100:4 -o "$ANYZOOM_ROOT/logs/%x-%j.out" slurm/train_multi.sbatch configs/pilot.yaml configs/pilot2_vitb_mae.yaml
#   sbatch -N 2 --gres=gpu:h100:4 ...   # eight GPUs on two nodes; -c and --mem count per node
#   train.ckpt_format=sharded: all processes write the checkpoint (large models). train.recompute=true: less memory.
#SBATCH -J anyzoom-train-ddp
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH --gres=gpu:h100:4
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --open-mode=append
#SBATCH -o %x-%j.out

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
NGPU=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
# Start the transfer-node job if none is running or queued (ORCD lets jobs submit jobs). ANYZOOM_AUTOSTART=0 skips it.
if [ "${ANYZOOM_AUTOSTART:-1}" != 0 ]; then
    "$PY" -m anyzoom.cli ensure-fetchd "${ARGS[@]}" || echo "warning: could not start the fetch daemon" >&2
fi
# The threads of the loader each get memory of their own from glibc and keep it, so every worker grows for hours (#26).
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export TMPDIR=${ANYZOOM_JOB_TMP:-/tmp}/anyzoom-${SLURM_JOB_ID:-$$} OMP_NUM_THREADS=4
mkdir -p "$TMPDIR"
RUN_DIR=$("$PY" -m anyzoom.cli train "${ARGS[@]}" --run-dir) || exit 1
mkdir -p "$RUN_DIR"
NODES=${SLURM_NNODES:-1}
echo "run dir $RUN_DIR on $NODES node(s) with $NGPU GPUs each"
LAUNCH=("$ANYZOOM_ENV/bin/torchrun" --standalone)
if [ "$NODES" -gt 1 ]; then  # one torchrun per node; they meet at the first node
    HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    LAUNCH=(srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --kill-on-bad-exit=1
            bash -c 'mkdir -p "$TMPDIR"; exec "$@"' _  # local to every node
            "$ANYZOOM_ENV/bin/torchrun" --nnodes="$NODES" --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d
            --rdzv_endpoint="$HEAD:$((20000 + SLURM_JOB_ID % 20000))")
fi
SIG=
trap 'SIG=USR1; touch "$RUN_DIR/STOP"' USR1
trap 'SIG=TERM; touch "$RUN_DIR/STOP"' TERM
"${LAUNCH[@]}" --nproc_per_node "$NGPU" -m anyzoom.cli train "${ARGS[@]}" &
PID=$!
while true; do wait $PID; rc=$?; kill -0 $PID 2>/dev/null || break; done
echo "trainer exit $rc"
rm -rf "$TMPDIR"
# torchrun turns the trainer's exit code 3 into 1, so the trainer leaves a REQUEUE marker instead
if [ -f "$RUN_DIR/REQUEUE" ] && [ "$SIG" != TERM ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    rm -f "$RUN_DIR/REQUEUE"
    scontrol requeue "$SLURM_JOB_ID" && echo "requeued $SLURM_JOB_ID"
fi
exit $rc
