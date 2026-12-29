#!/bin/bash
# One command to (re)build the snapshot bank on ORCD (issue #8):
#   ANYZOOM_WORK=/your/scratch/anyzoom-work bash scripts/snapshots/snapshot_bank.sh [OUT]
# 1. plan (bookkeeping over snapshot-bank/v1/assets.json.gz, no network, < 1 s), 2. a Slurm array, one restart-safe shard per acquisition,
# streaming chunks from DANDI S3 (preemptible first, --requeue; finished shards are skipped on requeue or rerun),
# 3. assemble on mit_quicktest after the array: manifest, counts, contact sheet, public sample, checksums -> snapshot-bank/.
# Env: ANYZOOM_WORK (scratch root; required), VENV (python env with numpy/scipy/zarr>=3.1/fsspec/aiohttp), PARTITIONS, MEM (per shard, default 32G), TMPDIR_BANK,
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ANYZOOM_WORK=${ANYZOOM_WORK:-/path/to/your/scratch/anyzoom-work}   # set this: a scratch directory you own
OUT=${1:-$ANYZOOM_WORK/snapshot-bank/v1}
VENV=${VENV:-$ANYZOOM_WORK/venv}
PARTITIONS=${PARTITIONS:-mit_preemptable,mit_normal}
for d in "$(dirname "$OUT")" "$VENV"; do
  mkdir -p "$(dirname "$OUT")" 2>/dev/null || true
  [ -d "$d" ] || { echo "missing $d: set ANYZOOM_WORK (and VENV if the env lives elsewhere)" >&2; exit 1; }
done
export TMPDIR=${TMPDIR_BANK:-$ANYZOOM_WORK/snapshot-bank/tmp}; mkdir -p "$TMPDIR"
PY="$VENV/bin/python"
mkdir -p "$OUT/logs"
CFG=(); [ -n "${CONFIG:-}" ] && CFG=(--config "$CONFIG")
N=$(PYTHONPATH="$REPO/src" "$PY" "$REPO/scripts/snapshots/snapshot_bank.py" plan --out "$OUT" "${CFG[@]}" | head -1)
echo "plan: $N shards -> $OUT"
# duct (con-duct) records wall time / CPU / memory per task when it is installed in the venv
WRAP=""; [ -x "$VENV/bin/con-duct" ] && WRAP="$VENV/bin/con-duct run -p $OUT/logs/duct/{datetime}-task\${SLURM_ARRAY_TASK_ID}_ --mode current-session -c none -l WARNING"
AID=$(sbatch --parsable -J snapbank -p "$PARTITIONS" --requeue -t 02:00:00 -c 4 --mem=${MEM:-32G} --array=0-$((N - 1)) \
  -o "$OUT/logs/sample-%A_%a.out" --chdir "$REPO" \
  --wrap "export PYTHONPATH=$REPO/src PATH=$VENV/bin:\$PATH; $WRAP $PY $REPO/scripts/snapshots/snapshot_bank.py sample --out $OUT --task \$SLURM_ARRAY_TASK_ID")
echo "sample array: $AID"
JID=$(sbatch --parsable -J snapbank-asm -p mit_quicktest -t 00:15:00 -c 2 --mem=8G --dependency=afterany:$AID \
  -o "$OUT/logs/assemble-%j.out" --chdir "$REPO" \
  --wrap "export PYTHONPATH=$REPO/src; $PY $REPO/scripts/snapshots/snapshot_bank.py assemble --out $OUT --commit-dir $REPO/snapshot-bank/$(basename "$OUT")")
echo "assemble: $JID (after $AID); rerun this script to fill any shards that failed or were preempted"
