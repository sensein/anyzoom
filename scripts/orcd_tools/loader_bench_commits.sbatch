#!/bin/bash
# Loader bench at two commits on the same node, new, old, new, old, then the sample hashes of both.
# usage: sbatch -p <partition> -c 24 --mem=96G -t 00:40:00 scripts/orcd_tools/loader_bench_commits.sbatch NEW_CHECKOUT OLD_CHECKOUT PIN.json
# Both checkouts must be separate git checkouts (git worktree add); the python environment is $ANYZOOM_ENV (from
# slurm/env.sh), whose editable install is overridden by PYTHONPATH. Ask for the node type that trains (CPUs next to a GPU).
source "$(dirname "$(readlink -f "$0")")/../../slurm/env.sh"
NEW=$(readlink -f "$1"); OLD=$(readlink -f "$2"); PIN=$3
TOOL=$(dirname "$(readlink -f "$0")")/loader_bench_commit.py
echo "cpus $(nproc) new $(git -C "$NEW" rev-parse --short HEAD) old $(git -C "$OLD" rev-parse --short HEAD)"
for tag in new old new old; do
  [ $tag = new ] && WT=$NEW || WT=$OLD
  cd "$WT"; echo -n "$tag: "; SEED=$RANDOM PYTHONPATH=$WT/src "$PY" "$TOOL" bench "$PIN" 20 60 2>&1 | tail -n 1
done
for tag in new old; do
  [ $tag = new ] && WT=$NEW || WT=$OLD
  cd "$WT"; echo -n "hash $tag: "; PYTHONPATH=$WT/src "$PY" "$TOOL" hash "$PIN" 4 0 2>&1 | tail -n 1
done
