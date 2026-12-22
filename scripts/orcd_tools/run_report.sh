#!/bin/bash
# Figures of a run (loss curves, reconstructions) into $ANYZOOM_ROOT/figures/<run>; run it as a small Slurm job.
# usage: sbatch -p <partition> -c 2 --mem=16G scripts/orcd_tools/run_report.sh RUN_DIR_NAME
source "$(dirname "$(readlink -f "$0")")/../../slurm/env.sh"
mkdir -p "$ANYZOOM_ROOT/figures"
cd "$ANYZOOM_REPO"
"$PY" -m anyzoom.cli report "$ANYZOOM_ROOT/runs/$1" --out "$ANYZOOM_ROOT/figures/$1" 2>&1 | tail -n 15
