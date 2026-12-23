#!/bin/bash
# Wrapper around slurm/train.sbatch that logs the memory of the job's cgroup once a minute and forwards the stop signals.
# usage: sbatch -p <partition> --gres=gpu:h100:1 -c 24 --mem=200G -t 04:00:00 scripts/orcd_tools/train_mon.sbatch CONFIG [CONFIG2 ...] [key=value ...]
# Arguments as slurm/train.sbatch (set ANYZOOM_REPO to the checkout that trains). Log: $ANYZOOM_ROOT/logs/mem-<job>.tsv with, per
# minute, process memory (anon), file cache, shared and mapped memory, cgroup usage (MiB) and the biggest process RSS. Slurm's MaxRSS
# counts the file cache, so it shows the limit, not the need.
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
source ~/.config/anyzoom/env.sh
LOG=$ANYZOOM_ROOT/logs/mem-${SLURM_JOB_ID}.tsv
CG=/sys/fs/cgroup/memory$(grep ':memory:' /proc/self/cgroup | cut -d: -f3)
( echo -e "time\tanon_rss\tcache\tshmem\tmapped_file\tusage\tmax_proc_rss_mb"; while true; do
    s=$CG/memory.stat
    if [ -r $s ]; then
      a=$(awk '$1=="total_rss"{print int($2/1048576)}' $s); f=$(awk '$1=="total_cache"{print int($2/1048576)}' $s)
      sh=$(awk '$1=="total_shmem"{print int($2/1048576)}' $s); m=$(awk '$1=="total_mapped_file"{print int($2/1048576)}' $s)
      c=$(( $(cat $CG/memory.usage_in_bytes) / 1048576 ))
    else a=-; f=-; sh=-; m=-; c=-; fi
    r=$(ps -eo rss= --sort=-rss | head -n1 | awk '{print int($1/1024)}')
    echo -e "$(date -u +%H:%M:%S)\t$a\t$f\t$sh\t$m\t$c\t$r"; sleep 60; done ) >> $LOG &
MON=$!
bash "${ANYZOOM_REPO:-$SLURM_SUBMIT_DIR}/slurm/train.sbatch" "$@" &
PID=$!
trap 'kill -USR1 $PID 2>/dev/null' USR1
trap 'kill -TERM $PID 2>/dev/null' TERM
while kill -0 $PID 2>/dev/null; do wait $PID; rc=$?; done
kill $MON 2>/dev/null
exit ${rc:-0}
