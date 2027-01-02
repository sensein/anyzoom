#!/bin/bash
# SynthSeg 2.0 (mri_synthseg of FreeSurfer 8.0.0, FreeSurfer license), --robust, on CPU; labels on a 1 mm grid, with its
# quality scores. usage: synthseg_region.sh DIR FREESURFER.sif   DIR as written by aomic_region_fetch.py. Restart-safe.
# Automatic labels: scores against them are agreement with software, not accuracy.
set -eu
A=$1; I=$2
mkdir -p "$A"/synthseg/{seg,image,qc}
for s in $(cat "$A/subjects.txt"); do
  [ -f "$A/synthseg/qc/$s.csv" ] && [ -f "$A/synthseg/seg/$s.nii.gz" ] && continue
  apptainer exec -B "$A" "$I" mri_synthseg --i "$A/t1w/${s}_run-1_T1w.nii.gz" --o "$A/synthseg/seg/$s.nii.gz" \
    --resample "$A/synthseg/image/$s.nii.gz" --qc "$A/synthseg/qc/$s.csv" --robust --cpu --threads "${SLURM_CPUS_PER_TASK:-8}"
  echo "done $s"
done
