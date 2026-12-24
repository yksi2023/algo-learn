#!/bin/bash
#SBATCH --partition=gpu_5090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --array=0-17%3
#SBATCH --job-name=representation-200m
#SBATCH --output=slurm-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh
rules=(sgd random_diagonal spd_1 spd_2 spd_narrow wide_diagonal)
rule=${rules[$((SLURM_ARRAY_TASK_ID / 3))]}
repeat=$((SLURM_ARRAY_TASK_ID % 3))
checkpoint="records/matrices_200m/matrices_200m-${rule}-${repeat}.pt"
if [[ -f "$checkpoint" ]]; then
  "$task_python" -u run.py --resume "$checkpoint" --until-step 200000000
else
  "$task_python" -u run.py --config configs/config_extended.yaml --run-id matrices_200m --rule "$rule" --repeat "$repeat"
fi
