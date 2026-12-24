#!/bin/bash
#SBATCH --partition=gpu_5090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=36:00:00
#SBATCH --array=0-7%8
#SBATCH --job-name=spectrum-200m
#SBATCH --output=slurm-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh
rules=(sgd spectrum_10_diagonal spectrum_25_dense spectrum_50_diagonal spectrum_50_dense spectrum_70_diagonal spectrum_90_dense spectrum_90_diagonal spectrum_98_dense)
for ((trial=SLURM_ARRAY_TASK_ID; trial<27; trial+=8)); do
  rule=${rules[$((trial % 9))]}
  repeat=$((trial / 9))
  checkpoint="records/spectrum_long_200m/spectrum_long_200m-${rule}-${repeat}.pt"
  if [[ -f "$checkpoint" ]]; then
    "$task_python" -u run.py --resume "$checkpoint" --until-step 200000000
  else
    "$task_python" -u run.py --config configs/config_spectrum_long.yaml --run-id spectrum_long_200m --rule "$rule" --repeat "$repeat"
  fi
done
