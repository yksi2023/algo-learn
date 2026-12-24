#!/bin/bash
#SBATCH --partition=gpu_4090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=3-00:00:00
#SBATCH --array=0-14%15
#SBATCH --job-name=parameters-200m
#SBATCH --output=slurm-%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh

suite=parameters_200m
rules=(sgd dense_narrow dense_wide diagonal_wide diagonal_grouped)
rule=${rules[$((SLURM_ARRAY_TASK_ID / 3))]}
repeat=$((SLURM_ARRAY_TASK_ID % 3))
checkpoint="records/$suite/$suite-$rule-$repeat.pt"

# The pre-timeout signal reaches this shell while it waits for the trainer.
# Requeue the same array element so the plotting job keeps its dependency.
trap 'scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit' USR1
if [[ -f "$checkpoint" ]]; then
    "$task_python" -u run.py --resume "$checkpoint" --until-step 200000000 &
else
    "$task_python" -u run.py --config configs/config_parameters_200m.yaml \
        --run-id "$suite" --rule "$rule" --repeat "$repeat" &
fi
wait "$!"
