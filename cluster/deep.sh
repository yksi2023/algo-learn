#!/bin/bash
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh
suite=$1
step=$2

if [[ ${3:-} == plot ]]; then
    "$task_python" plot_deep.py --run-id "$suite" --step "$step"
else
    trap 'scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"' USR1
    "$task_python" -u -m cluster.deep_runs "$suite" "$step" &
    wait "$!"
fi
