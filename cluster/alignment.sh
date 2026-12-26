#!/bin/bash
#SBATCH --partition=gpu_4090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh
export OPENBLAS_NUM_THREADS=1
if [[ $2 == plot ]]; then
    "$task_python" -u -m cluster.plot_alignment --run-id "$1"
else
    "$task_python" -u -m cluster.train_alignment "$@"
fi
