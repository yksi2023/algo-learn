#!/bin/bash
#SBATCH --partition=gpu_5090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=representation-plots
#SBATCH --output=slurm-plots-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh
experiment_id=${1:-matrices_200m}
"$task_python" plot.py --run-id "$experiment_id" --metric primary
