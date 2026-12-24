#!/bin/bash
#SBATCH --partition=gpu_5090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --job-name=representation
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh
# Prepare .venv on the login node before submitting; no downloads on compute nodes.
# Usage: sbatch cluster/submit.sh RUN_ID [training arguments]
experiment_id=$1
shift
"$task_python" -u run.py "$@"
"$task_python" plot.py --run-id "$experiment_id" --metric primary
