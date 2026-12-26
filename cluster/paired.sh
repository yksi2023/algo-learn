#!/bin/bash
#SBATCH --partition=gpu_4090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%j.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh

# Each submission owns one GPU and one checkpoint for the selected networks.
suite=${1:?Usage: sbatch cluster/paired.sh RUN_ID [ARCHITECTURE ...]}
shift
if (( $# == 0 )); then
    set -- L2H64 L3H64 L4H64 L6H64 L4H32
fi
checkpoint="records/$suite/$(IFS=_; echo "$*").pt"
if [[ -f $checkpoint ]]; then
    args=(--resume "$checkpoint")
else
    args=(--config configs/config_gaussian.yaml --run-id "$suite" --paired --architecture "$@")
fi

trap 'scontrol requeue "$SLURM_JOB_ID"' USR1
"$task_python" -u run.py "${args[@]}" &
wait "$!"
