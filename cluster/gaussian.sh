#!/bin/bash
#SBATCH --partition=gpu_4090,gpu_5090
#SBATCH --qos=gpugpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/runtime.sh

# Keep all three seeds on one GPU for the full run. Intermediate snapshots
# are written in place, so reaching a snapshot never releases the GPU.
suite=${1:?Usage: sbatch cluster/gaussian.sh RUN_ID}
architectures=(L6H64 L4H64 L3H64 L4H32 L2H64)
arch=${architectures[$SLURM_ARRAY_TASK_ID]}
checkpoint="records/$suite/$arch/gaussian/batch.pt"
if [[ -f $checkpoint ]]; then
    args=(--resume "$checkpoint")
else
    args=(--config configs/config_gaussian.yaml --run-id "$suite" --architecture "$arch")
fi

trap 'scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"' USR1
"$task_python" -u run.py "${args[@]}" &
wait "$!"
