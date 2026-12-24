#!/bin/bash
# Run from the repository root. Each stage starts after the previous plots.
set -euo pipefail
suite=${1:?Usage: bash cluster/submit_deep.sh RUN_ID [PARTITIONS]}
partition=${2:-gpu_4090,gpu_5090}
if [[ -d records/$suite ]]; then
    echo "Use a new run ID. To resume, submit the unfinished stage directly." >&2
    exit 1
fi

submit=(sbatch --parsable --partition="$partition" --kill-on-invalid-dep=yes)
dependency=()
stage() {
    local step=$1 workers=$2 limit=$3 training plot
    training=$("${submit[@]}" "${dependency[@]}" --job-name="deep-$step" --time="$limit" \
        --array="0-$((workers-1))%8" cluster/deep.sh "$suite" "$step")
    echo "$step steps, $workers workers, array $training"
    plot=$("${submit[@]}" --dependency="afterok:$training" --job-name="plot-$step" \
        --time=00:20:00 --output=slurm-plot-%j.log cluster/deep.sh "$suite" "$step" plot)
    echo "Plots $plot"
    dependency=(--dependency="afterok:$plot")
}
stage 200000 2 00:40:00
stage 20000000 6 12:00:00
stage 200000000 8 3-00:00:00
