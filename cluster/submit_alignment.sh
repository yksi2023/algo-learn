#!/bin/bash
# One GPU per job. Each worker owns a disjoint set of checkpoints.
set -euo pipefail
suite=${1:-alignment_400m}
root="records/$suite"
mkdir -p "$root/logs"
submit() {
    local name=$1
    shift
    sbatch --parsable --job-name="$name" --output="$root/logs/$name-%j.log" \
        cluster/alignment.sh "$suite" "$@"
}
jobs=()
jobs+=("$(submit paired-6x64-4x32 paired L6H64 L4H32)")
jobs+=("$(submit paired-2x64-3x64-4x64 paired L2H64 L3H64 L4H64)")
jobs+=("$(submit reference-2x64-3x64-4x32 baselines L2H64 L3H64 L4H32)")
jobs+=("$(submit reference-4x64-6x64 baselines L4H64 L6H64)")
echo "Training jobs ${jobs[*]}"
sbatch --parsable --dependency="afterok:$(IFS=:; echo "${jobs[*]}")" \
    --kill-on-invalid-dep=yes --time=00:20:00 --job-name=alignment-plots \
    --output="$root/logs/plots-%j.log" cluster/alignment.sh "$suite" plot
