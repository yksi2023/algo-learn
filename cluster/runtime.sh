# Source from a Slurm job. Set ALGO_RUNTIME_ARCHIVE to use the offline runtime.
if [[ -n ${ALGO_RUNTIME_ARCHIVE:-} ]]; then
  experiment_scratch=$(mktemp -d /tmp/algo-learn-${USER}-${SLURM_JOB_ID}-XXXXXX)
  trap 'rm -rf -- "$experiment_scratch"' EXIT
  tar -xzf "$ALGO_RUNTIME_ARCHIVE" -C "$experiment_scratch"
  if [[ -n ${ALGO_RUNTIME_EXTRA:-} ]]; then
    tar -xzf "$ALGO_RUNTIME_EXTRA" -C "$experiment_scratch/packages"
  fi
  export PYTHONPATH="$experiment_scratch/packages${PYTHONPATH:+:$PYTHONPATH}"
  task_python="$experiment_scratch/cpython-3.13.16-linux-x86_64-gnu/bin/python3.13"
else
  task_python="$SLURM_SUBMIT_DIR/.venv/bin/python"
fi
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/representation-mpl-$SLURM_JOB_ID"
