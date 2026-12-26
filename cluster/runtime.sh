# Source from a Slurm job. Use the offline bundles on compute nodes.
if [[ -f "$SLURM_SUBMIT_DIR/runtime/runtime.tar.gz" ]]; then
  ALGO_RUNTIME_ARCHIVE="$SLURM_SUBMIT_DIR/runtime/runtime.tar.gz"
  ALGO_RUNTIME_EXTRA="$SLURM_SUBMIT_DIR/runtime/runtime_extra.tar.gz"
fi
if [[ -n ${ALGO_RUNTIME_ARCHIVE:-} ]]; then
  experiment_scratch=$(mktemp -d /tmp/algo-learn-${USER}-${SLURM_JOB_ID}-XXXXXX)
  trap 'rm -rf -- "$experiment_scratch"' EXIT
  tar -xzf "$ALGO_RUNTIME_ARCHIVE" -C "$experiment_scratch"
  if [[ -n ${ALGO_RUNTIME_EXTRA:-} ]]; then
    tar -xzf "$ALGO_RUNTIME_EXTRA" -C "$experiment_scratch/packages"
  fi
  export PYTHONPATH="$experiment_scratch/packages${PYTHONPATH:+:$PYTHONPATH}"
  export TRITON_CACHE_DIR="$experiment_scratch/triton"
  task_python="$experiment_scratch/cpython-3.13.16-linux-x86_64-gnu/bin/python3.13"
else
  task_python="$SLURM_SUBMIT_DIR/.venv/bin/python"
fi
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/representation-mpl-$SLURM_JOB_ID"
