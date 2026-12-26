# Algorithm Dependent Representation Learning

Experiments on how matrix learning rates affect representations in deep linear networks, with neuron and layer balance tests for linear and ReLU networks.

## Setup

Use Python 3.13, uv and an NVIDIA GPU. The lockfile pins PyTorch 2.14 with CUDA 13.0 dependencies.

```bash
uv python install 3.13
uv sync --locked --group dev
```

## Representation alignment

Run from the repository root. The full experiment uses four independent single-GPU Slurm jobs and a plotting job that starts once training finishes.

```bash
bash cluster/submit_alignment.sh alignment_400m
```

Resubmit the same command after an interruption to continue from saved steps. Use a new run ID for a fresh experiment. On compute nodes, the scripts use the project environment or the offline Python and dependency bundles in `runtime/`.

| Group | Learning rate | Updates per model |
| --- | --- | ---: |
| `raw` | Two independent normalized Gaussian covariance factors per layer | 400M |
| `mix01` | Each factor mixed with 1% identity | 400M |
| `baselines/…/sgd` | Identity | 400M |
| `baselines/…/diagonal` | Diagonal parameter rates | 200M |

The [Gaussian](configs/config_gaussian.yaml) and [baseline](configs/config_deep.yaml) configurations use a common 32-dimensional linear map. Each rule runs on five architectures with three seeds each. The hidden width is 64 at depths 2, 3, 4 and 6, with a second depth-4 network of width 32. Paired runs share initialization, inputs and label noise. The step size is 0.001 and each update uses 16 samples.

For layer $i$, write $P_i=W_i\\cdots W_1$. The ordinary and weighted Gram matrices are $P_i^\\top P_i$ and $P_i^\\top M_i P_i$. Alignment is the Frobenius cosine between two Gram matrices. The summary pairs each hidden layer with the same layer of the matching SGD network, averages the 14 comparisons within each seed, then reports the mean and sample standard deviation across seeds.

```text
records/alignment_400m/
  raw/           Gaussian rates
  mix01/         Gaussian rates with identity mixing
  baselines/     SGD and diagonal controls
  logs/          Slurm output
  summary.csv    Matched comparisons at 200M, 300M and 400M
```

Each group stores histories and snapshots by architecture, rule and seed. Paired checkpoints at the run root contain all weights and sampling states for one GPU. The baseline checkpoints are per seed. Keep histories with their checkpoints.

To regenerate figures and summaries after training, run

```bash
uv run --locked python -m cluster.plot_alignment --run-id alignment_400m
```

The plotter also generates the original three-rule comparison at 200M when the prior dense results are present under `baselines/<architecture>/dense/`.

### Short runs on one GPU

```bash
uv run --locked python run.py --config configs/config_gaussian.yaml --paired --run-id pilot --steps 200000
uv run --locked python run.py --resume records/pilot --until-step 1000000
uv run --locked python run.py --config configs/config_deep.yaml --rule sgd --run-id reference --steps 1000000
uv run --locked python plot_deep.py --run-id pilot/raw --sgd-run-id reference --step 1000000
```

The Gaussian training code uses a fixed change of coordinates to turn left and right matrix multiplication into elementwise updates. FP64 kernels share weight reads across two samples and skip padding. Each update uses one fresh minibatch. Measurements use the original weights.

## Other experiments

```bash
# Two-layer representation learning
uv run --locked python run.py --config configs/config_parameters.yaml --run-id parameters01
uv run --locked python plot.py --run-id parameters01

# Neuron and layer balance
uv run --locked python run.py --config configs/config_balance.yaml --run-id balance01
uv run --locked python plot.py --run-id balance01

# Original deep linear comparison
uv run --locked python run.py --config configs/config_deep.yaml --run-id deep01 --repeat 0 --steps 200000
uv run --locked python plot_deep.py --run-id deep01 --step 200000
```

## Repository layout

| Path | Contents |
| --- | --- |
| `run.py`, `plot*.py` | Training and plotting commands |
| `algo_learn/` | Network updates, theoretical predictions, metrics and GPU kernels |
| `configs/` | Experiment presets |
| `cluster/` | Slurm submission, grouped training and plotting |
| `tools/` | Import and migration utilities, invoked with `python -m tools.<module>` |
| `tests/` | GPU and mathematical tests |
| `records/`, `archive/`, `runtime/` | Results, previous deployments and offline environments, excluded from Git |

Run the tests with `uv run --locked pytest -q`.
