# Algorithm Dependent Representation Learning

Experiments on how fixed matrix learning rates affect hidden representations in linear networks, with additional tests of neuron and layer balance in linear and ReLU networks.

## Setup

Python 3.13, PyTorch 2.14.0 and an NVIDIA GPU with a CUDA 13.0-compatible driver are required. Package installation uses the configured Tsinghua mirror.

```bash
uv python install 3.13
uv sync --locked --group dev
```

## Deep linear networks and weighted alignment

Run the 15 configurations with one seed, then plot a common snapshot.

```bash
uv run --locked python run.py --config configs/config_deep.yaml --run-id pilot --repeat 0 --steps 200000
uv run --locked python plot_deep.py --run-id pilot --step 200000
```

For the full staged experiment on Slurm, start with a fresh ID.

```bash
bash cluster/submit_deep.sh deep01 gpu_4090,gpu_5090
```

The three stages use 2, 6 and 8 single-GPU workers. At 200,000 steps the pilot covers one seed. At 20 million and 200 million steps all 45 runs contribute. Each stage resumes existing checkpoints, starts any new seeds and generates figures before the next stage begins.

The [preset](configs/config_deep.yaml) pairs stochastic gradient descent, random diagonal rates and dense positive definite rates at depths 2, 3, 4 and 6 with hidden width 64. A second depth-4 network uses width 32. All networks share a 32-dimensional linear map and standard Gaussian inputs and label noise. Within a repeat, each architecture shares initial weights and training batches across the three rules.

The first and last rate matrices act on all row-stacked parameters of their respective layers. The interior updates use a Kronecker product applied by left and right multiplication. The diagonal and dense rules share the spectrum of every layer. Spectra have mean one and lie in [0.2, 1.8] at the ends and [0.5, 1.5] for each interior factor.

Each trajectory lives in `records/<run-id>/<architecture>/<rule>/`. The numbered checkpoints store the full training state. Smaller files in `snapshots/` store all weights and the precomputed metrics for later comparisons.

```bash
uv run --locked python run.py --resume records/pilot/L4H64/dense/0.pt --until-step 20000000
uv run --locked python plot_deep.py --run-id deep01 --step 200000000
```

Figures and CSV summaries are saved in `figures/<step>/` within each suite. With no `--step`, the plotter uses the latest snapshot shared by all complete repeats.

- **Curves** show population loss and mean relative error across hidden layers. With $P_i=W_i\cdots W_1$, the prediction for $P_i^\top M_i P_i$ is $c_i^2(V^\top V)^{1/2}$. The error retains the predicted scale.
- **Layer errors** show the same comparison for each layer and the ordinary Gram error for SGD and diagonal rates. Dense rates can yield multiple ordinary Gram targets.
- **Alignment** compares all 42 hidden layers using Frobenius cosines of ordinary, weighted and shuffled Gram matrices. Shuffling permutes $M_i$ within each width. The paired summaries vary one of algorithm, depth or width while holding the layer index and other two settings fixed.

## Neuron and layer balance

Run from the repository root.

```bash
uv run --locked python run.py --config configs/config_balance.yaml --run-id balance01
uv run --locked python plot.py --run-id balance01
```

The default suite trains five paired Linear/ReLU runs for one million steps each. Each teacher and student has widths 16 → 12 → 12 → 16, no biases and a linear output. Inputs and additive label noise are independent standard Gaussian vectors. Within each pair, both networks share the teacher weights, student initialization, learning rates, inputs and noise. Each parameter gets an independent uniform draw in [0.2, 1.8], then each layer's diagonal is divided by its sample mean.

At each evaluation, the weights are fixed. The same 4,096 held-out batches of 16 examples are used at every step of a repeat. Each parameter contributes its rate times the mean squared batch gradient. For each comparison, the relative imbalance is $|A-B|/(A+B)$.

- **Neuron balance** compares the sum for row $j$ of $W_i$ with the sum for column $j$ of $W_{i+1}$, then averages over hidden neurons.
- **Layer balance** compares consecutive layer totals, then averages over adjacent pairs.

Pairs with two zero totals are omitted. `inactive_neurons` counts omitted neurons. `fit_excess` measures the mean squared distance to the noiseless teacher output. The independent evaluation stream leaves training samples unchanged.

`records/balance01/` contains `balance.csv`, `balance.png` and `balance.pdf`. The two panels show mean ± SD across seeds. The dashed line at zero marks the theoretical equilibrium.

## Two-layer experiments

```bash
uv run --locked python run.py --config configs/config_parameters.yaml --run-id parameters01
uv run --locked python plot.py --run-id parameters01
```

## Continue training

```bash
uv run --locked python run.py --resume records/balance01 --until-step 2000000
uv run --locked python run.py --resume records/parameters01 --until-step 40000
```

`--resume` accepts a suite directory or one `.pt` checkpoint. It restores weights and sampling state, preserves cumulative iteration numbers, and discards CSV entries newer than the saved checkpoint after an interruption. Learning rates, noise, and update rules remain fixed.

To start a separate experiment from saved weights, use a new ID and configuration:

```bash
uv run --locked python run.py --config configs/config_long.yaml --run-id continuation01 \
  --from-checkpoint records/matrices01/matrices01-sgd-0.pt --rule sgd --repeat 0
```

This starts at iteration zero with a fresh random stream. The source checkpoint remains unchanged.

New runs sample on the GPU and use CUDA Graphs for blocks of up to 50 updates. Conditions run sequentially. Set `train.cuda_graph: false` for eager execution. Legacy checkpoints retain CPU sampling to preserve their random streams. All weight updates require a GPU.

Metrics are recorded every 50 updates through step 20,000, every 1,000 through step 1,000,000, then at `eval_every`. With `dense_early: true`, the intervals through steps 10, 100 and 1,000 are 1, 5 and 10 updates. A finer configured interval is respected. Checkpoints and the final step are always recorded.

## Representation plots

```bash
uv run --locked python plot.py --run-id parameters01 --metric population_loss
uv run --locked python plot.py --run-id parameters01 --metric k_relative_error
```

Curves show mean ± SD across seeds. Single-metric plots use a logarithmic iteration axis by default. `population_loss` includes label noise. `fit_excess` subtracts its irreducible contribution. `entropy` records the expected weighted squared batch gradient multiplied by η.

With `learning_rate_space: parameters`, each learning-rate matrix acts on a layer’s row-stacked gradient. The first matrix has size $hd \times hd$ and the second has size $mh \times mh$. The reported Gram matrix is $K=W_1^\top\Gamma_2W_1$, where $\Gamma_2=\sum_{a,b}(\Sigma_\epsilon)_{ab}(\Lambda_2)_{ab}$ uses the $h \times h$ blocks of the second learning-rate matrix. The relative error compares this matrix against its common theoretical value for all minimizers under the configured distinct positive singular values of $\Sigma_\epsilon^{1/2}V\Sigma_x^{1/2}$.

Older configurations omit `learning_rate_space` and use the row-wise update with $K=W_1^\top W_1$. Resuming a checkpoint uses the rule and Gram target saved with that run.

Spectrum sweeps also support:

```bash
uv run --locked python plot_spectrum.py --run-id spectrum01
```

## Configurations and files

- `configs/config_parameters.yaml` is the default for new runs. It compares SGD and a dense positive definite matrix per layer on the 32-dimensional task.
- `configs/config_matrices.yaml`: identity, random diagonal, and two dense matrix pairs using row-wise updates.
- `configs/config_spectrum_long.yaml`: identity plus eight mean-one diagonal/dense settings, three matrix/initialization/data repeats each, 200 million updates. Draws and eigenvectors are paired across spectral widths within each repeat.
- `configs/config_extended.yaml`: six matrix settings, including a narrower dense spectrum and a diagonal counterpart to the wider dense spectrum; 200 million updates.
- `configs/config_long.yaml`: the same settings with 100 million updates and less frequent recording.
- `configs/config_sgd.yaml`: identity learning-rate matrices only.
- `configs/config_spectrum.yaml`, `config_spectrum_2d.yaml`: spectrum sweeps in 32 and 2 dimensions.
- `configs/config_isospectral.yaml`: matched diagonal and dense spectra.
- `configs/config_anisotropic.yaml`: nonidentity input and noise covariances.
- `configs/config_matrices_small_eta.yaml`: smaller learning rate.

`run.py` and `configuration.py` manage suites and paired seeds. `train.py` handles GPU execution, logging and checkpoints. `network.py` shares the forward and backward passes between `deep.py` and `balance.py`. The original two-layer experiments use `problem.py`, `theory.py` and `evaluate.py`.

Each suite occupies `records/<run-id>/`. Each run has a CSV history, JSON configuration/status, and a checkpoint containing current weights and RNG state. Checkpoints do not duplicate the full metric history or past weights. Keep the CSV, JSON, and checkpoint together when moving runs. Results are excluded from Git.

The existing long-training experiment can be imported into this format without modifying its sources:

```bash
uv run --locked python import_long_training.py --source /path/to/research-directory --run-id matrices_long
uv run --locked python plot.py --run-id matrices_long --metric population_loss
uv run --locked python plot.py --run-id matrices_long --metric k_relative_error
```

The importer joins the original and November 2026 continuation histories through 102,020,000 updates. Missing historical metrics remain NaN. Future continuation starts fresh per-run CUDA streams, explicitly recorded in metadata; the original shared batched stream is preserved in the source files. Subsequent checkpoints resume exactly.

## Cluster

Place the project under `~/run` and prepare its environment on the login node. Compute jobs do not download packages.

```bash
sbatch cluster/submit.sh balance01 --config configs/config_balance.yaml --run-id balance01
sbatch cluster/submit.sh long01 --config configs/config_long.yaml --run-id long01
sbatch cluster/submit.sh long01 --resume records/long01 --until-step 200000000
```

The script requests one GPU in `gpu_5090` and runs `plot.py --metric primary` after training. This produces the balance figure or the loss and Gram error figures, depending on the suite. Adjust Slurm resource directives for other partitions. Set `ALGO_RUNTIME_ARCHIVE` to unpack the offline `runtime.tar.gz` onto node-local storage. For the older runtime, set `ALGO_RUNTIME_EXTRA` to the supplementary archive containing PyYAML.

For the prepared six-condition experiment, `cluster/extended.sh` runs 18 tasks (six conditions × three repeats), with at most three GPUs concurrently. It resumes existing checkpoints and starts the two added conditions from initialization. All tasks stop at 200 million cumulative updates. Submit `cluster/plot_extended.sh` with an `afterok` dependency on the training array to generate the combined figures.

For the mean-one spectrum experiment, `cluster/spectrum_long.sh` distributes 27 runs across eight GPU jobs. Each job processes its assigned runs sequentially. Submit the plotting job with `cluster/plot_extended.sh spectrum_long_200m` and an `afterok` dependency on the array. Previous experiment directories remain separate.

## Tests

```bash
uv run --locked pytest
```

Tests cover theoretical formulas, gradients, batched updates, paired sampling, CUDA Graph/eager equivalence, exact continuation, legacy checkpoints, and plotting. Integration tests require a GPU and write only to temporary directories.
