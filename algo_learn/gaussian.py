"""Independent Gaussian Kronecker rates for deep linear regression."""

import csv
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
import time

import torch

from algo_learn import deep
from algo_learn.problem import DTYPE, _child_seed, _generator, make_problem
from algo_learn.train import _atomic_save, _resume_history, initialize, updates


def make_rule(config):
    """Generate the actual dense update and its equivalent diagonal form."""
    widths = config["problem"]["widths"]
    depth = len(widths) - 1

    def draw(i, side):
        # Scale X so that XX^T has mean eigenvalue one. Each draw uses
        # a separate stream, independent of initialization and training data.
        seed = _child_seed(config["seeds"]["rates"], f"{side}_{i}")
        x = torch.randn(widths[i], widths[i], generator=_generator(seed), dtype=DTYPE)
        x *= widths[i] ** 0.5 / x.norm()
        # Mix with identity BEFORE changing coordinates. Both factors keep
        # mean eigenvalue one, and the full rate has a lower bound equal to
        # the product of the two fractions. Cholesky supplies the X or Y
        # used below without changing the resulting dense matrix.
        fraction = config["identity_fraction"][side]
        covariance = (1 - fraction) * (x @ x.T) + fraction * torch.eye(widths[i], dtype=DTYPE)
        return torch.linalg.cholesky(covariance)

    X = [draw(i, "gamma") for i in range(1, depth + 1)]
    Y = [draw(i, "omega") for i in range(depth)]
    rates = [(x @ x.T, y @ y.T) for x, y in zip(X, Y)]

    # The reference update is W_i -= eta * Gamma_i @ grad_W @ Omega_{i-1}.
    # We can precompute a change of coordinates because the factors are
    # fixed and all layers are linear. A ReLU would break the cancellation.
    # Write A_i = T_i W_i T_{i-1}^{-1}. The internal changes of basis
    # cancel in the forward pass. T_0 and T_L are orthogonal, so rotating
    # both the input and the target preserves each sample's squared loss.
    # The gradient in A coordinates is T_i^{-T} grad_W T_{i-1}^T.
    # Consequently the two factors of the update become
    #   T_i Gamma_i T_i^T    and    T_{i-1}^{-T} Omega_{i-1} T_{i-1}^{-1}.
    # Diagonalize these ONCE, keeping every singular value, before training.
    input_rate, input_basis = torch.linalg.eigh(rates[0][1])
    output_rate, output_basis = torch.linalg.eigh(rates[-1][0])
    T, inverse = [input_basis.T], [input_basis]
    spectrum = [input_rate]
    for x, y in zip(X[:-1], Y[1:]):
        # At one hidden layer Gamma=XX^T and Omega=YY^T. From
        # Y^T X = U diag(s) V^T, the two formulas below are inverses.
        # T Gamma T^T = T^{-T} Omega T^{-1} = diag(s).
        # Using X,Y directly avoids inverting near-singular rate matrices.
        U, s, Vt = torch.linalg.svd(y.T @ x)
        T.append((U.T @ y.T) / s.sqrt()[:, None])
        inverse.append((x @ Vt.T) / s.sqrt())
        spectrum.append(s)
    T.append(output_basis.T)
    inverse.append(output_basis)
    spectrum.append(output_rate)
    # In A coordinates, left and right multiplication by diagonal matrices
    # scales entry (j,k) by spectrum[i][j] * spectrum[i-1][k]. Store those
    # products once. No dense matrix products are needed for the update.
    diagonal = [torch.outer(left, right) for left, right in zip(spectrum[1:], spectrum)]

    # Only the theoretical prediction contracts the endpoint factors with
    # the identity input/noise moments. Training uses the original rates.
    gamma = [g for g, _ in rates[:-1]]
    omega = [o for _, o in rates[1:]]
    gamma[0] = gamma[0] * rates[0][1].trace()
    omega[-1] = omega[-1] * rates[-1][0].trace()
    return dict(name="gaussian", rates=rates, gamma=gamma, omega=omega,
                T=T, inverse=inverse, diagonal=diagonal)


def architecture_groups(configs):
    """Keep both rate settings and all seeds of an architecture together."""
    start = 0
    for _, group in groupby(configs, key=lambda c: c["architecture"]):
        end = start + len(list(group))
        yield slice(start, end)
        start = end


def new_state(configs):
    problem = make_problem(configs[0])
    rules = [make_rule(c) for c in configs]
    initial = [initialize(problem, c, _generator(c["seeds"]["init"])) for c in configs]
    coordinates = []
    for weights, rule in zip(initial, rules):
        coordinates.append([t @ w @ inv for t, w, inv in
                            zip(rule["T"][1:], weights, rule["inverse"])])
    # Only stack weights with matching shapes. A six-layer and a two-layer
    # network contribute six and two tensors to the checkpoint, respectively.
    layers = [torch.stack(layer) for group in architecture_groups(configs)
              for layer in zip(*coordinates[group])]
    return dict(format_version=2, configs=configs, problem=problem, rules=rules,
                targets=[deep.compute_target(problem, rule) for rule in rules],
                coordinates=layers,
                step=0, elapsed_seconds=0.0)


def prepare_network(coordinates, rules, device, batch, eta, indices):
    """One GPU stream per architecture. Each rate/seed pair has its own weights."""
    from algo_learn.linear_kernels import linear_step

    def stack(key):
        return [torch.stack(layer).to(device) for layer in zip(*(r[key] for r in rules))]

    # SGD and diagonal checkpoints already store physical weights. Their
    # update rates need no change of coordinates at either endpoint.
    transformed = "T" in rules[0]
    if transformed:
        T, inverse = stack("T"), stack("inverse")
    diagonal = stack("diagonal")
    buffers, weights, step = linear_step(
        [a.to(device) for a in coordinates], diagonal, batch, eta)
    width = buffers[0].shape[-1]
    worker = torch.cuda.Stream(device=device)

    def pack(samples, basis):
        # Runs may join at different checkpoints. Match samples by data
        # seed, even if this network currently has only part of the group.
        samples = samples.index_select(0, indices)
        # Keep the matrix product shape fixed even for a partial block at a
        # checkpoint. This keeps rounding identical after an interrupted run.
        if basis is not None:
            samples = (samples.flatten(1, 2) @ basis.mT).view_as(samples)
        return torch.nn.functional.pad(samples.transpose(0, 1), (0, width - samples.shape[-1])).contiguous()

    def enqueue(x, y, count):
        # A common example must be rotated by each run's own endpoint bases.
        inputs = pack(x, T[0] if transformed else None)
        targets = pack(y, T[-1] if transformed else None)
        worker.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(worker):
            for j in range(count):
                step(inputs[j], targets[j])
        return inputs, targets

    def original_weights():
        if transformed:
            layers = [(inv @ a @ t).cpu() for inv, a, t in zip(inverse[1:], weights, T)]
        else:
            layers = [w.cpu() for w in weights]
        return zip(*layers)

    return buffers, weights, worker, enqueue, original_weights


def prepare(state, device):
    """Share samples across paired experiments, never gradients or weights."""
    configs = state["configs"]
    settings = configs[0]["train"]
    batch = settings["batch_size"]
    seeds = list(dict.fromkeys(c["seeds"]["data"] for c in configs))
    networks = []
    start = 0
    for group in architecture_groups(configs):
        end = start + len(state["rules"][group.start]["diagonal"])
        indices = torch.tensor([seeds.index(c["seeds"]["data"]) for c in configs[group]], device=device)
        networks.append(prepare_network(state["coordinates"][start:end], state["rules"][group],
                                        device, batch, settings["eta"], indices))
        start = end
    buffers, weights, workers, enqueue, decode = zip(*networks)

    # Generate each seed's x and noise once across all networks.
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    if state["step"]:
        for rng, saved in zip(generators, state["rng_states"]):
            rng.set_state(saved)
    V = state["problem"]["V"].to(device)
    # Prepare 20 batches at a time so the worker streams can overlap their
    # updates with the next draw. Each update still sees exactly one batch.
    group_size = 20
    x = V.new_zeros((len(seeds), group_size, batch, V.shape[1]))
    y = V.new_zeros((len(seeds), group_size, batch, V.shape[0]))

    def draw(count):
        # Only data preparation is independent across time. Draw each batch
        # in the original order and shape so the samples match the SGD run.
        # A single larger randn call would change the CUDA random stream.
        for i, rng in enumerate(generators):
            for j in range(count):
                torch.randn(x[i, j].shape, generator=rng, out=x[i, j])
                torch.randn(y[i, j].shape, generator=rng, out=y[i, j])
        labels = torch.addmm(y.flatten(0, 2), x.flatten(0, 2), V.T).view_as(y)
        return x, labels

    def advance(count):
        main = torch.cuda.current_stream(device)
        batches = []
        for start in range(0, count, group_size):
            size = min(group_size, count - start)
            inputs, targets = draw(size)
            # Keep rotated buffers alive while all networks train concurrently.
            # The main stream can already generate the next minibatches.
            batches.extend(train_batch(inputs, targets, size) for train_batch in enqueue)
        for worker in workers:
            main.wait_stream(worker)

    def original_weights():
        for network_weights in decode:
            yield from network_weights()

    return sum(buffers, ()), sum(weights, []), generators, advance, original_weights


@torch.no_grad()
def train(state, path):
    configs = state["configs"]
    settings = configs[0]["train"]
    log = settings["logging"]
    snapshots = set(log["snapshot_steps"]) | {settings["steps"]}
    folders = [Path(c["runtime"]["records_dir"]) for c in configs]
    buffers, weights, rngs, advance, original = prepare(state, configs[0]["runtime"]["device"])
    start, elapsed = state["step"], state["elapsed_seconds"]
    started = time.perf_counter()

    def record(n):
        # Decode before measuring. Both plots use the original physical
        # weights. Neither the metric M nor the prediction enters step().
        decoded = list(original())
        if not all(torch.isfinite(w).all() for ws in decoded for w in ws):
            raise FloatingPointError(f"Step {n}: non-finite weights")
        seconds = elapsed + time.perf_counter() - started
        for c, folder, writer, target, ws in zip(configs, folders, writers, state["targets"], decoded):
            metrics = deep.measure(ws, state["problem"]["V"], target)
            writer.writerow(dict(step=n, **metrics, elapsed_seconds=seconds))
            if n in snapshots:
                out = folder / "snapshots" / f"{c['repeat']}-{n}.pt"
                _atomic_save({"weights": [w.clone() for w in ws], "M": target["M"]}, out)
        if n % log["checkpoint_every"] == 0 or n == settings["steps"]:
            # One checkpoint commits all seeds at the same step. Keep A
            # directly to avoid round-off from decoding and re-encoding W.
            state.update(step=n, elapsed_seconds=seconds, coordinates=[a.cpu() for a in weights],
                         rng_states=[rng.get_state() for rng in rngs])
            _atomic_save(state, path)

    with ExitStack() as files:
        writers = []
        for c, folder in zip(configs, folders):
            (folder / "snapshots").mkdir(exist_ok=True)
            fields = ["step", "population_loss", "fit_excess"]
            fields.extend(f"weighted_{i}" for i in range(1, len(c["problem"]["widths"]) - 1))
            csv_path = folder / f"{c['repeat']}.csv"
            history = _resume_history(csv_path, state) if start else []
            stream = files.enter_context(csv_path.open("w", newline="", buffering=1))
            writer = csv.DictWriter(stream, fields + ["elapsed_seconds"])
            writer.writeheader()
            writer.writerows(history)
            writers.append(writer)
        if not start:
            record(0)
        for n in updates(advance, buffers, rngs, start, settings, snapshots, graph_steps=200):
            record(n)
