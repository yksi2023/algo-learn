"""Shared CUDA training, metric recording and exact checkpoint continuation."""

import copy
import csv
import math
from pathlib import Path
import time

import torch

from algo_learn import balance, deep
from algo_learn.evaluate import evaluate
from algo_learn.problem import sample_batch, sample_weights

CSV_FIELDS = (
    "step", "population_loss", "fit_excess", "entropy", "k_relative_error",
    "shape_error", "elapsed_seconds",
)


def initialize(problem, config, rng):
    widths = config["problem"].get("widths")
    if widths is None:
        widths = (problem["d"], problem["h"], problem["m"])
    return sample_weights(widths, rng, config["train"]["init_scale"])


def _parameter_delta(rate, gradient):
    if rate.ndim == 1:
        return rate.view(gradient.shape[-2:]) * gradient
    return (rate @ gradient.flatten(-2).unsqueeze(-1)).reshape_as(gradient)


def _training_rule(rule):
    if rule.get("space") != "parameters":
        return rule
    update_rule = rule.copy()
    for name in ("Lambda1", "Lambda2"):
        rate = rule[name]
        diagonal = rate.diagonal()
        if rate.count_nonzero() == diagonal.count_nonzero():
            update_rule[name] = diagonal.contiguous()
    return update_rule


@torch.no_grad()
def train_step(W1, W2, X, Y, rule, eta):
    """Use the same old weights for both gradients; allow leading batch axes."""
    hidden = X @ W1.mT
    error = hidden @ W2.mT - Y
    residual_gradient = (2.0 / X.shape[-2]) * error.mT
    G1 = W2.mT @ (residual_gradient @ X)
    G2 = residual_gradient @ hidden
    if rule.get("space") == "parameters":
        # Stack each gradient row by row, leaving any leading batch axes intact.
        delta1 = _parameter_delta(rule["Lambda1"], G1)
        delta2 = _parameter_delta(rule["Lambda2"], G2)
    else:
        delta1 = rule["Lambda1"] @ G1
        delta2 = rule["Lambda2"] @ G2
    W1.copy_(W1 - eta * delta1)
    W2.copy_(W2 - eta * delta2)


def _on_device(values, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in values.items()}


def _atomic_save(state, path):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def capture_steps(advance, weights, generators, count):
    """Capture updates without consuming training weights or random draws."""
    # Warm-up executes real updates. Restore every seed's stream and weights
    # so enabling the graph leaves the first training batch unchanged.
    saved = [w.clone() for w in weights]
    saved_rng = [rng.get_state() for rng in generators]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            advance(1)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        advance(count)
    for weight, original in zip(weights, saved):
        weight.copy_(original)
    for rng, state in zip(generators, saved_rng):
        rng.set_state(state)
    return graph


def next_evaluation(step, every, dense_early=False):
    """Record the early transient densely; keep any finer requested interval."""
    schedule = ((20000, 50), (1000000, 1000))
    if dense_early:
        schedule = ((10, 1), (100, 5), (1000, 10)) + schedule
    for boundary, interval in schedule:
        if step < boundary:
            interval = min(every, interval)
            return min(boundary, (step // interval + 1) * interval)
    return (step // every + 1) * every


def updates(advance, weights, generators, start, settings, snapshots, *, graph_steps=50):
    """Replay GPU updates only up to the next measurement or save boundary."""
    log = settings["logging"]
    steps = settings["steps"]
    checkpoint = log["checkpoint_every"]
    every = log["eval_every"]
    block = min(50, graph_steps, every, checkpoint)
    use_graph = (settings.get("cuda_graph", True) and generators[0].device.type == "cuda"
                 and steps - start >= 128)
    graph = None

    current = start
    for boundary in sorted(n for n in snapshots | {steps} if start < n <= steps):
        while current < boundary:
            end = min(boundary, next_evaluation(current, every, log.get("dense_early", False)),
                      (current // checkpoint + 1) * checkpoint)
            count = end - current
            # Keep the early 50-step measurements. Once the intervals grow,
            # a longer graph overlaps data preparation with more updates.
            # Capture at most once per size, including after a restart.
            if use_graph and count >= block:
                length = min(graph_steps, every, checkpoint)
                if graph is None or block < length <= count:
                    if length <= count:
                        block = length
                    with torch.cuda.device(weights[0].device):
                        graph = capture_steps(advance, weights, generators, block)
            # A block is a sequence of SGD steps with fresh samples. Finish
            # short intervals exactly, even if the checkpoint splits a block.
            blocks, remainder = divmod(count, block)
            for _ in range(blocks):
                if graph is None:
                    advance(block)
                else:
                    graph.replay()
            if remainder:
                advance(remainder)
            current = end
            yield current


def _prepare_representation(weights, problem, rule, target, settings, rng):
    W1, W2 = weights
    device = W1.device
    batch, eta = settings["batch_size"], settings["eta"]
    dp, dr, dt = (_on_device(item, device) for item in (problem, rule, target))
    update_rule = _training_rule(dr)
    sampling_problem = dp if rng.device.type == "cuda" else problem

    def step():
        X, Y = sample_batch(sampling_problem, batch, rng)
        train_step(W1, W2, X.to(device), Y.to(device), update_rule, eta)

    def measure():
        return evaluate(W1, W2, dp, dr, dt, batch_size=batch, eta=eta)

    return step, measure


def _resume_history(path, state):
    """Drop rows past the saved weights and fill missing metrics in old linear runs."""
    if state.get("format_version", 1) == 1:
        rows = state["history"]
    else:
        with path.open() as handle:
            rows = [row for row in csv.DictReader(handle) if int(row["step"]) <= state["step"]]
    if "k_relative_error" in rows[0] and rows[0].keys() != set(CSV_FIELDS):
        noise = float(torch.trace(state["problem"]["Sigma_epsilon"]))
        rows = [{key: row.get(key, math.nan) for key in CSV_FIELDS} |
                {"population_loss": float(row["fit_excess"]) + noise} for row in rows]
    return rows


@torch.no_grad()
def train(problem, rule, target, config, state=None):
    """CSV stores history; checkpoint stores only the current resumable state.

    Version-1 checkpoints retain CPU sampling for exact legacy continuation.
    New runs sample on the GPU and can replay 50 updates per CUDA Graph call.
    """
    settings = config["train"]
    steps = settings["steps"]
    experiment = config.get("experiment")
    checkpoint_every = settings["logging"]["checkpoint_every"]
    device = torch.device(config["runtime"]["device"])
    if device.type != "cuda":
        raise ValueError("Training requires a CUDA GPU.")
    folder = Path(config["runtime"]["records_dir"])
    checkpoint_path = folder / (config["runtime"]["run_id"] + ".pt")
    csv_path = checkpoint_path.with_suffix(".csv")
    sampling_device = "cuda" if state is None else state.get("sampling_device", "cpu")
    rng = torch.Generator(device=device if sampling_device == "cuda" else "cpu")
    depth = len(rule["rates"]) if experiment in ("balance", "deep") else 2
    names = [f"W{i}" for i in range(1, depth + 1)]
    if state is None:
        initial = initialize(problem, config, torch.Generator().manual_seed(config["seeds"]["init"]))
        if config["runtime"].get("initial_checkpoint"):
            source = torch.load(config["runtime"]["initial_checkpoint"], map_location="cpu", weights_only=True)
            shapes = {name: w.shape for name, w in zip(names, initial)}
            if shapes != {k: w.shape for k, w in source.items() if k.startswith("W")}:
                raise ValueError("Initial checkpoint and configured network dimensions differ")
            initial = [source[name] for name in names]
        weights = [w.to(device) for w in initial]
        rng.manual_seed(config["seeds"]["data"])
        start, prior_elapsed = 0, 0.0
    else:
        weights = [state[name].to(device) for name in names]
        initial = [state[f"initial_{name}"] for name in names]
        start, prior_elapsed = state["step"], state["elapsed_seconds"]
        rng.set_state(state["data_rng_state"])
    if experiment == "deep":
        step, measure = deep.prepare(weights, problem, rule, target, settings, rng)
    elif experiment == "balance":
        step, measure = balance.prepare(weights, problem, rule, config, rng)
    else:
        step, measure = _prepare_representation(weights, problem, rule, target, settings, rng)

    def advance(count):
        for _ in range(count):
            step()

    started = time.perf_counter()

    def metric_record(n):
        if not torch.stack([w.isfinite().all() for w in weights]).all():
            raise FloatingPointError(f"Step {n}: non-finite weights")
        return {"step": n, **measure(),
                "elapsed_seconds": prior_elapsed + time.perf_counter() - started}

    def save_checkpoint(n, elapsed):
        saved = {
            "format_version": 2, "config": copy.deepcopy(config),
            "problem": problem, "rule": rule, "target": target,
            "step": n, **{name: w.cpu() for name, w in zip(names, weights)},
            **{f"initial_{name}": w for name, w in zip(names, initial)},
            "sampling_device": sampling_device, "data_rng_state": rng.get_state(),
            "elapsed_seconds": elapsed,
        }
        _atomic_save(saved, checkpoint_path)
        return saved

    history = _resume_history(csv_path, state) if state is not None else [metric_record(0)]
    folder.mkdir(parents=True, exist_ok=True)
    snapshots = set()
    if experiment == "deep":
        (folder / "snapshots").mkdir(exist_ok=True)
        snapshots = set(settings["logging"]["snapshot_steps"]) | {steps}
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, history[0].keys())
        writer.writeheader()
        writer.writerows(history)
        handle.flush()
        final_state = save_checkpoint(start, prior_elapsed)
        for current in updates(advance, weights, [rng], start, settings, snapshots):
            row = metric_record(current)
            writer.writerow(row)
            handle.flush()
            if current in snapshots:
                snapshot = {"weights": [w.cpu() for w in weights], "M": target["M"]}
                _atomic_save(snapshot, folder / "snapshots" / f"{checkpoint_path.stem}-{current}.pt")
            if current % checkpoint_every == 0 or current == steps:
                final_state = save_checkpoint(current, row["elapsed_seconds"])
    return final_state
