"""Batch existing deep SGD and diagonal runs without changing their file format."""

import argparse
import csv
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import torch

from algo_learn import deep, gaussian
from run import _now, _write_json, prepare_runtime
from algo_learn.train import _atomic_save, _resume_history, updates


def pack(states):
    """Only runs at the same iteration can share the next minibatch."""
    configs = [s["config"] for s in states]
    streams, rules, weights = {}, [], []
    for s, c in zip(states, configs):
        seed = c["seeds"]["data"]
        saved = s["data_rng_state"]
        if not torch.equal(streams.setdefault(seed, saved), saved):
            raise ValueError(f"Data streams differ at step {s['step']} for seed {seed}")
        rates = s["rule"]["rates"]
        layers = [s[f"W{i+1}"] for i in range(len(rates))]
        # SGD has unit rate for every entry. Diagonal rates are already
        # stored in exactly the shape of the corresponding weight matrix.
        if c["rule_name"] == "sgd":
            rates = [torch.ones_like(w) for w in layers]
        rules.append({"diagonal": rates})
        weights.append(layers)
    coordinates = [torch.stack(layer) for group in gaussian.architecture_groups(configs)
                   for layer in zip(*weights[group])]
    return dict(configs=configs, problem=states[0]["problem"], rules=rules, seeds=list(streams),
                step=states[0]["step"], coordinates=coordinates, rng_states=list(streams.values()))


def stage(states, stop, writers):
    batch = pack(list(states.values()))
    config = batch["configs"][0]
    settings = dict(config["train"], steps=stop)
    log = settings["logging"]
    snapshots = set(log["snapshot_steps"])
    buffers, _, rngs, advance, decode = gaussian.prepare(batch, config["runtime"]["device"])
    streams = dict(zip(batch["seeds"], rngs))
    elapsed = {p: s["elapsed_seconds"] for p, s in states.items()}
    started = time.perf_counter()
    print(f"{len(states)} runs: {batch['step']} -> {stop}", flush=True)
    for n in updates(advance, buffers, rngs, batch["step"], settings, snapshots, graph_steps=200):
        for (path, s), weights in zip(states.items(), decode()):
            metrics = deep.measure(weights, s["problem"]["V"], s["target"])
            if not math.isfinite(metrics["population_loss"]):
                raise FloatingPointError(f"{path} diverged at step {n}")
            seconds = elapsed[path] + time.perf_counter() - started
            writers[path].writerow(dict(step=n, **metrics, elapsed_seconds=seconds))
            if n in snapshots:
                snap = path.parent / "snapshots" / f"{path.stem}-{n}.pt"
                _atomic_save(dict(weights=[w.clone() for w in weights], M=s["target"]["M"]), snap)
            if n % log["checkpoint_every"] == 0 or n == stop:
                for i, w in enumerate(weights, 1):
                    s[f"W{i}"] = w.clone()
                s.update(step=n, elapsed_seconds=seconds,
                         data_rng_state=streams[s["config"]["seeds"]["data"]].get_state())
                _atomic_save(s, path)
    print(f"Saved step {stop} in {time.perf_counter() - started:.1f} s", flush=True)


@torch.no_grad()
def resume(folder, architectures, limits, snapshots):
    states, metadata = {}, {}
    for arch in architectures:
        for rule, limit in limits.items():
            for path in sorted((folder / arch / rule).glob("*.pt")):
                s = torch.load(path, map_location="cpu", weights_only=True)
                if s["step"] >= limit:
                    continue
                c = s["config"]
                c["runtime"]["records_dir"] = str(path.parent.resolve())
                c["train"]["steps"] = limit
                log = c["train"]["logging"]
                log["snapshot_steps"] = sorted(set(log["snapshot_steps"]) | set(snapshots) | {limit})
                states[path] = s
                info = json.loads(path.with_suffix(".json").read_text())
                info.update(config=c, status="running", updated_at=_now(), last_step=s["step"])
                info["resume_history"].append(dict(at=_now(), from_step=s["step"], until_step=limit,
                                                   engine="batched FP64"))
                metadata[path] = info
    if not states:
        return
    prepare_runtime(next(iter(states.values()))["config"]["runtime"])
    with ExitStack() as files:
        writers = {}
        for path, s in states.items():
            _write_json(path.with_suffix(".json"), metadata[path])
            history = _resume_history(path.with_suffix(".csv"), s)
            out = files.enter_context(path.with_suffix(".csv").open("w", newline="", buffering=1))
            writers[path] = csv.DictWriter(out, history[0].keys())
            writers[path].writeheader()
            writers[path].writerows(history)

        # Train the least advanced runs up to the next saved step. Add the
        # runs already there, dropping each rule when it reaches its limit.
        while states:
            start = min(s["step"] for s in states.values())
            active = {p: s for p, s in states.items() if s["step"] == start}
            stop = min([s["step"] for s in states.values() if s["step"] > start] +
                       [s["config"]["train"]["steps"] for s in active.values()])
            stage(active, stop, writers)
            for path, s in active.items():
                if stop == s["config"]["train"]["steps"]:
                    metadata[path].update(status="completed", updated_at=_now(), last_step=stop)
                    _write_json(path.with_suffix(".json"), metadata[path])
                    del states[path]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("architectures", nargs="+")
    parser.add_argument("--sgd", type=int, required=True)
    parser.add_argument("--diagonal", type=int, required=True)
    parser.add_argument("--snapshot", type=int, nargs="*", default=[])
    args = parser.parse_args()
    resume(args.folder, args.architectures, {"sgd": args.sgd, "diagonal": args.diagonal}, args.snapshot)
