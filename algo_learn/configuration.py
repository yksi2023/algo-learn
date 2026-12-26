"""Read experiment settings and expand paired seeds into individual runs."""

from copy import deepcopy
from itertools import product
import math
from pathlib import Path
import re

import yaml


DEFAULTS = {
    "learning_rate_space": "rows",  # Existing configurations use left multiplication.
    "train": {
        "eta": 0.001, "batch_size": 16, "steps": 100000, "init_scale": 0.1,
        "logging": {"eval_every": 100, "checkpoint_every": 1000, "tail_fraction": 0.2},
    },
    "seeds": {"problem": 11, "init": [101], "data": [201]},
    "numerics": {"rtol": 1e-10, "atol": 1e-12, "gap_rtol": 1e-8},
    "runtime": {"device": "cuda:0", "dtype": "float64", "threads": 1},
}


def validate_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Run and rule names must contain only letters, digits, dots, underscores or hyphens")


def _merge(defaults: dict, supplied: dict) -> dict:
    result = deepcopy(defaults)
    for key, value in supplied.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def validate_config(config: dict) -> None:
    """Check user-supplied training controls once, when loading the YAML file."""
    train, seeds, runtime = config["train"], config["seeds"], config["runtime"]
    balance = config.get("experiment") == "balance"
    deep = config.get("experiment") == "deep"
    if config.get("learning_rate_space", "rows") not in ("parameters", "rows"):
        raise ValueError("learning_rate_space must be 'parameters' or 'rows'")
    for key in ("eta", "init_scale"):
        if not math.isfinite(train[key]) or train[key] <= 0:
            raise ValueError(f"train.{key} must be finite and positive")
    counts = {key: train[key] for key in ("batch_size", "steps")}
    if deep:
        problem = config["problem"]
        if any(problem[key]["kind"] != "identity" for key in ("Sigma_x", "Sigma_epsilon")):
            raise ValueError("The deep experiment assumes identity input and noise second moments")
        if config["learning_rate_space"] != "parameters":
            raise ValueError("Deep experiments require parameter-space learning rates")
        if config["rules"] != ["gaussian"] and not set(config["rules"]) <= {"sgd", "diagonal", "dense"}:
            raise ValueError("Use gaussian on its own, or select from sgd, diagonal and dense")
        for label in config.get("paired_rates", {}):
            validate_name(label)
        for name, widths in config["architectures"].items():
            validate_name(name)
            if min(widths) < problem["dimensions"]["rank"]:
                raise ValueError(f"{name} has a hidden layer narrower than rank(V)")
    if balance:
        counts["eval_batches"] = train["eval_batches"]
        if config["learning_rate_space"] != "parameters":
            raise ValueError("Balance uses one diagonal rate per parameter")
        if not set(config["rules"]) <= {"linear", "relu"}:
            raise ValueError("Balance experiments use linear or relu")
        if not 0 < config["diagonal"]["min"] <= config["diagonal"]["max"]:
            raise ValueError("Diagonal learning rates require 0 < min <= max")
        if len(config["problem"]["widths"]) < 3:
            raise ValueError("Neuron balance requires at least one hidden layer")
    counts.update({key: train["logging"][key] for key in ("eval_every", "checkpoint_every")})
    counts["threads"] = runtime["threads"]
    for key, value in counts.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < train["logging"]["tail_fraction"] <= 1:
        raise ValueError("tail_fraction must be in (0, 1]")
    all_seeds = [seeds["problem"]]
    paired = ["init", "data"]
    if balance or deep:
        paired.append("rates")
    if balance:
        paired.append("evaluation")
    for key in paired:
        if not seeds[key] or len(seeds[key]) != len(seeds["init"]):
            raise ValueError(f"seeds.{key} must be a nonempty list paired with seeds.init")
        if len(set(seeds[key])) != len(seeds[key]):
            raise ValueError(f"seeds.{key} must be distinct across repeats")
        all_seeds.extend(seeds[key])
    if runtime["dtype"] != "float64":
        raise ValueError("This implementation uses float64")
    for key, value in config["numerics"].items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"numerics.{key} must be finite and nonnegative")
    if not config["rules"]:
        raise ValueError("At least one learning rule is required")
    for name in config["rules"]:
        validate_name(name)
        if balance or deep:
            continue
        rule = config["rules"][name]
        for layer in ("Lambda1", "Lambda2"):
            if "seed" not in rule[layer]:
                continue
            matrix_seeds = rule[layer]["seed"]
            if isinstance(matrix_seeds, list):
                if len(matrix_seeds) != len(seeds["init"]):
                    raise ValueError(f"{name}.{layer}.seed must have one seed per repeat")
            else:
                matrix_seeds = [matrix_seeds]
            all_seeds.extend(matrix_seeds)
    for seed in all_seeds:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Seeds must be integers in [0, 2**63)")


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    config = _merge(DEFAULTS, yaml.safe_load(path.read_text(encoding="utf-8")))
    validate_config(config)
    if config.get("experiment") in ("balance", "deep"):
        return config
    specs = [config["problem"][key] for key in ("V", "Sigma_x", "Sigma_epsilon")]
    specs += [rule[key] for rule in config["rules"].values() for key in ("Lambda1", "Lambda2")]
    for spec in specs:
        if spec.get("kind") == "file":
            spec["path"] = str((path.parent / spec["path"]).resolve())
    return config


def expand_runs(
    config: dict, suite_id: str, records_dir: str | Path, *,
    rule_name: str | None = None, repeat: int | None = None,
    device: str | None = None, steps: int | None = None, architecture: str | None = None,
    paired: bool = False,
) -> list[dict]:
    """Each repeat uses the same initialization/data seed pair across rules."""
    validate_name(suite_id)
    names = [rule_name] if rule_name is not None else list(config["rules"])
    count = len(config["seeds"]["init"])
    if rule_name is not None and rule_name not in config["rules"]:
        raise ValueError(f"Unknown rule: {rule_name}")
    if repeat is not None and not 0 <= repeat < count:
        raise ValueError(f"repeat must be in 0..{count - 1}")
    if steps is not None and steps <= 0:
        raise ValueError("--steps must be positive")
    if architecture is not None and architecture not in config.get("architectures", {}):
        raise ValueError(f"Unknown architecture: {architecture}")
    networks = [architecture] if architecture else config.get("architectures", [None])
    repeats = [repeat] if repeat is not None else range(count)
    root = Path(records_dir).resolve() / suite_id
    runs = []
    rate_groups = config["paired_rates"] if paired else [None]
    for network, name, group, index in product(networks, names, rate_groups, repeats):
        single = deepcopy(config)
        single.update(rule_name=name, repeat=index)
        for key, values in config["seeds"].items():
            if isinstance(values, list):
                single["seeds"][key] = values[index]
        folder, stem = root, f"{suite_id}-{name}-{index}"
        if network:
            hidden = single.pop("architectures")[network]
            dims = single["problem"]["dimensions"]
            dims["h"] = min(hidden)
            single["problem"]["widths"] = [dims["d"], *hidden, dims["m"]]
            single["architecture"] = network
            folder, stem = root / network / name, str(index)
            if group is not None:
                single["identity_fraction"] = single["paired_rates"][group]
                single["rate_group"] = group
                folder = root / group / network / name
        elif config.get("experiment") != "balance":
            for layer in ("Lambda1", "Lambda2"):
                spec = single["rules"][name][layer]
                if isinstance(spec.get("seed"), list):
                    spec["seed"] = spec["seed"][index]
        single["runtime"].update(run_id=stem, suite_id=suite_id, records_dir=str(folder))
        if device is not None:
            single["runtime"]["device"] = device
        if steps is not None:
            single["train"]["steps"] = steps
        runs.append(single)
    return runs
