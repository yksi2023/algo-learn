"""Run paired experiments or continue a saved training trajectory."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import groupby
import json
from pathlib import Path
import platform

import torch

from algo_learn import balance, deep, gaussian
from algo_learn.configuration import expand_runs, load_config
from algo_learn.problem import make_problem, make_rule
from algo_learn.theory import compute_target
from algo_learn.train import train


ROOT = Path(__file__).resolve().parent


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, metadata: dict) -> None:
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def environment_info(device: str) -> dict:
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in ("torch", "matplotlib", "PyYAML")},
        "device": device, "threads": torch.get_num_threads(), "torch_cuda_build": torch.version.cuda,
    }


def prepare_runtime(runtime: dict) -> None:
    device = torch.device(runtime["device"])
    if device.type != "cuda":
        raise ValueError("Training requires a CUDA GPU. Use --device cuda:0.")
    torch.cuda.get_device_properties(device)
    torch.set_num_threads(runtime["threads"])


def _execute(problem: dict, rule: dict, target: dict, config: dict, metadata: dict,
             *, state: dict | None = None) -> None:
    """Keep the metadata status in sync with the training process."""
    runtime = config["runtime"]
    path = Path(runtime["records_dir"]) / f"{runtime['run_id']}.json"
    metadata.update(config=config, status="running", updated_at=_now())
    metadata.pop("error", None)
    _write_json(path, metadata)
    start = 0 if state is None else state["step"]
    print(f"{path.with_suffix('')}: steps {start} -> {config['train']['steps']} on {runtime['device']}", flush=True)
    try:
        final = train(problem, rule, target, config, state=state)
    except (Exception, KeyboardInterrupt) as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        updated_at=_now(), error=f"{type(exc).__name__}: {exc}")
        _write_json(path, metadata)
        raise
    metadata.update(status="completed", updated_at=_now(), last_step=final["step"])
    _write_json(path, metadata)
    print(f"{path.with_suffix('')}: completed", flush=True)


def _run_gaussian(state, path):
    """One synchronized checkpoint per GPU, one history per training run."""
    configs = state["configs"]
    env = environment_info(configs[0]["runtime"]["device"])

    def status(name, **extra):
        for c in configs:
            _write_json(Path(c["runtime"]["records_dir"]) / f"{c['repeat']}.json", dict(
                config=c, status=name, last_step=state["step"], environment=env,
                updated_at=_now(), **extra))

    status("running")
    print(f"{path}: steps {state['step']} -> {configs[0]['train']['steps']}", flush=True)
    try:
        gaussian.train(state, path)
    except (Exception, KeyboardInterrupt) as exc:
        status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    status("completed")
    print(f"{path}: completed", flush=True)


def run_new(configs: list[dict]) -> None:
    prepare_runtime(configs[0]["runtime"])
    for config in configs:
        records = Path(config["runtime"]["records_dir"])
        records.mkdir(parents=True, exist_ok=True)
        run_id = config["runtime"]["run_id"]
        if (records / "batch.pt").exists() or any(
                (records / f"{run_id}{suffix}").exists() for suffix in (".json", ".csv", ".pt")):
            raise FileExistsError(f"{run_id} already exists; choose a new ID or use --resume")

    experiment = configs[0].get("experiment")
    if "rate_group" in configs[0]:
        # Sibling suites can train on different GPUs without sharing a checkpoint.
        root = Path(configs[0]["runtime"]["records_dir"]).parents[2]
        architectures = dict.fromkeys(c["architecture"] for c in configs)
        path = root / ("_".join(architectures) + ".pt")
        if path.exists():
            raise FileExistsError(f"Use --resume {path} to continue this group")
        _run_gaussian(gaussian.new_state(configs), path)
        return
    if experiment == "deep" and configs[0]["rule_name"] == "gaussian":
        for folder, runs in groupby(configs, key=lambda c: c["runtime"]["records_dir"]):
            _run_gaussian(gaussian.new_state(list(runs)), Path(folder) / "batch.pt")
        return
    environment = environment_info(configs[0]["runtime"]["device"])
    for config in configs:
        runtime, name = config["runtime"], config["rule_name"]
        if experiment == "balance":
            problem = balance.make_problem(config)
            rule, target = balance.make_rule(config, problem), None
        elif experiment == "deep":
            problem = make_problem(config)
            rule = deep.make_rule(config)
            target = deep.compute_target(problem, rule)
        else:
            problem = make_problem(config)
            rule = make_rule(config["rules"][name], problem, space=config["learning_rate_space"])
            target = compute_target(problem, rule)
        metadata = {
            "format_version": 1, "run_id": runtime["run_id"], "suite_id": runtime["suite_id"],
            "rule_name": name, "repeat": config["repeat"], "environment": environment,
            "created_at": _now(), "resume_history": [],
        }
        _execute(problem, rule, target, config, metadata)


def resume(
    path: Path, *, until_step: int | None = None, device: str | None = None,
    checkpoint_every: int | None = None,
) -> None:
    path = path.resolve()
    state = torch.load(path, map_location="cpu", weights_only=True)
    configs = state["configs"] if "configs" in state else [deepcopy(state["config"])]
    if until_step is not None and until_step < state["step"]:
        raise ValueError("--until-step cannot precede the saved checkpoint step")
    for config in configs:
        folder = path.parent
        if "rate_group" in config:
            folder = folder / config["rate_group"] / config["architecture"] / config["rule_name"]
        config["runtime"]["records_dir"] = str(folder)
        if checkpoint_every is not None:
            config["train"]["logging"]["checkpoint_every"] = checkpoint_every
        if device is not None:
            config["runtime"]["device"] = device
        if until_step is not None:
            config["train"]["steps"] = until_step
    config = configs[0]
    prepare_runtime(config["runtime"])
    if "configs" in state:
        _run_gaussian(state, path)
        return
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    # Metadata retains the intended endpoint if a prior continuation was interrupted.
    if until_step is None:
        config["train"]["steps"] = metadata["config"]["train"]["steps"]
    config["runtime"]["run_id"] = path.stem
    metadata["resume_history"].append({
        "at": _now(), "from_step": state["step"], "until_step": config["train"]["steps"],
        "environment": environment_info(config["runtime"]["device"]),
    })
    _execute(state["problem"], state["rule"], state["target"], config, metadata, state=state)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="YAML configuration (default: configs/config_parameters.yaml)")
    source.add_argument("--resume", type=Path, help="Continue a .pt checkpoint or every checkpoint in a suite directory")
    parser.add_argument("--from-checkpoint", type=Path, help="Start a new experiment from saved weights, with new config and random stream")
    parser.add_argument("--run-id", help="Suite ID; actual IDs append the rule and zero-based repeat")
    parser.add_argument("--records", type=Path, help="Result root; runs go in <root>/<run-id>/ (default: ./records)")
    parser.add_argument("--rule", help="Run one configured rule")
    parser.add_argument("--architecture", nargs="+", help="Select deep architectures, e.g. L4H64 L6H64")
    parser.add_argument("--paired", action="store_true", help="Run paired Gaussian settings together on one GPU")
    parser.add_argument("--repeat", type=int, help="Run one zero-based paired seed index")
    parser.add_argument("--device", help="CUDA GPU: cuda or cuda:N (default: configured device)")
    parser.add_argument("--steps", type=int, help="Total steps for a new run")
    parser.add_argument("--until-step", type=int, help="New total step count when resuming")
    parser.add_argument("--checkpoint-every", type=int, help="Checkpoint interval when resuming")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.checkpoint_every is not None and args.checkpoint_every <= 0:
        parser.error("--checkpoint-every must be positive")
    if args.resume:
        if args.paired or any(value is not None for value in (args.run_id, args.records, args.rule, args.repeat,
                                                args.steps, args.from_checkpoint, args.architecture)):
            parser.error("--resume accepts only --until-step, --device and --checkpoint-every overrides")
        paths = (sorted(p for p in args.resume.rglob("*.pt") if p.parent.name != "snapshots")
                 if args.resume.is_dir() else [args.resume])
        if not paths:
            parser.error("The selected directory contains no checkpoints")
        for path in paths:
            resume(path, until_step=args.until_step, device=args.device,
                   checkpoint_every=args.checkpoint_every)
    else:
        if not args.run_id or args.until_step is not None or args.checkpoint_every is not None:
            parser.error("New experiments require --run-id; --until-step and --checkpoint-every are only for --resume")
        config = load_config(args.config or ROOT / "configs/config_parameters.yaml")
        if args.paired and (config["rules"] != ["gaussian"] or not config.get("paired_rates")):
            parser.error("--paired requires a Gaussian preset with paired_rates")
        if args.architecture:
            for name in args.architecture:
                if name not in config.get("architectures", {}):
                    parser.error(f"Unknown architecture: {name}")
            config["architectures"] = {k: config["architectures"][k] for k in args.architecture}
        if config["rules"] == ["gaussian"] and (args.repeat is not None or args.from_checkpoint):
            parser.error("Gaussian runs start all seeds together. Continue with --resume batch.pt.")
        configs = expand_runs(config, args.run_id, args.records or Path("records"),
                              rule_name=args.rule, repeat=args.repeat, device=args.device, steps=args.steps,
                              paired=args.paired)
        if args.from_checkpoint:
            for config in configs:
                config["runtime"]["initial_checkpoint"] = str(args.from_checkpoint.resolve())
        run_new(configs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
