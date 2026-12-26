"""Train one architecture group for the paired alignment experiment."""

import argparse
from pathlib import Path

from algo_learn.configuration import expand_runs, load_config
from cluster.resume_baselines import resume
import run


def baselines(folder, architectures, steps, diagonal_steps):
    config = load_config("configs/config_deep.yaml")
    limits = {"sgd": steps, "diagonal": diagonal_steps}
    config["rules"] = list(limits)
    for arch in architectures:
        configs = expand_runs(config, "baselines", folder, architecture=arch)
        for c in configs:
            path = Path(c["runtime"]["records_dir"]) / f"{c['repeat']}.pt"
            if not path.exists():
                # Save the usual initialization and RNG state before drawing
                # any samples. The batched engine then owns every update.
                c["train"]["steps"] = 0
                run.run_new([c])
    resume(folder / "baselines", architectures, limits, [300_000_000])


def paired(folder, architectures, steps):
    checkpoint = folder / ("_".join(architectures) + ".pt")
    if checkpoint.exists():
        run.resume(checkpoint, until_step=steps)
    else:
        run.main(["--config", "configs/config_gaussian.yaml", "--paired",
                  "--records", str(folder.parent), "--run-id", folder.name,
                  "--steps", str(steps), "--architecture", *architectures])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("group", choices=["paired", "baselines"])
    parser.add_argument("architectures", nargs="+")
    args = parser.parse_args()
    root = Path("records") / args.run_id
    if args.group == "paired":
        paired(root, args.architectures, 400_000_000)
    else:
        baselines(root, args.architectures, 400_000_000, 200_000_000)
