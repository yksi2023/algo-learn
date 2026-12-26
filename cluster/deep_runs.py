"""Distribute one stage of the deep suite across single-GPU Slurm tasks."""

import json
import os
from pathlib import Path
import sys

from algo_learn.configuration import expand_runs, load_config
from run import resume, run_new


def stage_runs(suite, step, worker, count):
    config = load_config("configs/config_deep.yaml")
    runs = expand_runs(config, suite, "records", steps=step, repeat=0 if step == 200_000 else None)
    # Spread the full dense updates and the deepest networks over all workers.
    runs.sort(key=lambda r: (r["rule_name"] == "dense", len(r["problem"]["widths"])), reverse=True)
    return runs[worker::count]


def main():
    suite, step = sys.argv[1], int(sys.argv[2])
    worker = int(os.environ["SLURM_ARRAY_TASK_ID"])
    count = int(os.environ["SLURM_ARRAY_TASK_COUNT"])
    for config in stage_runs(suite, step, worker, count):
        runtime = config["runtime"]
        folder = Path(runtime["records_dir"])
        path = folder / f"{runtime['run_id']}.pt"
        if path.exists():
            if json.loads(path.with_suffix(".json").read_text()).get("last_step", 0) >= step:
                continue
            resume(path, until_step=step)
        else:
            run_new([config])


if __name__ == "__main__":
    main()
