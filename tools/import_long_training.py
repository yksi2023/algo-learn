"""Import the November 2026 continuation histories without changing source files."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch

from algo_learn.train import CSV_FIELDS


def import_runs(source, records, suite_id):
    source, records = Path(source), Path(records)
    destination = records / suite_id
    destination.mkdir(parents=True, exist_ok=False)
    original = source / "algo-learn/records"
    cluster = source / "overnight_20261109/cluster_results/baseline"
    inputs = torch.load(source / "overnight_20261109/input.pt", map_location="cpu", weights_only=True)
    final = torch.load(cluster / "checkpoint.pt", map_location="cpu", weights_only=True)
    meta = json.loads((cluster / "metadata.json").read_text())
    histories = {}
    for name in inputs["source_runs"]:
        with (original / "matrices01" / f"{name}.csv").open() as f:
            histories[name] = {int(r["step"]): r for r in csv.DictReader(f)}
    for stage in ("causal_audit_20261108_32d", "matrices_long_20261108"):
        with (original / stage / "continuation.csv").open() as f:
            for row in csv.DictReader(f):
                histories[row["run"]][int(row["source_step"]) + int(row["added_step"])] = row
    with (cluster / "history.csv").open() as f:
        for row in csv.DictReader(f):
            histories[row["run"]][meta["source_step"] + int(row["step"])] = row
    labels = {
        "sgd": r"$\Lambda_1=\Lambda_2=I$",
        "random_diagonal": "Random diagonal matrices",
        "spd_1": "Dense matrices, same spectra as diagonal",
        "spd_2": "Dense matrices, wider spectra",
    }
    for index, name in enumerate(inputs["source_runs"]):
        state = torch.load(original / "matrices01" / f"{name}.pt", map_location="cpu", weights_only=True)
        config = state["config"]
        rule, repeat = config["rule_name"], config["repeat"]
        run_id = f"{suite_id}-{rule}-{repeat}"
        config["runtime"].update(run_id=run_id, suite_id=suite_id, records_dir=str(destination.resolve()))
        config["train"]["steps"] = meta["source_step"] + final["step"]
        config["train"]["logging"].update(eval_every=10000, checkpoint_every=100000)
        for key, label in labels.items():
            config["rules"][key]["label"] = label
        # The old batched stream cannot be split into per-run generators.
        # Explicitly begin fresh independent CUDA streams for future continuation.
        seed = 20261110 + index
        config["seeds"]["data"] = seed
        noise = float(torch.trace(state["problem"]["Sigma_epsilon"]))
        with (destination / f"{run_id}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, CSV_FIELDS)
            writer.writeheader()
            for step, row in sorted(histories[name].items()):
                writer.writerow({key: row.get(key, math.nan) for key in CSV_FIELDS} |
                                {"step": step, "population_loss": float(row["fit_excess"]) + noise})
        saved = {key: state[key] for key in ("problem", "rule", "target", "initial_W1", "initial_W2")}
        saved.update(format_version=2, config=config, W1=final["W1"][index].clone(),
                     W2=final["W2"][index].clone(), step=config["train"]["steps"],
                     elapsed_seconds=0., sampling_device="cuda",
                     data_rng_state=torch.Generator(device="cuda").manual_seed(seed).get_state())
        torch.save(saved, destination / f"{run_id}.pt")
        info = dict(format_version=2, run_id=run_id, suite_id=suite_id, rule_name=rule,
                    repeat=repeat, config=config, status="completed", last_step=saved["step"],
                    resume_history=[], source_runs=[name],
                    import_note="Historical metrics and final weights preserved. Future continuation uses a fresh per-run CUDA stream; elapsed time restarts at import. Unrecorded metrics remain NaN.",
                    source_root=str(source.resolve()), continuation_seed=seed)
        (destination / f"{run_id}.json").write_text(json.dumps(info, indent=2) + "\n")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original research directory containing algo-learn and overnight_20261109")
    parser.add_argument("--records", type=Path, default=Path("records"))
    parser.add_argument("--run-id", default="matrices_long")
    args = parser.parse_args()
    print(import_runs(args.source, args.records, args.run_id))
