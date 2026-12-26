"""Check the matrix update, paired runs and checkpoint continuation."""

import csv
from pathlib import Path

import pytest
import torch

from algo_learn import deep
import run
from algo_learn.problem import DTYPE, sample_weights


@pytest.mark.parametrize("name", ["sgd", "diagonal", "dense"])
def test_layer_updates_match_full_parameter_gradient(name):
    config = run.load_config("configs/config_deep.yaml")
    widths = [4, 5, 6, 3]
    config["problem"]["widths"] = widths
    config.update(rule_name=name, seeds={"rates": 301})
    rates = deep.make_rule(config)["rates"]
    rng = torch.Generator().manual_seed(4)
    x = torch.randn(9, 4, generator=rng, dtype=DTYPE)
    y = torch.randn(9, 3, generator=rng, dtype=DTYPE)
    weights = sample_weights(widths, rng)
    reference = [w.clone().requires_grad_() for w in weights]
    output = x
    for w in reference:
        output = output @ w.T
    grads = torch.autograd.grad((output - y).square().sum() / len(x), reference)

    deep.train_step(weights, rates, x, y, 0.001)
    for w, old, g, rate in zip(weights, reference, grads, rates):
        if name == "sgd":
            rate = torch.eye(g.numel(), dtype=DTYPE)
        elif name == "diagonal":
            rate = rate.flatten().diag()
        elif isinstance(rate, tuple):
            rate = torch.kron(*rate)
        torch.testing.assert_close(w.flatten(), old.flatten() - 0.001 * rate @ g.flatten())


def test_deep_paired_seeds_snapshots_and_resume(tmp_path):
    config = run.load_config("configs/config_deep.yaml")
    assert len(run.expand_runs(config, "suite", tmp_path)) == 45
    config["problem"]["dimensions"] = {"d": 4, "m": 4, "rank": 4}
    config["architectures"] = {"L4H6": [6, 6, 6]}
    config["train"]["logging"]["snapshot_steps"] = [73, 212]
    run.run_new(run.expand_runs(config, "split", tmp_path, repeat=0, steps=157))
    run.main(["--resume", str(tmp_path / "split"), "--until-step", "320"])
    run.run_new(run.expand_runs(config, "whole", tmp_path, repeat=0, steps=320))

    states = []
    for name in config["rules"]:
        path = Path("L4H6") / name / "0.pt"
        saved = tmp_path / "split" / path
        state = torch.load(saved, weights_only=True)
        states.append(state)
        whole = torch.load(tmp_path / "whole" / path, weights_only=True)
        for field in ("W1", "W2", "W3", "W4", "data_rng_state"):
            assert torch.equal(state[field], whole[field])
        for field in ("initial_W1", "initial_W4", "data_rng_state"):
            assert torch.equal(state[field], states[0][field])
        with saved.with_suffix(".csv").open() as handle:
            rows = list(csv.DictReader(handle))
        steps = [int(row["step"]) for row in rows]
        assert steps == sorted(set(steps))
        assert {73, 157, 212, 320} <= set(steps)
        assert "weighted_3" in rows[-1]
        assert ("ordinary_3" in rows[-1]) == (name != "dense")
        snapshot = torch.load(saved.parent / "snapshots/0-320.pt", weights_only=True)
        assert torch.equal(snapshot["weights"][-1], state["W4"])
        assert torch.equal(snapshot["M"][2], state["target"]["M"][2])
