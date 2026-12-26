"""Compare transformed training against independent, original-coordinate updates."""

import csv
from pathlib import Path

import pytest
import torch

from algo_learn import deep, gaussian
import run
from algo_learn.problem import DTYPE, _generator
from algo_learn.train import initialize


def suite(tmp_path, name, steps, hidden=(7, 6, 4)):
    cfg = run.load_config("configs/config_gaussian.yaml")
    # Unequal widths catch transposed factors and off-by-one layer indices.
    cfg["problem"]["dimensions"] = dict(d=5, m=3, rank=3)
    cfg["architectures"] = {"small": list(hidden)}
    cfg["train"]["logging"]["snapshot_steps"] = [73, 320]
    return run.expand_runs(cfg, name, tmp_path, steps=steps)


def test_dense_gradient_against_full_kronecker_autograd(tmp_path):
    configs = suite(tmp_path, "math", 1)
    state = gaussian.new_state(configs)
    problem = state["problem"]
    rule = state["rules"][0]
    weights = initialize(problem, configs[0], _generator(configs[0]["seeds"]["init"]))
    x = torch.randn(16, 5, dtype=DTYPE, generator=_generator(3))
    y = torch.randn(16, 3, dtype=DTYPE, generator=_generator(4))

    def loss_grads(ws, inputs, targets):
        out = inputs
        for w in ws:
            out = out @ w.requires_grad_().T
        return torch.autograd.grad((out - targets).square().sum() / len(inputs), ws)

    T, inverse = rule["T"], rule["inverse"]
    raw = loss_grads(weights, x, y)
    transformed = loss_grads([a[0] for a in state["coordinates"]], x @ T[0].T, y @ T[-1].T)
    for i, (left, right) in enumerate(rule["rates"]):
        full = torch.kron(left, right)
        assert full.diag().mean().item() == pytest.approx(1)
        assert torch.linalg.eigvalsh(left)[0] >= 0.9
        assert torch.linalg.eigvalsh(right)[0] >= 0.001
        expected = full @ raw[i].flatten()
        decoded = inverse[i+1] @ (rule["diagonal"][i] * transformed[i]) @ T[i]
        torch.testing.assert_close(decoded.flatten(), expected, atol=1e-10, rtol=1e-10)
    for i, M in enumerate(state["targets"][0]["M"]):
        torch.testing.assert_close(M @ rule["gamma"][i] @ M, rule["omega"][i])


@pytest.mark.parametrize("hidden", [[7, 6, 4], [64]])
def test_gaussian_graph_resume_and_independent_dense_runs(tmp_path, hidden):
    # Cover unequal widths and the two-layer case with no interior layer.
    split = suite(tmp_path, "split", 157, hidden)
    run.run_new(split)
    folder = tmp_path / "split/small/gaussian"
    path = folder / "batch.pt"
    run.resume(path, until_step=320)
    saved = torch.load(path, weights_only=True)
    run.run_new(suite(tmp_path, "whole", 320, hidden))
    whole = torch.load(tmp_path / "whole/small/gaussian/batch.pt", weights_only=True)
    for field in ("coordinates", "rng_states"):
        for a, b in zip(saved[field], whole[field]):
            assert torch.equal(a, b)

    for i, c in enumerate(saved["configs"]):
        # The reference takes every step separately in the original basis.
        # It has no access to the transformed rates, weights or RNG states.
        problem = saved["problem"]
        direct = initialize(problem, c, _generator(c["seeds"]["init"]))
        direct = [w.cuda() for w in direct]
        rng = torch.Generator(device="cuda").manual_seed(c["seeds"]["data"])
        step, measure = deep.prepare(direct, problem, saved["rules"][i],
                                     saved["targets"][i], c["train"], rng)
        for _ in range(320):
            step()
        assert torch.equal(rng.get_state(), saved["rng_states"][i])
        snapshot = torch.load(folder / f"snapshots/{i}-320.pt", weights_only=True)
        for actual, expected in zip(snapshot["weights"], direct):
            torch.testing.assert_close(actual, expected.cpu(), atol=1e-10, rtol=1e-9)
        with (folder / f"{i}.csv").open() as f:
            rows = list(csv.DictReader(f))
        steps = [int(row["step"]) for row in rows]
        assert steps == sorted(set(steps)) and {0, 73, 157, 320} <= set(steps)
        for key, value in measure().items():
            assert float(rows[-1][key]) == pytest.approx(value, abs=1e-9, rel=1e-8)


def test_paired_architectures_resume_and_match_separate_runs(tmp_path):
    args = ["--config", "configs/config_gaussian.yaml", "--records", str(tmp_path),
            "--run-id", "paired", "--paired", "--architecture", "L2H64", "L4H32"]
    run.main(args + ["--steps", "153"])
    folder = tmp_path / "paired"
    run.main(["--resume", str(folder), "--until-step", "321"])
    saved = torch.load(folder / "L2H64_L4H32.pt", weights_only=True)
    assert len(saved["configs"]) == 12
    assert len(saved["rng_states"]) == 3

    cfg = run.load_config("configs/config_gaussian.yaml")
    for name, rates in cfg["paired_rates"].items():
        cfg["identity_fraction"] = rates
        for arch in ("L2H64", "L4H32"):
            run.run_new(run.expand_runs(cfg, name, tmp_path, architecture=arch, steps=321))
            single = tmp_path / name / arch / "gaussian"
            for seed in range(3):
                snapshot = Path(name) / arch / "gaussian/snapshots" / f"{seed}-321.pt"
                paired = torch.load(folder / snapshot, weights_only=True)
                reference = torch.load(tmp_path / snapshot, weights_only=True)
                for a, b in zip(paired["weights"], reference["weights"], strict=True):
                    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)
            reference = torch.load(single / "batch.pt", weights_only=True)
            for a, b in zip(saved["rng_states"], reference["rng_states"], strict=True):
                assert torch.equal(a, b)
