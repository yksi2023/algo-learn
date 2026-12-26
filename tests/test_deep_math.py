"""Compare the deep predictions to explicit row-stacked quadratic forms."""

from itertools import pairwise

import pytest
import torch

from algo_learn import deep
from algo_learn.problem import DTYPE, make_problem


def config(name, widths):
    return {
        "rule_name": name,
        "seeds": {"problem": 11, "rates": 301},
        "spectra": {"ends": [0.2, 1.8], "interior": [0.5, 1.5]},
        "problem": {
            "widths": widths,
            "dimensions": {"d": widths[0], "m": widths[-1], "h": widths[1], "rank": 2},
            "V": {"kind": "svd", "values": [4, 1]},
        },
    }


def full_rate(rate, inputs, outputs):
    if rate is None:
        return torch.eye(inputs * outputs, dtype=DTYPE)
    if isinstance(rate, tuple):
        return torch.kron(*rate)
    if rate.shape == (outputs, inputs):
        return rate.flatten().diag()
    return rate


def test_paired_spectra_and_end_blocks():
    widths = [3, 6, 5, 4, 2]
    diagonal = deep.make_rule(config("diagonal", widths))
    dense = deep.make_rule(config("dense", widths))
    for i, (n, m) in enumerate(pairwise(widths)):
        spectrum = torch.linalg.eigvalsh(full_rate(dense["rates"][i], n, m))
        torch.testing.assert_close(spectrum, diagonal["rates"][i].flatten().sort().values)
        assert spectrum.mean().item() == pytest.approx(1)
    for rule in (dense, diagonal):
        first = full_rate(rule["rates"][0], 3, 6)
        last = full_rate(rule["rates"][-1], 4, 2)
        torch.testing.assert_close(rule["gamma"][0], sum(first[i::3, i::3] for i in range(3)))
        torch.testing.assert_close(rule["omega"][-1], last[:4, :4] + last[4:, 4:])


@pytest.mark.parametrize("widths", [[3, 6, 2], [3, 6, 5, 4, 2]])
@pytest.mark.parametrize("name", ["sgd", "diagonal", "dense"])
def test_predicted_prefixes_fit_all_layers_and_balance_the_penalty(name, widths):
    cfg = config(name, widths)
    problem, rule = make_problem(cfg), deep.make_rule(cfg)
    V = problem["V"]
    target = deep.compute_target(problem, rule)
    _, sigma, Rt = torch.linalg.svd(V, full_matrices=False)
    prefixes = [torch.eye(widths[0], dtype=DTYPE)]
    inverses = [prefixes[0]]
    for g, w, M, c in zip(rule["gamma"], rule["omega"], target["M"], target["c"]):
        torch.testing.assert_close(M @ g @ M, w)
        eig, basis = torch.linalg.eigh(w)
        root = (basis * eig.sqrt()) @ basis.T
        mu, Q = torch.linalg.eigh(root @ g @ root)
        D = sigma.sqrt() * mu[:2].pow(0.25)
        prefixes.append(c * torch.linalg.solve(root, Q[:, :2] * D) @ Rt)
        # Use the left inverse on the selected subspace in the Omega metric.
        inverses.append((Rt.T / (c * D)) @ Q[:, :2].T @ root)
    prefixes.append(V)
    weights = [P @ inverse for P, inverse in zip(prefixes[1:], inverses)]
    metrics = deep.measure(weights, V, target)
    assert metrics["population_loss"] == pytest.approx(widths[-1])
    assert metrics["fit_excess"] < 1e-22
    for i in range(1, len(weights)):
        assert metrics[f"weighted_{i}"] < 1e-11
        if name == "dense":
            assert f"ordinary_{i}" not in metrics
        else:
            assert metrics[f"ordinary_{i}"] < 1e-11

    # The correct c_i equalize the original layer penalties at an exact fit.
    suffix = torch.eye(widths[-1], dtype=DTYPE)
    contributions = []
    for i in reversed(range(len(weights))):
        P = prefixes[i]
        covariance = torch.kron(suffix.T @ suffix, P @ P.T)
        rate = full_rate(rule["rates"][i], widths[i], widths[i + 1])
        contributions.append(torch.trace(rate @ covariance).item())
        suffix = suffix @ weights[i]
    assert contributions == pytest.approx([contributions[0]] * len(weights), rel=1e-11)
