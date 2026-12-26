"""Checks for spectrum-level aggregation and constrained factor diagnostics."""

import math

import pytest
import torch

from plot import rule_label
from plot_spectrum import checkpoint_diagnostics, plot_spectra, summarize_spectra
from algo_learn.problem import make_problem, make_rule
from algo_learn.theory import compute_target, construct_minimizer


def example_state(identity=False):
    problem = make_problem({
        "problem": {
            "dimensions": {"d": 2, "m": 2, "h": 4, "rank": 2},
            "V": {"kind": "diagonal", "values": [3, 1]},
            "Sigma_x": {"kind": "identity"},
            "Sigma_epsilon": {"kind": "identity"},
        },
    })
    rule = make_rule({} if identity else {
        "Lambda1": {"kind": "diagonal", "values": [0.5, 0.8, 1.2, 1.5]},
        "Lambda2": {"kind": "diagonal", "values": [0.7, 1.3]},
    }, problem)
    target = compute_target(problem, rule)
    W1, W2 = construct_minimizer(problem, rule, target)
    return {"problem": problem, "rule": rule, "target": target, "W1": W1, "W2": W2}


def test_exact_minimizer_spectrum_and_weight_diagnostics():
    state = example_state()
    result = checkpoint_diagnostics(state)
    assert result["Lambda1_mean"] == pytest.approx(1)
    assert result["Lambda2_mean"] == pytest.approx(1)
    assert result["Lambda1_condition_number"] == pytest.approx(3)
    assert result["Lambda2_condition_number"] == pytest.approx(1.3 / 0.7)
    assert result["penalty_excess"] == pytest.approx(0, abs=1e-14)
    assert result["fit_after_correction"] < 1e-13
    assert result["excluded_eigenvalue_fraction"] == pytest.approx(0)
    assert result["actual_weighted_eigenvalue"] == pytest.approx(result["theory_weighted_eigenvalue"])
    assert result["K_trace"] == pytest.approx(result["K_theory_trace"])


def test_exact_fit_correction_retains_first_layer_and_known_penalty():
    state = example_state()
    state["W1"] = 1.7 * state["W1"]
    state["W2"] = state["W2"] / 1.7
    # Perturb the output map; projection must recover the scaled exact-fitting pair.
    state["W2"] = state["W2"] + 0.03 * torch.linalg.pinv(state["W1"])
    first, second = state["W1"].clone(), state["W2"].clone()
    result = checkpoint_diagnostics(state)
    assert torch.equal(state["W1"], first)
    assert torch.equal(state["W2"], second)
    assert result["W2_correction_relative"] > 0
    assert result["fit_after_correction"] < 1e-13
    assert result["penalty_excess"] == pytest.approx((1.7**2 + 1.7**-2) / 2 - 1)


def test_theoretical_weighted_eigenvalue_accounts_for_input_covariance():
    state = example_state()
    problem = state["problem"]
    variance = torch.tensor([0.25, 4.0], dtype=torch.float64)
    problem["Sigma_x"] = torch.diag(variance)
    problem["Sigma_x_sqrt"] = torch.diag(variance.sqrt())
    problem["Sigma_x_inv_sqrt"] = torch.diag(variance.rsqrt())
    state["target"] = compute_target(problem, state["rule"])
    state["W1"], state["W2"] = construct_minimizer(problem, state["rule"], state["target"])
    result = checkpoint_diagnostics(state)
    # Weighted singular values 2,1.5 correspond to input variances 4,0.25.
    first, second = 2 * math.sqrt(0.5) / 4, 1.5 * math.sqrt(0.8) / 0.25
    expected = (0.5 * first + 0.8 * second) / (first + second)
    assert result["theory_weighted_eigenvalue"] == pytest.approx(expected)
    assert result["actual_weighted_eigenvalue"] == pytest.approx(expected)


def test_excluded_fraction_has_no_identity_basis_artifact():
    identity = checkpoint_diagnostics(example_state(identity=True))
    assert math.isnan(identity["excluded_eigenvalue_fraction"])
    assert identity["actual_weighted_eigenvalue"] == pytest.approx(1)
    assert identity["theory_weighted_eigenvalue"] == pytest.approx(1)
    state = example_state()
    root = torch.diag(torch.tensor([3.0, 1.0], dtype=torch.float64).sqrt())
    state["W1"] = torch.cat((torch.zeros_like(root), root))
    state["W2"] = torch.cat((torch.zeros_like(root), root), dim=1)
    result = checkpoint_diagnostics(state)
    assert result["excluded_eigenvalue_fraction"] == pytest.approx(1)
    assert result["actual_weighted_eigenvalue"] == pytest.approx((3 * 1.2 + 1.5) / 4)


def test_repeats_are_aggregated_after_individual_tail_means():
    rows = [
        {"run_id": f"x-{repeat}", "rule_name": "spread005", "repeat": repeat,
         "alpha": 0.05, "steps": 20000, "tail_fraction": 0.2,
         "k_relative_error": value, "penalty_excess": value / 2,
         "excluded_eigenvalue_fraction": math.nan}
        for repeat, value in enumerate((1.0, 3.0, 5.0))
    ]
    result = summarize_spectra(rows)[0]
    assert result["repeat_count"] == 3
    assert result["k_relative_error_mean"] == pytest.approx(3)
    assert result["k_relative_error_std"] == pytest.approx(2)
    assert result["penalty_excess_mean"] == pytest.approx(1.5)
    assert math.isnan(result["excluded_eigenvalue_fraction_mean"])


def test_paired_spectrum_labels_show_bounds_and_mean():
    spec = {"kind": "spd", "spectrum": "paired_uniform", "min": 0.95, "max": 1.05}
    cfg = {"rules": {"spread005": {"Lambda1": spec, "Lambda2": spec}}}
    text = rule_label("spread005", cfg, ["spread005"])
    assert "[0.95, 1.05]" in text
    assert "mean 1" in text
    assert "linearly spaced" not in text


def test_spectrum_figure_exports_four_panels_with_defined_axis(monkeypatch, tmp_path):
    from matplotlib.figure import Figure

    captured = []
    original = Figure.savefig

    def capture(figure, path, **kwargs):
        captured.append(figure)
        return original(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    summary = []
    for alpha in (0, 0.05, 0.2, 0.8):
        row = {"alpha": alpha, "tail_fraction": 0.2, "repeat_count": 5, "steps": 20000}
        for name in ("k_relative_error", "shape_error", "fit_excess", "penalty_excess"):
            row[f"{name}_mean"] = 0.01 + alpha
            row[f"{name}_std"] = 0.005
        summary.append(row)
    paths = plot_spectra(summary, tmp_path, 0.001)
    assert all(path.stat().st_size > 0 for path in paths)
    figure = captured[0]
    assert len(figure.axes) == 4
    assert all(axis.get_xlabel() == r"Spectral half-width $\alpha$" for axis in figure.axes)
    assert "exact fitting" in figure.axes[-1].get_title()
    text = " ".join(item.get_text() for item in figure.texts)
    assert "[1-\\alpha,1+\\alpha]" in text
    assert "final 20%" in text
    assert "standard deviation across repeats" in text
    assert "5 repeats per spectrum; 20,000 updates" in text
