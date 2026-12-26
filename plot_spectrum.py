"""Compare theory agreement across mean-one learning-rate spectra.

Each repeat includes a fresh matrix pair, initialization, and data stream.
Time-series metrics are averaged over the configured final training interval.
The exact-fitting penalty diagnostic uses the final checkpoint, retaining W1
and applying the least Frobenius-norm correction of W2 that fits V exactly.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

from plot import COLORS, METRICS, RunRecord, _mean_std, _write_summary, gram_label, read_runs, summarize_curves, summarize_run
from algo_learn.theory import construct_minimizer, gradient_penalty


def checkpoint_diagnostics(state: dict) -> dict[str, float]:
    """Measure spectra, final factor selection, and exact-fitting penalty."""
    problem, rule, target = state["problem"], state["rule"], state["target"]
    W1, W2 = state["W1"], state["W2"]
    result = {}
    for name in ("Lambda1", "Lambda2"):
        eigenvalues = torch.linalg.eigvalsh(rule[name])
        mean = eigenvalues.mean()
        spread = eigenvalues.std(correction=0)
        result.update({
            f"{name}_minimum": float(eigenvalues[0]),
            f"{name}_maximum": float(eigenvalues[-1]),
            f"{name}_mean": float(mean),
            f"{name}_standard_deviation": float(spread),
            f"{name}_coefficient_of_variation": float(spread / mean),
            f"{name}_condition_number": float(eigenvalues[-1] / eigenvalues[0]),
        })

    corrected_W2 = W2 + (problem["V"] - W2 @ W1) @ torch.linalg.pinv(W1)
    penalty = gradient_penalty(problem, rule, W1, corrected_W2)
    theory_W1, _ = construct_minimizer(problem, rule, target)
    if rule.get("space") == "parameters":
        # In these coordinates the Gram is K and the selected columns belong to A.
        first = target["Gamma2_sqrt"] @ W1
        theory_first = target["Gamma2_sqrt"] @ theory_W1
        spectral_matrix = target["A"]
    else:
        first, theory_first, spectral_matrix = W1, theory_W1, rule["Lambda1"]
    mu, Q = target["mu"], target["Q"]
    trace = first.square().sum()
    rank = problem["rank"]
    # A tied cutoff does not define a unique excluded eigenspace.
    if rank == problem["h"]:
        excluded_fraction = 0.0
    elif mu[rank] - mu[rank - 1] <= problem["numerics"]["atol"] + problem["numerics"]["rtol"] * mu[-1]:
        excluded_fraction = math.nan
    else:
        excluded_fraction = float((first - Q @ (Q.T @ first)).square().sum() / trace)
    result.update({
        "K_trace": float(trace),
        "K_theory_trace": float(torch.trace(target["K_theory"])),
        "actual_weighted_eigenvalue": float((first * (spectral_matrix @ first)).sum() / trace),
        "theory_weighted_eigenvalue": float((theory_first * (spectral_matrix @ theory_first)).sum() / theory_first.square().sum()),
        "excluded_eigenvalue_fraction": excluded_fraction,
        "W2_correction_relative": float(torch.linalg.matrix_norm(corrected_W2 - W2) / torch.linalg.matrix_norm(W2)),
        "fit_after_correction": float(torch.linalg.matrix_norm(corrected_W2 @ W1 - problem["V"])),
        "penalty_after_correction": penalty,
        "minimum_penalty": target["min_penalty"],
        "penalty_excess": penalty / target["min_penalty"] - 1,
    })
    return result


def diagnose_run(run: RunRecord, suite_dir: Path) -> dict:
    spec = run.config["rules"][run.rule_name]["Lambda1"]
    alpha = 0.0 if spec["kind"] == "identity" else (spec["max"] - spec["min"]) / 2
    tail = summarize_run(run)
    state = torch.load(suite_dir / f"{run.run_id}.pt", map_location="cpu", weights_only=True)
    return {
        "run_id": run.run_id, "rule_name": run.rule_name, "repeat": run.repeat,
        "alpha": alpha, "steps": run.steps, "tail_fraction": run.tail_fraction,
        **{name: tail[f"{name}_mean"] for name in METRICS},
        **checkpoint_diagnostics(state),
    }


def summarize_spectra(diagnostics: list[dict]) -> list[dict]:
    """Give every matrix/initialization/data repeat equal weight."""
    result = []
    metadata = {"run_id", "rule_name", "repeat", "alpha", "steps", "tail_fraction"}
    for rule_name in sorted({row["rule_name"] for row in diagnostics}):
        group = [row for row in diagnostics if row["rule_name"] == rule_name]
        row = {key: group[0][key] for key in ("rule_name", "alpha", "steps", "tail_fraction")}
        row["repeat_count"] = len(group)
        for name in group[0]:
            if name not in metadata:
                row[f"{name}_mean"], row[f"{name}_std"] = _mean_std([item[name] for item in group])
        result.append(row)
    return sorted(result, key=lambda row: row["alpha"])


def plot_spectra(summary: list[dict], suite_dir: Path, eta: float, space: str = "rows") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), sharex=True)
    panels = (
        ("k_relative_error", r"$\frac{\|K-K_{\mathrm{theory}}\|_F}{\|K_{\mathrm{theory}}\|_F}$"),
        ("shape_error", r"$\left\|\frac{K}{\operatorname{tr}(K)}-\frac{K_{\mathrm{theory}}}{\operatorname{tr}(K_{\mathrm{theory}})}\right\|_F$"),
        ("fit_excess", r"$\mathbb{E}_x\|W_2W_1x-Vx\|_2^2$"),
        ("penalty_excess", "Gradient penalty / theoretical minimum − 1\n(final weights adjusted to exact fitting)"),
    )
    alpha = [row["alpha"] for row in summary]
    for axis, (name, title) in zip(axes.ravel(), panels, strict=True):
        mean = [row[f"{name}_mean"] for row in summary]
        deviation = [row[f"{name}_std"] for row in summary]
        axis.errorbar(alpha, mean, yerr=deviation, marker="o", linewidth=2,
                      markersize=6, capsize=4, color="tab:blue")
        lower = min(value - spread for value, spread in zip(mean, deviation, strict=True))
        upper = max(value + spread for value, spread in zip(mean, deviation, strict=True))
        axis.set_ylim(min(0, 1.1 * lower), 1.1 * upper if upper > 0 else 1)
        axis.set_title(title, fontsize=15 if name == "penalty_excess" else 20, pad=16)
        axis.set_xlabel(r"Spectral half-width $\alpha$")
        axis.tick_params(axis="x", labelbottom=True)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useOffset=False)
        axis.grid(alpha=0.2)
    heading = figure.suptitle("Spectrum spread and theory agreement", fontsize=21, y=0.995)
    heading.set_in_layout(False)
    figure.text(0.5, 0.935,
                r"$\Lambda_1,\Lambda_2$: eigenvalues in $[1-\alpha,1+\alpha]$, mean $1$; "
                + rf"$\eta={eta:g}$" + "\n"
                + f"{summary[0]['repeat_count']} repeats per spectrum; {summary[0]['steps']:,} updates",
                ha="center", va="center", fontsize=13)
    figure.text(0.5, 0.045,
                "Mean ± standard deviation across repeats;  " + gram_label(space),
                ha="center", fontsize=12)
    tail_percent = 100 * summary[0]["tail_fraction"]
    figure.text(0.5, 0.014,
                f"First three panels: final {tail_percent:g}% of updates. Last panel: final checkpoint.",
                ha="center", fontsize=11)
    figure.tight_layout(rect=(0, 0.075, 1, 0.91), pad=1, w_pad=1.3, h_pad=1.2)
    paths = [suite_dir / "spectrum_dependence.pdf", suite_dir / "spectrum_dependence.png"]
    for path in paths:
        figure.savefig(path, dpi=180)
    plt.close(figure)
    return paths


def plot_training_and_spectrum(
    curves: list[dict], summary: list[dict], suite_dir: Path, eta: float, space: str = "rows",
) -> list[Path]:
    """Put training trajectories beside their final-interval spectrum comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex="col")
    panels = (
        ("fit_excess", r"$\mathbb{E}_x\|W_2W_1x-Vx\|_2^2$"),
        ("k_relative_error", r"$\frac{\|K-K_{\mathrm{theory}}\|_F}{\|K_{\mathrm{theory}}\|_F}$"),
    )
    colors = COLORS
    alpha = [row["alpha"] for row in summary]
    for row_index, (name, title) in enumerate(panels):
        left, right = axes[row_index]
        right.plot(alpha, [row[f"{name}_mean"] for row in summary],
                   color="0.5", linewidth=1.5, zorder=1)
        for index, row in enumerate(summary):
            color = colors[index % len(colors)]
            group = [item for item in curves if item["rule_name"] == row["rule_name"]]
            left.errorbar(
                [item["step"] for item in group],
                [item[f"{name}_mean"] for item in group],
                yerr=[item[f"{name}_std"] for item in group],
                errorevery=max(1, math.ceil(len(group) / 12)),
                color=color, linewidth=1.8, elinewidth=1, capsize=2.5,
                label=rf"$\alpha={row['alpha']:g}$",
            )
            right.errorbar(row["alpha"], row[f"{name}_mean"],
                           yerr=row[f"{name}_std"], color=color,
                           marker="o", markersize=6, capsize=4, zorder=2)
        for axis in (left, right):
            axis.set_title(title, fontsize=21, pad=15)
            axis.tick_params(axis="x", labelbottom=True)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.grid(True, which="both", alpha=0.2)
        left.set_xlabel("Iteration")
        left.ticklabel_format(axis="x", style="plain", useOffset=False)
        right.set_xlabel(r"$\alpha$")
        upper = max(row[f"{name}_mean"] + row[f"{name}_std"] for row in summary)
        right.set_ylim(0, 1.1 * upper)
        right.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if name == "fit_excess":
            left.set_yscale("log")
        else:
            upper = max(upper, max(item[f"{name}_mean"] + item[f"{name}_std"] for item in curves))
            left.set_ylim(0, 1.1 * upper)
            right.set_ylim(left.get_ylim())
            left.yaxis.set_major_locator(MaxNLocator(nbins=5))
    heading = figure.suptitle("Training and theory agreement", fontsize=21, y=0.99)
    heading.set_in_layout(False)
    figure.text(0.5, 0.945,
                r"$\Lambda_1,\Lambda_2$: eigenvalues in $[1-\alpha,1+\alpha]$, mean $1$; "
                + rf"$\eta={eta:g}$", ha="center", fontsize=13)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
                           ncol=len(summary), frameon=False, fontsize=12, columnspacing=1.5)
    figure.text(0.5, 0.045,
                "Mean ± standard deviation across repeats;  " + gram_label(space),
                ha="center", fontsize=12)
    figure.text(0.5, 0.015,
                f"Right column: mean over the final {100 * summary[0]['tail_fraction']:g}% of iterations.",
                ha="center", fontsize=11)
    figure.canvas.draw()
    legend_bottom = legend.get_window_extent(figure.canvas.get_renderer()).transformed(figure.transFigure.inverted()).y0
    figure.tight_layout(rect=(0, 0.075, 1, legend_bottom - 0.01), pad=0.9, w_pad=1.4, h_pad=1)
    paths = [suite_dir / "training_and_spectrum.pdf", suite_dir / "training_and_spectrum.png"]
    for path in paths:
        figure.savefig(path, dpi=180)
    plt.close(figure)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--records", type=Path, default=Path("records"))
    args = parser.parse_args(argv)
    runs, skipped = read_runs(args.records, args.run_id)
    for message in skipped:
        print(message, file=sys.stderr)
    if not runs:
        parser.error(f"No completed runs have suite_id={args.run_id!r}")
    torch.set_num_threads(1)
    suite_dir = args.records / args.run_id
    diagnostics = [diagnose_run(run, suite_dir) for run in runs]
    summary = summarize_spectra(diagnostics)
    diagnostics_path = suite_dir / "spectrum_diagnostics.csv"
    summary_path = suite_dir / "spectrum_summary.csv"
    _write_summary(diagnostics_path, diagnostics)
    _write_summary(summary_path, summary)
    eta = runs[0].config["train"]["eta"]
    space = runs[0].config.get("learning_rate_space", "rows")
    paths = plot_spectra(summary, suite_dir, eta, space)
    paths += plot_training_and_spectrum(summarize_curves(runs), summary, suite_dir, eta, space)
    for path in [*paths, summary_path, diagnostics_path]:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
