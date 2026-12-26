"""Plot deep linear networks at a shared snapshot, including weighted PRH."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.ticker import LogLocator, PercentFormatter

from plot import _save_figure, _write_summary


# Entries are (depth, hidden width). Keep the width comparison last.
NETWORKS = [(2, 64), (3, 64), (4, 64), (6, 64), (4, 32)]
RULES = {
    "sgd": ("Stochastic gradient descent", "#1666A5", "-", "o"),
    "diagonal": ("Random diagonal", "#C64E00", "--", "s"),
    "dense": ("Dense positive definite", "#00836D", "-.", "^"),
}
GAUSSIAN_RULES = {
    "sgd": RULES["sgd"],
    "gaussian": ("Random dense", "#C64E00", "--", "s"),
}
KERNELS = ("ordinary", "weighted", "shuffled")
STYLE = {
    "font.size": 12, "axes.titlesize": 14,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8492A2",
    "axes.axisbelow": True, "grid.color": "#DFE5EB", "text.color": "#172B40",
    "legend.frameon": False, "pdf.fonttype": 42,
}


def mean_sd(values):
    return values.mean(0), values.std(0, ddof=1 if len(values) > 1 else 0)


def history(folder, repeats, step):
    """Keep paired seeds together when averaging the errors over layers."""
    runs = []
    for repeat in repeats:
        rows = np.genfromtxt(folder / f"{repeat}.csv", names=True, delimiter=",", ndmin=1)
        runs.append(rows[(rows["step"] > 0) & (rows["step"] <= step)])
    data = np.stack(runs)
    errors = {
        metric: np.stack([data[key] for key in data.dtype.names if key.startswith(metric + "_")], axis=-1)
        for metric in ("weighted", "ordinary") if metric + "_1" in data.dtype.names
    }
    curves = (data["population_loss"], errors["weighted"].mean(-1))
    final = {metric: mean_sd(values[:, -1]) for metric, values in errors.items()}
    return data["step"][0], curves, final


def plot_errors(folders, repeats, step, output, rules=RULES):
    curves, panels = plt.subplots(2, 4, figsize=(14.6, 6.4), sharex=True, sharey="row")
    # Dense rates can yield more than one ordinary Gram, so compare weighted errors.
    metrics = ("weighted",) if "gaussian" in rules else ("ordinary", "weighted")
    layers, axes = plt.subplots(len(metrics), 1, figsize=(12.9, 1.3 + 2.7 * len(metrics)),
                                sharex=True, squeeze=False)
    axes = axes[:, 0]
    rows = []
    offset = 0
    ticks, labels = [], []
    for col, (depth, width) in enumerate(NETWORKS):
        x = offset + np.arange(1, depth)
        ticks.extend(x)
        labels.extend(range(1, depth))
        axes[0].text(x.mean(), 1.05, rf"$L={depth},\ h={width}$", ha="center",
                     transform=axes[0].get_xaxis_transform())
        if col:
            for ax in axes:
                ax.axvline(offset, color="#B9C5D1", lw=1)
        offset += depth
        for j, (rule, (name, color, style, marker)) in enumerate(rules.items()):
            steps, series, final = history(folders[rule, depth, width], repeats, step)
            if width == 64:
                for ax, values in zip(panels[:, col], series):
                    mean, sd = mean_sd(values)
                    ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=.16,
                                    lw=0, rasterized=True)
                    ax.plot(steps, mean, color=color, ls=style, lw=1.9, label=name, rasterized=True)
            for metric, (mean, sd) in final.items():
                if metric not in metrics:
                    continue
                ax = axes[metrics.index(metric)]
                shift = (j - (0.5 if metric == "ordinary" else (len(rules) - 1) / 2)) * .22
                ax.errorbar(x + shift, mean, yerr=sd, fmt=marker, ms=6, capsize=3,
                            label=name, color=color, lw=1.4)
                for i, (value, err) in enumerate(zip(mean, sd), 1):
                    rows.append(dict(rule=rule, depth=depth, width=width, layer=i,
                                     metric=metric, mean=value, sd=err))
    _write_summary(output / "layer_errors.csv", rows)
    note = "Mean ± SD across seeds" if len(repeats) > 1 else "Single seed"
    for ax, (depth, _) in zip(panels[0], NETWORKS):
        ax.set_title(f"{depth} layers", pad=9)
        ax.axhline(32, color="#566274", lw=1.4, ls=":", label="Noise floor = 32")
    for ax in panels.flat:
        ax.set_xscale("log")
        ax.set_xlim(1, step)
        ax.xaxis.set_major_locator(LogLocator(numticks=6))
        ax.grid()
    panels[0, 0].set_ylim(bottom=0)
    panels[0, 0].set_ylabel("Population loss")
    panels[1, 0].set_yscale("log")
    panels[1, 0].set_ylabel("Mean relative error\n" + r"$P_i^\top M_i P_i$")
    curves.legend(*panels[0, 0].get_legend_handles_labels(), ncol=4, loc="upper center")
    curves.text(.5, .025, f"Iteration   ·   Hidden width 64   ·   {note}", ha="center")
    curves.tight_layout(rect=(0, .04, 1, .94), h_pad=.75)
    _save_figure(curves, output, "curves")

    for metric, ax in zip(metrics, axes):
        kernel = r"$P_i^\top M_i P_i$" if metric == "weighted" else r"$P_i^\top P_i$"
        ax.set_ylabel("Relative error\n" + kernel)
        ax.grid(axis="y")
        errors = [r["mean"] for r in rows if r["metric"] == metric]
        if 0 < np.median(errors) < ax.dataLim.ymax / 10:
            # Keep zero visible even when one layer is orders of magnitude off.
            knee = 10 ** np.floor(np.log10(min(x for x in errors if x > 0)))
            ax.set_yscale("symlog", linthresh=knee, linscale=.7)
            ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:g}%")
            ax.set_ylim(min(0, ax.dataLim.ymin * 1.4), ax.dataLim.ymax * 1.5)
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(bottom=min(0, ax.dataLim.ymin * 1.1))
    axes[-1].set_xlim(.35, ticks[-1] + .65)
    axes[-1].set_xticks(ticks, labels)
    handles, names = axes[-1].get_legend_handles_labels()
    count = len(rules)
    layers.legend(handles[:count], names[:count], ncol=count, loc="upper center")
    layers.text(.5, .025, f"Hidden layer   ·   {step:,} updates   ·   {note}", ha="center")
    layers.tight_layout(rect=(0, .04, 1, .94))
    _save_figure(layers, output, "layer_errors")


def shuffle_indices(widths):
    """One reproducible cycle per width, so no layer keeps its own index."""
    rng = np.random.default_rng(42)
    order = np.arange(len(widths))
    for width in np.unique(widths):
        group = rng.permutation(np.flatnonzero(np.asarray(widths) == width))
        order[group] = np.roll(group, 1)
    return order


def alignment(prefixes, metrics, order=None):
    """Pairwise Frobenius cosines of ordinary and weighted Grams, optionally shuffled."""
    matrices = []
    choices = [[None] * len(prefixes), metrics]
    if order is not None:
        choices.append([metrics[k] for k in order])
    for weights in choices:
        grams = torch.stack([p.T @ p if m is None else p.T @ m @ p
                             for p, m in zip(prefixes, weights)]).flatten(1)
        unit = grams / torch.linalg.vector_norm(grams, dim=1, keepdim=True)
        matrices.append((unit @ unit.T).clamp(0, 1).numpy())
    return np.stack(matrices)


def compare_layers(keys, scores):
    """Change one of rule, depth or width, holding the other two and layer index fixed."""
    rows = []
    for dim, field in enumerate(("rule", "depth", "width")):
        pairs = [(a, b) for a, b in combinations(range(len(keys)), 2)
                 if [j for j in range(4) if keys[a][j] != keys[b][j]] == [dim]]
        a, b = zip(*pairs)
        # Average pairs within each seed first. Pairs are dependent.
        mean, sd = mean_sd(scores[:, :, a, b].mean(axis=-1))
        for k, metric in enumerate(KERNELS[:len(mean)]):
            rows.append(dict(varied=field, pairs=len(pairs), metric=metric, mean=mean[k], sd=sd[k]))
    return rows


def plot_alignment(folders, repeats, step, output, rules=RULES):
    keys = [(*key, i) for key in folders for i in range(1, key[1])]
    labels = [f"{rule}/L{depth}H{width}/{i}" for rule, depth, width, i in keys]
    order = None if "gaussian" in rules else shuffle_indices([key[2] for key in keys])
    scores = []
    for repeat in repeats:
        prefixes, metrics = [], []
        for folder in folders.values():
            state = torch.load(folder / "snapshots" / f"{repeat}-{step}.pt",
                               weights_only=True, map_location="cpu")
            weights = state["weights"]
            p = weights[0]
            prefixes.append(p)
            for w in weights[1:-1]:
                p = w @ p
                prefixes.append(p)
            metrics.extend(state["M"])
        scores.append(alignment(prefixes, metrics, order))
    scores = np.stack(scores)
    mean, sd = mean_sd(scores)
    rows = [dict(metric=metric, layer_a=label_a, layer_b=label_b,
                 mean=mean[k, a, b], sd=sd[k, a, b])
            for k, metric in enumerate(KERNELS[:len(mean)])
            for a, label_a in enumerate(labels) for b, label_b in enumerate(labels)]
    _write_summary(output / "alignment.csv", rows)
    _write_summary(output / "comparisons.csv", compare_layers(keys, scores))
    if "gaussian" in rules:
        plot_gaussian_alignment(mean, repeats, step, output)
        return

    # A shared square-root scale resolves small differences near perfect alignment.
    lower = min(mean.min(), .999)
    norm = FuncNorm((lambda t: -np.sqrt(1 - t), lambda t: 1 - t**2), lower, 1, clip=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.9), sharey=True)
    bounds = np.cumsum([depth - 1 for depth, _ in NETWORKS])
    size = bounds[-1]
    centers = size * np.arange(len(RULES)) + (size - 1) / 2
    names = ["SGD", "Diagonal", "Dense"]
    for ax, values, title in zip(axes, mean, ("Ordinary inner product", "Weighted inner product",
                                             r"Shuffled $M_i$")):
        image = ax.imshow(values, norm=norm, cmap="viridis", interpolation="nearest")
        ax.set_title(title, pad=10)
        ax.set_xticks(centers, names)
        ax.set_yticks(centers, names)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        for j in range(len(RULES)):
            for edge in bounds:
                at = j * size + edge - .5
                lw = 1.6 if edge == size else .35
                ax.axvline(at, lw=lw, color="white", alpha=.85)
                ax.axhline(at, lw=lw, color="white", alpha=.85)
    fig.subplots_adjust(left=.066, right=.914, top=.92, bottom=.19, wspace=.065)
    ticks = 1 - (1 - lower) * np.linspace(1, 0, 5)**2
    fig.colorbar(image, cax=fig.add_axes([.93, .234, .012, .64]), ticks=ticks,
                 format=f"%.{int(np.ceil(-np.log10(1 - lower))) + 2}f")
    fig.text(.5, .097, r"Network order within each rule     $L=2,3,4,6$ at width 64, then $L=4$ at width 32",
             ha="center")
    note = f"Mean across {len(repeats)} seeds" if len(repeats) > 1 else "Single seed"
    fig.text(.5, .04, f"{step:,} updates   ·   {note}   ·   Square-root scale for 1 − alignment",
             ha="center")
    _save_figure(fig, output, "alignment")


def plot_gaussian_alignment(mean, repeats, step, output):
    """One cell per pair of hidden layers, grouped by architecture then rule."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7), sharey=True)
    bounds = np.cumsum([depth - 1 for depth, _ in NETWORKS] * 2)
    centers = (np.r_[0, bounds[:-1]] + bounds - 1) / 2
    labels = [f"{depth}×{width}" for depth, width in NETWORKS] * 2
    for ax, values, title in zip(axes, mean, ("Ordinary inner product", "Weighted inner product")):
        image = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        ax.set_title(title, pad=10)
        ax.set_xticks(centers, labels, fontsize=9, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(centers, labels, fontsize=10)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for edge in bounds[:-1]:
            lw = 2 if edge == bounds[-1] / 2 else .55
            ax.axvline(edge - .5, lw=lw, color="white")
            ax.axhline(edge - .5, lw=lw, color="white")
        for x, label in ((.25, "SGD"), (.75, "Random dense")):
            ax.text(x, -.12, label, transform=ax.transAxes, ha="center", weight="bold")
            if ax == axes[0]:
                ax.text(-.125, 1 - x, label, transform=ax.transAxes, va="center",
                        weight="bold", rotation=90)
    fig.subplots_adjust(left=.073, right=.93, top=.93, bottom=.19, wspace=.06)
    fig.colorbar(image, ax=axes, fraction=.025, pad=.02, label="Alignment")
    note = f"Mean across {len(repeats)} seeds" if len(repeats) > 1 else "Single seed"
    fig.text(.5, .035, f"Depth × width, hidden layers in order   ·   {step:,} updates   ·   {note}",
             ha="center")
    _save_figure(fig, output, "alignment")


def paired_snapshots(folders, step):
    """A repeat is ready only when every rule and architecture has its snapshot."""
    common = set.intersection(*({p.stem for p in f.glob("snapshots/*.pt")} for f in folders))
    by_repeat = {}
    for name in common:
        repeat, snapshot = map(int, name.split("-"))
        by_repeat.setdefault(repeat, set()).add(snapshot)
    if step is None and by_repeat:
        step = max(set.intersection(*by_repeat.values()), default=None)
    return step, sorted(r for r, steps in by_repeat.items() if step in steps)


def pairing_settings(folder, repeat):
    """Repeat indices from separate suites can refer to different training samples."""
    config = json.loads((folder / f"{repeat}.json").read_text())["config"]
    seeds = [config["seeds"][k] for k in ("problem", "init", "data")]
    training = [config["train"][k] for k in ("eta", "batch_size", "init_scale")]
    return config["problem"], seeds, training


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sgd-run-id", help="Compare Gaussian rates with SGD from this existing suite")
    parser.add_argument("--records", type=Path, default=Path("records"))
    parser.add_argument("--step", type=int, help="Snapshot step (default: latest common snapshot)")
    args = parser.parse_args(argv)
    root = args.records / args.run_id
    rules = GAUSSIAN_RULES if args.sgd_run_id else RULES
    folders = {}
    for rule in rules:
        source = args.records / args.sgd_run_id if rule == "sgd" and args.sgd_run_id else root
        for depth, width in NETWORKS:
            folders[rule, depth, width] = source / f"L{depth}H{width}" / rule
    step, repeats = paired_snapshots(folders.values(), args.step)
    if not repeats:
        parser.error("No complete paired snapshot at the requested step")
    if args.sgd_run_id:
        for depth, width in NETWORKS:
            for repeat in repeats:
                sgd, dense = (pairing_settings(folders[name, depth, width], repeat) for name in rules)
                if sgd != dense:
                    parser.error(f"Unpaired SGD and Gaussian settings for L{depth}H{width}, repeat {repeat}")
    output = root / "figures" / str(step)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with plt.rc_context(STYLE):
        plot_errors(folders, repeats, step, output, rules)
        plot_alignment(folders, repeats, step, output, rules)
    print(f"Saved plots and statistics for repeats {repeats} in {output}")


if __name__ == "__main__":
    main()
