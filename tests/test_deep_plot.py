import csv
import json

import numpy as np
import pytest
import torch

import plot_deep
from plot_deep import alignment, compare_layers, history, paired_snapshots, shuffle_indices


def test_weighted_alignment_and_shuffling():
    identity = torch.eye(2, dtype=torch.float64)
    scaled = torch.diag(torch.tensor([2., 1.], dtype=torch.float64))
    order = shuffle_indices([32, 64, 64, 32])
    assert order.tolist() == [3, 2, 1, 0]
    scores = alignment([3 * identity, scaled], [identity, scaled.inverse().square()], [1, 0])
    ordinary, weighted, shuffled = scores[:, 0, 1]
    assert ordinary == pytest.approx(5 / np.sqrt(34))
    assert weighted == pytest.approx(1.)
    assert shuffled == pytest.approx(8 / 17)


def test_paired_summary_changes_one_variable_and_averages_within_seed():
    keys = [("sgd", 2, 64, 1), ("dense", 2, 64, 1), ("sgd", 3, 64, 1),
            ("sgd", 3, 32, 1), ("sgd", 3, 64, 2), ("dense", 3, 64, 2)]
    scores = np.zeros((2, 3, len(keys), len(keys)))
    scores[:, 0, 0, 1] = [.2, .5]
    scores[:, 0, 4, 5] = [.6, .7]
    rows = [row for row in compare_layers(keys, scores) if row["metric"] == "ordinary"]
    assert [(r["varied"], r["pairs"]) for r in rows] == [("rule", 2), ("depth", 1), ("width", 1)]
    assert rows[0]["mean"] == pytest.approx(.5)
    assert rows[0]["sd"] == pytest.approx(np.sqrt(.02))


def test_shared_snapshot_step_and_layer_averages(tmp_path):
    folders = [tmp_path / "sgd", tmp_path / "dense"]
    for folder in folders:
        (folder / "snapshots").mkdir(parents=True)
        for repeat in (0, 1):
            (folder / "snapshots" / f"{repeat}-10.pt").touch()
            (folder / f"{repeat}.csv").write_text(
                "step,population_loss,weighted_1,weighted_2\n0,50,1,1\n"
                f"10,32,0.1,0.{3 + 2 * repeat}\n20,32,0,0\n"
            )
        (folder / "snapshots" / "0-20.pt").touch()
    (folders[0] / "snapshots" / "1-20.pt").touch()
    assert paired_snapshots(folders, None) == (10, [0, 1])
    assert paired_snapshots(folders, 20) == (20, [0])
    steps, (_, values), final = history(folders[1], [0, 1], 10)
    np.testing.assert_array_equal(steps, [10])
    np.testing.assert_allclose(values[:, 0], [.2, .3])
    mean, sd = final["weighted"]
    np.testing.assert_allclose(mean, [.1, .4])
    np.testing.assert_allclose(sd, [0, np.sqrt(.02)])


def test_gaussian_alignment_pairs_existing_sgd_snapshots(tmp_path, monkeypatch):
    # The two ordinary kernels differ, but applying each layer's metric cancels the scale.
    identity = torch.eye(2, dtype=torch.float64)
    scale = torch.diag(torch.tensor([2., 1.], dtype=torch.float64))
    metadata = {"config": {"seeds": {"problem": 1, "init": 2, "data": 3}, "problem": {},
                           "train": {"eta": .001, "batch_size": 16, "init_scale": 1}}}
    for suite, rule, first in (("old", "sgd", identity), ("new", "gaussian", scale)):
        for depth, width in plot_deep.NETWORKS:
            folder = tmp_path / suite / f"L{depth}H{width}" / rule
            (folder / "snapshots").mkdir(parents=True)
            (folder / "0.json").write_text(json.dumps(metadata))
            state = {"weights": [first] + [identity] * (depth - 1),
                     "M": [first.inverse().square()] * (depth - 1)}
            torch.save(state, folder / "snapshots/0-50.pt")
    monkeypatch.setattr(plot_deep, "plot_errors", lambda *args: None)
    monkeypatch.setattr(plot_deep, "_save_figure", lambda fig, *_: plot_deep.plt.close(fig))
    args = ["--records", str(tmp_path), "--run-id", "new", "--sgd-run-id", "old"]
    plot_deep.main(args)
    output = tmp_path / "new/figures/50"
    with (output / "alignment.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2 * 28**2
    with (output / "comparisons.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["varied"] == "rule"]
    assert [r["metric"] for r in rows] == ["ordinary", "weighted"]
    assert [float(r["mean"]) for r in rows] == pytest.approx([5 / np.sqrt(34), 1.])

    metadata["config"]["seeds"]["data"] += 1
    (folder / "0.json").write_text(json.dumps(metadata))
    with pytest.raises(SystemExit):
        plot_deep.main(args)
