import numpy as np
import pytest
import torch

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
