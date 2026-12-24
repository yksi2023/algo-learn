"""Integration checks for training, saved records and continuation."""

import json

import pytest
import torch
import yaml

import run
from plot import read_runs


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "environment_info", lambda device: {"device": device})
    config = {
        "problem": {
            "dimensions": {"d": 3, "m": 2, "h": 4, "rank": 2},
            "V": {"kind": "svd", "values": [2.0, 1.0]},
            "Sigma_x": {"kind": "identity"}, "Sigma_epsilon": {"kind": "identity"},
        },
        "rules": {
            "sgd": {"Lambda1": {"kind": "identity"}, "Lambda2": {"kind": "identity"}},
            "second_layer": {"Lambda1": {"kind": "identity"},
                             "Lambda2": {"kind": "scaled_identity", "scale": 2.0}},
        },
        "train": {"steps": 3, "logging": {"eval_every": 1, "checkpoint_every": 2}},
        "seeds": {"problem": 11, "init": [101, 102], "data": [201, 202]},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _args(config_path, records, *extra):
    return ["--config", str(config_path), "--run-id", "pilot", "--records", str(records), *extra]


def test_run_and_resume(config_path, tmp_path):
    records = tmp_path / "records"
    assert run.main(_args(config_path, records, "--repeat", "0")) == 0
    # Both rules start from identical weights and consume identical random draws.
    runs, skipped = read_runs(records, "pilot")
    assert len(runs) == 2 and not skipped
    first = torch.load(records / "pilot" / "pilot-sgd-0.pt", weights_only=True)
    second = torch.load(records / "pilot" / "pilot-second_layer-0.pt", weights_only=True)
    for key in ("initial_W1", "initial_W2", "data_rng_state"):
        assert torch.equal(first[key], second[key])
    assert not torch.equal(first["W2"], second["W2"])
    metadata = records / "pilot" / "pilot-sgd-0.json"
    before_resume = metadata.read_bytes()
    checkpoint = str(metadata.with_suffix(".pt"))
    with pytest.raises(ValueError, match="requires a CUDA GPU"):
        run.main(["--resume", checkpoint, "--device", "cpu"])
    assert metadata.read_bytes() == before_resume
    assert run.main(["--resume", checkpoint, "--until-step", "5"]) == 0
    meta = json.loads((records / "pilot" / "pilot-sgd-0.json").read_text())
    assert meta["status"] == "completed" and meta["last_step"] == 5
    assert meta["resume_history"][0]["from_step"] == 3
    assert sorted(item.steps for item in read_runs(records, "pilot")[0]) == [3, 5]
    before = (records / "pilot" / "pilot-sgd-0.pt").read_bytes()
    with pytest.raises(FileExistsError):
        run.main(_args(config_path, records, "--rule", "sgd", "--repeat", "0"))
    assert (records / "pilot" / "pilot-sgd-0.pt").read_bytes() == before


def test_failure_is_recorded(config_path, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise FloatingPointError("deliberate non-finite update")

    monkeypatch.setattr(run, "train", fail)
    records = tmp_path / "records"
    with pytest.raises(FloatingPointError):
        run.main(_args(config_path, records, "--rule", "sgd", "--repeat", "0"))
    meta = json.loads((records / "pilot" / "pilot-sgd-0.json").read_text())
    assert meta["status"] == "failed"
    assert read_runs(records, "pilot")[0] == []


def test_each_repeat_builds_its_own_matrices_and_target(config_path, tmp_path, monkeypatch):
    config = yaml.safe_load(config_path.read_text())
    spec = {"kind": "spd", "spectrum": "paired_uniform", "min": 0.5, "max": 1.5}
    config["rules"] = {"matrices": {
        "Lambda1": spec | {"seed": [17, 18]},
        "Lambda2": spec | {"seed": [23, 24]},
    }}
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(run, "prepare_runtime", lambda runtime: None)
    executed = []
    monkeypatch.setattr(run, "_execute", lambda problem, rule, target, config, metadata:
                        executed.append((rule, target, config)))
    assert run.main(_args(config_path, tmp_path / "records")) == 0
    assert len(executed) == 2
    for layer in ("Lambda1", "Lambda2"):
        assert not torch.equal(executed[0][0][layer], executed[1][0][layer])
    assert not torch.equal(executed[0][1]["K_theory"], executed[1][1]["K_theory"])
    assert [item[2]["rules"]["matrices"]["Lambda1"]["seed"] for item in executed] == [17, 18]


def test_cpu_is_rejected_before_creating_records(config_path, tmp_path):
    records = tmp_path / "records"
    with pytest.raises(ValueError, match="requires a CUDA GPU"):
        run.main(_args(config_path, records, "--device", "cpu"))
    assert not records.exists()


def test_unavailable_cuda_is_rejected_before_creating_records(config_path, tmp_path, monkeypatch):
    def unavailable(device):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "get_device_properties", unavailable)
    records = tmp_path / "records"
    with pytest.raises(RuntimeError, match="CUDA"):
        run.main(_args(config_path, records, "--device", "cuda:0"))
    assert not records.exists()


def test_resume_arguments_are_unambiguous():
    with pytest.raises(SystemExit) as error:
        run.main(["--resume", "saved.pt", "--steps", "10"])
    assert error.value.code == 2


def test_fork_uses_weights_with_new_config_and_does_not_touch_source(config_path, tmp_path):
    records = tmp_path / 'records'
    run.main(_args(config_path, records, '--rule', 'sgd', '--repeat', '0'))
    path = records / 'pilot/pilot-sgd-0.pt'
    original = path.read_bytes()
    source = torch.load(path, weights_only=True)
    config = yaml.safe_load(config_path.read_text())
    config['train']['eta'] = .002
    config_path.write_text(yaml.safe_dump(config))
    run.main(['--config', str(config_path), '--run-id', 'fork', '--records', str(records),
              '--from-checkpoint', str(path), '--rule', 'sgd', '--repeat', '0'])
    child = torch.load(records / 'fork/fork-sgd-0.pt', weights_only=True)
    assert child['step'] == 3
    assert child['config']['train']['eta'] == .002
    assert torch.equal(child['initial_W1'], source['W1'])
    assert torch.equal(child['initial_W2'], source['W2'])
    assert path.read_bytes() == original
    run.main(['--resume', str(records/'fork'), '--until-step', '5'])
    assert torch.load(records/'fork/fork-sgd-0.pt', weights_only=True)['step'] == 5


def test_balance_pairs_and_exact_continuation(tmp_path):
    config = run.load_config("configs/config_balance.yaml")
    assert len(run.expand_runs(config, "all", tmp_path)) == 10
    config["train"]["eval_batches"] = 8
    split = run.expand_runs(config, "split", tmp_path, repeat=0, steps=1071)
    run.run_new(split)
    folder = tmp_path / "split"
    run.main(["--resume", str(folder), "--until-step", "1246"])

    # A different evaluation schedule and eager execution must preserve the trajectory.
    config["train"]["cuda_graph"] = False
    config["train"]["logging"]["dense_early"] = False
    run.run_new(run.expand_runs(config, "whole", tmp_path, repeat=0, steps=1246))
    states = [torch.load(path, weights_only=True) for path in sorted(folder.glob("*.pt"))]
    linear, relu = states
    for key in ("initial_W1", "initial_W2", "initial_W3", "data_rng_state"):
        assert torch.equal(linear[key], relu[key])
    for a, b in zip(linear["rule"]["rates"], relu["rule"]["rates"]):
        assert torch.equal(a, b)
        assert a.mean().item() == pytest.approx(1)
    assert not torch.equal(linear["W3"], relu["W3"])

    for state in states:
        name = state["config"]["rule_name"]
        whole = torch.load(tmp_path / "whole" / f"whole-{name}-0.pt", weights_only=True)
        for key in ("W1", "W2", "W3", "data_rng_state"):
            assert torch.equal(state[key], whole[key])
    for resumed, reference in zip(read_runs(tmp_path, "split")[0], read_runs(tmp_path, "whole")[0]):
        steps = [row["step"] for row in resumed.rows]
        assert steps.count(1071) == 1 and steps[-1] == 1246
        for metric in ("neuron_imbalance", "layer_imbalance", "inactive_neurons", "fit_excess"):
            assert resumed.rows[-1][metric] == reference.rows[-1][metric]
