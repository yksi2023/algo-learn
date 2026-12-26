"""Mathematics, CUDA execution, and exact checkpoint continuation."""
import copy
import csv

import pytest
import torch

from algo_learn.evaluate import evaluate
from algo_learn.problem import make_problem, make_rule, sample_batch
from algo_learn.theory import compute_target
from algo_learn import train as training


def small_config(tmp_path, run_id="check", *, steps=10, eval_every=3, checkpoint_every=4):
    return {
        "problem": {
            "dimensions": {"d": 5, "m": 3, "h": 2, "rank": 2},
            "V": {"kind": "svd", "spectrum": "linear", "max": 2.0, "min": 1.0},
            "Sigma_x": {"kind": "spd", "spectrum": "linear", "min": 0.5, "max": 1.5},
            "Sigma_epsilon": {"kind": "spd", "spectrum": "linear", "min": 0.8, "max": 1.2},
        },
        "rules": {"sgd": {"Lambda1": {"kind": "identity"}, "Lambda2": {"kind": "identity"}}},
        "train": {"eta": 0.001, "batch_size": 7, "steps": steps, "init_scale": 0.1,
                  "logging": {"eval_every": eval_every, "checkpoint_every": checkpoint_every, "tail_fraction": 0.2}},
        "seeds": {"problem": 11, "init": 101, "data": 201},
        "runtime": {"device": "cuda:0", "dtype": "float64", "records_dir": str(tmp_path),
                    "run_id": run_id, "suite_id": "checks"},
        "rule_name": "sgd", "repeat": 0,
    }


def build_task(config, *, space="rows"):
    problem = make_problem(config)
    rule = make_rule(config["rules"]["sgd"], problem, space=space)
    return problem, rule, compute_target(problem, rule)


def history(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("batched", [False, True])
def test_updates_match_autograd(batched):
    rng = torch.Generator().manual_seed(123)
    shape = (3,) if batched else ()
    W1 = torch.randn((*shape, 2, 5), generator=rng, dtype=torch.float64)
    W2 = torch.randn((*shape, 3, 2), generator=rng, dtype=torch.float64)
    X = torch.randn((*shape, 7, 5), generator=rng, dtype=torch.float64)
    Y = torch.randn((*shape, 7, 3), generator=rng, dtype=torch.float64)
    first = torch.tensor([[1., .2], [.2, 2.]], dtype=torch.float64)
    second = torch.tensor([[2., .2, .1], [.2, 1., .3], [.1, .3, 1.5]], dtype=torch.float64)
    for _ in range(2):
        u, v = W1.clone().requires_grad_(), W2.clone().requires_grad_()
        loss = (X @ u.mT @ v.mT - Y).square().sum() / 7
        g1, g2 = torch.autograd.grad(loss, (u, v))
        expected1, expected2 = u - .001 * first @ g1, v - .001 * second @ g2
        training.train_step(W1, W2, X, Y, {"Lambda1": first, "Lambda2": second}, .001)
        torch.testing.assert_close(W1, expected1, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(W2, expected2, rtol=1e-12, atol=1e-12)


def test_parameter_space_updates_match_autograd(tmp_path):
    problem = make_problem(small_config(tmp_path))
    spec = {"kind": "spd", "min": 0.3, "max": 1.7}
    rule = make_rule({"Lambda1": spec, "Lambda2": spec}, problem, space="parameters")
    rng = torch.Generator().manual_seed(123)
    W1, W2, X, Y = [torch.randn(3, *shape, generator=rng, dtype=torch.float64)
                     for shape in ((2, 5), (3, 2), (7, 5), (7, 3))]
    u, v = W1.clone().requires_grad_(), W2.clone().requires_grad_()
    loss = (X @ u.mT @ v.mT - Y).square().sum() / X.shape[-2]
    gradients = torch.autograd.grad(loss, (u, v))
    training.train_step(W1, W2, X, Y, rule, .001)
    for actual, initial, gradient, name in zip((W1, W2), (u, v), gradients, ("Lambda1", "Lambda2")):
        rows, columns = initial.shape[-2:]
        blocks = rule[name].reshape(rows, columns, rows, columns)
        expected = initial - .001 * torch.einsum("ijab,nab->nij", blocks, gradient)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


def test_diagonal_parameter_step_matches_dense_on_cuda(tmp_path):
    config = small_config(tmp_path)
    problem = make_problem(config)
    spec = {"kind": "diagonal", "min": 0.2, "max": 1.8}
    rule = training._on_device(make_rule({"Lambda1": spec}, problem, space="parameters"), "cuda")
    fast = training._training_rule(rule)
    assert fast["Lambda1"].ndim == fast["Lambda2"].ndim == 1
    W1, W2 = (x.cuda() for x in training.initialize(problem, config, torch.Generator().manual_seed(101)))
    expected1, expected2 = W1.clone(), W2.clone()
    X, Y = (x.cuda() for x in sample_batch(problem, 16, torch.Generator().manual_seed(201)))
    training.train_step(W1, W2, X, Y, fast, 0.001)
    training.train_step(expected1, expected2, X, Y, rule, 0.001)
    assert torch.equal(W1, expected1) and torch.equal(W2, expected2)


@pytest.mark.parametrize("use_graph", [False, True])
def test_resume_matches_whole_run(tmp_path, use_graph):
    # Split and logging boundaries deliberately do not divide the graph length.
    config = small_config(tmp_path, "whole", steps=777, eval_every=300, checkpoint_every=350)
    config["train"]["cuda_graph"] = use_graph
    task = build_task(config, space="parameters" if use_graph else "rows")
    whole = training.train(*task, config)
    split = copy.deepcopy(config)
    split["runtime"]["run_id"] = "split"
    split["train"]["steps"] = 369
    saved = training.train(*task, split)
    with (tmp_path / 'split.csv').open('a') as f:
        f.write('999,1,1,1,1,1,1\n')
    split["train"]["steps"] = 777
    resumed = training.train(*task, split, state=saved)
    for key in ("W1", "W2", "data_rng_state"):
        assert torch.equal(whole[key], resumed[key]), key
    rows = history(tmp_path/'split.csv')
    assert [int(r['step']) for r in rows] == sorted([*range(0, 751, 50), 369, 777])
    assert 'history' not in resumed and 'snapshots' not in resumed
    assert resumed['sampling_device'] == 'cuda'
    computed = evaluate(resumed['W1'], resumed['W2'], *task,
                        batch_size=7, eta=.001)
    for name, value in computed.items():
        assert float(rows[-1][name]) == pytest.approx(value, rel=1e-10)


def test_graph_and_eager_match_and_logging_does_not_change_rng(tmp_path):
    config = small_config(tmp_path, 'graph', steps=515, eval_every=256, checkpoint_every=512)
    task = build_task(config)
    graph = training.train(*task, config)
    config['runtime']['run_id'] = 'eager'
    config['train']['cuda_graph'] = False
    config['train']['logging']['eval_every'] = 37
    config['train']['logging']['dense_early'] = True
    eager = training.train(*task, config)
    for key in ('W1', 'W2', 'data_rng_state'):
        assert torch.equal(graph[key], eager[key]), key


def test_paired_rules_share_initialization_and_cuda_samples(tmp_path):
    config = small_config(tmp_path, 'first', steps=260, eval_every=256, checkpoint_every=256)
    p, r, t = build_task(config)
    before = torch.random.get_rng_state().clone()
    first = training.train(p, r, t, config)
    config['runtime']['run_id'] = 'second'
    r = {'Lambda1': r['Lambda1'], 'Lambda2': 2*r['Lambda2']}
    second = training.train(p, r, compute_target(p,r), config)
    for key in ('initial_W1', 'initial_W2', 'data_rng_state'):
        assert torch.equal(first[key], second[key])
    assert not torch.equal(first['W2'], second['W2'])
    assert torch.equal(before, torch.random.get_rng_state())


def test_legacy_cpu_rng_resume(tmp_path):
    config = small_config(tmp_path, steps=12)
    p, r, t = build_task(config)
    w1,w2 = training.initialize(p,config,torch.Generator().manual_seed(101))
    initial1,initial2 = w1.clone(),w2.clone()
    rng = torch.Generator().manual_seed(201)
    a,b = w1.cuda(),w2.cuda()
    dr = {k:v.cuda() for k,v in r.items()}
    saved = None
    for n in range(1,13):
        x,y = sample_batch(p,7,rng)
        training.train_step(a,b,x.cuda(),y.cuda(),dr,.001)
        if n == 5:
            saved = dict(format_version=1, W1=a.cpu(), W2=b.cpu(), step=n,
                         initial_W1=initial1, initial_W2=initial2,
                         data_rng_state=rng.get_state(), elapsed_seconds=0,
                         history=[dict(step=5, **evaluate(a,b,p,r,t,batch_size=7,eta=.001), elapsed_seconds=0)])
    resumed = training.train(p,r,t,config,state=saved)
    assert torch.equal(resumed['W1'], a.cpu())
    assert torch.equal(resumed['W2'], b.cpu())
    assert torch.equal(resumed['data_rng_state'],rng.get_state())
    assert resumed['sampling_device'] == 'cpu'


def test_divergence_retains_checkpoint(tmp_path,monkeypatch):
    config=small_config(tmp_path,steps=8,eval_every=1,checkpoint_every=3)
    task=build_task(config)
    count=0
    def bad_batch(problem,n,rng):
        nonlocal count
        count+=1
        x,y=sample_batch(problem,n,rng)
        if count==5: y.fill_(float('inf'))
        return x,y
    monkeypatch.setattr(training,'sample_batch',bad_batch)
    with pytest.raises(FloatingPointError,match='Step 5'):
        training.train(*task,config)
    saved=torch.load(tmp_path/'check.pt',weights_only=True)
    assert saved['step']==3
    assert torch.isfinite(saved['W1']).all()
    assert history(tmp_path/'check.csv')[-1]['step']=='4'


@pytest.mark.parametrize("step,every,expected", [(0,10000,50), (19950,10000,20000), (19999,10000,20000), (20000,10000,21000), (999999,10000,1000000), (1000000,10000,1010000), (100,20,120)])
def test_recording_schedule(step,every,expected):
    assert training.next_evaluation(step,every)==expected


def test_dense_early_schedule_for_log_axis():
    steps = [0]
    while steps[-1] < 1050:
        steps.append(training.next_evaluation(steps[-1], 10000, dense_early=True))
    assert steps == [*range(11), *range(15, 101, 5), *range(110, 1001, 10), 1050]
