"""Gradient balance in bias-free linear and ReLU teacher-student networks."""

import torch

from problem import DTYPE, sample_weights


def make_problem(config):
    task = config["problem"]
    rng = torch.Generator().manual_seed(config["seeds"]["problem"])
    teacher = sample_weights(task["widths"], rng)
    return {"teacher": teacher, "noise_std": task["noise_std"]}


def make_rule(config, problem):
    """Store only the diagonal, reshaped like each layer's weights."""
    rng = torch.Generator().manual_seed(config["seeds"]["rates"])
    bounds = config["diagonal"]
    rates = []
    for weight in problem["teacher"]:
        rate = torch.empty_like(weight).uniform_(bounds["min"], bounds["max"], generator=rng)
        rates.append(rate / rate.mean())
    return {"activation": config["rule_name"], "rates": rates}


def forward(weights, x, activation):
    layers = [x]
    for weight in weights[:-1]:
        hidden = layers[-1] @ weight.T
        layers.append(hidden.relu() if activation == "relu" else hidden)
    return layers + [layers[-1] @ weights[-1].T]


def gradients(weights, x, y, activation):
    """One gradient per mini-batch, with an optional leading evaluation-batch axis."""
    layers = forward(weights, x, activation)
    error = (2 / x.shape[-2]) * (layers[-1] - y)
    grads = []
    for i in reversed(range(len(weights))):
        grads.append(error.mT @ layers[i])
        if i:
            error = error @ weights[i]
            if activation == "relu":
                error *= layers[i] > 0
    return layers[-1], grads[::-1]


def balance_metrics(grads, rates):
    """Take expectations before forming any ratios. Exclude zero/zero pairs."""
    energy = [rate * g.square().mean(dim=0) for g, rate in zip(grads, rates)]
    # Incoming weights are a row of W_i, outgoing weights a column of W_{i+1}.
    incoming = torch.cat([e.sum(dim=1) for e in energy[:-1]])
    outgoing = torch.cat([e.sum(dim=0) for e in energy[1:]])
    totals = torch.stack([e.sum() for e in energy])

    def imbalance(a, b):
        return ((a - b).abs() / (a + b)).nanmean()

    return {
        "neuron_imbalance": float(imbalance(incoming, outgoing)),
        "layer_imbalance": float(imbalance(totals[:-1], totals[1:])),
        "inactive_neurons": int(((incoming + outgoing) == 0).sum()),
    }


def prepare(weights, problem, rule, config, rng):
    """Use fresh training samples and the same independent evaluation set at every step."""
    train = config["train"]
    device = weights[0].device
    teacher = [w.to(device) for w in problem["teacher"]]
    rates = [r.to(device) for r in rule["rates"]]
    activation = rule["activation"]

    def sample(generator, *shape):
        x = torch.randn(*shape, teacher[0].shape[1], generator=generator, device=device, dtype=DTYPE)
        clean = forward(teacher, x, activation)[-1]
        noise = torch.randn(clean.shape, generator=generator, device=device, dtype=DTYPE)
        return x, clean + problem["noise_std"] * noise, clean

    def step():
        x, y, _ = sample(rng, train["batch_size"])
        _, grads = gradients(weights, x, y, activation)
        for weight, rate, grad in zip(weights, rates, grads):
            weight.addcmul_(grad, rate, value=-train["eta"])

    eval_rng = torch.Generator(device=device).manual_seed(config["seeds"]["evaluation"])
    x_eval, y_eval, clean_eval = sample(eval_rng, train["eval_batches"], train["batch_size"])

    def measure():
        prediction, grads = gradients(weights, x_eval, y_eval, activation)
        fit = (prediction - clean_eval).square().sum(dim=-1).mean()
        return {"fit_excess": float(fit), **balance_metrics(grads, rates)}

    return step, measure
