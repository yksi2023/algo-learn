"""Layer rates and absolute Gram predictions for deep linear regression with identity moments."""

import torch

from algo_learn.network import gradients
from algo_learn.problem import DTYPE, _child_seed, _generator, _orthogonal, _spectrum


def make_rule(config):
    """Use full parameter rates at the ends and Kronecker factors in between."""
    name = config["rule_name"]
    widths = config["problem"]["widths"]
    d, m = widths[0], widths[-1]
    hidden = widths[1:-1]
    dense = name == "dense"

    def draw(size, key, group):
        if name == "sgd":
            return torch.ones(size, dtype=DTYPE)
        seed = _child_seed(config["seeds"]["rates"], key)
        low, high = config["spectra"][group]
        spec = {"spectrum": "paired_uniform", "min": low, "max": high}
        values = _spectrum(spec, size, key, seed=seed, descending=False)
        if not dense:
            return values
        basis = _orthogonal(size, _generator(seed))
        return (basis * values) @ basis.T

    first = draw(hidden[0] * d, "first", "ends")
    last = draw(m * hidden[-1], "last", "ends")
    # Equation (4): take the trace of each input block and sum diagonal output blocks.
    if dense:
        gamma1 = torch.einsum("iaja->ij", first.view(hidden[0], d, hidden[0], d))
        omega_last = torch.einsum("aiaj->ij", last.view(m, hidden[-1], m, hidden[-1]))
    else:
        first = first.view(hidden[0], d)
        last = last.view(m, hidden[-1])
        gamma1 = first.sum(dim=1).diag()
        omega_last = last.sum(dim=0).diag()

    gamma, omega = [gamma1], []
    rates = [first]
    for i, (cols, rows) in enumerate(zip(hidden, hidden[1:]), start=2):
        left = draw(rows, f"gamma_{i}", "interior")
        right = draw(cols, f"omega_{i-1}", "interior")
        gamma.append(left if dense else left.diag())
        omega.append(right if dense else right.diag())
        rates.append((left, right) if dense else torch.outer(left, right))
    omega.append(omega_last)
    rates.append(last)
    if name == "sgd":
        rates = [None] * len(rates)
    return {"name": name, "rates": rates, "gamma": gamma, "omega": omega}


def compute_target(problem, rule):
    """Theorem 1 and Corollaries 2–3, including the layer-dependent scale c_i."""
    rank = problem["rank"]
    _, sigma, Rt = torch.linalg.svd(problem["V"], full_matrices=False)
    sigma, Rt = sigma[:rank], Rt[:rank]
    metrics, norm_sq = [], []
    dense = rule["name"] in ("dense", "gaussian")
    ordinary = None if dense else []
    for gamma, omega in zip(rule["gamma"], rule["omega"]):
        if dense:
            values, basis = torch.linalg.eigh(omega)
            root = (basis * values.sqrt()) @ basis.T
            mu, Q = torch.linalg.eigh(root @ gamma @ root)
            # All eigenpairs enter M_i, but only the smallest r enter ||D_i||_F².
            B = root @ Q
            metrics.append((B * mu.rsqrt()) @ B.T)
        else:
            g, w = gamma.diagonal(), omega.diagonal()
            mu, order = (g * w).sort()
            if rule["name"] == "diagonal":
                tol = problem["numerics"]["gap_rtol"]
                if (mu[:rank+1].diff() <= tol * mu[-1]).any() or (-sigma.diff() <= tol * sigma[0]).any():
                    raise ValueError("Ordinary Gram prediction requires separated products and singular values")
            metrics.append((w / g).sqrt().diag())
            factors = sigma * (g / w).sqrt()[order[:rank]]
            ordinary.append((Rt.T * factors) @ Rt)
        norm_sq.append((sigma * mu[:rank].sqrt()).sum())

    norm_sq = torch.stack(norm_sq)
    scale = norm_sq.prod().pow(1 / (len(norm_sq) + 1))
    c = [value.sqrt() * norm_sq[:i].prod() / scale**(i+1) for i, value in enumerate(norm_sq)]
    common = (Rt.T * sigma) @ Rt
    weighted = [ci.square() * common for ci in c]
    if ordinary is not None:
        ordinary = [ci.square() * gram for ci, gram in zip(c, ordinary)]
    return {"M": metrics, "c": c, "weighted": weighted, "ordinary": ordinary}


@torch.no_grad()
def measure(weights, V, target):
    """Measure every prefix on device, transferring only the scalars to the host."""
    def relative(gram, prediction):
        return torch.linalg.norm(gram - prediction) / torch.linalg.norm(prediction)

    errors = {}
    P = weights[0]
    for i, weight in enumerate(weights[1:]):
        weighted = P.T @ target["M"][i] @ P
        errors[f"weighted_{i+1}"] = relative(weighted, target["weighted"][i])
        if target["ordinary"] is not None:
            errors[f"ordinary_{i+1}"] = relative(P.T @ P, target["ordinary"][i])
        P = weight @ P
    excess = (P - V).square().sum()
    values = {"population_loss": excess + V.shape[0], "fit_excess": excess, **errors}
    return dict(zip(values, torch.stack(list(values.values())).tolist()))


@torch.no_grad()
def train_step(weights, rates, x, y, eta):
    """Compute every gradient before updating any layer."""
    _, grads = gradients(weights, x, y, "linear")
    for weight, grad, rate in zip(weights, grads, rates):
        if rate is None:
            weight.add_(grad, alpha=-eta)
        elif isinstance(rate, tuple):
            left, right = rate
            weight.addmm_(left @ grad, right, alpha=-eta)
        elif rate.shape == weight.shape:
            weight.addcmul_(grad, rate, value=-eta)
        else:
            weight.view(-1).addmv_(rate, grad.flatten(), alpha=-eta)


def prepare(weights, problem, rule, target, settings, rng):
    device = weights[0].device
    V = problem["V"].to(device)
    batch, eta = settings["batch_size"], settings["eta"]
    rates = []
    for rate in rule["rates"]:
        if isinstance(rate, tuple):
            rate = tuple(factor.to(device) for factor in rate)
        elif rate is not None:
            rate = rate.to(device)
        rates.append(rate)
    predictions = {k: [t.to(device) for t in ts] if ts is not None else None
                   for k, ts in target.items()}

    def step():
        x = torch.randn(batch, V.shape[1], device=device, dtype=DTYPE, generator=rng)
        noise = torch.randn(batch, V.shape[0], device=device, dtype=DTYPE, generator=rng)
        train_step(weights, rates, x, noise.addmm_(x, V.T), eta)

    return step, lambda: measure(weights, V, predictions)
