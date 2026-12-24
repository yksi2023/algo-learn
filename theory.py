"""The proposition's Gram matrix and one of its complete minimizer pairs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch


def _contract_layer_rates(Lambda1, Lambda2, Sigma_x, Sigma_epsilon):
    """Contract the input and output indices of the row-stacked layer rates."""
    d, m = Sigma_x.shape[0], Sigma_epsilon.shape[0]
    h = Lambda1.shape[0] // d
    Gamma1 = torch.einsum("iajb,ab->ij", Lambda1.reshape(h, d, h, d), Sigma_x)
    Gamma2 = torch.einsum("aibj,ab->ij", Lambda2.reshape(m, h, m, h), Sigma_epsilon)
    return Gamma1, Gamma2


def compute_target(problem: Mapping[str, Any], rule: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the unique Gram target for distinct positive weighted singular values."""
    rank = problem["rank"]
    weighted_V = problem["Sigma_epsilon_sqrt"] @ problem["V"] @ problem["Sigma_x_sqrt"]
    U, singular_values, Rh = torch.linalg.svd(weighted_V, full_matrices=False)
    threshold = max(problem["numerics"]["atol"], problem["numerics"]["rank_rtol"] * float(singular_values[0]))
    weighted_rank = int((singular_values > threshold).sum())
    if weighted_rank != rank:
        raise ValueError(f"Weighted V has numerical rank {weighted_rank}; expected {rank}")
    sigma, U, R = singular_values[:rank], U[:, :rank], Rh[:rank].T
    if rank > 1:
        threshold = problem["numerics"]["atol"] + problem["numerics"]["gap_rtol"] * float(sigma[0])
        if bool(((sigma[:-1] - sigma[1:]) <= threshold).any()):
            raise ValueError(
                "The weighted positive singular values are repeated or too close "
                f"(gap tolerance {threshold:.6g}). This pilot requires distinct "
                "weighted singular values to compare against a single Gram target."
            )
    if rule.get("space") == "parameters":
        Gamma1, Gamma2 = _contract_layer_rates(
            rule["Lambda1"], rule["Lambda2"], problem["Sigma_x"], problem["Sigma_epsilon"]
        )
        values, vectors = torch.linalg.eigh(Gamma2)
        Gamma2_sqrt = (vectors * values.sqrt()) @ vectors.T
        Gamma2_inv_sqrt = (vectors * values.rsqrt()) @ vectors.T
        A = Gamma2_sqrt @ Gamma1 @ Gamma2_sqrt
        mu, eigenvectors = torch.linalg.eigh(A)
        factors = sigma * mu[:rank].sqrt()
        min_penalty = 8 * float(factors.sum())
        effective = {"Gamma2": Gamma2, "Gamma2_sqrt": Gamma2_sqrt,
                     "Gamma2_inv_sqrt": Gamma2_inv_sqrt, "A": A}
    else:
        # Row-wise experiments use the ordinary Gram and the spectrum of Lambda1.
        mu, eigenvectors = torch.linalg.eigh(rule["Lambda1"])
        trace_x = float(torch.trace(problem["Sigma_x"]))
        trace_rule_noise = float(torch.trace(rule["Lambda2"] @ problem["Sigma_epsilon"]))
        factors = sigma * mu[:rank].sqrt()
        min_penalty = 8 * math.sqrt(trace_x * trace_rule_noise) * float(factors.sum())
        factors = math.sqrt(trace_x / trace_rule_noise) * factors
        effective = {}
    input_basis = problem["Sigma_x_inv_sqrt"] @ R
    return {
        "K_theory": (input_basis * factors) @ input_basis.T,
        "sigma": sigma, "mu": mu, "U": U, "R": R, "Q": eigenvectors[:, :rank],
        "min_penalty": min_penalty, **effective,
    }


def construct_minimizer(
    problem: Mapping[str, Any], rule: Mapping[str, Any], target: Mapping[str, Any] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct W1[h,d], W2[m,h] from the proposition, for algebra checks."""
    if target is None:
        target = compute_target(problem, rule)
    rank = problem["rank"]
    sigma, mu, Q, U, R = (target[key] for key in ("sigma", "mu", "Q", "U", "R"))
    B = (Q * (mu[:rank].pow(0.25) * sigma.sqrt())) @ R.T @ problem["Sigma_x_inv_sqrt"]
    C = problem["Sigma_epsilon_inv_sqrt"] @ (U * (mu[:rank].pow(-0.25) * sigma.sqrt())) @ Q.T
    if rule.get("space") == "parameters":
        return target["Gamma2_inv_sqrt"] @ B, C @ target["Gamma2_sqrt"]
    scale = (float(torch.trace(problem["Sigma_x"])) / float(torch.trace(rule["Lambda2"] @ problem["Sigma_epsilon"]))) ** 0.25
    return scale * B, C / scale


def gradient_penalty(
    problem: Mapping[str, Any], rule: Mapping[str, Any], W1: torch.Tensor, W2: torch.Tensor
) -> float:
    """Expected single-sample gradient penalty at an exact-fitting pair.

    The formula applies on W2 @ W1 = V. Reject off-constraint inputs so this
    helper cannot accidentally be interpreted as the penalty along training.
    """
    with torch.no_grad():
        def local(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device=W1.device, dtype=W1.dtype)

        if not torch.allclose(W2 @ W1, local(problem["V"]), rtol=problem["numerics"]["rtol"], atol=problem["numerics"]["atol"]):
            raise ValueError("gradient_penalty requires W2 @ W1 = V within the recorded tolerances")
        Sigma_x, Sigma_epsilon = local(problem["Sigma_x"]), local(problem["Sigma_epsilon"])
        Lambda1, Lambda2 = local(rule["Lambda1"]), local(rule["Lambda2"])
        if rule.get("space") == "parameters":
            Gamma1, Gamma2 = _contract_layer_rates(Lambda1, Lambda2, Sigma_x, Sigma_epsilon)
            return float(4 * (torch.trace(Sigma_epsilon @ W2 @ Gamma1 @ W2.T)
                              + torch.trace(Gamma2 @ W1 @ Sigma_x @ W1.T)))
        value = 4 * (
            torch.trace(Sigma_x) * torch.trace(Sigma_epsilon @ W2 @ Lambda1 @ W2.T)
            + torch.trace(Lambda2 @ Sigma_epsilon) * torch.trace(W1 @ Sigma_x @ W1.T)
        )
        return float(value)
