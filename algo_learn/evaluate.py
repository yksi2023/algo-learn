"""Deterministic matrix diagnostics; evaluation consumes no random samples."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch


def _flat_batch_penalty(rate, cov_left, cov_right, cross, batch_size):
    """E[gᵀΛg] for the batch mean of row-stacked gradients 2 left ⊗ right."""
    rows, cols = cross.shape
    blocks = rate.reshape(rows, cols, rows, cols)
    # The mean outer product is cross. The two other Gaussian fourth-moment
    # pairings give its covariance, which batch averaging divides by batch_size.
    mean = cross.reshape(-1)
    mean_term = mean @ rate @ mean
    cov_term = (
        torch.einsum("ijkl,ik,jl->", blocks, cov_left, cov_right)
        + torch.einsum("ijkl,il,kj->", blocks, cross, cross)
    )
    return 4 * (mean_term + cov_term / batch_size)


def expected_gradient_penalty(
    problem: Mapping[str, Any], rule: Mapping[str, Any],
    W1: torch.Tensor, W2: torch.Tensor, batch_size: int,
) -> float:
    """Expected weighted squared batch gradient, including fitting residuals.

    Uses Gaussian input fourth moments and independent zero-mean label noise.
    The batch loss averages independent samples. At W2 @ W1 = V, this equals
    the single-sample penalty in theory.py divided by batch_size.
    """
    with torch.no_grad():
        def local(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device=W1.device, dtype=W1.dtype)

        Sigma_x, Sigma_epsilon = local(problem["Sigma_x"]), local(problem["Sigma_epsilon"])
        Lambda1, Lambda2 = local(rule["Lambda1"]), local(rule["Lambda2"])
        residual = W2 @ W1 - local(problem["V"])
        covariance = residual @ Sigma_x @ residual.T + Sigma_epsilon
        cross = residual @ Sigma_x
        if rule.get("space") == "parameters":
            # The two outer products are (W2ᵀ error) xᵀ and error (W1 x)ᵀ.
            first = _flat_batch_penalty(
                Lambda1, W2.T @ covariance @ W2, Sigma_x, W2.T @ cross, batch_size
            )
            second = _flat_batch_penalty(
                Lambda2, covariance, W1 @ Sigma_x @ W1.T, cross @ W1.T, batch_size
            )
            return float(first + second)
        weighted_output = W2 @ Lambda1 @ W2.T
        gram = W1.T @ W1
        base = (
            torch.trace(Sigma_x) * torch.trace(weighted_output @ covariance)
            + torch.trace(gram @ Sigma_x) * torch.trace(Lambda2 @ covariance)
        )
        mean_term = (
            torch.trace(cross.T @ weighted_output @ cross)
            + torch.trace(gram @ cross.T @ Lambda2 @ cross)
        )
        return float(4 * (base / batch_size + (1 + 1 / batch_size) * mean_term))


def evaluate(
    W1: torch.Tensor, W2: torch.Tensor, problem: Mapping[str, Any],
    rule: Mapping[str, Any], target: Mapping[str, Any], *, batch_size: int, eta: float,
) -> dict[str, float]:
    """Return fitting error, eta-scaled gradient penalty, and Gram errors.

    ``shape_error`` is NaN when W1 is exactly zero: trace normalization is
    undefined there. The other diagnostics remain defined. No inverse of
    the potentially rank-deficient Gram matrix is taken.
    """
    with torch.no_grad():
        def local(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device=W1.device, dtype=W1.dtype)

        V = local(problem["V"])
        Sigma_x_sqrt = local(problem["Sigma_x_sqrt"])
        K_theory = local(target["K_theory"])
        target_norm = torch.linalg.vector_norm(K_theory)
        target_trace = torch.trace(K_theory)
        if rule.get("space") == "parameters":
            K = W1.T @ local(target["Gamma2"]) @ W1
        else:
            K = W1.T @ W1
        fit_excess = ((W2 @ W1 - V) @ Sigma_x_sqrt).square().sum()
        k_relative_error = torch.linalg.vector_norm(K - K_theory) / target_norm
        trace = float(torch.trace(K))
        shape_error = (
            float(torch.linalg.vector_norm(K / trace - K_theory / target_trace))
            if trace > 0 else math.nan
        )
        return {
            "fit_excess": float(fit_excess),
            "population_loss": float(fit_excess + torch.trace(local(problem["Sigma_epsilon"]))),
            "entropy": eta * expected_gradient_penalty(problem, rule, W1, W2, batch_size),
            "k_relative_error": float(k_relative_error),
            "shape_error": shape_error,
        }
