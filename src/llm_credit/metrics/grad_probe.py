"""Gradient-level credit-assignment probe: SNR and cosine alignment to solver-oracle g*.

Enforces equal group bucketing (`num_eval_groups`) so arms with different natural group
counts (e.g., 8 groups for RL vs. 64 prompts for OPD/OPSD) are compared without the 1/M
pure-noise SNR artifact.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _to_1d_numpy(vec) -> np.ndarray:
    if hasattr(vec, "detach"):
        vec = vec.detach().float().cpu().numpy()
    return np.asarray(vec, dtype=np.float64).reshape(-1)


def _rechunk_grads(grads: np.ndarray, num_eval_groups: int) -> np.ndarray:
    """Average gradient vectors evenly into `num_eval_groups` matched chunks."""
    m = len(grads)
    if num_eval_groups <= 0 or num_eval_groups >= m:
        return grads
    chunks = np.array_split(grads, num_eval_groups, axis=0)
    return np.stack([c.mean(axis=0) for c in chunks if len(c) > 0], axis=0)


def compute_grad_snr_and_oracle_cosine(
    per_group_grads: Sequence,
    oracle_grad=None,
    num_eval_groups: int | None = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute policy-gradient SNR and cosine similarity to the exact solver-oracle gradient g*.

    Args:
        per_group_grads: List of M flattened gradient vectors evaluated on a frozen checkpoint.
        oracle_grad: Optional flattened gradient vector g* computed on the same rollouts using
            exact 1-step solver-oracle advantages A*_k.
        num_eval_groups: Optional fixed number of chunks to re-bucket gradients into so SNR is
            strictly comparable across arms with different prompt/group counts.
    """
    if not per_group_grads:
        return {}

    grads = np.stack([_to_1d_numpy(g) for g in per_group_grads], axis=0)
    if num_eval_groups is not None:
        grads = _rechunk_grads(grads, num_eval_groups)

    mean_g = grads.mean(axis=0)
    signal_sq = float(np.dot(mean_g, mean_g))
    grad_norm = float(np.sqrt(signal_sq))

    out: dict[str, float] = {
        "grad_probe/grad_norm": grad_norm,
        "grad_probe/num_groups": float(len(grads)),
    }

    if len(grads) >= 2:
        diffs = grads - mean_g[None, :]
        # Unbiased sample variance across groups (ddof=1)
        noise_sq = float(np.sum(diffs * diffs) / (len(grads) - 1))
        out["grad_probe/grad_snr"] = float(signal_sq / (noise_sq + eps))
        out["grad_probe/grad_noise_norm"] = float(np.sqrt(noise_sq))

    if oracle_grad is not None:
        g_star = _to_1d_numpy(oracle_grad)
        g_star_norm = float(np.linalg.norm(g_star))
        if grad_norm > eps and g_star_norm > eps:
            cos_sim = float(np.dot(mean_g, g_star) / (grad_norm * g_star_norm))
        else:
            cos_sim = 0.0
        out["grad_probe/oracle_cosine"] = cos_sim

    return out
