"""Unified PyTorch policy-gradient / reverse-KL loss over per-token credits w_t."""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional for pure-CPU unit tests
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


@dataclass
class LossOutput:
    loss: object  # torch.Tensor
    pg_loss: float
    kl_loss: float
    clip_frac: float
    mean_entropy: float


def compute_policy_loss(
    new_logprobs,
    old_logprobs,
    token_credits,
    mask,
    clip_eps: float = 0.2,
    ref_logprobs=None,
    kl_beta: float = 0.0,
    entropies=None,
) -> LossOutput:
    """Unified clipped policy-gradient / on-policy distillation loss.

    Args:
        new_logprobs: [B, T] current policy log pi_theta(a_t | s_t)
        old_logprobs: [B, T] behavior policy log pi_old(a_t | s_t)
        token_credits: [B, T] unified per-token credit w_t (detached)
        mask: [B, T] float/bool mask (1 on generated assistant tokens, 0 elsewhere)
        clip_eps: PPO/GRPO clipping epsilon
        ref_logprobs: optional [B, T] frozen reference policy logprobs
        kl_beta: coefficient for Schulman k3 KL penalty
        entropies: optional [B, T] token entropies for logging
    """
    if torch is None:
        raise ImportError("PyTorch is required for compute_policy_loss.")

    mask_f = mask.float()
    denom = mask_f.sum().clamp_min(1.0)

    log_ratio = new_logprobs - old_logprobs.detach()
    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
    w = token_credits.detach()

    surr1 = ratio * w
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * w
    pg_per_tok = -torch.minimum(surr1, surr2)
    pg_loss = (pg_per_tok * mask_f).sum() / denom

    clipped = ((ratio - 1.0).abs() > clip_eps).float()
    clip_frac = float(((clipped * mask_f).sum() / denom).item())

    kl_loss = torch.zeros((), device=new_logprobs.device, dtype=new_logprobs.dtype)
    if ref_logprobs is not None and kl_beta > 0.0:
        # Schulman unbiased low-variance k3 KL estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1
        delta = (ref_logprobs.detach() - new_logprobs).clamp(-20.0, 20.0)
        k3 = torch.exp(delta) - delta - 1.0
        kl_loss = (k3 * mask_f).sum() / denom

    total_loss = pg_loss + kl_beta * kl_loss

    mean_entropy = 0.0
    if entropies is not None:
        mean_entropy = float(((entropies.detach() * mask_f).sum() / denom).item())

    return LossOutput(
        loss=total_loss,
        pg_loss=float(pg_loss.item()),
        kl_loss=float(kl_loss.item()),
        clip_frac=clip_frac,
        mean_entropy=mean_entropy,
    )
