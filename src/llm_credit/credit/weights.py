"""Unified per-token credit assignment w_t across all experimental arms.

Every arm populates `turn.token_credits` (length == turn.num_tokens):
- terminal_rl:            sparse terminal reward, gamma=1.0, flat trajectory advantage
- discounted_terminal_rl: sparse terminal reward, gamma<1.0, turn-level return-to-go (isolates gamma)
- discounted_dense_rl:    non-telescoping dense progress + win, gamma<1.0, turn-level return-to-go
- oracle_rl:              exact 1-step budget-aware oracle advantage (no backward blunder smearing)
- opsd / opd:             per-token reverse-KL credit log pi_teacher(a_t) - log pi_student(a_t)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from llm_credit.config import CreditConfig
from llm_credit.credit.types import Rollout


def _group_baseline(values: list[float], use_rloo: bool) -> list[float]:
    n = len(values)
    if n <= 1:
        return [0.0 for _ in values]
    total = sum(values)
    if use_rloo:
        return [(total - v) / (n - 1) for v in values]
    mean = total / n
    return [mean for _ in values]


def _discounted_returns(rewards: list[float], gamma: float) -> list[float]:
    out = [0.0] * len(rewards)
    running = 0.0
    for k in range(len(rewards) - 1, -1, -1):
        running = rewards[k] + gamma * running
        out[k] = running
    return out


def compute_oracle_turn_advantages(rollout: Rollout) -> list[float]:
    """Exact 1-step budget-aware solver-oracle step advantage A*_k for each turn."""
    return [t.step_result.oracle_step_advantage for t in rollout.turns]


def assign_credit_weights(
    rollouts: list[Rollout],
    config: CreditConfig,
    eps: float = 1e-6,
) -> list[Rollout]:
    """Compute and populate `turn.token_credits` in-place for all rollouts."""
    arm = config.arm

    if arm == "terminal_rl":
        _assign_terminal_rl(rollouts, config, eps=eps)
    elif arm == "discounted_terminal_rl":
        _assign_discounted_rl(rollouts, config, use_dense=False, eps=eps)
    elif arm == "discounted_dense_rl":
        _assign_discounted_rl(rollouts, config, use_dense=True, eps=eps)
    elif arm == "oracle_rl":
        _assign_oracle_rl(rollouts, config, eps=eps)
    elif arm in ("opsd", "opd"):
        _assign_distillation(rollouts, config)
    else:
        raise ValueError(f"Unknown credit arm: {arm}")

    return rollouts


def _assign_terminal_rl(
    rollouts: list[Rollout],
    config: CreditConfig,
    eps: float = 1e-6,
) -> None:
    groups: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        groups[r.group_id].append(r)

    raw_advs: list[tuple[Rollout, float]] = []
    for grp in groups.values():
        rewards = [r.total_terminal_reward for r in grp]
        baselines = _group_baseline(rewards, use_rloo=config.use_rloo)
        grp_std = float(np.std(rewards)) if len(rewards) > 1 else 1.0
        for r, rew, base in zip(grp, rewards, baselines):
            adv = rew - base
            if config.normalize_advantages and config.norm_scope == "group" and len(rewards) > 1:
                adv = adv / (grp_std + eps) if grp_std > eps else 0.0
            raw_advs.append((r, float(adv)))

    if config.normalize_advantages and config.norm_scope == "batch" and len(raw_advs) > 1:
        batch_std = float(np.std([a for _, a in raw_advs]))
        if batch_std > eps:
            raw_advs = [(r, a / (batch_std + eps)) for r, a in raw_advs]

    for r, adv in raw_advs:
        for turn in r.turns:
            turn.token_credits = [adv] * turn.num_tokens


def _assign_discounted_rl(
    rollouts: list[Rollout],
    config: CreditConfig,
    use_dense: bool,
    eps: float = 1e-6,
) -> None:
    returns_by_rollout: dict[str, list[float]] = {}
    for r in rollouts:
        step_rewards = [
            t.step_result.dense_reward if use_dense else t.step_result.terminal_reward
            for t in r.turns
        ]
        returns_by_rollout[r.rollout_id] = _discounted_returns(step_rewards, gamma=config.gamma)

    groups: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        groups[r.group_id].append(r)

    all_turn_advs: list[float] = []
    turn_adv_map: dict[tuple[str, int], float] = {}

    for grp in groups.values():
        max_len = max((len(r.turns) for r in grp), default=0)
        for k in range(max_len):
            present = [r for r in grp if k < len(r.turns)]
            g_vals = [returns_by_rollout[r.rollout_id][k] for r in present]
            if len(present) > 1:
                baselines = _group_baseline(g_vals, use_rloo=config.use_rloo)
            else:
                baselines = [0.0]
            grp_std = float(np.std(g_vals)) if len(g_vals) > 1 else 1.0
            for r, g_val, base in zip(present, g_vals, baselines):
                adv = float(g_val - base)
                if config.normalize_advantages and config.norm_scope == "group" and len(g_vals) > 1:
                    adv = adv / (grp_std + eps) if grp_std > eps else 0.0
                turn_adv_map[(r.rollout_id, k)] = adv
                all_turn_advs.append(adv)

    batch_std = float(np.std(all_turn_advs)) if len(all_turn_advs) > 1 else 1.0
    for r in rollouts:
        for k, turn in enumerate(r.turns):
            adv = turn_adv_map[(r.rollout_id, k)]
            if config.normalize_advantages and config.norm_scope == "batch" and batch_std > eps:
                adv = adv / (batch_std + eps)
            turn.token_credits = [float(adv)] * turn.num_tokens


def _assign_oracle_rl(
    rollouts: list[Rollout],
    config: CreditConfig,
    eps: float = 1e-6,
) -> None:
    """1-step exact oracle advantage upper bound (never smears late blunders backwards)."""
    all_advs = [t.step_result.oracle_step_advantage for r in rollouts for t in r.turns]
    batch_mean = float(np.mean(all_advs)) if (config.center_oracle_advantages and all_advs) else 0.0
    batch_std = float(np.std(all_advs)) if len(all_advs) > 1 else 1.0
    for r in rollouts:
        for turn in r.turns:
            adv = float(turn.step_result.oracle_step_advantage) - batch_mean
            if config.normalize_advantages and batch_std > eps:
                adv = adv / (batch_std + eps)
            turn.token_credits = [adv] * turn.num_tokens


def _assign_distillation(rollouts: list[Rollout], config: CreditConfig) -> None:
    clip = float(config.distill_clip)
    for r in rollouts:
        for turn in r.turns:
            if turn.teacher_logprobs is None:
                raise ValueError(
                    f"Arm '{config.arm}' requires teacher_logprobs on every TurnRecord "
                    f"(missing on rollout={r.rollout_id}, turn={turn.turn_idx})."
                )
            if len(turn.teacher_logprobs) != len(turn.student_logprobs):
                raise ValueError(
                    f"Length mismatch: teacher_logprobs={len(turn.teacher_logprobs)} "
                    f"vs student_logprobs={len(turn.student_logprobs)}"
                )
            credits = [
                float(np.clip(t_lp - s_lp, -clip, clip))
                for t_lp, s_lp in zip(turn.teacher_logprobs, turn.student_logprobs)
            ]
            turn.token_credits = credits
