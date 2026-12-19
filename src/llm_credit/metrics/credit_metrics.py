"""Granular turn-level and token-level credit-assignment diagnostics.

All metrics operate on the unified per-token credit weights `turn.token_credits` (w_t)
and the exact budget-aware Countdown solvability oracle `turn.step_result.oracle_v_{before,after}`.

Key fairness safeguards:
- Move-level AUROC and blunder localization score `turn.decision_mean_credit` (strictly the
  executed <move> tokens) so long <think> traces do not dilute move attribution.
- Sign-based metrics (`good_prefix_fn_rate`, `oracle_sign_flip_rate`) center turn credits by
  the batch mean so reverse-KL arms (whose expectation is -KL <= 0) are not biased by offset.
- `compare_arms_on_shared_rollouts` evaluates all arms on one frozen rollout set to eliminate
  policy and state-distribution confounds.
"""

from __future__ import annotations

import copy
from collections import defaultdict

import numpy as np

from llm_credit.config import CreditConfig
from llm_credit.credit.types import Rollout
from llm_credit.credit.weights import assign_credit_weights, compute_oracle_turn_advantages


def compute_auroc(scores: list[float], labels: list[int]) -> float | None:
    """Exact AUROC via rank statistics (handles ties cleanly, no sklearn needed)."""
    if len(scores) != len(labels) or len(scores) < 2:
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_scores = arr[order]

    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    n = len(arr)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_gini(values: list[float]) -> float:
    """Gini coefficient of |values| in [0, 1). 0.0 = perfectly uniform."""
    if not values:
        return 0.0
    arr = np.abs(np.asarray(values, dtype=np.float64))
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr) / (n * total)) - (n + 1.0) / n)


def _find_first_fatal_turn(rollout: Rollout) -> int | None:
    """Return index k* of the first turn where budget-aware V*(s_k)=1 -> V*(s_{k+1})=0."""
    for k, turn in enumerate(rollout.turns):
        sr = turn.step_result
        if sr.oracle_v_before > 0.5 and sr.oracle_v_after < 0.5:
            return k
    return None


def compute_credit_metrics(rollouts: list[Rollout]) -> dict[str, float]:
    """Compute full turn-level, token-level, and task-level credit diagnostics."""
    if not rollouts:
        return {}

    metrics: dict[str, float] = {}

    # 1. Task summary
    metrics["task/win_rate"] = float(np.mean([1.0 if r.won else 0.0 for r in rollouts]))
    metrics["task/mean_turns"] = float(np.mean([len(r.turns) for r in rollouts]))
    metrics["task/mean_tokens"] = float(np.mean([r.total_generated_tokens for r in rollouts]))
    metrics["task/unique_prompts"] = float(len({r.problem.problem_id for r in rollouts}))

    all_turns = [t for r in rollouts for t in r.turns]
    if all_turns:
        metrics["task/valid_move_rate"] = float(
            np.mean([1.0 if t.step_result.valid else 0.0 for t in all_turns])
        )

    # Batch mean of executed-move credits for offset-invariant sign metrics
    all_move_credits = [t.decision_mean_credit for t in all_turns]
    batch_credit_mean = float(np.mean(all_move_credits)) if all_move_credits else 0.0

    # 2. Turn-level oracle credit metrics (scored on executed decision tokens)
    blunder_localized: list[float] = []
    blunder_margins: list[float] = []
    good_prefix_neg_centered: list[float] = []
    good_prefix_neg_raw: list[float] = []

    auroc_scores: list[float] = []
    auroc_labels: list[int] = []
    per_turn_scores: dict[int, list[float]] = defaultdict(list)
    per_turn_labels: dict[int, list[int]] = defaultdict(list)

    sign_flips_centered: list[float] = []
    per_turn_flips: dict[int, list[float]] = defaultdict(list)

    for r in rollouts:
        oracle_advs = compute_oracle_turn_advantages(r)
        turn_credits = [t.decision_mean_credit for t in r.turns]
        centered_credits = [c - batch_credit_mean for c in turn_credits]

        if not r.won and len(r.turns) >= 2:
            k_star = _find_first_fatal_turn(r)
            if k_star is not None:
                min_credit = min(turn_credits)
                min_indices = [
                    i for i, c in enumerate(turn_credits) if abs(c - min_credit) <= 1e-9
                ]
                blunder_localized.append(
                    (1.0 / len(min_indices)) if k_star in min_indices else 0.0
                )

                pre_raw = [
                    turn_credits[k]
                    for k in range(k_star)
                    if r.turns[k].step_result.valid and r.turns[k].step_result.oracle_v_after > 0.5
                ]
                pre_centered = [
                    centered_credits[k]
                    for k in range(k_star)
                    if r.turns[k].step_result.valid and r.turns[k].step_result.oracle_v_after > 0.5
                ]
                if pre_raw:
                    blunder_margins.append(float(np.mean(pre_raw) - turn_credits[k_star]))
                    for c in pre_raw:
                        good_prefix_neg_raw.append(1.0 if c < -1e-9 else 0.0)
                    for c in pre_centered:
                        good_prefix_neg_centered.append(1.0 if c < -1e-9 else 0.0)

        for k, (turn, a_star, w_raw, w_cen) in enumerate(
            zip(r.turns, oracle_advs, turn_credits, centered_credits)
        ):
            sr = turn.step_result
            if sr.valid and sr.oracle_v_before > 0.5:
                label = 1 if sr.oracle_v_after > 0.5 else 0
                auroc_scores.append(w_raw)
                auroc_labels.append(label)
                per_turn_scores[k].append(w_raw)
                per_turn_labels[k].append(label)

            if abs(a_star) > 1e-9:
                if abs(w_cen) <= 1e-9:
                    flip = 0.5
                else:
                    flip = 1.0 if (w_cen * a_star < 0.0) else 0.0
                sign_flips_centered.append(flip)
                per_turn_flips[k].append(flip)

    if blunder_localized:
        metrics["credit/blunder_localization_rate"] = float(np.mean(blunder_localized))
        metrics["credit/num_blunder_trajs"] = float(len(blunder_localized))
    if blunder_margins:
        metrics["credit/blunder_margin"] = float(np.mean(blunder_margins))
    if good_prefix_neg_centered:
        metrics["credit/good_prefix_fn_rate"] = float(np.mean(good_prefix_neg_centered))
        metrics["credit/good_prefix_fn_rate_raw"] = float(np.mean(good_prefix_neg_raw))

    overall_auroc = compute_auroc(auroc_scores, auroc_labels)
    if overall_auroc is not None:
        metrics["credit/move_auroc"] = overall_auroc
    if sign_flips_centered:
        metrics["credit/oracle_sign_flip_rate"] = float(np.mean(sign_flips_centered))

    for k in sorted(per_turn_scores.keys()):
        if k > 5:
            continue
        k_auroc = compute_auroc(per_turn_scores[k], per_turn_labels[k])
        if k_auroc is not None:
            metrics[f"credit/turn_{k}_move_auroc"] = k_auroc
    for k in sorted(per_turn_flips.keys()):
        if k > 5:
            continue
        if per_turn_flips[k]:
            metrics[f"credit/turn_{k}_sign_flip_rate"] = float(np.mean(per_turn_flips[k]))

    # 3. Token-level credit concentration & sparsity
    role_abs_mass: dict[str, float] = {"decision": 0.0, "think": 0.0, "boilerplate": 0.0}
    role_tok_count: dict[str, int] = {"decision": 0, "think": 0, "boilerplate": 0}
    ginis: list[float] = []

    for r in rollouts:
        traj_credits: list[float] = []
        for turn in r.turns:
            traj_credits.extend(turn.token_credits)
            for role, w in zip(turn.token_roles, turn.token_credits):
                role_abs_mass[role] = role_abs_mass.get(role, 0.0) + abs(w)
                role_tok_count[role] = role_tok_count.get(role, 0) + 1
        if traj_credits:
            ginis.append(compute_gini(traj_credits))

    total_mass = sum(role_abs_mass.values())
    total_toks = sum(role_tok_count.values())
    if total_mass > 1e-12 and total_toks > 0:
        for role in ("decision", "think", "boilerplate"):
            share = role_abs_mass[role] / total_mass
            tok_share = role_tok_count[role] / total_toks
            metrics[f"token_credit/share_{role}"] = float(share)
            metrics[f"token_credit/tok_frac_{role}"] = float(tok_share)
            if tok_share > 1e-9:
                metrics[f"token_credit/enrichment_{role}"] = float(share / tok_share)

    if ginis:
        metrics["token_credit/gini_sparsity"] = float(np.mean(ginis))

    return metrics


def compare_arms_on_shared_rollouts(
    frozen_rollouts: list[Rollout],
    arm_configs: dict[str, CreditConfig],
) -> dict[str, dict[str, float]]:
    """Evaluate multiple credit-assignment arms on ONE identical frozen rollout set.

    Eliminates policy-quality and state-distribution confounds across arms.
    """
    results: dict[str, dict[str, float]] = {}
    for name, cfg in arm_configs.items():
        cloned = copy.deepcopy(frozen_rollouts)
        assign_credit_weights(cloned, cfg)
        results[name] = compute_credit_metrics(cloned)
    return results


def compute_prefix_collateral_damage(
    rollouts: list[Rollout],
    before_turn_mean_logprobs: dict[tuple[str, int], float],
    after_turn_mean_logprobs: dict[tuple[str, int], float],
) -> dict[str, float]:
    """Measure Delta log pi_theta on good pre-blunder moves vs. fatal blunders after an update."""
    good_prefix_deltas: list[float] = []
    fatal_move_deltas: list[float] = []

    for r in rollouts:
        if r.won:
            continue
        k_star = _find_first_fatal_turn(r)
        if k_star is None:
            continue

        key_star = (r.rollout_id, k_star)
        if key_star in before_turn_mean_logprobs and key_star in after_turn_mean_logprobs:
            fatal_move_deltas.append(
                after_turn_mean_logprobs[key_star] - before_turn_mean_logprobs[key_star]
            )

        for k in range(k_star):
            sr = r.turns[k].step_result
            if sr.valid and sr.oracle_v_after > 0.5:
                key = (r.rollout_id, k)
                if key in before_turn_mean_logprobs and key in after_turn_mean_logprobs:
                    good_prefix_deltas.append(
                        after_turn_mean_logprobs[key] - before_turn_mean_logprobs[key]
                    )

    out: dict[str, float] = {}
    if good_prefix_deltas:
        out["collateral/good_prefix_delta_logp"] = float(np.mean(good_prefix_deltas))
        out["collateral/good_prefix_drop_rate"] = float(
            np.mean([1.0 if d < 0.0 else 0.0 for d in good_prefix_deltas])
        )
    if fatal_move_deltas:
        out["collateral/fatal_move_delta_logp"] = float(np.mean(fatal_move_deltas))
    if good_prefix_deltas and fatal_move_deltas:
        out["collateral/update_selectivity"] = float(
            np.mean(good_prefix_deltas) - np.mean(fatal_move_deltas)
        )
    return out
