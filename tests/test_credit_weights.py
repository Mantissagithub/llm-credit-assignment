import pytest

from llm_credit.config import CreditConfig, EnvConfig, TrainConfig
from llm_credit.credit.weights import assign_credit_weights
from llm_credit.env.dataset import generate_dataset
from llm_credit.metrics.credit_metrics import (
    compare_arms_on_shared_rollouts,
    compute_credit_metrics,
)
from llm_credit.train.rollout import MockHeuristicBackend, collect_rollouts


@pytest.mark.parametrize(
    "arm",
    [
        "terminal_rl",
        "discounted_terminal_rl",
        "discounted_dense_rl",
        "oracle_rl",
        "opsd",
        "opd",
    ],
)
def test_all_arms_assign_credits_cleanly(arm):
    probs = generate_dataset(num_problems=6, num_operands_choices=[4], seed=123, split="test")
    k = 1 if arm in ("opsd", "opd") else 4
    env_cfg = EnvConfig()
    credit_cfg = CreditConfig(arm=arm, group_size=k, gamma=0.9)
    train_cfg = TrainConfig()

    backend = MockHeuristicBackend(solve_prob=0.55, seed=123)
    rollouts = collect_rollouts(probs, backend, env_cfg, credit_cfg, train_cfg)
    assign_credit_weights(rollouts, credit_cfg)

    for r in rollouts:
        assert len(r.turns) >= 1
        for t in r.turns:
            assert len(t.token_credits) == t.num_tokens

    metrics = compute_credit_metrics(rollouts)
    assert "task/win_rate" in metrics

    if arm == "terminal_rl":
        assert metrics.get("token_credit/gini_sparsity", 0.0) == pytest.approx(0.0, abs=1e-6)
    if arm == "oracle_rl":
        # 1-step oracle never smears later blunders onto good pre-blunder moves
        assert metrics.get("credit/good_prefix_fn_rate_raw", 0.0) == pytest.approx(0.0, abs=1e-6)
        assert metrics.get("credit/move_auroc", 1.0) == pytest.approx(1.0, abs=1e-6)
    if arm in ("opsd", "opd"):
        assert metrics["token_credit/gini_sparsity"] > 0.1
        assert metrics["token_credit/enrichment_decision"] > 1.2


def test_compare_arms_on_shared_frozen_rollouts():
    probs = generate_dataset(num_problems=6, num_operands_choices=[4], seed=77, split="test")
    env_cfg = EnvConfig()
    train_cfg = TrainConfig()
    # Collect one frozen set with teacher logprobs populated so all arms can score the exact same rollouts
    collect_cfg = CreditConfig(arm="opsd", group_size=4)
    backend = MockHeuristicBackend(solve_prob=0.5, seed=77)
    frozen = collect_rollouts(probs, backend, env_cfg, collect_cfg, train_cfg)

    arm_configs = {
        "terminal_rl": CreditConfig(arm="terminal_rl", group_size=4),
        "discounted_terminal_rl": CreditConfig(arm="discounted_terminal_rl", group_size=4, gamma=0.9),
        "discounted_dense_rl": CreditConfig(arm="discounted_dense_rl", group_size=4, gamma=0.9),
        "oracle_rl": CreditConfig(arm="oracle_rl", group_size=4),
        "opsd": CreditConfig(arm="opsd", group_size=4),
    }
    res = compare_arms_on_shared_rollouts(frozen, arm_configs)
    assert set(res.keys()) == set(arm_configs.keys())
    # All arms evaluated on identical rollouts -> identical task win_rate
    win_rates = {round(m["task/win_rate"], 6) for m in res.values()}
    assert len(win_rates) == 1
    assert res["oracle_rl"]["credit/move_auroc"] == pytest.approx(1.0)
