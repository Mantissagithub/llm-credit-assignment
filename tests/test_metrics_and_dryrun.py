from pathlib import Path

import numpy as np
import pytest

from llm_credit.config import ExperimentConfig
from llm_credit.env.dataset import generate_dataset
from llm_credit.metrics.credit_metrics import (
    compute_auroc,
    compute_gini,
    compute_prefix_collateral_damage,
)
from llm_credit.metrics.grad_probe import compute_grad_snr_and_oracle_cosine
from llm_credit.train.rollout import MockHeuristicBackend, collect_rollouts
from llm_credit.train.runner import build_disjoint_splits, compute_pass_at_k, run_dry_simulation


def test_auroc_and_gini_sanity():
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert compute_auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == pytest.approx(0.5)
    assert compute_gini([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert compute_gini([0.0, 0.0, 0.0, 10.0]) == pytest.approx(0.75)


def test_grad_probe_snr_equal_group_bucketing():
    rng = np.random.default_rng(0)
    oracle = np.array([1.0, 0.0, 0.0])
    clean_grads = [
        np.array([1.0, 0.1, 0.0]),
        np.array([1.0, -0.1, 0.0]),
        np.array([1.0, 0.0, 0.05]),
    ]
    res = compute_grad_snr_and_oracle_cosine(clean_grads, oracle_grad=oracle)
    assert res["grad_probe/grad_snr"] > 50.0
    assert res["grad_probe/oracle_cosine"] > 0.99

    # Equal-group bucketing: 64 grads re-chunked to 8 groups reports num_groups == 8
    noisy_64 = [rng.normal(size=16) for _ in range(64)]
    res_bucketed = compute_grad_snr_and_oracle_cosine(noisy_64, num_eval_groups=8)
    assert res_bucketed["grad_probe/num_groups"] == 8.0


def test_collateral_damage_metric():
    cfg = ExperimentConfig.from_yaml(
        Path(__file__).resolve().parents[1] / "configs" / "terminal_rl.yaml"
    )
    probs = generate_dataset(num_problems=8, num_operands_choices=[4], seed=99)
    backend = MockHeuristicBackend(solve_prob=0.4, seed=99)
    rollouts = collect_rollouts(probs, backend, cfg.env, cfg.credit, cfg.train)

    before = {(r.rollout_id, t.turn_idx): -1.0 for r in rollouts for t in r.turns}
    after = {
        (r.rollout_id, t.turn_idx): (-1.2 if not r.won else -0.9)
        for r in rollouts
        for t in r.turns
    }
    res = compute_prefix_collateral_damage(rollouts, before, after)
    if "collateral/good_prefix_delta_logp" in res:
        assert res["collateral/good_prefix_delta_logp"] == pytest.approx(-0.2)
        assert res["collateral/good_prefix_drop_rate"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "cfg_name",
    [
        "terminal_rl.yaml",
        "discounted_terminal_rl.yaml",
        "discounted_rl.yaml",
        "oracle_rl.yaml",
        "opsd.yaml",
        "opd.yaml",
    ],
)
def test_dry_run_all_configs(cfg_name, tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / cfg_name
    cfg = ExperimentConfig.from_yaml(cfg_path)
    cfg.train.output_dir = str(tmp_path)
    cfg.train.rollouts_per_step = 16
    history = run_dry_simulation(cfg, steps=2)
    assert len(history) == 2
    assert (tmp_path / cfg.train.run_name / "metrics.jsonl").exists()


def test_disjoint_splits_and_pass_at_k():
    cfg = ExperimentConfig.from_yaml(
        Path(__file__).resolve().parents[1] / "configs" / "terminal_rl.yaml"
    )
    cfg.train.eval_num_prompts = 8
    train_ds, eval_id, eval_ood = build_disjoint_splits(cfg, num_train=16)

    train_keys = {(tuple(sorted(p.numbers)), p.target) for p in train_ds}
    id_keys = {(tuple(sorted(p.numbers)), p.target) for p in eval_id}
    ood_keys = {(tuple(sorted(p.numbers)), p.target) for p in eval_ood}
    assert train_keys.isdisjoint(id_keys)
    assert train_keys.isdisjoint(ood_keys)
    assert id_keys.isdisjoint(ood_keys)

    backend = MockHeuristicBackend(solve_prob=0.5, seed=7)
    rollouts = collect_rollouts(eval_id[:4], backend, cfg.env, cfg.credit, cfg.train)
    stats = compute_pass_at_k(rollouts, ks=(1, 8))
    assert 0.0 <= stats["pass@1"] <= stats["pass@8"] <= 1.0
    assert "truncation_rate" in stats

