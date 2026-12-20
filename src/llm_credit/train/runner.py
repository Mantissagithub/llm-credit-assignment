"""Unified CLI, baseline gate, CPU dry-run, and live GPU training runner."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from llm_credit.config import CreditConfig, ExperimentConfig
from llm_credit.credit.types import Rollout
from llm_credit.credit.weights import assign_credit_weights
from llm_credit.env.countdown import CountdownProblem
from llm_credit.env.dataset import generate_dataset, save_dataset
from llm_credit.metrics.credit_metrics import (
    compare_arms_on_shared_rollouts,
    compute_credit_metrics,
    compute_prefix_collateral_damage,
)
from llm_credit.train.prompts import build_opsd_turn_system_prompt, build_student_system_prompt
from llm_credit.train.rollout import (
    MockHeuristicBackend,
    VLLMOpenAIBackend,
    collect_rollouts,
    collect_rollouts_async,
)


def compute_pass_at_k(rollouts: list[Rollout], ks: tuple[int, ...] = (1, 8)) -> dict[str, float]:
    """Unbiased pass@k estimator plus valid-move and truncation rates."""
    if not rollouts:
        return {}

    by_prob: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        by_prob[r.problem.problem_id].append(r)

    out: dict[str, float] = {}
    for k in ks:
        vals: list[float] = []
        for grp in by_prob.values():
            n = len(grp)
            c = sum(1 for r in grp if r.won)
            if n < k:
                continue
            if n - c < k:
                vals.append(1.0)
            else:
                vals.append(1.0 - math.comb(n - c, k) / math.comb(n, k))
        if vals:
            out[f"pass@{k}"] = float(np.mean(vals))

    all_turns = [t for r in rollouts for t in r.turns]
    if all_turns:
        out["valid_move_rate"] = float(
            np.mean([1.0 if t.step_result.valid else 0.0 for t in all_turns])
        )
        out["truncation_rate"] = float(
            np.mean([1.0 if t.truncated else 0.0 for t in all_turns])
        )
        out["mean_turns"] = float(np.mean([len(r.turns) for r in rollouts]))
        out["mean_tokens"] = float(np.mean([r.total_generated_tokens for r in rollouts]))
    return out


def build_disjoint_splits(
    cfg: ExperimentConfig,
    num_train: int = 2048,
) -> tuple[list[CountdownProblem], list[CountdownProblem], list[CountdownProblem]]:
    """Generate guaranteed-disjoint train, eval_id, and eval_ood problem splits."""
    eval_id = generate_dataset(
        num_problems=cfg.train.eval_num_prompts,
        num_operands_choices=cfg.env.train_num_operands,
        min_target=cfg.env.min_target,
        max_target=cfg.env.max_target,
        min_solution_depth=cfg.env.min_solution_depth,
        seed=cfg.train.seed + 10_000,
        split="eval_id",
        allow_negative=cfg.env.allow_negative,
    )
    used_keys = {(tuple(sorted(p.numbers)), p.target) for p in eval_id}

    eval_ood = generate_dataset(
        num_problems=cfg.train.eval_num_prompts,
        num_operands_choices=cfg.env.ood_num_operands,
        min_target=cfg.env.min_target,
        max_target=cfg.env.max_target,
        min_solution_depth=max(cfg.env.min_solution_depth, 2),
        seed=cfg.train.seed + 20_000,
        split="eval_ood",
        allow_negative=cfg.env.allow_negative,
        exclude_keys=used_keys,
    )
    used_keys.update((tuple(sorted(p.numbers)), p.target) for p in eval_ood)

    train_ds = generate_dataset(
        num_problems=num_train,
        num_operands_choices=cfg.env.train_num_operands,
        min_target=cfg.env.min_target,
        max_target=cfg.env.max_target,
        min_solution_depth=cfg.env.min_solution_depth,
        seed=cfg.train.seed,
        split="train",
        allow_negative=cfg.env.allow_negative,
        exclude_keys=used_keys,
    )
    return train_ds, eval_id, eval_ood


def run_dry_simulation(cfg: ExperimentConfig, steps: int = 3) -> list[dict[str, float]]:
    """Run an end-to-end CPU dry-run (dataset -> rollouts -> credit weights -> metrics)."""
    rng = random.Random(cfg.train.seed)
    n_prompts = max(cfg.unique_prompts_per_step * steps, 16)
    train_ds = generate_dataset(
        num_problems=n_prompts,
        num_operands_choices=cfg.env.train_num_operands,
        min_target=cfg.env.min_target,
        max_target=cfg.env.max_target,
        min_solution_depth=cfg.env.min_solution_depth,
        seed=cfg.train.seed,
        split="train",
        allow_negative=cfg.env.allow_negative,
    )

    backend = MockHeuristicBackend(solve_prob=0.6, seed=cfg.train.seed)
    out_dir = Path(cfg.train.output_dir) / cfg.train.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"

    history: list[dict[str, float]] = []
    with log_path.open("w") as f:
        for step in range(steps):
            t0 = time.perf_counter()
            batch_probs = rng.sample(train_ds, k=min(cfg.unique_prompts_per_step, len(train_ds)))
            rollouts = collect_rollouts(
                problems=batch_probs,
                backend=backend,
                env_cfg=cfg.env,
                credit_cfg=cfg.credit,
                train_cfg=cfg.train,
                step_idx=step,
            )
            assign_credit_weights(rollouts, cfg.credit)
            metrics = compute_credit_metrics(rollouts)
            metrics["step"] = float(step)
            metrics["wall_sec"] = float(time.perf_counter() - t0)
            history.append(metrics)
            f.write(json.dumps(metrics) + "\n")
    return history


async def _score_frozen_rollouts_with_teacher(
    rollouts: list[Rollout],
    backend: VLLMOpenAIBackend,
    env_cfg,
    arm: str,
    teacher_url: str | None = None,
    teacher_model: str | None = None,
) -> list[Rollout]:
    """Attach real OPSD or OPD teacher_logprobs onto a frozen set of student rollouts."""
    import httpx

    cloned = copy.deepcopy(rollouts)
    student_sys = build_student_system_prompt(allow_think=env_cfg.allow_think)
    sem = asyncio.Semaphore(backend.max_concurrency)

    async with httpx.AsyncClient(timeout=backend.timeout) as client:
        tasks = []
        targets = []
        for r in cloned:
            convo_msgs: list[dict[str, str]] = [
                {"role": "user", "content": _reconstruct_init_obs(r)}
            ]
            for turn in r.turns:
                sr = turn.step_result
                if arm == "opsd":
                    t_sys = build_opsd_turn_system_prompt(
                        remaining_numbers=sr.remaining_before,
                        target=r.problem.target,
                        steps_left=sr.steps_left_before,
                        allow_negative=env_cfg.allow_negative,
                        allow_think=env_cfg.allow_think,
                    )
                else:
                    t_sys = student_sys
                t_msgs = [{"role": "system", "content": t_sys}] + list(convo_msgs)
                tasks.append(
                    backend.ascore_teacher_logprobs(
                        client=client,
                        sem=sem,
                        teacher_messages=t_msgs,
                        token_ids=turn.token_ids,
                        teacher_url_override=teacher_url,
                        teacher_model_override=teacher_model,
                    )
                )
                targets.append(turn)
                convo_msgs.append({"role": "assistant", "content": turn.response_text})
                convo_msgs.append({"role": "user", "content": sr.observation})

        scored_lps = await asyncio.gather(*tasks)
        for turn, lps in zip(targets, scored_lps):
            turn.teacher_logprobs = lps
    return cloned


def _reconstruct_init_obs(rollout: Rollout) -> str:
    nums_str = ", ".join(str(x) for x in rollout.problem.numbers)
    steps0 = rollout.turns[0].step_result.steps_left_before if rollout.turns else len(rollout.problem.numbers)
    return (
        f"Target: {rollout.problem.target}\n"
        f"Available numbers: [{nums_str}]\n"
        f"Turns remaining: {steps0}\n"
        f"Make one move using two available numbers and +, -, *, or /."
    )


def run_baseline_gate(
    cfg: ExperimentConfig,
    student_url: str,
    teacher_url: str | None = None,
    num_prompts: int = 32,
    k_student: int = 4,
) -> dict:
    """Cheap pre-training gate on Modal:
    1. Untrained 4B student pass@1, pass@4, valid_move_rate, truncation_rate
    2. 4B + per-turn OPSD reference prompt pass@1
    3. Optional 14B OPD teacher pass@1
    4. vLLM vs. PyTorch trainer logprob parity check
    5. Shared frozen-rollout credit-assignment comparison across all arms + Grad SNR/Cosine
    """
    from transformers import AutoTokenizer

    from llm_credit.train.trainer import PolicyTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.student_model)
    backend = VLLMOpenAIBackend(
        student_base_url=student_url,
        student_model=cfg.model.student_model,
        tokenizer=tokenizer,
        teacher_base_url=teacher_url or student_url,
        teacher_model=cfg.model.teacher_model if teacher_url else cfg.model.student_model,
        enable_thinking=cfg.model.enable_thinking,
        freeze_teacher=cfg.credit.freeze_opsd_teacher,
    )

    gate_probs = generate_dataset(
        num_problems=num_prompts,
        num_operands_choices=cfg.env.train_num_operands,
        min_target=cfg.env.min_target,
        max_target=cfg.env.max_target,
        min_solution_depth=cfg.env.min_solution_depth,
        seed=cfg.train.seed + 99_999,
        split="gate",
        allow_negative=cfg.env.allow_negative,
    )

    report: dict = {}

    # 1. Untrained 4B student rollouts (frozen shared set)
    frozen_rollouts = asyncio.run(
        collect_rollouts_async(
            problems=gate_probs,
            backend=backend,
            env_cfg=cfg.env,
            credit_cfg=cfg.credit,
            train_cfg=cfg.train,
            group_size_override=k_student,
            score_teacher_override=False,
        )
    )
    report["student_4b_baseline"] = compute_pass_at_k(frozen_rollouts, ks=(1, k_student))

    # 2. 4B + per-turn OPSD privileged prompt baseline
    opsd_policy_rollouts = asyncio.run(
        collect_rollouts_async(
            problems=gate_probs,
            backend=backend,
            env_cfg=cfg.env,
            credit_cfg=cfg.credit,
            train_cfg=cfg.train,
            group_size_override=1,
            use_opsd_prompt_as_policy=True,
            score_teacher_override=False,
        )
    )
    report["opsd_4b_privileged_baseline"] = compute_pass_at_k(opsd_policy_rollouts, ks=(1,))

    # 3. Optional 14B OPD teacher baseline
    if teacher_url is not None:
        teacher_rollouts = asyncio.run(
            collect_rollouts_async(
                problems=gate_probs,
                backend=backend,
                env_cfg=cfg.env,
                credit_cfg=cfg.credit,
                train_cfg=cfg.train,
                group_size_override=1,
                model_override=cfg.model.teacher_model,
                base_url_override=teacher_url,
                score_teacher_override=False,
            )
        )
        report["opd_14b_teacher_baseline"] = compute_pass_at_k(teacher_rollouts, ks=(1,))

    # 4. Logprob parity check + shared-rollout credit comparison + frozen grad probe
    trainer = PolicyTrainer(cfg.model, cfg.train, device="cuda:0")
    report["logprob_parity"] = trainer.check_logprob_parity(frozen_rollouts, max_turns=16)

    rl_arms = {
        "terminal_rl": CreditConfig(arm="terminal_rl", group_size=k_student),
        "discounted_terminal_rl": CreditConfig(
            arm="discounted_terminal_rl", group_size=k_student, gamma=0.90
        ),
        "discounted_dense_rl": CreditConfig(
            arm="discounted_dense_rl", group_size=k_student, gamma=0.90
        ),
        "oracle_rl": CreditConfig(arm="oracle_rl", group_size=k_student),
    }
    shared_metrics = compare_arms_on_shared_rollouts(frozen_rollouts, rl_arms)

    # Score frozen rollouts with real OPSD teacher logprobs
    opsd_scored = asyncio.run(
        _score_frozen_rollouts_with_teacher(
            frozen_rollouts,
            backend,
            cfg.env,
            arm="opsd",
            teacher_url=student_url,
            teacher_model=cfg.model.student_model,
        )
    )
    opsd_cfg = CreditConfig(arm="opsd", group_size=k_student)
    assign_credit_weights(opsd_scored, opsd_cfg)
    shared_metrics["opsd"] = compute_credit_metrics(opsd_scored)

    if teacher_url is not None:
        opd_scored = asyncio.run(
            _score_frozen_rollouts_with_teacher(
                frozen_rollouts,
                backend,
                cfg.env,
                arm="opd",
                teacher_url=teacher_url,
                teacher_model=cfg.model.teacher_model,
            )
        )
        opd_cfg = CreditConfig(arm="opd", group_size=k_student)
        assign_credit_weights(opd_scored, opd_cfg)
        shared_metrics["opd"] = compute_credit_metrics(opd_scored)

    report["shared_rollout_credit_metrics"] = shared_metrics

    # Equal-group (8-group) frozen gradient SNR & oracle cosine probe on a 16-prompt subset
    probe_subset = frozen_rollouts[: min(len(frozen_rollouts), 32)]
    grad_probes: dict[str, dict[str, float]] = {}
    for name, arm_cfg in rl_arms.items():
        if name == "oracle_rl":
            continue
        grad_probes[name] = trainer.run_grad_probe(probe_subset, arm_cfg, num_eval_groups=8)
    grad_probes["opsd"] = trainer.run_grad_probe(
        opsd_scored[: len(probe_subset)], opsd_cfg, num_eval_groups=8
    )
    if teacher_url is not None:
        grad_probes["opd"] = trainer.run_grad_probe(
            opd_scored[: len(probe_subset)], opd_cfg, num_eval_groups=8
        )
    report["shared_grad_probe"] = grad_probes

    out_dir = Path(cfg.train.output_dir) / f"baseline_gate_{cfg.train.run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_gate.json").write_text(json.dumps(report, indent=2))
    return report


def run_gpu_training(
    cfg: ExperimentConfig,
    student_url: str,
    teacher_url: str | None = None,
    resume_from: str | None = None,
) -> dict:
    """Full live GPU training loop with async vLLM rollouts, LoRA hot-reload, and eval."""
    from transformers import AutoTokenizer

    from llm_credit.train.trainer import PolicyTrainer

    rng = random.Random(cfg.train.seed)
    out_dir = Path(cfg.train.output_dir) / cfg.train.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_tmp_dir = Path("/tmp/llm_credit_lora") / cfg.train.run_name
    lora_tmp_dir.mkdir(parents=True, exist_ok=True)

    train_ds, eval_id, eval_ood = build_disjoint_splits(cfg)
    save_dataset(train_ds, out_dir / "datasets" / "train.jsonl")
    save_dataset(eval_id, out_dir / "datasets" / "eval_id.jsonl")
    save_dataset(eval_ood, out_dir / "datasets" / "eval_ood.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.student_model)
    backend = VLLMOpenAIBackend(
        student_base_url=student_url,
        student_model=cfg.model.student_model,
        tokenizer=tokenizer,
        teacher_base_url=teacher_url or student_url,
        teacher_model=cfg.model.teacher_model if teacher_url else cfg.model.student_model,
        enable_thinking=cfg.model.enable_thinking,
        freeze_teacher=cfg.credit.freeze_opsd_teacher,
    )
    trainer = PolicyTrainer(cfg.model, cfg.train, device="cuda:0")

    start_step = 0
    if resume_from is not None:
        start_step = trainer.load_checkpoint(resume_from) + 1
        adapter_path = trainer.save_lora_adapter(lora_tmp_dir / f"step_{start_step - 1}")
        backend.hot_reload_lora(f"policy_step_{start_step - 1}", adapter_path)

    import os

    wandb_run = None
    if cfg.train.wandb_project and os.environ.get("WANDB_API_KEY"):
        import wandb

        wandb_run = wandb.init(
            project=cfg.train.wandb_project,
            name=cfg.train.run_name,
            config=cfg.model_dump(),
        )

    log_path = out_dir / "metrics.jsonl"
    cum_tokens = 0
    cum_prompts = 0
    t_start = time.perf_counter()
    last_metrics: dict[str, float] = {}

    for step in range(start_step, cfg.train.total_steps):
        t0 = time.perf_counter()
        batch_probs = rng.sample(train_ds, k=min(cfg.unique_prompts_per_step, len(train_ds)))
        rollouts = collect_rollouts(
            problems=batch_probs,
            backend=backend,
            env_cfg=cfg.env,
            credit_cfg=cfg.credit,
            train_cfg=cfg.train,
            step_idx=step,
        )
        assign_credit_weights(rollouts, cfg.credit)

        metrics = compute_credit_metrics(rollouts)

        # Logprob parity check on step 0
        if step == start_step:
            metrics.update(trainer.check_logprob_parity(rollouts, max_turns=16))

        # Measure pre-update decision logprobs on a small slice for collateral-damage tracking
        collateral_slice = rollouts[: min(len(rollouts), 16)]
        before_lps = trainer.score_turn_decision_logprobs(collateral_slice)

        # Optional frozen-checkpoint gradient SNR + oracle cosine probe BEFORE stepping
        if cfg.train.grad_probe_every > 0 and (step % cfg.train.grad_probe_every == 0):
            probe_slice = rollouts[: min(len(rollouts), 32)]
            metrics.update(
                trainer.run_grad_probe(probe_slice, cfg.credit, num_eval_groups=8)
            )

        # Optimizer step
        train_stats = trainer.train_step(rollouts, cfg.credit)
        metrics.update(train_stats)

        # Post-update collateral damage on good prefixes vs. fatal blunders
        after_lps = trainer.score_turn_decision_logprobs(collateral_slice)
        metrics.update(compute_prefix_collateral_damage(collateral_slice, before_lps, after_lps))

        # Hot-reload LoRA adapter into vLLM
        if cfg.model.use_lora:
            adapter_path = trainer.save_lora_adapter(lora_tmp_dir / f"step_{step}")
            backend.hot_reload_lora(f"policy_step_{step}", adapter_path)

        # Periodic ID & OOD evaluation + checkpointing
        if (step + 1) % cfg.train.eval_every == 0 or step == cfg.train.total_steps - 1:
            id_rollouts = asyncio.run(
                collect_rollouts_async(
                    problems=eval_id,
                    backend=backend,
                    env_cfg=cfg.env,
                    credit_cfg=cfg.credit,
                    train_cfg=cfg.train,
                    step_idx=step,
                    group_size_override=cfg.train.eval_k,
                    score_teacher_override=False,
                )
            )
            ood_rollouts = asyncio.run(
                collect_rollouts_async(
                    problems=eval_ood,
                    backend=backend,
                    env_cfg=cfg.env,
                    credit_cfg=cfg.credit,
                    train_cfg=cfg.train,
                    step_idx=step,
                    group_size_override=cfg.train.eval_k,
                    score_teacher_override=False,
                )
            )
            for k, v in compute_pass_at_k(id_rollouts, ks=(1, cfg.train.eval_k)).items():
                metrics[f"eval_id/{k}"] = v
            for k, v in compute_pass_at_k(ood_rollouts, ks=(1, cfg.train.eval_k)).items():
                metrics[f"eval_ood/{k}"] = v
            trainer.save_checkpoint(out_dir / "checkpoints" / f"step_{step}", step=step)

        cum_tokens += sum(r.total_generated_tokens for r in rollouts)
        cum_prompts += len(batch_probs)
        metrics["step"] = float(step)
        metrics["budget/cum_tokens"] = float(cum_tokens)
        metrics["budget/cum_unique_prompts"] = float(cum_prompts)
        metrics["budget/step_wall_sec"] = float(time.perf_counter() - t0)
        metrics["budget/total_wall_sec"] = float(time.perf_counter() - t_start)

        with log_path.open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        if wandb_run is not None:
            wandb_run.log(metrics, step=step)
        last_metrics = metrics

    if wandb_run is not None:
        wandb_run.finish()
    return last_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run llm-credit-assignment experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--dry-run", action="store_true", help="Run CPU simulation with mock policy")
    parser.add_argument("--steps", type=int, default=3, help="Number of steps for --dry-run")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.dry_run:
        history = run_dry_simulation(cfg, steps=args.steps)
        print(
            f"[dry-run] arm={cfg.credit.arm} K={cfg.credit.group_size} "
            f"unique_prompts/step={cfg.unique_prompts_per_step}"
        )
        print(json.dumps(history[-1], indent=2))
        return

    raise NotImplementedError(
        "Live GPU training is launched via `modal run modal_app.py --config <yaml>` "
        "(or run with `--dry-run` locally on CPU)."
    )


if __name__ == "__main__":
    main()
