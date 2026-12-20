"""Modal GPU launcher for llm-credit-assignment.

Entrypoints:
- `modal run modal_app.py --mode gate --config configs/opd.yaml`
    Cheap ~5-min baseline & frozen-rollout credit gate (4B vs 4B+ref vs 14B + logprob parity).
- `modal run modal_app.py --mode train --config configs/terminal_rl.yaml`
    1x H100 (80GB) for Terminal RL, Discounted RL, Oracle RL, and OPSD.
- `modal run modal_app.py --mode train --config configs/opd.yaml`
    2x H100 (80GB) for OPD (GPU 0: 4B student + vLLM, GPU 1: 14B teacher vLLM).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("llm-credit-assignment")

hf_cache_vol = modal.Volume.from_name("llm-credit-hf-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("llm-credit-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.6.0",
        "vllm==0.8.5.post1",
        "transformers>=4.51.0,<5.0.0",
        "peft>=0.14.0,<0.17.0",
        "accelerate>=1.3.0",
        "liger-kernel>=0.5.4",
        "httpx>=0.28.0",
        "pyyaml>=6.0",
        "pydantic>=2.7",
        "numpy>=1.26",
        "wandb>=0.19.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("configs", remote_path="/root/project/configs")
)


def _wait_for_vllm(url: str, timeout_s: int = 600) -> None:
    import httpx

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server at {url} did not become healthy within {timeout_s}s.")


def _launch_vllm(
    model: str,
    port: int,
    gpu_ids: str,
    gpu_memory_utilization: float = 0.35,
    enable_lora: bool = False,
) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_ids
    env["HF_HOME"] = "/hf_cache"
    env["VLLM_CACHE_ROOT"] = "/hf_cache/vllm_cache"
    if enable_lora:
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--enable-prefix-caching",
        "--return-tokens-as-token-ids",
        "--disable-log-requests",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        "256",
    ]
    if enable_lora:
        cmd += ["--enable-lora", "--max-lora-rank", "32"]
    return subprocess.Popen(cmd, env=env)


@app.function(
    image=image,
    gpu="H100:2",
    timeout=60 * 60,
    volumes={"/hf_cache": hf_cache_vol, "/outputs": outputs_vol},
)
def run_gate_with_teacher(
    config_rel_path: str = "configs/opd.yaml",
    num_prompts: int = 32,
) -> dict:
    """Cheap pre-training gate on 2x H100: 4B vs 4B+ref vs 14B + logprob parity + shared credit."""
    import sys

    os.environ["HF_HOME"] = "/hf_cache"
    sys.path.insert(0, "/root/project/src")
    from llm_credit.config import ExperimentConfig
    from llm_credit.train.runner import run_baseline_gate

    cfg = ExperimentConfig.from_yaml(Path("/root/project") / config_rel_path)
    cfg.train.output_dir = "/outputs"

    student_proc = _launch_vllm(
        model=cfg.model.student_model,
        port=8000,
        gpu_ids="0",
        gpu_memory_utilization=0.35,
        enable_lora=cfg.model.use_lora,
    )
    teacher_proc = _launch_vllm(
        model=cfg.model.teacher_model,
        port=8001,
        gpu_ids="1",
        gpu_memory_utilization=0.85,
        enable_lora=False,
    )
    try:
        _wait_for_vllm("http://127.0.0.1:8000")
        _wait_for_vllm("http://127.0.0.1:8001")
        hf_cache_vol.commit()
        return run_baseline_gate(
            cfg=cfg,
            student_url="http://127.0.0.1:8000",
            teacher_url="http://127.0.0.1:8001",
            num_prompts=num_prompts,
        )
    finally:
        student_proc.terminate()
        teacher_proc.terminate()
        outputs_vol.commit()


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60 * 6,
    volumes={"/hf_cache": hf_cache_vol, "/outputs": outputs_vol},
)
def run_single_gpu(
    config_rel_path: str = "configs/terminal_rl.yaml",
    steps_override: int | None = None,
    eval_every_override: int | None = None,
    eval_prompts_override: int | None = None,
    seed_override: int | None = None,
    run_suffix: str | None = None,
    resume_from: str | None = None,
) -> dict:
    """Run Terminal RL, Discounted RL, Oracle RL, or OPSD on 1x H100 (80GB)."""
    import sys

    os.environ["HF_HOME"] = "/hf_cache"
    sys.path.insert(0, "/root/project/src")
    from llm_credit.config import ExperimentConfig
    from llm_credit.train.runner import run_gpu_training

    cfg = ExperimentConfig.from_yaml(Path("/root/project") / config_rel_path)
    cfg.train.output_dir = "/outputs"
    if steps_override is not None:
        cfg.train.total_steps = steps_override
    if eval_every_override is not None:
        cfg.train.eval_every = eval_every_override
    if eval_prompts_override is not None:
        cfg.train.eval_num_prompts = eval_prompts_override
    if seed_override is not None:
        cfg.train.seed = seed_override
    if run_suffix:
        cfg.train.run_name = f"{cfg.train.run_name}_{run_suffix}"

    vllm_proc = _launch_vllm(
        model=cfg.model.student_model,
        port=8000,
        gpu_ids="0",
        gpu_memory_utilization=0.35,
        enable_lora=cfg.model.use_lora,
    )
    try:
        _wait_for_vllm("http://127.0.0.1:8000")
        return run_gpu_training(
            cfg=cfg,
            student_url="http://127.0.0.1:8000",
            teacher_url=None,
            resume_from=resume_from,
        )
    finally:
        vllm_proc.terminate()
        outputs_vol.commit()


@app.function(
    image=image,
    gpu="H100:2",
    timeout=60 * 60 * 6,
    volumes={"/hf_cache": hf_cache_vol, "/outputs": outputs_vol},
)
def run_opd(
    config_rel_path: str = "configs/opd.yaml",
    steps_override: int | None = None,
    eval_every_override: int | None = None,
    eval_prompts_override: int | None = None,
    seed_override: int | None = None,
    run_suffix: str | None = None,
    resume_from: str | None = None,
) -> dict:
    """Run OPD on 2x H100 (GPU 0: 4B student + vLLM, GPU 1: 14B teacher vLLM)."""
    import sys

    os.environ["HF_HOME"] = "/hf_cache"
    sys.path.insert(0, "/root/project/src")
    from llm_credit.config import ExperimentConfig
    from llm_credit.train.runner import run_gpu_training

    cfg = ExperimentConfig.from_yaml(Path("/root/project") / config_rel_path)
    cfg.train.output_dir = "/outputs"
    if steps_override is not None:
        cfg.train.total_steps = steps_override
    if eval_every_override is not None:
        cfg.train.eval_every = eval_every_override
    if eval_prompts_override is not None:
        cfg.train.eval_num_prompts = eval_prompts_override
    if seed_override is not None:
        cfg.train.seed = seed_override
    if run_suffix:
        cfg.train.run_name = f"{cfg.train.run_name}_{run_suffix}"

    student_proc = _launch_vllm(
        model=cfg.model.student_model,
        port=8000,
        gpu_ids="0",
        gpu_memory_utilization=0.35,
        enable_lora=cfg.model.use_lora,
    )
    teacher_proc = _launch_vllm(
        model=cfg.model.teacher_model,
        port=8001,
        gpu_ids="1",
        gpu_memory_utilization=0.85,
        enable_lora=False,
    )
    try:
        _wait_for_vllm("http://127.0.0.1:8000")
        _wait_for_vllm("http://127.0.0.1:8001")
        return run_gpu_training(
            cfg=cfg,
            student_url="http://127.0.0.1:8000",
            teacher_url="http://127.0.0.1:8001",
            resume_from=resume_from,
        )
    finally:
        student_proc.terminate()
        teacher_proc.terminate()
        outputs_vol.commit()


@app.function(
    image=image,
    gpu="H100:2",
    timeout=60 * 30,
    volumes={"/hf_cache": hf_cache_vol, "/outputs": outputs_vol},
)
def run_token_dump(
    config_rel_path: str = "configs/opd.yaml",
    num_prompts: int = 32,
    k_student: int = 4,
) -> dict:
    """Inference-only token-space credit dump (~3 min) scoring all 6 methods on identical rollouts."""
    import asyncio
    import copy
    import sys

    os.environ["HF_HOME"] = "/hf_cache"
    sys.path.insert(0, "/root/project/src")
    from transformers import AutoTokenizer

    from llm_credit.config import CreditConfig, ExperimentConfig
    from llm_credit.credit.weights import assign_credit_weights
    from llm_credit.env.dataset import generate_dataset
    from llm_credit.metrics.credit_metrics import _find_first_fatal_turn
    from llm_credit.train.rollout import VLLMOpenAIBackend, collect_rollouts_async
    from llm_credit.train.runner import _score_frozen_rollouts_with_teacher

    cfg = ExperimentConfig.from_yaml(Path("/root/project") / config_rel_path)

    student_proc = _launch_vllm(
        model=cfg.model.student_model,
        port=8000,
        gpu_ids="0",
        gpu_memory_utilization=0.35,
        enable_lora=False,
    )
    teacher_proc = _launch_vllm(
        model=cfg.model.teacher_model,
        port=8001,
        gpu_ids="1",
        gpu_memory_utilization=0.85,
        enable_lora=False,
    )
    try:
        _wait_for_vllm("http://127.0.0.1:8000")
        _wait_for_vllm("http://127.0.0.1:8001")

        tokenizer = AutoTokenizer.from_pretrained(cfg.model.student_model)
        backend = VLLMOpenAIBackend(
            student_base_url="http://127.0.0.1:8000",
            student_model=cfg.model.student_model,
            tokenizer=tokenizer,
            teacher_base_url="http://127.0.0.1:8001",
            teacher_model=cfg.model.teacher_model,
            enable_thinking=cfg.model.enable_thinking,
            freeze_teacher=True,
        )

        probs = generate_dataset(
            num_problems=num_prompts,
            num_operands_choices=cfg.env.train_num_operands,
            min_target=cfg.env.min_target,
            max_target=cfg.env.max_target,
            min_solution_depth=cfg.env.min_solution_depth,
            seed=cfg.train.seed + 77_777,
            split="token_dump",
            allow_negative=cfg.env.allow_negative,
        )

        frozen = asyncio.run(
            collect_rollouts_async(
                problems=probs,
                backend=backend,
                env_cfg=cfg.env,
                credit_cfg=cfg.credit,
                train_cfg=cfg.train,
                group_size_override=k_student,
                score_teacher_override=False,
            )
        )

        opsd_scored = asyncio.run(
            _score_frozen_rollouts_with_teacher(
                frozen,
                backend,
                cfg.env,
                arm="opsd",
                teacher_url="http://127.0.0.1:8000",
                teacher_model=cfg.model.student_model,
            )
        )
        opd_scored = asyncio.run(
            _score_frozen_rollouts_with_teacher(
                frozen,
                backend,
                cfg.env,
                arm="opd",
                teacher_url="http://127.0.0.1:8001",
                teacher_model=cfg.model.teacher_model,
            )
        )

        arm_rollouts = {}
        for name, arm_cfg, base_r in [
            ("terminal_rl", CreditConfig(arm="terminal_rl", group_size=k_student), frozen),
            (
                "discounted_terminal_rl",
                CreditConfig(arm="discounted_terminal_rl", group_size=k_student, gamma=0.90),
                frozen,
            ),
            (
                "discounted_dense_rl",
                CreditConfig(arm="discounted_dense_rl", group_size=k_student, gamma=0.90),
                frozen,
            ),
            (
                "oracle_rl_centered",
                CreditConfig(
                    arm="oracle_rl", group_size=k_student, center_oracle_advantages=True
                ),
                frozen,
            ),
            ("opsd_frozen", CreditConfig(arm="opsd", group_size=k_student), opsd_scored),
            ("opd", CreditConfig(arm="opd", group_size=k_student), opd_scored),
        ]:
            cloned = copy.deepcopy(base_r)
            assign_credit_weights(cloned, arm_cfg)
            arm_rollouts[name] = cloned

        records = []
        for r_idx, r in enumerate(frozen):
            fatal_k = _find_first_fatal_turn(r)
            total_toks = max(r.total_generated_tokens, 1)
            global_t = 0
            for t_idx, turn in enumerate(r.turns):
                sr = turn.step_result
                tok_strs = [tokenizer.decode([tid]) for tid in turn.token_ids]
                for j, (tok_s, role) in enumerate(zip(tok_strs, turn.token_roles)):
                    w_map = {
                        name: float(arm_rollouts[name][r_idx].turns[t_idx].token_credits[j])
                        for name in arm_rollouts
                    }
                    records.append(
                        {
                            "rollout_id": r.rollout_id,
                            "won": bool(r.won),
                            "fatal_turn": fatal_k,
                            "turn_idx": t_idx,
                            "num_turns": len(r.turns),
                            "is_fatal_turn": bool(fatal_k is not None and t_idx == fatal_k),
                            "tok_in_turn": j,
                            "turn_len": turn.num_tokens,
                            "norm_turn_pos": j / max(turn.num_tokens - 1, 1),
                            "norm_ep_pos": global_t / max(total_toks - 1, 1),
                            "token": tok_s,
                            "role": role,
                            "valid": bool(sr.valid),
                            "v_before": float(sr.oracle_v_before),
                            "v_after": float(sr.oracle_v_after),
                            "w": w_map,
                        }
                    )
                    global_t += 1

        out_path = Path("/outputs/token_space_dump.json")
        out_path.write_text(json.dumps({"num_rollouts": len(frozen), "tokens": records}))
        return {"num_rollouts": len(frozen), "num_tokens": len(records), "path": str(out_path)}
    finally:
        student_proc.terminate()
        teacher_proc.terminate()
        outputs_vol.commit()


@app.local_entrypoint()
def main(
    mode: str = "gate",
    config: str = "configs/opd.yaml",
    steps: int = 0,
    eval_every: int = 0,
    eval_prompts: int = 0,
    seed: int = 0,
    run_suffix: str = "",
    num_prompts: int = 32,
    resume_from: str = "",
) -> None:
    steps_override = steps if steps > 0 else None
    eval_every_override = eval_every if eval_every > 0 else None
    eval_prompts_override = eval_prompts if eval_prompts > 0 else None
    seed_override = seed if seed > 0 else None
    suffix_arg = run_suffix or None
    resume_arg = resume_from or None

    if mode == "gate":
        result = run_gate_with_teacher.remote(config, num_prompts=num_prompts)
    elif mode == "token_dump":
        result = run_token_dump.remote(config, num_prompts=num_prompts)
    elif mode == "train":
        if "opd.yaml" in config:
            result = run_opd.remote(
                config,
                steps_override=steps_override,
                eval_every_override=eval_every_override,
                eval_prompts_override=eval_prompts_override,
                seed_override=seed_override,
                run_suffix=suffix_arg,
                resume_from=resume_arg,
            )
        else:
            result = run_single_gpu.remote(
                config,
                steps_override=steps_override,
                eval_every_override=eval_every_override,
                eval_prompts_override=eval_prompts_override,
                seed_override=seed_override,
                run_suffix=suffix_arg,
                resume_from=resume_arg,
            )
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'gate' or 'train'.")
    print(json.dumps(result, indent=2))
