from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ArmName = Literal[
    "terminal_rl",
    "discounted_terminal_rl",
    "discounted_dense_rl",
    "oracle_rl",
    "opsd",
    "opd",
]


class EnvConfig(BaseModel):
    train_num_operands: list[int] = Field(default_factory=lambda: [4, 5])
    ood_num_operands: list[int] = Field(default_factory=lambda: [6])
    min_target: int = 10
    max_target: int = 100
    min_solution_depth: int = 2
    max_turns_margin: int = 1
    allow_negative: bool = False
    allow_think: bool = True
    invalid_move_penalty: float = -0.25
    terminate_on_invalid: bool = False
    shaping_coef: float = 0.25


class ModelConfig(BaseModel):
    student_model: str = "Qwen/Qwen3-4B"
    teacher_model: str = "Qwen/Qwen3-14B"
    dtype: Literal["bfloat16", "float16"] = "bfloat16"
    enable_thinking: bool = False  # Disable Qwen3 native thinking so prompt <think> stays bounded
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    use_liger: bool = True
    gradient_checkpointing: bool = True


class CreditConfig(BaseModel):
    arm: ArmName = "terminal_rl"
    group_size: int = 8  # K rollouts per prompt (K=8 for RL, K=1 for OPD/OPSD; also test matched K)
    gamma: float = 0.90  # Discount factor for discounted_*_rl
    normalize_advantages: bool = True
    norm_scope: Literal["batch", "group"] = "batch"  # Consistent scope across all RL arms
    clip_eps: float = 0.2
    kl_beta: float = 0.01  # Reference KL penalty for RL arms (0 for pure OPD/OPSD)
    distill_clip: float = 10.0  # Clamp per-token reverse-KL weight for stability
    use_rloo: bool = False  # True -> leave-one-out baseline; False -> GRPO group mean
    freeze_opsd_teacher: bool = False  # Keep OPSD teacher pinned to frozen base 4B weights
    center_oracle_advantages: bool = False  # Zero-mean center 1-step oracle_rl advantages


class TrainConfig(BaseModel):
    seed: int = 42
    total_steps: int = 300
    rollouts_per_step: int = 64  # Fixed total rollouts/step -> unique_prompts = rollouts // K
    micro_batch_size: int = 4
    lr: float = 1e-4  # Tune per arm in pilot (OPD/OPSD may prefer 3e-5..5e-5)
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_new_tokens_per_turn: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    eval_every: int = 25
    grad_probe_every: int = 50
    eval_num_prompts: int = 256
    eval_k: int = 8
    output_dir: str = "outputs"
    run_name: str = "debug"
    wandb_project: str | None = "llm-credit-assignment"


class ExperimentConfig(BaseModel):
    env: EnvConfig = Field(default_factory=EnvConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    credit: CreditConfig = Field(default_factory=CreditConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)

    @property
    def unique_prompts_per_step(self) -> int:
        return max(1, self.train.rollouts_per_step // self.credit.group_size)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        p = Path(path)
        raw = yaml.safe_load(p.read_text()) or {}
        base_ref = raw.pop("extends", None)
        if base_ref is not None:
            base_path = (p.parent / base_ref).resolve()
            base_raw = yaml.safe_load(base_path.read_text()) or {}
            merged = _deep_merge(base_raw, raw)
        else:
            merged = raw
        return cls.model_validate(merged)


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
