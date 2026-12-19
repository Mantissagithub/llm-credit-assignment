"""Unified rollout and credit-weight data structures shared across all arms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from llm_credit.env.countdown import CountdownProblem, StepResult

TokenRole = Literal["decision", "think", "boilerplate"]


@dataclass
class TurnRecord:
    turn_idx: int
    response_text: str
    token_ids: list[int]
    token_roles: list[TokenRole]
    student_logprobs: list[float]
    step_result: StepResult
    prompt_token_ids: list[int] = field(default_factory=list)
    truncated: bool = False
    teacher_logprobs: list[float] | None = None
    ref_logprobs: list[float] | None = None
    token_credits: list[float] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def mean_credit(self) -> float:
        if not self.token_credits:
            return 0.0
        return sum(self.token_credits) / len(self.token_credits)

    @property
    def sum_credit(self) -> float:
        return sum(self.token_credits)

    @property
    def decision_mean_credit(self) -> float:
        """Mean credit strictly over the executed <move> decision tokens."""
        vals = [
            w for role, w in zip(self.token_roles, self.token_credits) if role == "decision"
        ]
        if vals:
            return sum(vals) / len(vals)
        return self.mean_credit


@dataclass
class Rollout:
    problem: CountdownProblem
    rollout_id: str
    group_id: str
    turns: list[TurnRecord] = field(default_factory=list)
    won: bool = False
    total_terminal_reward: float = 0.0
    total_dense_reward: float = 0.0

    @property
    def total_generated_tokens(self) -> int:
        return sum(t.num_tokens for t in self.turns)
