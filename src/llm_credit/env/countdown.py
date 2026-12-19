"""Multi-step interactive Countdown environment with budget-aware exact oracle."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from llm_credit.config import EnvConfig
from llm_credit.env.solver import Move, Op, apply_move, is_solvable

_MOVE_TAG_RE = re.compile(r"<move>\s*(.*?)\s*</move>", re.IGNORECASE | re.DOTALL)
_EXPR_RE = re.compile(
    r"^\s*(-?\d+)\s*([+\-*/x×÷])\s*(-?\d+)(?:\s*=\s*-?\d+)?\s*$"
)


@dataclass
class CountdownProblem:
    problem_id: str
    numbers: tuple[int, ...]
    target: int
    reference_solution: list[Move]
    shortest_depth: int = 0
    split: str = "train"
    winning_first_moves: int = 0
    total_first_moves: int = 0

    def to_dict(self) -> dict:
        return {
            "problem_id": self.problem_id,
            "numbers": list(self.numbers),
            "target": self.target,
            "reference_solution": [m.to_dict() for m in self.reference_solution],
            "shortest_depth": self.shortest_depth or len(self.reference_solution),
            "split": self.split,
            "winning_first_moves": self.winning_first_moves,
            "total_first_moves": self.total_first_moves,
        }

    @classmethod
    def from_dict(cls, d: dict) -> CountdownProblem:
        ref_sol = [Move.from_dict(m) for m in d["reference_solution"]]
        return cls(
            problem_id=d["problem_id"],
            numbers=tuple(int(x) for x in d["numbers"]),
            target=int(d["target"]),
            reference_solution=ref_sol,
            shortest_depth=int(d.get("shortest_depth", len(ref_sol))),
            split=d.get("split", "train"),
            winning_first_moves=int(d.get("winning_first_moves", 0)),
            total_first_moves=int(d.get("total_first_moves", 0)),
        )


@dataclass
class StepResult:
    valid: bool
    move: Move | None
    done: bool
    won: bool
    terminal_reward: float
    dense_reward: float
    oracle_step_advantage: float
    oracle_v_before: float
    oracle_v_after: float
    steps_left_before: int
    steps_left_after: int
    remaining_before: tuple[int, ...]
    remaining_after: tuple[int, ...]
    observation: str
    error: str | None = None


def parse_move(text: str) -> tuple[int, Op, int] | None:
    """Extract (a, op, b) from the LAST <move>a op b</move> tag in model output."""
    matches = _MOVE_TAG_RE.findall(text)
    if not matches:
        return None
    raw_expr = matches[-1].strip()
    m = _EXPR_RE.match(raw_expr)
    if not m:
        return None
    a_str, op_str, b_str = m.groups()
    op_map: dict[str, Op] = {
        "+": "+",
        "-": "-",
        "*": "*",
        "x": "*",
        "×": "*",
        "/": "/",
        "÷": "/",
    }
    return int(a_str), op_map[op_str], int(b_str)


def _potential(numbers: tuple[int, ...], target: int) -> float:
    """Smooth proximity score Phi(s) in (0, 1] based on closest number to target."""
    if not numbers:
        return 0.0
    min_dist = min(abs(x - target) for x in numbers)
    scale = max(float(abs(target)), 10.0)
    return math.exp(-min_dist / scale)


class CountdownEnv:
    """Stateful multi-step Countdown environment.

    Emits three synchronized reward/advantage channels on every step:
    - terminal_reward: sparse 1.0 on win, 0.0 on valid non-win, invalid_move_penalty on invalid
    - dense_reward: non-telescoping non-negative progress reward + terminal win bonus
      (guaranteed >= 0.0 on every valid move, strictly > invalid_move_penalty)
    - oracle_step_advantage: exact 1-step budget-aware solvability credit (never backpropagates
      later blunders onto earlier good moves)
    """

    def __init__(self, config: EnvConfig | None = None, gamma: float = 0.90) -> None:
        self.config = config or EnvConfig()
        self.gamma = gamma
        self.problem: CountdownProblem | None = None
        self.numbers: tuple[int, ...] = ()
        self.turn: int = 0
        self.max_turns: int = 0
        self.done: bool = False
        self.history: list[Move] = []

    @property
    def steps_left(self) -> int:
        return max(0, self.max_turns - self.turn)

    def reset(self, problem: CountdownProblem) -> str:
        self.problem = problem
        self.numbers = tuple(problem.numbers)
        self.turn = 0
        self.max_turns = max(1, len(problem.numbers) - 1 + self.config.max_turns_margin)
        self.done = False
        self.history = []
        return self._format_initial_obs()

    def _format_initial_obs(self) -> str:
        assert self.problem is not None
        nums_str = ", ".join(str(x) for x in self.numbers)
        return (
            f"Target: {self.problem.target}\n"
            f"Available numbers: [{nums_str}]\n"
            f"Turns remaining: {self.steps_left}\n"
            f"Make one move using two available numbers and +, -, *, or /."
        )

    def step(self, action_text: str) -> StepResult:
        assert self.problem is not None, "Call reset() before step()"
        if self.done:
            raise RuntimeError("Episode is already done; call reset().")

        target = self.problem.target
        rem_before = self.numbers
        steps_before = self.steps_left
        v_before = (
            1.0
            if is_solvable(
                rem_before,
                target,
                allow_negative=self.config.allow_negative,
                max_steps=steps_before,
            )
            else 0.0
        )
        phi_before = _potential(rem_before, target)

        self.turn += 1
        steps_after = self.steps_left

        parsed = parse_move(action_text)
        applied = None
        err = None
        if parsed is None:
            err = "Could not parse <move>a op b</move>."
        else:
            a, op, b = parsed
            applied = apply_move(rem_before, a, op, b, allow_negative=self.config.allow_negative)
            if applied is None:
                err = f"Illegal move '{a} {op} {b}' for numbers {list(rem_before)}."

        if applied is None:
            rem_after = rem_before
            self.done = self.config.terminate_on_invalid or (steps_after <= 0)
            v_after = (
                0.0
                if self.done
                else (
                    1.0
                    if is_solvable(
                        rem_after,
                        target,
                        allow_negative=self.config.allow_negative,
                        max_steps=steps_after,
                    )
                    else 0.0
                )
            )
            inv_pen = self.config.invalid_move_penalty
            # If the invalid move caused budget exhaustion from a solvable state, full -1.0 blunder
            oracle_adv = -1.0 if (v_before > 0.5 and v_after < 0.5) else min(-0.5, inv_pen)
            obs = (
                f"Invalid move ({err}) Available numbers remain: {list(rem_after)}. "
                f"Target: {target}. Turns remaining: {steps_after}."
            )
            return StepResult(
                valid=False,
                move=None,
                done=self.done,
                won=False,
                terminal_reward=inv_pen,
                dense_reward=inv_pen,
                oracle_step_advantage=oracle_adv,
                oracle_v_before=v_before,
                oracle_v_after=v_after,
                steps_left_before=steps_before,
                steps_left_after=steps_after,
                remaining_before=rem_before,
                remaining_after=rem_after,
                observation=obs,
                error=err,
            )

        move, rem_after = applied
        self.numbers = rem_after
        self.history.append(move)

        won = target in rem_after
        no_moves_left = len(rem_after) <= 1
        self.done = won or no_moves_left or (steps_after <= 0)

        v_after = (
            1.0
            if won
            else (
                0.0
                if self.done
                else (
                    1.0
                    if is_solvable(
                        rem_after,
                        target,
                        allow_negative=self.config.allow_negative,
                        max_steps=steps_after,
                    )
                    else 0.0
                )
            )
        )
        phi_after = 1.0 if won else _potential(rem_after, target)

        terminal_reward = 1.0 if won else 0.0
        # Non-telescoping, strictly non-negative progress reward on valid moves
        progress = max(0.0, phi_after - phi_before)
        dense_reward = terminal_reward + self.config.shaping_coef * progress

        # Exact 1-step budget-aware oracle advantage
        if won:
            oracle_adv = 1.0
        elif v_before > 0.5 and v_after < 0.5:
            oracle_adv = -1.0
        elif v_before > 0.5 and v_after > 0.5:
            oracle_adv = 0.25
        else:
            oracle_adv = 0.0

        if won:
            obs = f"Applied {move.format_equation()}. Target {target} reached! Solved."
        elif self.done:
            obs = (
                f"Applied {move.format_equation()}. Remaining: {list(rem_after)}. "
                f"No turns/moves left; failed to reach {target}."
            )
        else:
            nums_str = ", ".join(str(x) for x in rem_after)
            obs = (
                f"Applied {move.format_equation()}.\n"
                f"Target: {target}\n"
                f"Available numbers: [{nums_str}]\n"
                f"Turns remaining: {steps_after}\n"
                f"Make your next move."
            )

        return StepResult(
            valid=True,
            move=move,
            done=self.done,
            won=won,
            terminal_reward=terminal_reward,
            dense_reward=dense_reward,
            oracle_step_advantage=oracle_adv,
            oracle_v_before=v_before,
            oracle_v_after=v_after,
            steps_left_before=steps_before,
            steps_left_after=steps_after,
            remaining_before=rem_before,
            remaining_after=rem_after,
            observation=obs,
        )
