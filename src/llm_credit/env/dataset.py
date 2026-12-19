"""Deterministic generator for guaranteed-solvable multi-step Countdown datasets."""

from __future__ import annotations

import json
import random
from pathlib import Path

from llm_credit.env.countdown import CountdownProblem
from llm_credit.env.solver import count_winning_first_moves, find_solution


def generate_dataset(
    num_problems: int,
    num_operands_choices: list[int],
    min_target: int = 10,
    max_target: int = 100,
    min_solution_depth: int = 2,
    seed: int = 42,
    split: str = "train",
    allow_negative: bool = False,
    exclude_keys: set[tuple[tuple[int, ...], int]] | None = None,
) -> list[CountdownProblem]:
    """Generate unique, guaranteed-solvable Countdown problems with exact shortest depth >= min_solution_depth."""
    rng = random.Random(seed)
    seen: set[tuple[tuple[int, ...], int]] = set(exclude_keys or ())
    problems: list[CountdownProblem] = []

    small_pool = list(range(1, 11))
    large_pool = [12, 15, 20, 25]

    attempts = 0
    max_attempts = num_problems * 100
    while len(problems) < num_problems and attempts < max_attempts:
        attempts += 1
        n = rng.choice(num_operands_choices)
        n_large = 1 if (n >= 4 and rng.random() < 0.35) else 0
        nums = [rng.choice(large_pool) for _ in range(n_large)] + [
            rng.choice(small_pool) for _ in range(n - n_large)
        ]
        rng.shuffle(nums)
        target = rng.randint(min_target, max_target)

        if target in nums:
            continue

        key = (tuple(sorted(nums)), target)
        if key in seen:
            continue

        # find_solution uses iterative-deepening search -> guaranteed shortest solution!
        sol = find_solution(nums, target, allow_negative=allow_negative)
        if sol is None or len(sol) < min_solution_depth:
            continue

        seen.add(key)
        w_first, t_first = count_winning_first_moves(nums, target, allow_negative=allow_negative)
        problems.append(
            CountdownProblem(
                problem_id=f"{split}_{len(problems):05d}",
                numbers=tuple(nums),
                target=target,
                reference_solution=sol,
                shortest_depth=len(sol),
                split=split,
                winning_first_moves=w_first,
                total_first_moves=t_first,
            )
        )

    if len(problems) < num_problems:
        raise RuntimeError(
            f"Only generated {len(problems)}/{num_problems} problems after {max_attempts} attempts."
        )
    return problems


def save_dataset(problems: list[CountdownProblem], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for prob in problems:
            f.write(json.dumps(prob.to_dict()) + "\n")


def load_dataset(path: str | Path) -> list[CountdownProblem]:
    p = Path(path)
    with p.open("r") as f:
        return [CountdownProblem.from_dict(json.loads(line)) for line in f if line.strip()]
