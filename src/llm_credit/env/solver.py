"""Exact memoized solver for multi-step Countdown.

Provides:
- Exact shortest-solution depth d*(s) via depth-bounded search
- Budget-aware solvability oracle V*(s, steps_left) in {0, 1}
- Shortest reference trajectory for OPSD (re-solvable from any mid-episode state)
- Winning-move branching factor diagnostics
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

Op = Literal["+", "-", "*", "/"]


@dataclass(frozen=True)
class Move:
    a: int
    op: Op
    b: int
    result: int

    def format_expr(self) -> str:
        return f"{self.a} {self.op} {self.b}"

    def format_equation(self) -> str:
        return f"{self.a} {self.op} {self.b} = {self.result}"

    def to_dict(self) -> dict:
        return {"a": self.a, "op": self.op, "b": self.b, "result": self.result}

    @classmethod
    def from_dict(cls, d: dict) -> Move:
        return cls(a=int(d["a"]), op=d["op"], b=int(d["b"]), result=int(d["result"]))


def apply_move(
    numbers: tuple[int, ...],
    a: int,
    op: Op,
    b: int,
    allow_negative: bool = False,
) -> tuple[Move, tuple[int, ...]] | None:
    """Validate and apply (a op b) to a multiset of remaining numbers.

    Returns (Move, new_numbers_tuple) if legal, else None.
    """
    nums = list(numbers)
    try:
        nums.remove(a)
        nums.remove(b)
    except ValueError:
        return None

    if op == "+":
        res = a + b
    elif op == "-":
        res = a - b
        if not allow_negative and res < 0:
            return None
    elif op == "*":
        res = a * b
    elif op == "/":
        if b == 0 or a % b != 0:
            return None
        res = a // b
    else:
        return None

    nums.append(res)
    return Move(a=a, op=op, b=b, result=res), tuple(nums)


def _iter_unique_moves(
    sorted_nums: tuple[int, ...],
    allow_negative: bool = False,
):
    """Yield (Move, next_sorted_nums) for all distinct legal moves."""
    n = len(sorted_nums)
    seen_pairs: set[tuple[int, int]] = set()
    for i in range(n):
        for j in range(i + 1, n):
            x, y = sorted_nums[i], sorted_nums[j]
            if (x, y) in seen_pairs:
                continue
            seen_pairs.add((x, y))

            rest = sorted_nums[:i] + sorted_nums[i + 1 : j] + sorted_nums[j + 1 :]

            # Commutative ops: + and *
            for op, res in (("+", x + y), ("*", x * y)):
                nxt = tuple(sorted(rest + (res,)))
                yield Move(a=x, op=op, b=y, result=res), nxt

            # Non-commutative ops: - and /
            candidates: list[tuple[int, Op, int, int]] = []
            if y - x >= 0 or allow_negative:
                candidates.append((y, "-", x, y - x))
            if x != y and (x - y >= 0 or allow_negative):
                candidates.append((x, "-", y, x - y))
            if x != 0 and y % x == 0:
                candidates.append((y, "/", x, y // x))
            if x != y and y != 0 and x % y == 0:
                candidates.append((x, "/", y, x // y))

            for a, op, b, res in candidates:
                nxt = tuple(sorted(rest + (res,)))
                yield Move(a=a, op=op, b=b, result=res), nxt


@lru_cache(maxsize=500_000)
def _solve_within_depth(
    sorted_nums: tuple[int, ...],
    target: int,
    max_depth: int,
    allow_negative: bool,
) -> tuple[Move, ...] | None:
    """Return a solution of length <= max_depth, or None."""
    if target in sorted_nums:
        return ()
    if max_depth <= 0 or len(sorted_nums) <= 1:
        return None

    # Fast 1-step check before recursing deeper
    moves_and_next = list(_iter_unique_moves(sorted_nums, allow_negative=allow_negative))
    for move, _ in moves_and_next:
        if move.result == target:
            return (move,)

    if max_depth == 1:
        return None

    for move, nxt in moves_and_next:
        sub = _solve_within_depth(nxt, target, max_depth - 1, allow_negative)
        if sub is not None:
            return (move,) + sub
    return None


@lru_cache(maxsize=500_000)
def _shortest_solution_cached(
    sorted_nums: tuple[int, ...],
    target: int,
    allow_negative: bool,
) -> tuple[Move, ...] | None:
    """Iterative-deepening search guaranteeing the minimum-move solution."""
    if target in sorted_nums:
        return ()
    max_possible = len(sorted_nums) - 1
    for depth in range(1, max_possible + 1):
        sol = _solve_within_depth(sorted_nums, target, depth, allow_negative)
        if sol is not None:
            return sol
    return None


def shortest_solution_depth(
    numbers: tuple[int, ...] | list[int],
    target: int,
    allow_negative: bool = False,
) -> int | None:
    """Exact minimum number of moves d*(s) to reach target, or None if unsolvable."""
    sol = _shortest_solution_cached(tuple(sorted(numbers)), target, allow_negative)
    return len(sol) if sol is not None else None


def is_solvable(
    numbers: tuple[int, ...] | list[int],
    target: int,
    allow_negative: bool = False,
    max_steps: int | None = None,
) -> bool:
    """Budget-aware solvability oracle V*(s, max_steps) in {0, 1}.

    When `max_steps` is provided, returns True iff the target is reachable within
    `max_steps` remaining turns (so timeout / wasted invalid turns drop V* to 0).
    """
    depth = shortest_solution_depth(numbers, target, allow_negative=allow_negative)
    if depth is None:
        return False
    if max_steps is not None:
        return depth <= max_steps
    return True


def find_solution(
    numbers: tuple[int, ...] | list[int],
    target: int,
    allow_negative: bool = False,
    max_steps: int | None = None,
) -> list[Move] | None:
    """Return a shortest valid sequence of Moves solving Countdown, or None."""
    sol = _shortest_solution_cached(tuple(sorted(numbers)), target, allow_negative)
    if sol is None:
        return None
    if max_steps is not None and len(sol) > max_steps:
        return None
    return list(sol)


def count_winning_first_moves(
    numbers: tuple[int, ...] | list[int],
    target: int,
    allow_negative: bool = False,
    max_steps: int | None = None,
) -> tuple[int, int]:
    """Return (num_winning_moves, num_total_legal_moves) from this state."""
    sorted_nums = tuple(sorted(numbers))
    next_budget = None if max_steps is None else max_steps - 1
    winning = 0
    total = 0
    for move, nxt in _iter_unique_moves(sorted_nums, allow_negative=allow_negative):
        total += 1
        if move.result == target:
            if max_steps is None or max_steps >= 1:
                winning += 1
        elif (next_budget is None or next_budget >= 1) and is_solvable(
            nxt, target, allow_negative=allow_negative, max_steps=next_budget
        ):
            winning += 1
    return winning, total
