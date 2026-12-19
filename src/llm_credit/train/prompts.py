"""Chat prompt builders (student + dynamic per-turn OPSD teacher) and token-role tagging."""

from __future__ import annotations

import re

from llm_credit.credit.types import TokenRole
from llm_credit.env.countdown import CountdownProblem
from llm_credit.env.solver import Move, find_solution

_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_MOVE_INNER_RE = re.compile(
    r"<move>\s*(-?\d+\s*[+\-*/x×÷]\s*-?\d+)(?:\s*=\s*-?\d+)?\s*</move>",
    re.IGNORECASE | re.DOTALL,
)


def build_student_system_prompt(allow_think: bool = True) -> str:
    if allow_think:
        return (
            "You are playing multi-step Countdown. Each turn, combine two available numbers "
            "using +, -, *, or / (exact integer division only, no negative results) to reach "
            "the target.\n"
            "First reason briefly inside <think>...</think>, then output exactly one move "
            "inside <move>a op b</move>, for example:\n"
            "<think>7 * 6 = 42 gets close to 45.</think>\n"
            "<move>7 * 6</move>"
        )
    return (
        "You are playing multi-step Countdown. Each turn, combine two available numbers "
        "using +, -, *, or / (exact integer division only, no negative results) to reach "
        "the target.\n"
        "Output ONLY one move inside <move>a op b</move>, for example: <move>7 * 6</move>."
    )


def build_opsd_system_prompt(problem: CountdownProblem, allow_think: bool = True) -> str:
    """Turn-0 privileged-context prompt for OPSD (kept for backward compatibility)."""
    return _format_opsd_prompt(
        numbers=problem.numbers,
        target=problem.target,
        solution=problem.reference_solution,
        allow_think=allow_think,
    )


def build_opsd_turn_system_prompt(
    remaining_numbers: tuple[int, ...],
    target: int,
    steps_left: int,
    allow_negative: bool = False,
    allow_think: bool = True,
) -> str:
    """Dynamic per-turn OPSD privileged prompt re-solved from the current state s_k.

    Prevents the turn-0 reference solution from going stale when the student takes a
    valid alternative winning path.
    """
    sol = find_solution(
        remaining_numbers,
        target,
        allow_negative=allow_negative,
        max_steps=steps_left,
    )
    return _format_opsd_prompt(
        numbers=remaining_numbers,
        target=target,
        solution=sol,
        allow_think=allow_think,
    )


def _format_opsd_prompt(
    numbers: tuple[int, ...],
    target: int,
    solution: list[Move] | None,
    allow_think: bool,
) -> str:
    base = build_student_system_prompt(allow_think=allow_think)
    if not solution:
        return (
            f"{base}\n\n"
            f"[Privileged State Note: Target {target} is no longer reachable from "
            f"{list(numbers)} within the remaining turns.]"
        )
    steps_str = "\n".join(
        f"  Step {i + 1}: {m.format_equation()}" for i, m in enumerate(solution)
    )
    return (
        f"{base}\n\n"
        f"[Privileged Continuation from {list(numbers)} to Target {target}]\n"
        f"{steps_str}\n"
        "Prefer moves that keep the puzzle solvable and follow a valid path to the target."
    )


def _find_role_char_spans(text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (decision_spans, think_spans).

    Only the LAST <move>...</move> match is tagged as decision, matching `parse_move`.
    """
    move_matches = list(_MOVE_INNER_RE.finditer(text))
    decision_spans = [move_matches[-1].span(1)] if move_matches else []
    think_spans = [m.span(1) for m in _THINK_SPAN_RE.finditer(text)]
    return decision_spans, think_spans


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def tag_token_roles_by_offsets(
    text: str,
    offsets: list[tuple[int, int]],
) -> list[TokenRole]:
    """Tag each token using tokenizer character offset mappings [(start, end), ...]."""
    decision_spans, think_spans = _find_role_char_spans(text)
    roles: list[TokenRole] = []
    for span in offsets:
        if any(_overlap(span, ds) > 0 for ds in decision_spans):
            roles.append("decision")
        elif any(_overlap(span, ts) > 0 for ts in think_spans):
            roles.append("think")
        else:
            roles.append("boilerplate")
    return roles


def tag_token_roles_simple(text: str, token_strings: list[str]) -> list[TokenRole]:
    """Fallback role tagger when only decoded token strings are available."""
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for tok in token_strings:
        pos = text.find(tok, cursor)
        if pos == -1:
            offsets.append((cursor, cursor + len(tok)))
            cursor += len(tok)
        else:
            offsets.append((pos, pos + len(tok)))
            cursor = pos + len(tok)
    return tag_token_roles_by_offsets(text, offsets)
