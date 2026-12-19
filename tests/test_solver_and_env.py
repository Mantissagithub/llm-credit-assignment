from llm_credit.env.countdown import CountdownEnv, parse_move
from llm_credit.env.dataset import generate_dataset
from llm_credit.env.solver import (
    apply_move,
    find_solution,
    is_solvable,
    shortest_solution_depth,
)
from llm_credit.train.prompts import build_opsd_turn_system_prompt, tag_token_roles_simple


def test_solver_exact_shortest_and_replay():
    # (10, 5, 2, 1) -> target 15 is solvable in 1 move (10 + 5), must return depth 1
    assert shortest_solution_depth((10, 5, 2, 1), 15) == 1
    sol = find_solution((10, 5, 2, 1), 15)
    assert sol is not None and len(sol) == 1

    nums = (3, 7, 8, 25)
    target = 77
    sol = find_solution(nums, target)
    assert sol is not None
    cur = nums
    for move in sol:
        res = apply_move(cur, move.a, move.op, move.b)
        assert res is not None
        _, cur = res
    assert target in cur


def test_solver_unsolvable_and_budget_aware():
    assert not is_solvable((1, 1), 10)
    assert find_solution((1, 1), 10) is None
    # Solvable in >= 2 steps, so max_steps=1 must return False
    ds = generate_dataset(num_problems=1, num_operands_choices=[4], min_solution_depth=2, seed=42)
    prob = ds[0]
    assert not is_solvable(prob.numbers, prob.target, max_steps=1)
    assert is_solvable(prob.numbers, prob.target, max_steps=prob.shortest_depth)


def test_dataset_zero_one_move_leaks():
    ds = generate_dataset(
        num_problems=64,
        num_operands_choices=[4, 5],
        min_solution_depth=2,
        seed=42,
        split="train",
    )
    assert len(ds) == 64
    for prob in ds:
        d = shortest_solution_depth(prob.numbers, prob.target)
        assert d is not None and d >= 2
        assert prob.shortest_depth == d


def test_parse_move_and_last_move_only_tagging():
    text = "<think>Not <move>1 + 2</move>, instead</think> <move>7 * 6</move>"
    assert parse_move(text) == (7, "*", 6)
    tokens = [t + " " for t in text.split(" ")]
    roles = tag_token_roles_simple(text, tokens)
    # Only the LAST <move>7 * 6</move> tokens should be tagged as decision
    decision_toks = [tok.strip() for tok, role in zip(tokens, roles) if role == "decision"]
    assert any("7" in t for t in decision_toks) and any("6" in t for t in decision_toks)
    assert not any("1" in t for t in decision_toks)


def test_env_budget_exhaustion_drops_oracle_and_invalid_worse_than_valid():
    ds = generate_dataset(num_problems=3, num_operands_choices=[4], min_solution_depth=2, seed=7)
    prob = ds[0]

    # Repeated invalid moves must eventually drop oracle V_after to 0.0 before/at timeout
    env = CountdownEnv()
    env.reset(prob)
    v_afters = []
    while not env.done:
        sr = env.step("garbage output with no move")
        assert not sr.valid
        assert sr.dense_reward < 0.0
        v_afters.append(sr.oracle_v_after)
    assert not sr.won
    assert v_afters[-1] == 0.0

    # Replay exact reference solution -> must win and keep V*(s) == 1.0 throughout
    env2 = CountdownEnv()
    env2.reset(prob)
    for move in prob.reference_solution:
        sr = env2.step(f"<think>ok</think><move>{move.format_expr()}</move>")
        assert sr.valid
        assert sr.dense_reward >= 0.0
        assert sr.oracle_v_before == 1.0
        assert sr.oracle_v_after == 1.0
    assert env2.done and sr.won


def test_dynamic_opsd_prompt_resolves_from_mid_episode_state():
    prompt_solvable = build_opsd_turn_system_prompt((6, 7), target=42, steps_left=1)
    assert "6 * 7 = 42" in prompt_solvable
    prompt_doomed = build_opsd_turn_system_prompt((1, 1), target=42, steps_left=1)
    assert "no longer reachable" in prompt_doomed
