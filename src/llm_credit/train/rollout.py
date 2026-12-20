"""Multi-step rollout collector with sync mock CPU backend and async batched vLLM backend."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Protocol

from llm_credit.config import CreditConfig, EnvConfig, TrainConfig
from llm_credit.credit.types import Rollout, TurnRecord
from llm_credit.env.countdown import CountdownEnv, CountdownProblem
from llm_credit.env.solver import _iter_unique_moves, find_solution
from llm_credit.train.prompts import (
    build_opsd_turn_system_prompt,
    build_student_system_prompt,
    tag_token_roles_simple,
)


@dataclass
class TurnGeneration:
    text: str
    token_ids: list[int]
    token_strings: list[str]
    logprobs: list[float]
    prompt_token_ids: list[int] = field(default_factory=list)
    truncated: bool = False


class RolloutBackend(Protocol):
    def generate_turn(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        env_state: tuple[tuple[int, ...], int] | None = None,
    ) -> TurnGeneration: ...

    def score_teacher_logprobs(
        self,
        teacher_messages: list[dict[str, str]],
        response_text: str,
        token_ids: list[int],
        token_strings: list[str],
        student_logprobs: list[float],
        is_winning_move: bool | None = None,
    ) -> list[float]: ...


class MockHeuristicBackend:
    """Deterministic CPU backend for dry-runs and unit tests."""

    def __init__(self, solve_prob: float = 0.65, seed: int = 0) -> None:
        self.solve_prob = solve_prob
        self.rng = random.Random(seed)

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        env_state: tuple[tuple[int, ...], int] | None = None,
    ) -> TurnGeneration:
        assert env_state is not None, "MockHeuristicBackend requires env_state=(numbers, target)"
        numbers, target = env_state

        sol = find_solution(numbers, target)
        chosen_expr = None
        if sol and self.rng.random() < self.solve_prob:
            chosen_expr = sol[0].format_expr()
        else:
            legal = [m for m, _ in _iter_unique_moves(tuple(sorted(numbers)))]
            if legal:
                chosen_expr = self.rng.choice(legal).format_expr()
            else:
                chosen_expr = "1 + 1"

        text = f"<think>Try {chosen_expr}.</think>\n<move>{chosen_expr}</move>"
        token_strings = text.split(" ")
        spaced = [
            t + (" " if i < len(token_strings) - 1 else "")
            for i, t in enumerate(token_strings)
        ]
        token_ids = [abs(hash(t)) % 50000 for t in spaced]
        prompt_ids = [1, 2, 3, 4]
        logprobs = [-0.6 - 0.2 * self.rng.random() for _ in spaced]
        return TurnGeneration(
            text=text,
            token_ids=token_ids,
            token_strings=spaced,
            logprobs=logprobs,
            prompt_token_ids=prompt_ids,
            truncated=False,
        )

    def score_teacher_logprobs(
        self,
        teacher_messages: list[dict[str, str]],
        response_text: str,
        token_ids: list[int],
        token_strings: list[str],
        student_logprobs: list[float],
        is_winning_move: bool | None = None,
    ) -> list[float]:
        roles = tag_token_roles_simple(response_text, token_strings)
        out: list[float] = []
        for role, s_lp in zip(roles, student_logprobs):
            if role == "decision":
                delta = 0.8 if is_winning_move else -2.2
            elif role == "think":
                delta = 0.15 if is_winning_move else -0.35
            else:
                delta = 0.02
            out.append(min(-0.01, s_lp + delta))
        return out


class VLLMOpenAIBackend:
    """Async + sync OpenAI-compatible vLLM client with LoRA hot-reload.

    Sends exact `prompt_token_ids` to `/v1/completions` and requires `return_token_ids=True`
    so the trainer and vLLM operate on bit-for-bit identical token IDs.
    """

    def __init__(
        self,
        student_base_url: str,
        student_model: str,
        tokenizer,
        teacher_base_url: str | None = None,
        teacher_model: str | None = None,
        enable_thinking: bool = False,
        freeze_teacher: bool = False,
        max_concurrency: int = 32,
        timeout: float = 180.0,
    ) -> None:
        import httpx

        self.student_base_url = student_base_url.rstrip("/")
        self.base_student_model = student_model
        self.active_student_model = student_model
        self.teacher_base_url = (teacher_base_url or student_base_url).rstrip("/")
        self.teacher_model = teacher_model or student_model
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.freeze_teacher = freeze_teacher
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self._active_lora_name: str | None = None
        self.sync_client = httpx.Client(timeout=timeout)

    def _encode_messages(self, messages: list[dict[str, str]]) -> list[int]:
        try:
            prompt_str = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            prompt_str = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return list(self.tokenizer.encode(prompt_str, add_special_tokens=False))

    def hot_reload_lora(self, lora_name: str, lora_path: str) -> None:
        """Dynamically load a newly saved LoRA adapter into vLLM and unload the previous one."""
        resp = self.sync_client.post(
            f"{self.student_base_url}/v1/load_lora_adapter",
            json={"lora_name": lora_name, "lora_path": lora_path},
        )
        resp.raise_for_status()
        prev = self._active_lora_name
        self._active_lora_name = lora_name
        self.active_student_model = lora_name
        # For moving-teacher OPSD, keep teacher synced to updated policy unless frozen
        if (
            not self.freeze_teacher
            and self.teacher_base_url == self.student_base_url
            and self.teacher_model in (self.base_student_model, prev)
        ):
            self.teacher_model = lora_name
        if prev is not None and prev != lora_name:
            import httpx

            try:
                self.sync_client.post(
                    f"{self.student_base_url}/v1/unload_lora_adapter",
                    json={"lora_name": prev},
                )
            except httpx.HTTPError:
                return

    def _parse_completion_choice(
        self, choice: dict, prompt_ids: list[int]
    ) -> TurnGeneration:
        text = choice["text"]
        lp_info = choice["logprobs"]
        raw_tokens = lp_info["tokens"]
        raw_lps = lp_info["token_logprobs"]
        if any(x is None for x in raw_lps):
            raise ValueError("vLLM returned None in student token_logprobs.")
        logprobs = [float(x) for x in raw_lps]
        token_ids = choice.get("token_ids")
        if token_ids is None and raw_tokens and all(
            isinstance(t, str) and t.startswith("token_id:") for t in raw_tokens
        ):
            token_ids = [int(t.split("token_id:", 1)[1]) for t in raw_tokens]
            token_strings = [self.tokenizer.decode([tid]) for tid in token_ids]
        elif token_ids is not None:
            token_strings = list(raw_tokens)
        else:
            raise ValueError(
                "vLLM did not return `token_ids` or `token_id:<int>` tokens; launch vLLM with "
                "`--return-tokens-as-token-ids` to prevent ID/logprob misalignment."
            )
        if not (len(token_ids) == len(logprobs) == len(token_strings)):
            raise ValueError(
                f"vLLM length mismatch: token_ids={len(token_ids)}, "
                f"logprobs={len(logprobs)}, tokens={len(token_strings)}"
            )
        truncated = choice.get("finish_reason") == "length"
        return TurnGeneration(
            text=text,
            token_ids=list(token_ids),
            token_strings=list(token_strings),
            logprobs=logprobs,
            prompt_token_ids=prompt_ids,
            truncated=truncated,
        )

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        env_state: tuple[tuple[int, ...], int] | None = None,
    ) -> TurnGeneration:
        prompt_ids = self._encode_messages(messages)
        resp = self.sync_client.post(
            f"{self.student_base_url}/v1/completions",
            json={
                "model": self.active_student_model,
                "prompt": prompt_ids,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "logprobs": 1,
                "return_token_ids": True,
            },
        )
        resp.raise_for_status()
        return self._parse_completion_choice(resp.json()["choices"][0], prompt_ids)

    async def _apost_with_retry(
        self,
        client,
        sem: asyncio.Semaphore,
        url: str,
        payload: dict,
        max_retries: int = 4,
    ) -> dict:
        import httpx

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                async with sem:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    return resp.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    async def agenerate_turn(
        self,
        client,
        sem: asyncio.Semaphore,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        model_override: str | None = None,
        base_url_override: str | None = None,
    ) -> TurnGeneration:
        prompt_ids = self._encode_messages(messages)
        url = (base_url_override or self.student_base_url).rstrip("/")
        model = model_override or self.active_student_model
        data = await self._apost_with_retry(
            client=client,
            sem=sem,
            url=f"{url}/v1/completions",
            payload={
                "model": model,
                "prompt": prompt_ids,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "logprobs": 1,
                "return_token_ids": True,
            },
        )
        return self._parse_completion_choice(data["choices"][0], prompt_ids)

    def score_teacher_logprobs(
        self,
        teacher_messages: list[dict[str, str]],
        response_text: str,
        token_ids: list[int],
        token_strings: list[str],
        student_logprobs: list[float],
        is_winning_move: bool | None = None,
    ) -> list[float]:
        prompt_ids = self._encode_messages(teacher_messages)
        full_ids = prompt_ids + list(token_ids)
        resp = self.sync_client.post(
            f"{self.teacher_base_url}/v1/completions",
            json={
                "model": self.teacher_model,
                "prompt": full_ids,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 1,
            },
        )
        resp.raise_for_status()
        all_lps = resp.json()["choices"][0]["logprobs"]["token_logprobs"]
        resp_lps = all_lps[len(prompt_ids) : len(prompt_ids) + len(token_ids)]
        if len(resp_lps) != len(token_ids) or any(x is None for x in resp_lps):
            raise ValueError(
                f"Missing/None teacher logprobs (expected {len(token_ids)}, got {len(resp_lps)})."
            )
        return [float(x) for x in resp_lps]

    async def ascore_teacher_logprobs(
        self,
        client,
        sem: asyncio.Semaphore,
        teacher_messages: list[dict[str, str]],
        token_ids: list[int],
        teacher_url_override: str | None = None,
        teacher_model_override: str | None = None,
    ) -> list[float]:
        prompt_ids = self._encode_messages(teacher_messages)
        full_ids = prompt_ids + list(token_ids)
        url = (teacher_url_override or self.teacher_base_url).rstrip("/")
        model = teacher_model_override or self.teacher_model
        data = await self._apost_with_retry(
            client=client,
            sem=sem,
            url=f"{url}/v1/completions",
            payload={
                "model": model,
                "prompt": full_ids,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 1,
            },
        )
        all_lps = data["choices"][0]["logprobs"]["token_logprobs"]
        resp_lps = all_lps[len(prompt_ids) : len(prompt_ids) + len(token_ids)]
        if len(resp_lps) != len(token_ids) or any(x is None for x in resp_lps):
            raise ValueError(
                f"Missing/None teacher logprobs (expected {len(token_ids)}, got {len(resp_lps)})."
            )
        return [float(x) for x in resp_lps]


async def _collect_single_rollout_async(
    client,
    sem: asyncio.Semaphore,
    backend: VLLMOpenAIBackend,
    prob: CountdownProblem,
    group_id: str,
    k: int,
    env_cfg: EnvConfig,
    credit_cfg: CreditConfig,
    train_cfg: TrainConfig,
    use_opsd_prompt_as_policy: bool = False,
    model_override: str | None = None,
    base_url_override: str | None = None,
    score_teacher: bool = False,
) -> Rollout:
    student_sys = build_student_system_prompt(allow_think=env_cfg.allow_think)
    env = CountdownEnv(config=env_cfg, gamma=credit_cfg.gamma)
    init_obs = env.reset(prob)

    convo_msgs: list[dict[str, str]] = [{"role": "user", "content": init_obs}]
    rollout = Rollout(problem=prob, rollout_id=f"{group_id}_r{k}", group_id=group_id)

    turn_idx = 0
    while not env.done:
        state_nums = env.numbers
        state_steps_left = env.steps_left

        if use_opsd_prompt_as_policy:
            policy_sys = build_opsd_turn_system_prompt(
                remaining_numbers=state_nums,
                target=prob.target,
                steps_left=state_steps_left,
                allow_negative=env_cfg.allow_negative,
                allow_think=env_cfg.allow_think,
            )
        else:
            policy_sys = student_sys

        policy_msgs = [{"role": "system", "content": policy_sys}] + list(convo_msgs)
        gen = await backend.agenerate_turn(
            client=client,
            sem=sem,
            messages=policy_msgs,
            max_tokens=train_cfg.max_new_tokens_per_turn,
            temperature=train_cfg.temperature,
            top_p=train_cfg.top_p,
            model_override=model_override,
            base_url_override=base_url_override,
        )
        sr = env.step(gen.text)
        roles = tag_token_roles_simple(gen.text, gen.token_strings)

        teacher_lps: list[float] | None = None
        if score_teacher:
            if credit_cfg.arm == "opsd":
                t_sys = build_opsd_turn_system_prompt(
                    remaining_numbers=state_nums,
                    target=prob.target,
                    steps_left=state_steps_left,
                    allow_negative=env_cfg.allow_negative,
                    allow_think=env_cfg.allow_think,
                )
            else:
                t_sys = student_sys
            teacher_msgs = [{"role": "system", "content": t_sys}] + list(convo_msgs)
            teacher_lps = await backend.ascore_teacher_logprobs(
                client=client,
                sem=sem,
                teacher_messages=teacher_msgs,
                token_ids=gen.token_ids,
            )

        rollout.turns.append(
            TurnRecord(
                turn_idx=turn_idx,
                response_text=gen.text,
                token_ids=gen.token_ids,
                token_roles=roles,
                student_logprobs=gen.logprobs,
                prompt_token_ids=gen.prompt_token_ids,
                truncated=gen.truncated,
                teacher_logprobs=teacher_lps,
                step_result=sr,
            )
        )

        convo_msgs.append({"role": "assistant", "content": gen.text})
        convo_msgs.append({"role": "user", "content": sr.observation})
        rollout.total_terminal_reward += sr.terminal_reward
        rollout.total_dense_reward += sr.dense_reward
        if sr.won:
            rollout.won = True
        turn_idx += 1

    return rollout


async def collect_rollouts_async(
    problems: list[CountdownProblem],
    backend: VLLMOpenAIBackend,
    env_cfg: EnvConfig,
    credit_cfg: CreditConfig,
    train_cfg: TrainConfig,
    step_idx: int = 0,
    group_size_override: int | None = None,
    use_opsd_prompt_as_policy: bool = False,
    model_override: str | None = None,
    base_url_override: str | None = None,
    score_teacher_override: bool | None = None,
) -> list[Rollout]:
    """Collect K multi-step rollouts per problem concurrently against vLLM."""
    import httpx

    k_size = group_size_override if group_size_override is not None else credit_cfg.group_size
    score_teacher = (
        score_teacher_override
        if score_teacher_override is not None
        else (credit_cfg.arm in ("opsd", "opd"))
    )
    sem = asyncio.Semaphore(backend.max_concurrency)
    limits = httpx.Limits(
        max_connections=backend.max_concurrency * 2,
        max_keepalive_connections=backend.max_concurrency,
    )

    async with httpx.AsyncClient(timeout=backend.timeout, limits=limits) as client:
        tasks = []
        for p_idx, prob in enumerate(problems):
            group_id = f"s{step_idx}_p{p_idx}_{prob.problem_id}"
            for k in range(k_size):
                tasks.append(
                    _collect_single_rollout_async(
                        client=client,
                        sem=sem,
                        backend=backend,
                        prob=prob,
                        group_id=group_id,
                        k=k,
                        env_cfg=env_cfg,
                        credit_cfg=credit_cfg,
                        train_cfg=train_cfg,
                        use_opsd_prompt_as_policy=use_opsd_prompt_as_policy,
                        model_override=model_override,
                        base_url_override=base_url_override,
                        score_teacher=score_teacher,
                    )
                )
        return list(await asyncio.gather(*tasks))


def collect_rollouts(
    problems: list[CountdownProblem],
    backend: RolloutBackend,
    env_cfg: EnvConfig,
    credit_cfg: CreditConfig,
    train_cfg: TrainConfig,
    step_idx: int = 0,
) -> list[Rollout]:
    """Unified rollout collection: async batched for vLLM, sync for MockHeuristicBackend."""
    if isinstance(backend, VLLMOpenAIBackend):
        return asyncio.run(
            collect_rollouts_async(
                problems=problems,
                backend=backend,
                env_cfg=env_cfg,
                credit_cfg=credit_cfg,
                train_cfg=train_cfg,
                step_idx=step_idx,
            )
        )

    rollouts: list[Rollout] = []
    needs_teacher = credit_cfg.arm in ("opsd", "opd")
    student_sys = build_student_system_prompt(allow_think=env_cfg.allow_think)

    for p_idx, prob in enumerate(problems):
        group_id = f"s{step_idx}_p{p_idx}_{prob.problem_id}"

        for k in range(credit_cfg.group_size):
            env = CountdownEnv(config=env_cfg, gamma=credit_cfg.gamma)
            init_obs = env.reset(prob)

            student_msgs = [
                {"role": "system", "content": student_sys},
                {"role": "user", "content": init_obs},
            ]
            convo_msgs = [{"role": "user", "content": init_obs}]

            rollout = Rollout(
                problem=prob,
                rollout_id=f"{group_id}_r{k}",
                group_id=group_id,
            )

            turn_idx = 0
            while not env.done:
                state_nums = env.numbers
                state_steps_left = env.steps_left

                gen = backend.generate_turn(
                    messages=student_msgs,
                    max_tokens=train_cfg.max_new_tokens_per_turn,
                    temperature=train_cfg.temperature,
                    top_p=train_cfg.top_p,
                    env_state=(state_nums, prob.target),
                )
                sr = env.step(gen.text)
                roles = tag_token_roles_simple(gen.text, gen.token_strings)

                teacher_lps: list[float] | None = None
                if needs_teacher:
                    if credit_cfg.arm == "opsd":
                        teacher_sys = build_opsd_turn_system_prompt(
                            remaining_numbers=state_nums,
                            target=prob.target,
                            steps_left=state_steps_left,
                            allow_negative=env_cfg.allow_negative,
                            allow_think=env_cfg.allow_think,
                        )
                    else:
                        teacher_sys = student_sys
                    teacher_msgs = [{"role": "system", "content": teacher_sys}] + list(convo_msgs)
                    is_win_move = bool(sr.valid and sr.oracle_v_after > 0.5)
                    teacher_lps = backend.score_teacher_logprobs(
                        teacher_messages=teacher_msgs,
                        response_text=gen.text,
                        token_ids=gen.token_ids,
                        token_strings=gen.token_strings,
                        student_logprobs=gen.logprobs,
                        is_winning_move=is_win_move,
                    )

                rollout.turns.append(
                    TurnRecord(
                        turn_idx=turn_idx,
                        response_text=gen.text,
                        token_ids=gen.token_ids,
                        token_roles=roles,
                        student_logprobs=gen.logprobs,
                        prompt_token_ids=gen.prompt_token_ids,
                        truncated=gen.truncated,
                        teacher_logprobs=teacher_lps,
                        step_result=sr,
                    )
                )

                student_msgs.append({"role": "assistant", "content": gen.text})
                student_msgs.append({"role": "user", "content": sr.observation})
                convo_msgs.append({"role": "assistant", "content": gen.text})
                convo_msgs.append({"role": "user", "content": sr.observation})

                rollout.total_terminal_reward += sr.terminal_reward
                rollout.total_dense_reward += sr.dense_reward
                if sr.won:
                    rollout.won = True
                turn_idx += 1

            rollouts.append(rollout)

    return rollouts
