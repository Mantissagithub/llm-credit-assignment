"""PyTorch + PEFT LoRA + Liger trainer with batched forward/backward, logprob parity, and grad probe."""

from __future__ import annotations

import copy
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from llm_credit.config import CreditConfig, ModelConfig, TrainConfig
from llm_credit.credit.losses import compute_policy_loss
from llm_credit.credit.types import Rollout, TurnRecord
from llm_credit.credit.weights import assign_credit_weights
from llm_credit.metrics.grad_probe import compute_grad_snr_and_oracle_cosine


class PolicyTrainer:
    """Single-GPU PyTorch/LoRA trainer for all credit-assignment arms."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        device: str = "cuda:0",
        model=None,
    ) -> None:
        import torch

        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if model_cfg.dtype == "bfloat16" else torch.float16

        if model is not None:
            self.model = model.to(self.device)
        else:
            self.model = self._build_model(model_cfg)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            betas=(0.9, 0.95),
        )

    def _build_model(self, cfg: ModelConfig):
        from transformers import AutoModelForCausalLM

        model_cls = AutoModelForCausalLM
        if cfg.use_liger:
            try:
                from liger_kernel.transformers import AutoLigerKernelForCausalLM

                model_cls = AutoLigerKernelForCausalLM
            except ImportError:
                pass

        model = model_cls.from_pretrained(
            cfg.student_model,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
        )
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        if cfg.use_lora:
            from peft import LoraConfig, TaskType, get_peft_model

            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=cfg.lora_target_modules,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)

        return model.to(self.device)

    def _forward_batch_turn_logprobs(
        self,
        batch_turns: list[TurnRecord],
        disable_adapter: bool = False,
        compute_entropy: bool = False,
    ) -> tuple[list, list | None]:
        """Batched right-padded forward pass returning per-turn [T_resp] logprobs & optional entropies.

        Slices ONLY response-predicting positions before log_softmax to keep Qwen3 151k-vocab
        VRAM low while giving a ~4-5x speedup over per-turn sequential forward passes.
        """
        import torch
        import torch.nn.functional as F

        if not batch_turns:
            return [], ([] if compute_entropy else None)

        seqs = []
        p_lens = []
        r_lens = []
        for turn in batch_turns:
            if not turn.prompt_token_ids or not turn.token_ids:
                raise ValueError("TurnRecord must have non-empty prompt_token_ids and token_ids.")
            seqs.append(turn.prompt_token_ids + turn.token_ids)
            p_lens.append(len(turn.prompt_token_ids))
            r_lens.append(len(turn.token_ids))

        max_len = max(len(s) for s in seqs)
        bsz = len(seqs)
        input_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        for i, seq in enumerate(seqs):
            n = len(seq)
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long, device=self.device)
            attention_mask[i, :n] = 1

        ctx = (
            self.model.disable_adapter()
            if (disable_adapter and hasattr(self.model, "disable_adapter"))
            else nullcontext()
        )
        with ctx:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            logits = outputs.logits

        tok_lps_list = []
        ent_list = [] if compute_entropy else None
        for i, turn in enumerate(batch_turns):
            p_len = p_lens[i]
            r_len = r_lens[i]
            resp_logits = logits[i, p_len - 1 : p_len - 1 + r_len, :].float()
            log_probs = F.log_softmax(resp_logits, dim=-1)
            target_ids = torch.tensor(turn.token_ids, dtype=torch.long, device=self.device)
            tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            tok_lps_list.append(tok_lps)
            if compute_entropy and ent_list is not None:
                probs = log_probs.exp()
                ent_list.append(-(probs * log_probs).sum(dim=-1))

        return tok_lps_list, ent_list

    def _forward_turn_logprobs(
        self,
        turn: TurnRecord,
        disable_adapter: bool = False,
        compute_entropy: bool = False,
    ):
        lps_list, ent_list = self._forward_batch_turn_logprobs(
            [turn], disable_adapter=disable_adapter, compute_entropy=compute_entropy
        )
        return lps_list[0], (ent_list[0] if ent_list is not None else None)

    def check_logprob_parity(
        self, rollouts: list[Rollout], max_turns: int = 16
    ) -> dict[str, float]:
        """Verify trainer logprobs match vLLM sampler logprobs before spending training steps."""
        import torch

        self.model.eval()
        turns = [t for r in rollouts for t in r.turns if t.num_tokens > 0][:max_turns]
        diffs: list[float] = []
        mbs = max(1, self.train_cfg.micro_batch_size)
        with torch.no_grad():
            for i in range(0, len(turns), mbs):
                batch = turns[i : i + mbs]
                lps_list, _ = self._forward_batch_turn_logprobs(batch, disable_adapter=False)
                for turn, tok_lps in zip(batch, lps_list):
                    sampler_lps = torch.tensor(
                        turn.student_logprobs, dtype=torch.float32, device=self.device
                    )
                    abs_diff = (tok_lps - sampler_lps).abs().cpu().numpy()
                    diffs.extend(abs_diff.tolist())

        if not diffs:
            return {
                "parity/num_tokens": 0.0,
                "parity/mean_abs_diff": 0.0,
                "parity/max_abs_diff": 0.0,
            }
        arr = np.asarray(diffs, dtype=np.float64)
        return {
            "parity/num_tokens": float(len(arr)),
            "parity/mean_abs_diff": float(arr.mean()),
            "parity/max_abs_diff": float(arr.max()),
            "parity/p95_abs_diff": float(np.percentile(arr, 95)),
        }

    def score_turn_decision_logprobs(
        self, rollouts: list[Rollout]
    ) -> dict[tuple[str, int], float]:
        """Score mean logprob on executed decision tokens per turn (for collateral damage)."""
        import torch

        self.model.eval()
        items = [(r.rollout_id, t) for r in rollouts for t in r.turns if t.num_tokens > 0]
        mbs = max(1, self.train_cfg.micro_batch_size)
        out: dict[tuple[str, int], float] = {}
        with torch.no_grad():
            for i in range(0, len(items), mbs):
                chunk = items[i : i + mbs]
                lps_list, _ = self._forward_batch_turn_logprobs(
                    [t for _, t in chunk], disable_adapter=False
                )
                for (rid, turn), tok_lps in zip(chunk, lps_list):
                    lps_list_cpu = tok_lps.cpu().tolist()
                    dec_lps = [
                        lp
                        for role, lp in zip(turn.token_roles, lps_list_cpu)
                        if role == "decision"
                    ]
                    out[(rid, turn.turn_idx)] = float(
                        np.mean(dec_lps if dec_lps else lps_list_cpu)
                    )
        return out

    def _populate_ref_logprobs(self, rollouts: list[Rollout]) -> None:
        """Compute frozen base-model ref_logprobs in batches with zero extra VRAM via disable_adapter()."""
        import torch

        if not hasattr(self.model, "disable_adapter"):
            return
        turns = [t for r in rollouts for t in r.turns if t.num_tokens > 0 and t.ref_logprobs is None]
        if not turns:
            return
        self.model.eval()
        mbs = max(1, self.train_cfg.micro_batch_size)
        with torch.no_grad():
            for i in range(0, len(turns), mbs):
                batch = turns[i : i + mbs]
                lps_list, _ = self._forward_batch_turn_logprobs(batch, disable_adapter=True)
                for turn, ref_lps in zip(batch, lps_list):
                    turn.ref_logprobs = ref_lps.cpu().tolist()

    def train_step(
        self,
        rollouts: list[Rollout],
        credit_cfg: CreditConfig,
    ) -> dict[str, float]:
        """Run one optimizer update over all turns in `rollouts` using batched micro-batches."""
        import torch

        if credit_cfg.kl_beta > 0.0:
            self._populate_ref_logprobs(rollouts)

        turns = [t for r in rollouts for t in r.turns if t.num_tokens > 0]
        if not turns:
            return {"train/pg_loss": 0.0, "train/kl_loss": 0.0, "train/grad_norm": 0.0}

        total_tokens = sum(t.num_tokens for t in turns)
        mbs = max(1, self.train_cfg.micro_batch_size)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        pg_sum = 0.0
        kl_sum = 0.0
        clip_sum = 0.0
        ent_sum = 0.0

        for i in range(0, len(turns), mbs):
            batch = turns[i : i + mbs]
            lps_list, ent_list = self._forward_batch_turn_logprobs(
                batch, disable_adapter=False, compute_entropy=True
            )
            assert ent_list is not None

            batch_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            for turn, new_lps, ent in zip(batch, lps_list, ent_list):
                old_lps = torch.tensor(
                    turn.student_logprobs, dtype=torch.float32, device=self.device
                )
                credits = torch.tensor(
                    turn.token_credits, dtype=torch.float32, device=self.device
                )
                mask = torch.ones_like(new_lps)
                ref_lps = (
                    torch.tensor(turn.ref_logprobs, dtype=torch.float32, device=self.device)
                    if turn.ref_logprobs is not None
                    else None
                )

                out = compute_policy_loss(
                    new_logprobs=new_lps.unsqueeze(0),
                    old_logprobs=old_lps.unsqueeze(0),
                    token_credits=credits.unsqueeze(0),
                    mask=mask.unsqueeze(0),
                    clip_eps=credit_cfg.clip_eps,
                    ref_logprobs=ref_lps.unsqueeze(0) if ref_lps is not None else None,
                    kl_beta=credit_cfg.kl_beta,
                    entropies=ent.unsqueeze(0),
                )

                weight = turn.num_tokens / max(total_tokens, 1)
                batch_loss = batch_loss + out.loss * weight
                pg_sum += out.pg_loss * weight
                kl_sum += out.kl_loss * weight
                clip_sum += out.clip_frac * weight
                ent_sum += out.mean_entropy * weight

            batch_loss.backward()

        trainable = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable, self.train_cfg.max_grad_norm).item()
            if trainable
            else 0.0
        )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        return {
            "train/pg_loss": float(pg_sum),
            "train/kl_loss": float(kl_sum),
            "train/clip_frac": float(clip_sum),
            "train/entropy": float(ent_sum),
            "train/grad_norm": grad_norm,
            "train/num_turns": float(len(turns)),
            "train/num_tokens": float(total_tokens),
        }

    def _flatten_trainable_grad(self):
        import torch

        parts = []
        for p in self.model.parameters():
            if p.requires_grad:
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                parts.append(g.detach().float().reshape(-1).cpu())
        return torch.cat(parts)

    def _compute_group_grad(self, group_rollouts: list[Rollout], clip_eps: float):
        import torch

        turns = [t for r in group_rollouts for t in r.turns if t.num_tokens > 0]
        total_toks = max(sum(t.num_tokens for t in turns), 1)
        mbs = max(1, self.train_cfg.micro_batch_size)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        for i in range(0, len(turns), mbs):
            batch = turns[i : i + mbs]
            lps_list, _ = self._forward_batch_turn_logprobs(batch, disable_adapter=False)
            batch_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            for turn, new_lps in zip(batch, lps_list):
                old_lps = torch.tensor(
                    turn.student_logprobs, dtype=torch.float32, device=self.device
                )
                credits = torch.tensor(
                    turn.token_credits, dtype=torch.float32, device=self.device
                )
                mask = torch.ones_like(new_lps)
                out = compute_policy_loss(
                    new_logprobs=new_lps.unsqueeze(0),
                    old_logprobs=old_lps.unsqueeze(0),
                    token_credits=credits.unsqueeze(0),
                    mask=mask.unsqueeze(0),
                    clip_eps=clip_eps,
                )
                batch_loss = batch_loss + out.loss * (turn.num_tokens / total_toks)
            batch_loss.backward()

        vec = self._flatten_trainable_grad()
        self.optimizer.zero_grad(set_to_none=True)
        return vec

    def run_grad_probe(
        self,
        frozen_rollouts: list[Rollout],
        credit_cfg: CreditConfig,
        num_eval_groups: int = 8,
    ) -> dict[str, float]:
        """Compute Gradient SNR and cosine similarity to exact solver-oracle gradient g*."""
        method_rollouts = copy.deepcopy(frozen_rollouts)
        assign_credit_weights(method_rollouts, credit_cfg)
        groups: dict[str, list[Rollout]] = defaultdict(list)
        for r in method_rollouts:
            groups[r.group_id].append(r)

        per_group_grads = [
            self._compute_group_grad(grp, clip_eps=credit_cfg.clip_eps)
            for grp in groups.values()
        ]

        oracle_rollouts = copy.deepcopy(frozen_rollouts)
        oracle_cfg = CreditConfig(arm="oracle_rl", group_size=credit_cfg.group_size)
        assign_credit_weights(oracle_rollouts, oracle_cfg)
        oracle_grad = self._compute_group_grad(oracle_rollouts, clip_eps=credit_cfg.clip_eps)

        return compute_grad_snr_and_oracle_cosine(
            per_group_grads=per_group_grads,
            oracle_grad=oracle_grad,
            num_eval_groups=num_eval_groups,
        )

    def save_lora_adapter(self, path: str | Path) -> str:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(p))
        return str(p)

    def save_checkpoint(self, ckpt_dir: str | Path, step: int) -> None:
        import torch

        p = Path(ckpt_dir)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(p / "adapter"))
        torch.save(
            {"step": step, "optimizer": self.optimizer.state_dict()},
            p / "trainer_state.pt",
        )

    def load_checkpoint(self, ckpt_dir: str | Path) -> int:
        import torch
        from peft import PeftModel

        p = Path(ckpt_dir)
        state = torch.load(p / "trainer_state.pt", map_location=self.device)
        if isinstance(self.model, PeftModel):
            self.model.load_adapter(str(p / "adapter"), adapter_name="default")
        self.optimizer.load_state_dict(state["optimizer"])
        return int(state["step"])
