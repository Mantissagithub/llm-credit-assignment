# llm-credit-assignment

Controlled study of **credit assignment in multi-step LLM RL**, continuing the variance/diversity/horizon diagnostics from `crn-puffer-rl`:

1. **Terminal RL (GRPO / RLOO)** — sparse binary win/loss, $K=8$ rollouts/prompt, flat trajectory credit $w_t = \hat{A}_{\text{traj}}$.
2. **Discounted RL** — multi-step $\gamma < 1$ with potential-based intermediate shaping + terminal win bonus, turn-level credit $w_t = \hat{A}_{\text{step}}(k)$.
3. **OPSD (On-Policy Self-Distillation)** — on-policy student rollouts ($K=1$, $8\times$ unique prompts), per-token reverse KL against the *same* 4B model conditioned on the exact solver's reference solution.
4. **OPD (On-Policy Distillation)** — on-policy student rollouts ($K=1$), per-token reverse KL against a stronger same-tokenizer teacher (`Qwen/Qwen3-14B`).
5. **Oracle-Shaped RL (optional control)** — dense step reward from the exact Countdown solvability oracle $\gamma V^*(s_{k+1}) - V^*(s_k)$.

## Environment: Multi-Step Interactive Countdown

Each turn, the model outputs optional `<think>...</think>` followed by `<move>a op b</move>`. The environment validates the move, updates the multiset of remaining numbers, and returns the new state.

An **exact memoized Countdown solver** (`src/llm_credit/env/solver.py`) provides:
- Guaranteed-solvable **ID ($N \in \{4, 5\}$)** and **OOD ($N = 6$)** datasets.
- Exact reference trajectories for OPSD.
- Ground-truth solvability $V^*(s_k) \in \{0, 1\}$ and solution count $M^*(s_k)$ at every turn.

## Granular Credit-Assignment Metrics

All four arms are mapped onto a unified per-token credit signal $w_t$ (and turn-level sum $\bar{w}_k$), enabling apples-to-apples diagnostics:
- **Turn-level:** Blunder Localization Rate, Good-Prefix Collateral Damage (false-negative rate & $\Delta\log\pi$), Move-Quality AUROC (overall & by turn index $k$).
- **Token-level:** Decision-token (`a op b`) vs. `<think>` vs. boilerplate share of $|w_t|$, plus Gini sparsity.
- **Gradient-level:** Gradient SNR and cosine alignment $\cos(\hat{g}_{\text{method}}, g^*)$ to the solver-oracle gradient on a frozen checkpoint.

## Local Setup & CPU Verification

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
pytest
```

## Running on Modal

```bash
# Terminal RL / Discounted RL / OPSD on 1x H100 (80GB)
modal run modal_app.py --config configs/terminal_rl.yaml
modal run modal_app.py --config configs/discounted_rl.yaml
modal run modal_app.py --config configs/opsd.yaml

# OPD on 2x H100 (GPU 0: 4B student + vLLM, GPU 1: 14B teacher vLLM)
modal run modal_app.py::run_opd --config configs/opd.yaml
```
