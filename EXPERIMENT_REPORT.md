# Experiment Report: Credit Assignment in Multi-Step LLM RL (Seed 42)

Controlled comparison of **Terminal RL**, **Discounted RL**, **OPSD**, **OPD**, and **Oracle RL** on multi-step interactive Countdown (`Qwen/Qwen3-4B`, all-linear LoRA `r=32, alpha=64`, `lr=2.5e-5`, 64 rollouts/step, 100 steps = 6,400 rollouts/arm, evaluated on 128 disjoint ID $N \in \{4,5\}$ and 128 OOD $N=6$ prompts).

All raw logs are stored in `results/seed42/*.jsonl` and plots in `figures/`.

## 1. Baseline Gate (Step 0, 32 ID prompts)

| Policy | `pass@1` | Valid Move Rate | Truncation |
| :--- | :---: | :---: | :---: |
| Untrained `Qwen3-4B` | **11.7%** | 91.8% | 0.0% |
| Unprivileged `Qwen3-14B` (OPD teacher) | **21.9%** | 87.5% | 1.7% |
| Privileged `Qwen3-4B` + per-turn reference (OPSD teacher) | **50.0%** | 96.0% | 0.0% |

vLLM vs. PyTorch trainer logprob parity on step 0: `mean_abs_diff = 0.00125`, `p95_abs_diff = 0.00032`.

## 2. Main 9-Arm Results (100 Steps, Seed 42)

| Arm | Peak ID `p@1` | Final ID `p@1` / `p@8` | Peak OOD `p@1` | Final OOD `p@1` / `p@8` | Final Entropy | Decision Share | Blunder Loc. (mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`discounted_dense_rl`** ($K=8, \gamma=0.9$) | **22.8%** | **22.8%** / 26.6% | **46.0%** | **45.9%** / 50.8% | 0.0127 | 41.7% | 29% |
| **`oracle_rl_centered`** ($K=8$, 1-step centered) | **25.2%** | 22.5% / 25.8% | **48.2%** | 44.9% / 59.4% | 0.0242 | 42.3% | **100%** |
| **`opd` (14B frozen)** ($K=1$, `2× H100`) | **23.5%** | 20.1% / 35.9% | 42.1% | 40.5% / 58.6% | 0.0434 | **98.0%** | 37% |
| **`discounted_terminal_rl`** ($K=8, \gamma=0.9$) | 20.4% | 20.4% / 23.4% | 36.4% | 36.4% / 42.2% | 0.0058 | 39.3% | 36% |
| **`opsd_frozen`** ($K=1$, frozen 4B teacher) | 15.8% | 14.4% / **44.5%** | 32.8% | 26.6% / **71.9%** | 0.1078 | **98.1%** | **56%** |
| **`oracle_rl`** ($K=8$, 1-step uncentered) | 26.8% | 12.1% / **48.4%** | 44.5% | 23.0% / **79.7%** | 0.5728 | 3.5% | **100%** |
| **`terminal_rl`** ($K=8, \gamma=1.0$, sparse) | 15.5% | 7.8% / 7.8% | 27.7% | 12.7% / 13.3% | 0.0012 | 0.0% | 28% |
| **`opsd` (moving self-teacher)** ($K=1$) | 1.7% | 0.0% / 0.0% | 3.3% | 0.0% / 0.0% | 0.3940 | 85.0% | 38% |
| **`opsd_k8` (moving self-teacher)** ($K=8$) | 8.7% | 0.0% / 0.0% | 13.1% | 0.0% / 0.0% | 0.1390 | 98.1% | 40% |

![ID and OOD learning curves](figures/fig01_id_ood_learning_curves.png)

## 3. Five Key Findings

1. **Discounting + per-turn baselines rescued sparse RL from entropy collapse.**
   With identical sparse binary reward, $K=8$, and `lr=2.5e-5`, `terminal_rl` ($\gamma=1.0$) collapsed to `entropy = 0.0012` (`7.8%` ID / `12.7%` OOD `pass@1`, `grad_norm = 0.0` by step 50), while `discounted_terminal_rl` ($\gamma=0.90$) reached `20.4%` ID / `36.4%` OOD (`oracle_cosine = +0.966` at step 50).

2. **Non-telescoping dense RL matched the exact centered oracle ceiling and beat 14B OPD on `pass@1`.**
   `discounted_dense_rl` achieved **22.8% ID / 45.9% OOD `pass@1`** on `1× H100`, matching `oracle_rl_centered` (**22.5% / 44.9%**) and beating both `opd` (**20.1% / 40.5%** on `2× H100`) and the 14B teacher's own baseline (**21.9%**).

3. **RL sharpens `pass@1`; token-level distillation preserves `pass@8` diversity.**
   Both `opd` (`98.0%` decision-token credit share, `entropy = 0.043`) and `opsd_frozen` (`98.1%` share, `entropy = 0.108`) concentrated credit surgically on `<move>` tokens instead of smearing ~59% onto boilerplate. That yielded massive `pass@8` gains: `opsd_frozen` reached **44.5% ID / 71.9% OOD `pass@8`** (beating `discounted_dense_rl` by +17.9 pts ID / +21.1 pts OOD) on a single `1× H100`.

   ![pass@1 vs pass@8 frontier](figures/fig02_pass1_vs_pass8_entropy.png)

   ![Granular credit diagnostics](figures/fig03_granular_credit_diagnostics.png)

4. **Freezing the OPSD teacher is mandatory to prevent self-distillation collapse.**
   Syncing the OPSD teacher to the updating student LoRA caused both `opsd` ($K=1$) and `opsd_k8` ($K=8$) to collapse to `0.0%`. Pinning the OPSD teacher to frozen base 4B weights (`opsd_frozen`) completely eliminated collapse (`0.0% → 44.5%` ID / `71.9%` OOD `pass@8`).

5. **Even a 100% perfect oracle requires zero-mean baselining.**
   Uncentered 1-step `oracle_rl` (`AUROC = 1.0`, `blunder_localization = 1.0`) hit the highest peak ID `pass@1` (**26.8%** at step 24), then net negative blunder pressure drove entropy to `0.573` and verbosity to `449` tokens/episode (`19.2%` truncation), crashing `pass@1` to `12.1%` while rocketing OOD `pass@8` to `79.7%`. Zero-mean centering (`oracle_rl_centered`) restored `0.0%` truncation and doubled final `pass@1` (**12.1% → 22.5% ID**, **23.0% → 44.9% OOD**).

   ![Stability ablations](figures/fig04_ablations_stability.png)
