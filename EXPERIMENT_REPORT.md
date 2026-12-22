# Experiment report

This is the detailed version of the results in the [README](README.md). The [blog post](https://www.pradheep.dev/blogs/llm-credit-assignment) explains the ideas behind them.

All runs train `Qwen/Qwen3-4B` on multi-step Countdown with a LoRA adapter (`r=32`, `alpha=64`), a learning rate of `2.5e-5` and seed 42. Each run has 100 steps with 64 games per step, which is 6,400 games. The logs are in `results/seed42/`.

- **ID** means 128 new games with 4 or 5 numbers, the same size as in training.
- **OOD** means 128 games with 6 numbers, which the model never trains on.
- **pass@1** is how often one attempt wins, and **pass@8** is how often at least one of 8 attempts wins.

## Before training

This check uses 32 ID puzzles. The student played each one 4 times and the teachers played each one once.

| Model | pass@1 | Valid moves | Cut off |
|---|---:|---:|---:|
| `Qwen3-4B`, the student | 11.7% | 91.8% | 0.0% |
| `Qwen3-14B`, the OPD teacher | 21.9% | 87.5% | 1.7% |
| `Qwen3-4B` with the solution in its prompt, the OPSD teacher | 50.0% | 96.0% | 0.0% |

vLLM generates the games and PyTorch trains on them, so both need to agree on the log probabilities. At step 0 the mean absolute difference was 0.00125 and the 95th percentile was 0.00032.

## Results after 100 steps

Peak is the best of the four evaluations, which ran every 25 steps.

| Run | ID pass@1, peak | ID pass@1 | ID pass@8 | OOD pass@1, peak | OOD pass@1 | OOD pass@8 | Final entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `discounted_dense_rl` (step rewards) | 22.8% | **22.8%** | 26.6% | 46.0% | **45.9%** | 50.8% | 0.013 |
| `oracle_rl_centered` | 25.2% | 22.5% | 25.8% | **48.2%** | 44.9% | 59.4% | 0.024 |
| `discounted_terminal_rl` | 20.4% | 20.4% | 23.4% | 36.4% | 36.4% | 42.2% | 0.006 |
| `opd` | 23.5% | 20.1% | 35.9% | 42.1% | 40.5% | 58.6% | 0.043 |
| `opsd_frozen` | 15.8% | 14.4% | 44.5% | 32.8% | 26.6% | 71.9% | 0.108 |
| `oracle_rl` (uncentered) | **26.8%** | 12.1% | **48.4%** | 44.5% | 23.0% | **79.7%** | 0.573 |
| `terminal_rl` | 15.5% | 7.8% | 7.8% | 27.7% | 12.7% | 13.3% | 0.001 |
| `opsd_k8` (teacher updated with the student) | 8.7% | 0.0% | 0.0% | 13.1% | 0.0% | 0.0% | 0.139 |
| `opsd` (teacher updated with the student) | 1.7% | 0.0% | 0.0% | 3.3% | 0.0% | 0.0% | 0.394 |

`opd` used two H100s because the 14B teacher needs its own GPU. The other runs used one.

![ID and OOD scores after 100 steps](assets/fig05_final_results_dotplot.png)

## Where the credit goes

I scored the same 128 games from the untrained model with six of the methods. Distillation puts 98 to 100% of its credit on the move. The RL methods put about 59% on the tags and the end-of-text token, because every token in a turn gets the same weight.

![Share of credit on each kind of token](assets/fig03_token_role_heatmap.png)

Within a game, 80% of the credit sits on 3.2% of the tokens for OPSD and 3.6% for OPD. Terminal RL needs 80% of the tokens.

![How few tokens hold most of the credit](assets/fig11_credit_concentration.png)

### Does it blame the right move?

The first table uses 32 different lost games from the untrained model. It counts which move got the most blame, meaning the most negative weight. If two moves tie, the earlier one counts.

| Method | Right move | First move, wrongly | Another wrong move | Every move the same | No blame |
|---|---:|---:|---:|---:|---:|
| Oracle RL | 32 | 0 | 0 | 0 | 0 |
| OPD | 16 | 7 | 9 | 0 | 0 |
| OPSD | 14 | 16 | 2 | 0 | 0 |
| RL with step rewards | 5 | 0 | 7 | 0 | 20 |
| Discounted RL | 2 | 0 | 4 | 0 | 26 |
| Terminal RL | 0 | 0 | 0 | 6 | 26 |

![Which move each method blames, across 32 lost games](assets/fig10_blunder_staircase.png)

The training logs track two similar numbers. The last column splits ties evenly, so a run that blames no move still scores about 25%. Treat values near 25% as no signal.

| Run | Credit on the move, last step | Losing move found, average over training |
|---|---:|---:|
| `oracle_rl_centered` | 42.3% | 100% |
| `oracle_rl` | 3.5% | 100% |
| `opsd_frozen` | 98.1% | 56% |
| `opsd_k8` | 98.1% | 47% |
| `opsd` | 85.0% | 44% |
| `opd` | 98.0% | 39% |
| `terminal_rl` | no credit left | 28% |
| `discounted_terminal_rl` | 39.3% | 27% |
| `discounted_dense_rl` | 41.7% | 27% |

## Findings

### Discounting kept RL learning

`terminal_rl` and `discounted_terminal_rl` use the same win or lose reward, 8 attempts per prompt and the same learning rate. Terminal RL stopped learning after step 38. In every group, all 8 attempts got the same reward, so its gradient was zero. It ended at 7.8% ID and 12.7% OOD pass@1.

Discounting the reward and comparing attempts turn by turn gave the model something to learn from in 66 of the 100 steps instead of 20. It ended at 20.4% ID and 36.4% OOD.

![Scores and entropy during training](assets/fig06_ood_learning_and_entropy.png)

### Step rewards matched the oracle at pass@1

`discounted_dense_rl` reached 22.8% ID and 45.9% OOD, against 22.5% and 44.9% for the centered oracle. OPD ended at 20.1% and 40.5%. The oracle keeps an advantage with 8 tries on OOD games, 59.4% against 50.8%.

![Win rate during training for each method](assets/fig09_reward_climbing.png)

### Distillation gains more from extra tries

With 8 tries, `opsd_frozen` reached 44.5% ID and 71.9% OOD. That is 17.9 and 21.1 points above `discounted_dense_rl`. The distilled models also keep a higher entropy, 0.108 for OPSD and 0.043 for OPD against 0.013 with step rewards.

![pass@1 against pass@8 for every method](assets/fig07_sharpness_vs_diversity.png)

### OPSD needs a frozen teacher

When the teacher was updated along with the student, both `opsd` and `opsd_k8` fell to 0.0%. Keeping the teacher at the original 4B weights brought pass@8 to 44.5% ID and 71.9% OOD.

### The oracle needs a baseline

The uncentered oracle had the best ID pass@1 of any evaluation, 26.8% at step 25. After that, its negative scores outweighed the positive ones. Entropy rose to 0.573 and games grew to 449 tokens, with 19.2% of the answers cut off. It ended at 12.1% ID pass@1, but had the highest pass@8 of all, 48.4% ID and 79.7% OOD.

Subtracting the batch average removed the cut-off answers. Final pass@1 rose from 12.1% to 22.5% ID and from 23.0% to 44.9% OOD.

![OPSD and oracle runs before and after the fix](assets/fig08_stability_fixes.png)
