# llm-credit-assignment

When a model loses a game, which of its tokens should take the blame? This repo trains `Qwen/Qwen3-4B` on the same game with different answers to that question and compares the results.

**Read the blog post: [Where Does the Credit Go, and Does It Help?](https://www.pradheep.dev/blogs/llm-credit-assignment)**

![Credit distribution and win rates for every method](assets/results_summary.png)

## What I found

- **OPD's credit is much denser than RL's.** It scores every token, and 80% of its credit sits on about 4% of them. Terminal RL needs 80% of the tokens to hold the same share.
- **Dense doesn't mean correct.** OPD blamed the losing move the most in 16 of 32 lost games. The oracle got all 32, because it uses a solver.
- **Discounting matches OPD with one try, without a teacher.** It took terminal RL from 7.8% to 20.4%. OPD reached 20.1%.
- **Step rewards did as well as the oracle with one try**, 22.8% against 22.5%.
- **Distillation gains more from extra tries.** With 8 tries, OPSD wins 44.5% of games and RL with step rewards wins 26.6%.

## The game

Countdown gives the model a few numbers and a target. Each turn the model plays one move, such as `<move>7 * 6</move>`, and sees the numbers that are left. A solver checks after every move if the target can still be reached, so we know exactly which move lost each game.

![One lost game, scored by every method](assets/fig04_failed_trajectory_strip.png)

## Methods

Every method turns a game into one weight per token. The rest of the training loop is shared.

| Method | Config | How it scores a token |
|---|---|---|
| Terminal RL | `terminal_rl.yaml` | The final reward minus the group average. Every token in the game gets the same number. |
| Discounted RL | `discounted_terminal_rl.yaml` | Discounted reward from that turn onwards, minus the group average for the same turn. |
| RL with step rewards | `discounted_rl.yaml` | Discounted RL plus a small reward for getting closer to the target. |
| Oracle RL | `oracle_rl_centered.yaml` | The solver gives `+1` for the winning move, `-1` for the losing move and `+0.25` for a move that keeps the game winnable. The batch average is then subtracted. |
| Oracle RL, uncentered | `oracle_rl.yaml` | The same scores without subtracting the average. |
| OPD | `opd.yaml` | How much more likely a `Qwen/Qwen3-14B` teacher finds the token than the student does (log probability difference). |
| OPSD | `opsd_frozen.yaml` | The same as OPD, but the teacher is the original 4B model with the solution in its prompt. |

The RL methods play each prompt 8 times and compare the attempts. OPD and OPSD play 64 different prompts once.

## Full results

Scores after 100 training steps with 64 games per step, on 128 new games of each kind. `pass@1` is how often one attempt wins. `pass@8` is how often at least one of 8 attempts wins. Before training, the model wins 11.7% of 4 and 5 number games at `pass@1`, measured on 32 separate puzzles.

| Method | 4 or 5 numbers, pass@1 | 4 or 5 numbers, pass@8 | 6 numbers, pass@1 | 6 numbers, pass@8 | Final entropy |
|---|---:|---:|---:|---:|---:|
| RL with step rewards | **22.8%** | 26.6% | **45.9%** | 50.8% | 0.013 |
| Oracle RL | 22.5% | 25.8% | 44.9% | 59.4% | 0.024 |
| Discounted RL | 20.4% | 23.4% | 36.4% | 42.2% | 0.006 |
| OPD | 20.1% | 35.9% | 40.5% | 58.6% | 0.043 |
| OPSD | 14.4% | 44.5% | 26.6% | 71.9% | 0.108 |
| Oracle RL, uncentered | 12.1% | **48.4%** | 23.0% | **79.7%** | 0.573 |
| Terminal RL | 7.8% | 7.8% | 12.7% | 13.3% | 0.001 |
| OPSD, teacher updated with the student | 0.0% | 0.0% | 0.0% | 0.0% | 0.394 |

The model never trains on 6 number games. All runs use seed 42, a LoRA adapter (`r=32`, `alpha=64`), a learning rate of `2.5e-5` and a sampling temperature of 0.8.

### Which move gets the blame

I took 32 different lost games and checked if the move that got the most blame was the one that lost the game. In the 19 games where the mistake came after the first move, OPD blamed the right move in 8 and OPSD in 2. OPSD blamed the first move in 16 of them.

![Which move each method blames, across 32 lost games](assets/fig10_blunder_staircase.png)

### Two runs that broke

OPSD fell to 0% when its teacher was updated along with the student. Keeping the teacher frozen fixed it.

The uncentered oracle became more random and wrote much longer answers, 449 tokens per game instead of about 42. Subtracting the average brought `pass@1` on 6 number games from 23.0% to 44.9%.

![OPSD and oracle runs before and after the fix](assets/fig08_stability_fixes.png)

The rest of the figures are in [`assets/`](assets), and [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) has the detailed numbers.

## Run it

Install and run the tests:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev,modal]"
pytest
```

Training runs on [Modal](https://modal.com). This trains one method with the settings from the table above:

```bash
modal run modal_app.py --mode train --config configs/terminal_rl.yaml --steps 100 --eval-prompts 128
```

Change `--config` to run another method. All of them use one H100, except `configs/opd.yaml`, which uses two because the 14B teacher needs its own GPU.

Without `--mode train`, the command only runs a quick check of the untrained models.

## What's in the repo

| Path | Contents |
|---|---|
| `src/llm_credit/env/` | The game and the solver |
| `src/llm_credit/credit/` | How each method computes its weights, and the losses |
| `src/llm_credit/train/` | Prompts, rollouts and the training loop |
| `src/llm_credit/metrics/` | Measurements of where the credit goes |
| `configs/` | One file per method |
| `results/seed42/` | Training and evaluation logs for every run |
| `results/token_space_dump.json` | 128 games from the untrained model, with every method's weight for each token |
