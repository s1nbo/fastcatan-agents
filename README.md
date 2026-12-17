# fastcatan-agents

Code, results and protocols of an MSc thesis (TU Berlin, DAI-Labor) on multi-agent reinforcement learning in
4-player Catan with player-to-player trading:

> **When does trading benefit competing agents, and how does competitive threat change their willingness and
> terms of cooperation?**

Three learners (PPO, Double DQN and a Gumbel ISMCTS AlphaZero) are trained by self-play against a league of
their own past versions, then compared with each other and with a PIMC Alpha-Beta search baseline. They are
analysed through trade logs, scripted offer probes and counterfactual rollouts.

- **Simulator:** [fastCatan](https://github.com/s1nbo/fastcatan) 2.2.4 for the final evaluations, 2.2.3 for training (C++ with
  Python bindings, `pip install fastcatan`; 2.2.4 only masks an accept the responder cannot pay).
- **Weights:** every kept checkpoint of every run is on Hugging Face:
  [huggingface.co/s1nbo/fastcatan-agents](https://huggingface.co/s1nbo/fastcatan-agents) (section "Weights").
- **How the agents were trained**, in prose: [`results/training.md`](results/training.md).
- **The final evaluations** (thesis chapter 4): [`EXPERIMENTS.md`](EXPERIMENTS.md); status, deviations and
  results in [`results/final/`](results/final/).

## Final models

Picked by the thesis rule (§3.4.2): crossplay over the checkpoints around the peak, then the top 3 against
Alpha-Beta K=1 (4,000 games, player trades off). On a tie, the crossplay rating decides.

| | checkpoint | net | training | vs Alpha-Beta K=8 (2v2, 1,000 games) | details |
|---|---|---|---|---|---|
| PPO | `runs/ppo_big_s1/ckpt_006000000000.pt` | 2048 × 3 | 6.0B env steps, 50.3 h | 0.144 [0.130, 0.158] | [`results/ppo_long/final.md`](results/ppo_long/final.md) |
| DQN | `runs/dqn_long_s1/ckpt_019000000000.pt` | 2048 × 3 | 19.0B env steps, 144.6 h | 0.303 [0.288, 0.318] | [`results/dqn_long/final.md`](results/dqn_long/final.md) |
| AlphaZero | `runs/az_boot_s1/ckpt_001200000000.pt` | 2048 × 3 | 1.2B env steps, 90.5 h | 0.053 [0.044, 0.063]¹ | [`results/az_long/final.md`](results/az_long/final.md) |

Per-seat win rate of the learner with a Wilson 95% interval; 0.25 is an even match. From the full rerun of the final
evaluations (2026-12-17, [`results/final/RESULTS.md`](results/final/RESULTS.md)). ¹ The final AZ model, picked on
2026-12-17 over 600M to 1800M of `az_boot_s1` (value target the search's root value 4 turns later), replaced
`runs/az_long2_s1/ckpt_000400000000.pt` (1024 × 5, 0.011 [0.008, 0.017] against K=8, searched with TOP_K 16), whose
value head memorized its training games. AZ wins 0.883 alone against three random agents, below the 0.90 the spec
requires, so the hypothesis tests cover PPO and DQN only (`results/final/DEVIATIONS.md` 17).

## Setup

Python 3.12 on Linux (x86-64, CUDA optional) or macOS (Apple silicon, CPU):

```bash
git clone https://github.com/s1nbo/fastcatan-agents.git && cd fastcatan-agents
uv venv --python 3.12                 # or: python3.12 -m venv .venv
uv pip install -r requirements.txt    # or: .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q test_core.py
```

The shell scripts under `results/` use `.venv/bin/python` if it exists. Set `PY=/path/to/python` for another interpreter.
Training needs a CUDA GPU (12 GB were enough). Evaluating PPO and DQN runs fine on a laptop CPU. AlphaZero searches
every move, so its evaluations need many cores.

## Weights

The Hugging Face repo mirrors `runs/`: one folder per run with its kept checkpoints `ckpt_<env steps>.pt`,
`config.json` (every setting, seed, versions, commit), `metrics.jsonl` (training log) and `code.diff`
(uncommitted changes the run trained with). Download into `runs/`, so every path in this repo works as written:

```bash
# the three final models
.venv/bin/hf download s1nbo/fastcatan-agents --local-dir runs \
  --include "ppo_big_s1/ckpt_006000000000.pt" --include "dqn_long_s1/ckpt_019000000000.pt" \
  --include "az_boot_s1/ckpt_001200000000.pt" --include "*/config.json"

# what results/final/run_ppo_dqn.sh and run_b2_training.sh need (60 checkpoints, 3.3 GB)
.venv/bin/hf download s1nbo/fastcatan-agents --local-dir runs \
  --include "ppo_big_s1/ckpt_0??[05]00000000.pt" --include "ppo_big_s1/ckpt_000[12]00000000.pt" \
  --include "dqn_long_s1/ckpt_0??[05]00000000.pt" --include "dqn_long_s1/ckpt_000[12]00000000.pt" \
  --include "ppo_big_s1/*.json*" --include "dqn_long_s1/*.json*"

# everything (74 runs, about 27 GB)
.venv/bin/hf download s1nbo/fastcatan-agents --local-dir runs
```

Add `--dry-run` to see what a command would fetch. An AlphaZero checkpoint needs its run's `config.json` next to
it: `AZAgent.load` takes the search settings from it. `results/hf/upload.sh` published the weights. Rerun it to add
a run, e.g. `az_big_s1` once it has finished.

## Try it

```bash
# the final PPO model alone against three random agents, 400 games
.venv/bin/python evaluate.py vs runs/ppo_big_s1/ckpt_006000000000.pt random --seats 1v3 --games 400
# PPO against DQN, 2v2 with the seats swapped on the same boards, trades on
.venv/bin/python evaluate.py vs runs/ppo_big_s1/ckpt_006000000000.pt runs/dqn_long_s1/ckpt_019000000000.pt --games 400
# watch recorded games (drop a runs/<name>/games/*.jsonl.gz or results/ppo_long/*.jsonl.gz onto the viewer)
.venv/bin/fastcatan view
```

Every match appends one row to `results/eval.jsonl`: A's per-seat win rate with a Wilson 95% interval.

## Reproducing the thesis, step by step

The pipeline is the same for every algorithm. All runs used seed 1 on one workstation (RTX 4070 12 GB,
24 threads). Training budgets are wall-clock hours (`--hours`), so equal hours means equal compute.
Every long command is crash-safe: trainers write `resume.pt` every 10 minutes and `--resume` continues.

**1. Hyperparameter search** (`hpsearch.py`). Stage 1: 16 trials of 1 h at 1024 × 5 (trial 00 = defaults, the
rest random draws). Stage 2: the stage-1 winner at every width {1024, 2048} × depth {3, 5, 7}, 2 h each.
Results: `results/hpsearch_<algo>_s{1,2}/` (report, figures, one row per trial) and the winner in
`results/hpsearch_<algo>_best.json`.

```bash
until .venv/bin/python hpsearch.py ppo --search s1 --trials 16 --hours 1; do sleep 60; done   # also dqn, az
until .venv/bin/python hpsearch.py ppo --search s2 --sizes --hours 2; do sleep 60; done
```

**2. Long runs** (`results/ppo_long/run.sh NAME CONFIG EVERY`). Trains `runs/NAME` for at most 168 h in a restart
loop and evaluates its checkpoints as they appear (against itself a day earlier, the 2 h search winner and
Alpha-Beta K=1). It stops when two lag results in a row show no gain. Learning curves:
`results/<algo>_long/figures/`.

```bash
bash results/ppo_long/run.sh ppo_long_s1 results/hpsearch_ppo_best.json 1000000000   # 1024 x 3, pool 20
bash results/ppo_long/run.sh ppo_big_s1  results/ppo_long/big.json 500000000         # 2048 x 3, pool 50 (final PPO)
bash results/ppo_long/run.sh dqn_long_s1 results/dqn_long/long.json 500000000        # final DQN
bash results/ppo_long/run.sh az_long2_s1 results/az_long/long.json 100000000         # earlier final AZ (until 2026-12-17)
bash results/ppo_long/run.sh az_big_s1   results/az_long/big.json 100000000          # AZ at 2048 x 3
bash results/ppo_long/run.sh az_boot_s1  results/az_long/boot.json 100000000         # final AZ (VALUE_TURNS 4)
```

**3. Final-model selection**: `results/ppo_long/select_big.sh`, `results/dqn_long/select.sh` and
`results/az_long/select.sh` write `crossplay*.log`, `select*.log` and the decision in `final.md`.

**4. Benefit of trading, first study** (Q1, before the final models): `results/benefit/run.sh`, report in
`results/benefit/report.md`.

**5. Final evaluations** (`EXPERIMENTS.md`): every run of thesis Table 4.2 on the final models.

```bash
caffeinate -i bash results/final/run_ppo_dqn.sh    # PPO and DQN: tests, then 19 jobs (drop caffeinate on Linux)
bash results/final/run_b2_training.sh              # P2: b2 over the training checkpoints
OMP_NUM_THREADS=1 .venv/bin/python metrics.py --verdicts ppo=runs/ppo_big_s1/ckpt_006000000000.pt dqn=runs/dqn_long_s1/ckpt_019000000000.pt az=<AZ>
```

Run `metrics.py` with `OMP_NUM_THREADS=1`. Unlike the other scripts it doesn't set this itself, and with one BLAS
thread per core its bootstrap is more than 100 times slower on a busy machine. The run scripts set it.

The runs append to `results/eval.jsonl`, `metrics.jsonl`, `probe.jsonl`, `counterfactual.jsonl` and
`verdicts.jsonl`. These files merge by keeping both sides' rows (`.gitattributes`), so several machines can run
parts of the plan and push their results.

## What is where

| File | What it is |
|---|---|
| `common.py` | observation, trade rules (`TradeRules`), batched matches (`play`), random agent, Wilson CI, run folders and crash recovery, the network body `Trunk` |
| `league.py` | the league of frozen past learners every trainer plays against (PFSP) |
| `ppo.py`, `dqn.py`, `alphazero.py` | the three trainers. They take only `--name --seed --hours --no-trades --config --resume` |
| `alphabeta.py` | the PIMC Alpha-Beta baseline (depth 2, K determinizations) |
| `evaluate.py` | `vs` matches and `crossplay` ratings → `results/eval.jsonl` |
| `metrics.py` | statistics from trade logs (H2, H3, H4) and `--verdicts` (H1-H4, Holm) |
| `probe.py` | scripted offers at real states with an edited lead (H2, H3 in the probe) |
| `counterfactual.py` | confirm vs cancel rollouts at real trades (H1) |
| `robber.py` | the robber's choice of victim and tile |
| `hpsearch.py` | the two-stage hyperparameter search |
| `test_core.py` | tests (`pytest -q test_core.py`) |
| `ppo_demo.py` | a minimal standalone PPO example |
| `EXPERIMENTS.md` | the frozen plan of the final evaluations |
| `CLAUDE.md` (= `AGENTS.md`) | the project rules and conventions, the detailed file table, fastCatan notes |

| Folder | What it holds |
|---|---|
| `results/hpsearch_<algo>_s1`, `_s2` | the searches: `plan.json`, `trials.jsonl`, `results.csv`, `report.md`, `figures/` |
| `results/ppo_long`, `dqn_long`, `az_long` | long runs: driver and selection scripts, configs, logs, learning curves, `final.md` |
| `results/benefit` | the first benefit-of-trading study (Q1) |
| `results/final` | the final evaluations: `STATUS.md`, `DEVIATIONS.md`, run scripts, console logs |
| `results/hf` | the Hugging Face model card and the upload script |
| `results/*.jsonl` | every result row (`eval`, `metrics`, `probe`, `counterfactual`, `verdicts`, `robber`) |
| `runs/<name>` (not in git) | a run's checkpoints, `config.json`, `metrics.jsonl`. From Hugging Face, or written by the trainers |

Trade logs (`*.fcev`) and game recordings (`*.jsonl.gz`) are not in git. They are large, and the scripts
regenerate them.

## License

MIT. The Alpha-Beta value function uses Catanatron's feature list and weights (ideas and numbers only, no code).
