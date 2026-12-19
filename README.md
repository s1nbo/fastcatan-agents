# fastcatan-agents

Code, results and trained agents for the master thesis

> **Reinforcement Learning in Stochastic Multi-Agent Environments: Mastering Settlers of Catan**
> Sinan Bove, Technische Universität Berlin, 2026

The thesis asks whether agents that are rewarded only for winning learn to cooperate through player-to-player
trades in 4-player Catan, and how the threat of a leading opponent changes with whom, at what price and when
they trade. Three learners are trained by self-play: **PPO**, **Double DQN** and an **AlphaZero-style MCTS agent**
(Gumbel root, information-set search). They are compared with a random agent and a PIMC **Alpha-Beta** baseline,
and their trading is analysed through trade logs, scripted offer probes and counterfactual rollouts.

- **Simulator:** [fastCatan](https://github.com/s1nbo/fastcatan) (`pip install fastcatan`), version 2.2.3 for
  training and 2.2.4 for the final evaluations. 2.2.4 only masks an accept that the responder cannot pay.
- **Weights:** every kept checkpoint is on Hugging Face:
  [huggingface.co/s1nbo/fastcatan-agents](https://huggingface.co/s1nbo/fastcatan-agents).
- **Results:** every number in Chapter 5 comes from a row in `results/*.jsonl`. A readable summary of the final
  evaluations is in [`results/final/RESULTS.md`](results/final/RESULTS.md), and everything that was run differently
  from the plan is listed in [`results/final/DEVIATIONS.md`](results/final/DEVIATIONS.md).

## Final models

Each learner was trained once with seed 1 and stopped by the rule of thesis Section 3.5.4. The final model is the
best checkpoint, picked by a round robin around the peak and a match against Alpha-Beta (thesis Appendix D).

| Learner | Checkpoint | Training | Alone vs 3 random | vs 2 Alpha-Beta K=8, no trades | Selection |
|---|---|---|---|---|---|
| PPO | `runs/ppo_big_s1/ckpt_006000000000.pt` | 6.0·10⁹ steps, 50.3 h | 2,398 / 2,400 | 14.4% [13.0, 15.8] | [`results/ppo_long/final.md`](results/ppo_long/final.md) |
| DQN | `runs/dqn_long_s1/ckpt_019000000000.pt` | 1.9·10¹⁰ steps, 144.6 h | 2,394 / 2,400 | 30.4% [28.8, 31.8] | [`results/dqn_long/final.md`](results/dqn_long/final.md) |
| MCTS | `runs/az_boot_s1/ckpt_001200000000.pt` | 1.2·10⁹ steps, 90.5 h | 2,119 / 2,400 | 5.3% [4.4, 6.3] | [`results/az_long/final.md`](results/az_long/final.md) |

All three use a 2048 × 3 network. Win rates against Alpha-Beta are per seat with a 95% Wilson interval, and 25% is an
even match. The MCTS agent wins fewer than 90% of its games against random agents, so following the protocol of
Section 4.4 only its results are described and the hypothesis tests cover PPO and DQN.

## Setup

Python 3.12 on Linux (x86-64, CUDA optional) or macOS (Apple silicon, CPU):

```bash
git clone https://github.com/s1nbo/fastcatan-agents.git && cd fastcatan-agents
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q test_core.py
```

Training needs a CUDA GPU (12 GB were enough). Evaluating PPO and DQN runs on a laptop CPU. The MCTS agent searches
every move, so its evaluations need many cores. The shell scripts under `results/` use `.venv/bin/python` if it
exists. Set `PY=/path/to/python` for another interpreter.

### Download the weights

The Hugging Face repository mirrors `runs/`. Download into `runs/` so every path in this repository works as written:

```bash
# the three final models
.venv/bin/hf download s1nbo/fastcatan-agents --local-dir runs \
  --include "ppo_big_s1/ckpt_006000000000.pt" --include "dqn_long_s1/ckpt_019000000000.pt" \
  --include "az_boot_s1/ckpt_001200000000.pt" --include "*/config.json"

# everything (about 27 GB)
.venv/bin/hf download s1nbo/fastcatan-agents --local-dir runs
```

An MCTS checkpoint needs its run's `config.json` next to it, because the search settings are read from it.

## Try it

```bash
# PPO alone against three random agents
.venv/bin/python evaluate.py vs runs/ppo_big_s1/ckpt_006000000000.pt random --seats 1v3 --games 400
# PPO against DQN, two seats each, seats swapped on the same boards, trading on
.venv/bin/python evaluate.py vs runs/ppo_big_s1/ckpt_006000000000.pt runs/dqn_long_s1/ckpt_019000000000.pt --games 400
# watch recorded games in the browser viewer
.venv/bin/fastcatan view
```

Every match appends one row to `results/eval.jsonl`.

## How the thesis maps to this repository

| Thesis | What | Code | Results |
|---|---|---|---|
| 3.1 | Random and Alpha-Beta baselines | `common.py`, `alphabeta.py` | |
| 3.2–3.4 | Observation, network, PPO, DQN, MCTS agent | `common.py`, `ppo.py`, `dqn.py`, `alphazero.py` | |
| 3.5.2 | Self-play with an opponent pool (PFSP) | `league.py` | |
| 3.5.3, App. B | Two-stage hyperparameter search | `hpsearch.py` | `results/hpsearch_<algo>_s1`, `_s2`, `results/hpsearch_<algo>_best.json` |
| 3.5.4, App. D | Final runs, stop rule, model selection | `results/<algo>_long/run.sh`, `select*.sh` | `results/ppo_long`, `dqn_long`, `az_long` (logs, learning curves, `final.md`) |
| 5.2 | Strength against random and Alpha-Beta, cross-play | `evaluate.py` | `results/eval.jsonl` |
| 5.3 | Prerequisite: good against bad offers | `probe.py` | `results/probe.jsonl` |
| 5.4 (H1) | Benefit: B2, B3, B_AB tables and single-trade rollouts | `evaluate.py`, `counterfactual.py` | `results/eval.jsonl`, `results/counterfactual.jsonl` |
| 5.5 (H2) | Willingness to trade with the leader: logs, lead probes, robber | `metrics.py`, `probe.py`, `robber.py` | `results/metrics.jsonl`, `probe.jsonl`, `robber.jsonl` |
| 5.6 (H3) | Terms of trade | `metrics.py`, `counterfactual.py` | `results/metrics.jsonl`, `counterfactual.jsonl` |
| 5.7 (H4) | Cooperation near the end of the game | `metrics.py`, `probe.py` | `results/metrics.jsonl`, `probe.jsonl` |
| 5.1, 5.8 (H5) | Verdicts with Holm correction, consistency across learners | `metrics.py --verdicts` | `results/verdicts.jsonl` |
| 5.9 | Robustness (other rollout rule, neighbouring checkpoints) | `counterfactual.py --offers-after free`, `explain.py` | `results/counterfactual.jsonl`, `results/explain.jsonl` |
| 5.10 | Why the learners differ (exploratory) | `explain.py` | `results/explain.jsonl` |

## Reproducing the thesis

All runs used one workstation (RTX 4070 with 12 GB, 24 hardware threads). Training budgets are wall-clock hours
(`--hours`). Trainers save their full state every 10 minutes and continue with `--resume` after a crash.

**1. Hyperparameter search** (Section 3.5.3). Stage 1 trains the defaults and 15 random draws for 1 h each. Stage 2
trains the stage-1 winner for 2 h at every width {1024, 2048} × depth {3, 5, 7}.

```bash
until .venv/bin/python hpsearch.py ppo --search s1 --trials 16 --hours 1; do sleep 60; done   # also dqn, az
until .venv/bin/python hpsearch.py ppo --search s2 --sizes --hours 2; do sleep 60; done
```

**2. Final runs** (Section 3.5.4). Each run trains for at most 168 h, evaluates its checkpoints as they appear and
stops when two evaluations in a row show no progress.

```bash
bash results/ppo_long/run.sh ppo_big_s1  results/ppo_long/big.json 500000000   # PPO
bash results/ppo_long/run.sh dqn_long_s1 results/dqn_long/long.json 500000000  # DQN
bash results/ppo_long/run.sh az_boot_s1  results/az_long/boot.json 100000000   # MCTS agent
```

The earlier MCTS runs of Appendix D.4 (`az_long2_s1` at 1024 × 5 and `az_big_s1` at 2048 × 3, whose value heads
memorized their training games) have their configs and logs in `results/az_long/`.

**3. Model selection** (Appendix D): `results/ppo_long/select_big.sh`, `results/dqn_long/select.sh` and
`results/az_long/select_boot.sh`. The decision is recorded in each folder's `final.md`.

**4. Evaluations** (Chapter 4, Table 4.2). The numbers in the thesis come from one full rerun of every evaluation
for all three learners on the workstation, from a single commit:

```bash
AZ=runs/az_boot_s1/ckpt_001200000000.pt bash results/final/run_rerun.sh
```

It runs every evaluation of Table 4.2, the robustness checks of Section 5.9 and the analyses of Section 5.10, and
ends with `metrics.py --verdicts` (one Holm family). It skips jobs that already finished, so after a crash it can
simply be started again, and `DRY=1` lists the jobs without running them. Console logs go to
`results/final/runlogs_ws/`, and every number goes to `results/*.jsonl`. `results/final/results_md.py` turns those
rows into [`results/final/RESULTS.md`](results/final/RESULTS.md).

Run `metrics.py` by hand only with `OMP_NUM_THREADS=1`. Its bootstrap is much slower with one BLAS thread per core.

## Files

| File | What it is |
|---|---|
| `common.py` | observation, trade rules, batched matches, random agent, Wilson intervals, run folders, the network body |
| `league.py` | the pool of frozen past learners every trainer plays against (PFSP sampling) |
| `ppo.py`, `dqn.py`, `alphazero.py` | the three trainers |
| `alphabeta.py` | the PIMC Alpha-Beta baseline (depth 2, K determinizations) |
| `evaluate.py` | `vs` matches and `crossplay` ratings |
| `probe.py` | scripted offers at real states, with an edited lead of the proposer or of a third player |
| `counterfactual.py` | confirm-or-cancel rollouts at real trades |
| `metrics.py` | statistics from trade logs and the Holm-corrected verdicts |
| `robber.py` | the robber's choice of victim and tile |
| `explain.py` | the robustness checks and exploratory analyses of Sections 5.9 and 5.10 |
| `hpsearch.py` | the two-stage hyperparameter search |
| `test_core.py` | tests (`pytest -q test_core.py`) |
| `ppo_demo.py` | a minimal standalone PPO example |
| `EXPERIMENTS.md` | the evaluation plan, fixed before the final evaluations were run |
| `results/final/DEVIATIONS.md` | every point where the evaluations differ from that plan, with the reason |

Trade logs (`*.fcev`), game recordings (`*.jsonl.gz`) and checkpoints are not in git. The checkpoints are on
Hugging Face, and the scripts regenerate the logs.

## License

MIT. The Alpha-Beta value function uses Catanatron's feature list and weights (ideas and numbers only, no code).
