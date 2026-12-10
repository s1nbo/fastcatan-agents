# Hyperparameter search: AZ, stage 2 (`s2`)

Started 2026-11-10 01:11; 6 of 6 trials finished. Code f3318007e5 with uncommitted changes (`code.diff`); fastCatan 2.2.3, torch 2.5.1+cu124; NVIDIA GeForce RTX 4070, 24 CPUs (`macintosh`).

## Protocol

- 6 trials of 2.0 h of training each, one at a time, trades on, seed 1 for every trial. League snapshots every 20,000 games, self-play share P_SELFPLAY = 0.8.
- Trial 00 is the reference: the stage-1 winner at its own size; the others are the same settings at every other size.
- Each final checkpoint plays 400 games on the same boards (seeds 7000 + 100k for k < 10, one process each), 2v2 with the seats swapped, against the reference (trial 00), trades on; Alpha-Beta K=1, player trades off; random, trades on. Per-seat win rate with a Wilson 95% interval (chance 0.25; truncated games count for nobody).
- Trading: 200 games of each agent against itself, with trade logs (metrics.py).
- Ranking by vs reference (trial 00), ties broken by the other two.

## Search space

| setting | default | searched |
|---|---|---|
| WIDTH | 1024 | 1024, 2048 |
| DEPTH | 5 | 3, 5, 7 |

## Results

| rank | trial | settings | vs reference | vs AB K=1 | vs random | env steps | steps/s | games | trades/game | acceptance |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 00 (reference) | N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8 | 0.259 [0.234, 0.283] | 0.000 [0.000, 0.005] | 0.380 [0.358, 0.400] | 20M | 3k | 5,845 | 7.93 | 0.12 |
| 2 | 03 | N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8, WIDTH=2048, DEPTH=3 | 0.253 [0.228, 0.277] | 0.000 [0.000, 0.005] | 0.391 [0.370, 0.410] | 20M | 3k | 9,306 | 6.97 | 0.116 |
| 3 | 04 | N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8, WIDTH=2048 | 0.225 [0.201, 0.249] | 0.000 [0.000, 0.005] | 0.362 [0.340, 0.383] | 17M | 2k | 6,337 | 9.22 | 0.167 |
| 4 | 05 | N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8, WIDTH=2048, DEPTH=7 | 0.211 [0.188, 0.236] | 0.000 [0.000, 0.005] | 0.357 [0.334, 0.379] | 15M | 2k | 5,700 | 6.88 | 0.112 |
| 5 | 02 | N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8, DEPTH=7 | 0.195 [0.172, 0.219] | 0.003 [0.001, 0.009] | 0.334 [0.310, 0.356] | 20M | 3k | 7,954 | 7.96 | 0.129 |
| 6 | 01 | N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8, DEPTH=3 | 0.191 [0.168, 0.216] | 0.001 [0.000, 0.007] | 0.294 [0.269, 0.317] | 22M | 3k | 10,092 | 5.01 | 0.094 |

**Winner: trial 00** (N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8), vs reference (trial 00) 0.259 [0.234, 0.283]. The reference itself ranks first.

## Figures

![ranking](figures/ranking.png)

*Per-seat win rate of every trial's final checkpoint after 2.0 h of training (400 games each, 2v2 with seats swapped, Wilson 95% intervals; dashed: chance 0.25). Trials are sorted by vs reference (trial 00).* (`figures/ranking.pdf`)

![sizes](figures/sizes.png)

*Win rate vs reference (trial 00) after 2.0 h of training, by network size (the stage-1 winner's settings).* (`figures/sizes.pdf`)

![speed](figures/speed.png)

*Env steps per second (thousands) after 2.0 h of training, by network size (the stage-1 winner's settings).* (`figures/speed.pdf`)

![curves](figures/curves.png)

*Training curves of every trial (time-binned means), colored by its final ranking score (vs reference (trial 00)): darker is better.* (`figures/curves.pdf`)

![trading](figures/trading.png)

*Left: ranking score against trades per game (200 self-play games per trial). Right: share of offers accepted by the proposer's lead, for the best trial and the reference (Wilson 95%); a falling line means the leader is frozen out.* (`figures/trading.pdf`)

## Data

- `plan.json`: the protocol, every trial's config, trainer defaults, versions, machine.
- `trials.jsonl`: one row per trial (`eval.<opponent>.rate / ci95 / wins / games`, `trading.*`, `training.*`, `settings`).
- `results.csv`: the results table, flat, with every setting.
- `runs/hp_az_s2_NN/metrics.jsonl`: each trial's learning curve; `selfplay.A*.fcev`: its self-play trade logs (`metrics.py` reads them).
