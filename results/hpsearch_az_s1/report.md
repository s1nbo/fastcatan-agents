# Hyperparameter search: AZ, stage 1 (`s1`)

Started 2026-11-08 16:41; 16 of 16 trials finished. Code f3318007e5 with uncommitted changes (`code.diff`); fastCatan 2.2.3, torch 2.5.1+cu124; NVIDIA GeForce RTX 4070, 24 CPUs (`macintosh`).

## Protocol

- 16 trials of 1.0 h of training each, one at a time, trades on, seed 1 for every trial. League snapshots every 20,000 games, self-play share P_SELFPLAY = 0.8.
- Trial 00 is the reference: the hand-set defaults; the others are random draws from the search space (seed 0).
- Each final checkpoint plays 400 games on the same boards (seeds 7000 + 100k for k < 10, one process each), 2v2 with the seats swapped, against the reference (trial 00), trades on; Alpha-Beta K=1, player trades off; random, trades on. Per-seat win rate with a Wilson 95% interval (chance 0.25; truncated games count for nobody).
- Trading: 200 games of each agent against itself, with trade logs (metrics.py).
- Ranking by vs reference (trial 00), ties broken by the other two.

## Search space

| setting | default | searched |
|---|---|---|
| N_SIMS | 32 | 16, 32, 64 |
| C_PUCT | 1.5 | 1, 1.5, 2.5 |
| LR | 0.0003 | log-uniform 0.0001 to 0.001 |
| REPLAY_RATIO | 4 | 2, 4, 8 |
| TOP_K | 16 | 8, 16 |

## Results

| rank | trial | settings | vs reference | vs AB K=1 | vs random | env steps | steps/s | games | trades/game | acceptance |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 15 | N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8 | 0.336 [0.313, 0.358] | 0.001 [0.000, 0.007] | 0.399 [0.378, 0.417] | 10M | 3k | 2,410 | 9.86 | 0.114 |
| 2 | 09 | N_SIMS=16, LR=0.0002419 | 0.323 [0.298, 0.345] | 0.001 [0.000, 0.007] | 0.343 [0.319, 0.364] | 46M | 13k | 13,319 | 8.29 | 0.128 |
| 3 | 01 | N_SIMS=64, LR=0.0001861, REPLAY_RATIO=2, TOP_K=8 | 0.320 [0.296, 0.343] | 0.001 [0.000, 0.007] | 0.379 [0.357, 0.398] | 10M | 3k | 2,540 | 9.15 | 0.107 |
| 4 | 02 | N_SIMS=16, C_PUCT=1, LR=0.0006505 | 0.319 [0.295, 0.342] | 0.000 [0.000, 0.005] | 0.366 [0.344, 0.387] | 46M | 13k | 12,292 | 7.09 | 0.113 |
| 5 | 11 | N_SIMS=64, C_PUCT=2.5, LR=0.0002449, REPLAY_RATIO=8, TOP_K=8 | 0.318 [0.293, 0.340] | 0.000 [0.000, 0.005] | 0.365 [0.342, 0.386] | 10M | 3k | 2,802 | 7.49 | 0.11 |
| 6 | 05 | C_PUCT=2.5, LR=0.000108, REPLAY_RATIO=8 | 0.316 [0.292, 0.339] | 0.000 [0.000, 0.005] | 0.362 [0.340, 0.383] | 22M | 6k | 6,068 | 8.84 | 0.109 |
| 7 | 06 | N_SIMS=64, C_PUCT=1, LR=0.0007298, REPLAY_RATIO=2 | 0.294 [0.269, 0.317] | 0.000 [0.000, 0.005] | 0.355 [0.332, 0.376] | 10M | 3k | 2,470 | 8.49 | 0.108 |
| 8 | 12 | C_PUCT=2.5, LR=0.0003352, TOP_K=8 | 0.291 [0.267, 0.315] | 0.000 [0.000, 0.005] | 0.326 [0.302, 0.349] | 22M | 6k | 6,348 | 8.22 | 0.115 |
| 9 | 13 | LR=0.0007753, REPLAY_RATIO=2 | 0.278 [0.253, 0.301] | 0.001 [0.000, 0.007] | 0.323 [0.298, 0.345] | 23M | 7k | 6,739 | 5.88 | 0.104 |
| 10 | 07 | N_SIMS=16, C_PUCT=1, LR=0.0002647, TOP_K=8 | 0.263 [0.238, 0.287] | 0.003 [0.001, 0.009] | 0.309 [0.284, 0.332] | 50M | 14k | 14,749 | 8.12 | 0.146 |
| 11 | 10 | N_SIMS=64, C_PUCT=2.5, LR=0.0004848, REPLAY_RATIO=8 | 0.255 [0.231, 0.279] | 0.000 [0.000, 0.005] | 0.323 [0.298, 0.345] | 10M | 3k | 2,360 | 9.67 | 0.109 |
| 12 | 04 | C_PUCT=2.5, LR=0.0006544, REPLAY_RATIO=8, TOP_K=8 | 0.254 [0.229, 0.278] | 0.005 [0.002, 0.013] | 0.318 [0.293, 0.340] | 22M | 6k | 5,970 | 8.74 | 0.11 |
| 13 | 14 | LR=0.0003728, REPLAY_RATIO=2, TOP_K=8 | 0.253 [0.228, 0.277] | 0.003 [0.001, 0.009] | 0.326 [0.302, 0.349] | 23M | 6k | 6,857 | 5.37 | 0.092 |
| 14 | 08 | N_SIMS=16, C_PUCT=1, LR=0.0004684 | 0.246 [0.222, 0.271] | 0.001 [0.000, 0.007] | 0.281 [0.257, 0.305] | 46M | 13k | 12,618 | 6.57 | 0.112 |
| 15 | 00 (reference) | defaults | 0.241 [0.217, 0.266] | 0.001 [0.000, 0.007] | 0.292 [0.268, 0.316] | 23M | 6k | 6,082 | 6.53 | 0.104 |
| 16 | 03 | LR=0.0005364 | 0.234 [0.210, 0.258] | 0.000 [0.000, 0.005] | 0.290 [0.266, 0.314] | 23M | 6k | 6,113 | 7.39 | 0.103 |

**Winner: trial 15** (N_SIMS=64, LR=0.0002177, REPLAY_RATIO=8, TOP_K=8), vs reference (trial 00) 0.336 [0.313, 0.358]. Its interval lies above 0.25: it beats the reference.
Against Alpha-Beta K=1: winner 0.001 [0.000, 0.007], reference 0.001 [0.000, 0.007].

## Figures

![ranking](figures/ranking.png)

*Per-seat win rate of every trial's final checkpoint after 1.0 h of training (400 games each, 2v2 with seats swapped, Wilson 95% intervals; dashed: chance 0.25). Trials are sorted by vs reference (trial 00).* (`figures/ranking.pdf`)

![sensitivity](figures/sensitivity.png)

*Ranking score (vs reference (trial 00), per seat, Wilson 95%) against each searched setting. Orange: the hand-set defaults (trial 00), the reference that every trial plays.* (`figures/sensitivity.pdf`)

![curves](figures/curves.png)

*Training curves of every trial (time-binned means), colored by its final ranking score (vs reference (trial 00)): darker is better.* (`figures/curves.pdf`)

![trading](figures/trading.png)

*Left: ranking score against trades per game (200 self-play games per trial). Right: share of offers accepted by the proposer's lead, for the best trial and the reference (Wilson 95%); a falling line means the leader is frozen out.* (`figures/trading.pdf`)

## Data

- `plan.json`: the protocol, every trial's config, trainer defaults, versions, machine.
- `trials.jsonl`: one row per trial (`eval.<opponent>.rate / ci95 / wins / games`, `trading.*`, `training.*`, `settings`).
- `results.csv`: the results table, flat, with every setting.
- `runs/hp_az_s1_NN/metrics.jsonl`: each trial's learning curve; `selfplay.A*.fcev`: its self-play trade logs (`metrics.py` reads them).
