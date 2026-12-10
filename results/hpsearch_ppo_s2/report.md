# Hyperparameter search: PPO, stage 2 (`s2`)

Started 2026-11-04 14:05; 6 of 6 trials finished. Code f3318007e5 with uncommitted changes (`code.diff`); fastCatan 2.2.3, torch 2.5.1+cu124; NVIDIA GeForce RTX 4070, 24 CPUs (`macintosh`).

## Protocol

- 6 trials of 2.0 h of training each, one at a time, trades on, seed 1 for every trial. League snapshots every 20,000 games, self-play share P_SELFPLAY = 0.8.
- Trial 00 is the reference: the stage-1 winner at its own size; the others are the same settings at every other size.
- Each final checkpoint plays 400 games on the same boards (seed 7000), 2v2 with the seats swapped, against the reference (trial 00), trades on; Alpha-Beta K=1, player trades off; random, trades on. Per-seat win rate with a Wilson 95% interval (chance 0.25; truncated games count for nobody).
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
| 1 | 01 | LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048, DEPTH=3 | 0.292 [0.268, 0.316] | 0.107 [0.089, 0.129] | 0.497 [0.491, 0.499] | 627M | 87k | 314,180 | 9.95 | 0.039 |
| 2 | 00 (reference) | LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048 | 0.237 [0.213, 0.262] | 0.100 [0.082, 0.121] | 0.500 [0.495, 0.500] | 421M | 58k | 209,785 | 10.54 | 0.05 |
| 3 | 02 | LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048, DEPTH=7 | 0.221 [0.197, 0.246] | 0.089 [0.072, 0.109] | 0.500 [0.495, 0.500] | 316M | 44k | 167,726 | 12.43 | 0.077 |
| 4 | 03 | LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048, WIDTH=2048, DEPTH=3 | 0.207 [0.184, 0.232] | 0.087 [0.070, 0.108] | 0.500 [0.495, 0.500] | 274M | 38k | 126,869 | 20.77 | 0.083 |
| 5 | 04 | LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048, WIDTH=2048 | 0.139 [0.118, 0.162] | 0.077 [0.061, 0.097] | 0.500 [0.495, 0.500] | 159M | 22k | 69,710 | 13.07 | 0.043 |
| 6 | 05 | LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048, WIDTH=2048, DEPTH=7 | 0.068 [0.052, 0.086] | 0.039 [0.028, 0.054] | 0.494 [0.486, 0.497] | 112M | 16k | 46,344 | 16.0 | 0.06 |

**Winner: trial 01** (LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048, DEPTH=3), vs reference (trial 00) 0.292 [0.268, 0.316]. Its interval lies above 0.25: it beats the reference.
Against Alpha-Beta K=1: winner 0.107 [0.089, 0.129], reference 0.100 [0.082, 0.121].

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
- `runs/hp_ppo_s2_NN/metrics.jsonl`: each trial's learning curve; `selfplay.A*.fcev`: its self-play trade logs (`metrics.py` reads them).
