# Hyperparameter search: DQN, stage 2 (`s2`)

Started 2026-11-07 07:34; 6 of 6 trials finished. Code f3318007e5 with uncommitted changes (`code.diff`); fastCatan 2.2.3, torch 2.5.1+cu124; NVIDIA GeForce RTX 4070, 24 CPUs (`macintosh`).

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
| 1 | 03 | LR=0.000159, BATCH=1024, TRAIN_EVERY=4, WIDTH=2048, DEPTH=3 | 0.284 [0.259, 0.308] | 0.141 [0.120, 0.164] | 0.500 [0.495, 0.500] | 440M | 61k | 283,801 | 0.52 | 0.097 |
| 2 | 01 | LR=0.000159, BATCH=1024, TRAIN_EVERY=4, DEPTH=3 | 0.263 [0.238, 0.287] | 0.160 [0.138, 0.184] | 0.497 [0.491, 0.499] | 521M | 72k | 379,017 | 0.46 | 0.232 |
| 3 | 02 | LR=0.000159, BATCH=1024, TRAIN_EVERY=4, DEPTH=7 | 0.254 [0.229, 0.278] | 0.126 [0.106, 0.149] | 0.499 [0.493, 0.500] | 442M | 61k | 293,210 | 2.74 | 0.308 |
| 4 | 00 (reference) | LR=0.000159, BATCH=1024, TRAIN_EVERY=4 | 0.250 [0.226, 0.274] | 0.138 [0.117, 0.160] | 0.499 [0.493, 0.500] | 472M | 66k | 337,544 | 2.9 | 0.323 |
| 5 | 04 | LR=0.000159, BATCH=1024, TRAIN_EVERY=4, WIDTH=2048 | 0.246 [0.222, 0.271] | 0.149 [0.127, 0.172] | 0.497 [0.491, 0.499] | 355M | 49k | 232,696 | 0.51 | 0.171 |
| 6 | 05 | LR=0.000159, BATCH=1024, TRAIN_EVERY=4, WIDTH=2048, DEPTH=7 | 0.217 [0.194, 0.242] | 0.099 [0.081, 0.120] | 0.496 [0.489, 0.499] | 309M | 43k | 174,955 | 0.4 | 0.15 |

**Winner: trial 03** (LR=0.000159, BATCH=1024, TRAIN_EVERY=4, WIDTH=2048, DEPTH=3), vs reference (trial 00) 0.284 [0.259, 0.308]. Its interval lies above 0.25: it beats the reference.
Against Alpha-Beta K=1: winner 0.141 [0.120, 0.164], reference 0.138 [0.117, 0.160].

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
- `runs/hp_dqn_s2_NN/metrics.jsonl`: each trial's learning curve; `selfplay.A*.fcev`: its self-play trade logs (`metrics.py` reads them).
