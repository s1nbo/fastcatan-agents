# Hyperparameter search: DQN, stage 1 (`s1`)

Started 2026-11-06 14:28; 16 of 16 trials finished. Code f3318007e5 with uncommitted changes (`code.diff`); fastCatan 2.2.3, torch 2.5.1+cu124; NVIDIA GeForce RTX 4070, 24 CPUs (`macintosh`).

## Protocol

- 16 trials of 1.0 h of training each, one at a time, trades on, seed 1 for every trial. League snapshots every 20,000 games, self-play share P_SELFPLAY = 0.8.
- Trial 00 is the reference: the hand-set defaults; the others are random draws from the search space (seed 0).
- Each final checkpoint plays 400 games on the same boards (seed 7000), 2v2 with the seats swapped, against the reference (trial 00), trades on; Alpha-Beta K=1, player trades off; random, trades on. Per-seat win rate with a Wilson 95% interval (chance 0.25; truncated games count for nobody).
- Trading: 200 games of each agent against itself, with trade logs (metrics.py).
- Ranking by vs reference (trial 00), ties broken by the other two.

## Search space

| setting | default | searched |
|---|---|---|
| LR | 3e-05 | log-uniform 1e-05 to 0.0003 |
| N_STEP | 5 | 3, 5, 10 |
| GAMMA | 0.999 | 0.995, 0.999 |
| EPS_DECAY | 0.02 | 0.01, 0.02, 0.05 |
| TARGET_EVERY | 2000 | 500, 2000, 5000 |
| BATCH | 512 | 256, 512, 1024 |
| TRAIN_EVERY | 2 | 1, 2, 4 |

## Results

| rank | trial | settings | vs reference | vs AB K=1 | vs random | env steps | steps/s | games | trades/game | acceptance |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 02 | LR=0.000159, BATCH=1024, TRAIN_EVERY=4 | 0.311 [0.287, 0.334] | 0.100 [0.082, 0.121] | 0.500 [0.495, 0.500] | 273M | 76k | 151,913 | 0.65 | 0.395 |
| 2 | 12 | LR=3.789e-05, N_STEP=3, EPS_DECAY=0.01, TARGET_EVERY=500, BATCH=1024 | 0.287 [0.263, 0.311] | 0.114 [0.095, 0.136] | 0.497 [0.491, 0.499] | 209M | 58k | 138,175 | 0.02 | 0.143 |
| 3 | 00 (reference) | defaults | 0.250 [0.226, 0.274] | 0.089 [0.072, 0.109] | 0.491 [0.482, 0.496] | 258M | 72k | 139,750 | 1.15 | 0.134 |
| 4 | 05 | LR=0.0001884, N_STEP=3, EPS_DECAY=0.01, TARGET_EVERY=500 | 0.247 [0.223, 0.272] | 0.104 [0.085, 0.125] | 0.496 [0.489, 0.499] | 258M | 72k | 164,194 | 0.08 | 0.199 |
| 5 | 08 | LR=0.000103, N_STEP=10, EPS_DECAY=0.05, TARGET_EVERY=5000, BATCH=1024 | 0.246 [0.222, 0.271] | 0.095 [0.077, 0.116] | 0.492 [0.484, 0.497] | 212M | 59k | 109,915 | 0.39 | 0.392 |
| 6 | 10 | LR=5.22e-05, N_STEP=10, EPS_DECAY=0.01, TARGET_EVERY=5000 | 0.225 [0.201, 0.249] | 0.087 [0.070, 0.108] | 0.494 [0.486, 0.497] | 259M | 72k | 129,658 | 0.04 | 0.181 |
| 7 | 11 | LR=6.986e-05, N_STEP=3, GAMMA=0.995, EPS_DECAY=0.05 | 0.209 [0.185, 0.233] | 0.070 [0.055, 0.089] | 0.496 [0.489, 0.499] | 261M | 73k | 141,488 | 0.35 | 0.248 |
| 8 | 04 | LR=0.0001847, GAMMA=0.995, EPS_DECAY=0.05, TARGET_EVERY=5000, BATCH=1024, TRAIN_EVERY=1 | 0.200 [0.177, 0.224] | 0.048 [0.035, 0.064] | 0.486 [0.476, 0.492] | 147M | 41k | 71,364 | 0.2 | 0.24 |
| 9 | 14 | LR=0.0001971, N_STEP=3, GAMMA=0.995, EPS_DECAY=0.05, TRAIN_EVERY=1 | 0.194 [0.171, 0.218] | 0.061 [0.047, 0.079] | 0.485 [0.474, 0.491] | 198M | 55k | 106,245 | 0.06 | 0.344 |
| 10 | 03 | LR=6.353e-05, EPS_DECAY=0.01, TARGET_EVERY=5000, BATCH=1024, TRAIN_EVERY=1 | 0.189 [0.166, 0.213] | 0.068 [0.052, 0.086] | 0.492 [0.484, 0.497] | 146M | 41k | 76,646 | 0.68 | 0.051 |
| 11 | 15 | LR=4.626e-05, N_STEP=10, EPS_DECAY=0.05, TARGET_EVERY=500, BATCH=1024, TRAIN_EVERY=1 | 0.180 [0.157, 0.204] | 0.048 [0.035, 0.064] | 0.479 [0.466, 0.487] | 146M | 41k | 73,204 | 1.64 | 0.258 |
| 12 | 07 | LR=8.11e-05, N_STEP=10, GAMMA=0.995, TARGET_EVERY=5000, BATCH=1024, TRAIN_EVERY=4 | 0.176 [0.154, 0.200] | 0.054 [0.040, 0.071] | 0.479 [0.466, 0.487] | 272M | 76k | 131,179 | 0.49 | 0.123 |
| 13 | 09 | LR=1.583e-05, EPS_DECAY=0.05, TRAIN_EVERY=1 | 0.172 [0.150, 0.196] | 0.034 [0.023, 0.048] | 0.490 [0.481, 0.495] | 198M | 55k | 103,602 | 0.01 | 0.005 |
| 14 | 01 | LR=8.727e-05, GAMMA=0.995, EPS_DECAY=0.01, TARGET_EVERY=500, BATCH=256, TRAIN_EVERY=1 | 0.165 [0.143, 0.189] | 0.036 [0.025, 0.051] | 0.475 [0.462, 0.484] | 240M | 67k | 122,313 | 0.03 | 0.096 |
| 15 | 13 | LR=1.331e-05, TARGET_EVERY=5000, BATCH=256, TRAIN_EVERY=1 | 0.136 [0.116, 0.159] | 0.029 [0.019, 0.042] | 0.465 [0.450, 0.476] | 244M | 68k | 108,926 | 2.46 | 0.161 |
| 16 | 06 | LR=1.101e-05, N_STEP=3, GAMMA=0.995, EPS_DECAY=0.01, TARGET_EVERY=5000 | 0.074 [0.058, 0.093] | 0.011 [0.006, 0.021] | 0.424 [0.404, 0.440] | 266M | 74k | 117,628 | 3.21 | 0.305 |

**Winner: trial 02** (LR=0.000159, BATCH=1024, TRAIN_EVERY=4), vs reference (trial 00) 0.311 [0.287, 0.334]. Its interval lies above 0.25: it beats the reference.
Against Alpha-Beta K=1: winner 0.100 [0.082, 0.121], reference 0.089 [0.072, 0.109].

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
- `runs/hp_dqn_s1_NN/metrics.jsonl`: each trial's learning curve; `selfplay.A*.fcev`: its self-play trade logs (`metrics.py` reads them).
