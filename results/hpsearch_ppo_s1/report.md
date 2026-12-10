# Hyperparameter search: PPO, stage 1 (`s1`)

Started 2026-11-03 20:43; 16 of 16 trials finished. Code 6a875ec416 with uncommitted changes (`code.diff`); fastCatan 2.2.3, torch 2.5.1+cu124; NVIDIA GeForce RTX 4070, 24 CPUs (`macintosh`).

## Protocol

- 16 trials of 1.0 h of training each, one at a time, trades on, seed 1 for every trial. League snapshots every 20,000 games, self-play share P_SELFPLAY = 0.8.
- Trial 00 is the reference: the hand-set defaults; the others are random draws from the search space (seed 0).
- Each final checkpoint plays 400 games on the same boards (seed 7000), 2v2 with the seats swapped, against the reference (trial 00), trades on; Alpha-Beta K=1, player trades off; random, trades on. Per-seat win rate with a Wilson 95% interval (chance 0.25; truncated games count for nobody).
- Trading: 200 games of each agent against itself, with trade logs (metrics.py).
- Ranking by vs reference (trial 00), ties broken by the other two.

## Search space

| setting | default | searched |
|---|---|---|
| LR | 0.0001 | log-uniform 3e-05 to 0.0003 |
| ENT_COEF | 0.01 | log-uniform 0.001 to 0.03 |
| GAMMA | 0.999 | 0.995, 0.999, 0.9995 |
| LAMBDA | 0.95 | 0.9, 0.95, 0.98 |
| CLIP | 0.2 | 0.1, 0.2, 0.3 |
| EPOCHS | 4 | 2, 4, 8 |
| NUM_ENVS | 1024 | 512, 1024, 2048 |

## Results

| rank | trial | settings | vs reference | vs AB K=1 | vs random | env steps | steps/s | games | trades/game | acceptance |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 06 | LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048 | 0.276 [0.252, 0.300] | 0.076 [0.060, 0.096] | 0.499 [0.493, 0.500] | 216M | 60k | 102,242 | 17.03 | 0.065 |
| 2 | 15 | LR=0.0001141, ENT_COEF=0.002762, GAMMA=0.9995, LAMBDA=0.98, CLIP=0.3, EPOCHS=2, NUM_ENVS=2048 | 0.274 [0.249, 0.298] | 0.049 [0.036, 0.065] | 0.486 [0.476, 0.492] | 373M | 104k | 108,268 | 0.0 | 0.0 |
| 3 | 00 (reference) | defaults | 0.270 [0.246, 0.294] | 0.085 [0.068, 0.105] | 0.497 [0.491, 0.499] | 207M | 58k | 87,974 | 18.14 | 0.076 |
| 4 | 13 | LR=6.505e-05, ENT_COEF=0.001667, GAMMA=0.9995, CLIP=0.3, EPOCHS=8, NUM_ENVS=2048 | 0.240 [0.216, 0.264] | 0.045 [0.033, 0.061] | 0.500 [0.495, 0.500] | 115M | 32k | 45,142 | 22.8 | 0.073 |
| 5 | 03 | LR=0.0002583, ENT_COEF=0.01604, GAMMA=0.9995, LAMBDA=0.9, EPOCHS=8 | 0.237 [0.213, 0.262] | 0.074 [0.058, 0.093] | 0.499 [0.493, 0.500] | 115M | 32k | 56,678 | 22.74 | 0.115 |
| 6 | 05 | LR=5.982e-05, ENT_COEF=0.004211, LAMBDA=0.9, CLIP=0.1, EPOCHS=2, NUM_ENVS=512 | 0.211 [0.188, 0.236] | 0.060 [0.046, 0.078] | 0.495 [0.487, 0.498] | 306M | 85k | 95,175 | 0.0 | 0.0 |
| 7 | 10 | LR=6.295e-05, ENT_COEF=0.007548, EPOCHS=8 | 0.206 [0.183, 0.231] | 0.043 [0.031, 0.058] | 0.500 [0.495, 0.500] | 115M | 32k | 47,245 | 17.11 | 0.078 |
| 8 | 07 | LR=0.000287, ENT_COEF=0.0103, GAMMA=0.9995, CLIP=0.3, EPOCHS=8, NUM_ENVS=2048 | 0.204 [0.180, 0.228] | 0.061 [0.047, 0.079] | 0.499 [0.493, 0.500] | 118M | 33k | 58,114 | 17.95 | 0.115 |
| 9 | 11 | LR=0.000233, ENT_COEF=0.002165, GAMMA=0.9995, CLIP=0.1, EPOCHS=2 | 0.180 [0.157, 0.204] | 0.033 [0.022, 0.047] | 0.494 [0.486, 0.497] | 347M | 96k | 103,234 | 0.0 | 0.0 |
| 10 | 08 | LR=4.095e-05, ENT_COEF=0.01163, LAMBDA=0.98, NUM_ENVS=512 | 0.171 [0.149, 0.195] | 0.061 [0.047, 0.079] | 0.494 [0.486, 0.497] | 192M | 53k | 81,342 | 17.18 | 0.056 |
| 11 | 12 | LR=0.0001837, ENT_COEF=0.002257, GAMMA=0.9995, LAMBDA=0.98, CLIP=0.3, EPOCHS=2, NUM_ENVS=512 | 0.161 [0.139, 0.185] | 0.046 [0.034, 0.062] | 0.475 [0.462, 0.484] | 306M | 85k | 92,357 | 0.0 | 0.0 |
| 12 | 02 | LR=0.0002454, ENT_COEF=0.007872, GAMMA=0.9995, LAMBDA=0.98, CLIP=0.3 | 0.158 [0.136, 0.181] | 0.048 [0.035, 0.064] | 0.496 [0.489, 0.499] | 207M | 58k | 85,461 | 15.78 | 0.067 |
| 13 | 14 | LR=3.382e-05, ENT_COEF=0.003959, GAMMA=0.995, LAMBDA=0.98, CLIP=0.1, EPOCHS=8, NUM_ENVS=512 | 0.142 [0.121, 0.166] | 0.035 [0.024, 0.050] | 0.496 [0.489, 0.499] | 110M | 31k | 38,602 | 21.95 | 0.151 |
| 14 | 01 | LR=0.00013, ENT_COEF=0.002503, GAMMA=0.995, LAMBDA=0.9, CLIP=0.1, EPOCHS=2, NUM_ENVS=512 | 0.116 [0.097, 0.138] | 0.035 [0.024, 0.050] | 0.466 [0.452, 0.477] | 308M | 86k | 87,472 | 0.01 | 0.0 |
| 15 | 09 | LR=9.182e-05, ENT_COEF=0.0206, GAMMA=0.995, LAMBDA=0.98, NUM_ENVS=2048 | 0.111 [0.092, 0.133] | 0.051 [0.038, 0.068] | 0.492 [0.484, 0.497] | 216M | 60k | 100,189 | 15.89 | 0.146 |
| 16 | 04 | LR=0.000161, ENT_COEF=0.001817, GAMMA=0.995, LAMBDA=0.9, CLIP=0.3, EPOCHS=2 | 0.039 [0.028, 0.054] | 0.022 [0.014, 0.035] | 0.476 [0.464, 0.485] | 349M | 97k | 90,014 | 0.0 | - |

**Winner: trial 06** (LR=0.0001331, ENT_COEF=0.00811, GAMMA=0.9995, LAMBDA=0.98, NUM_ENVS=2048), vs reference (trial 00) 0.276 [0.252, 0.300]. Its interval lies above 0.25: it beats the reference.
Against Alpha-Beta K=1: winner 0.076 [0.060, 0.096], reference 0.085 [0.068, 0.105].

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
- `runs/hp_ppo_s1_NN/metrics.jsonl`: each trial's learning curve; `selfplay.A*.fcev`: its self-play trade logs (`metrics.py` reads them).
