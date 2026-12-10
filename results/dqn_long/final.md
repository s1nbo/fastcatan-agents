# Final DQN model

**`runs/dqn_long_s1/ckpt_019000000000.pt`** (19.0B, not the last checkpoint 20.0B): Double DQN, 2048 × 3 (config
`results/dqn_long/long.json`: the hpsearch best settings, pool 50, a new copy every 50k games), seed 1, 19.0B env
steps, 144.6 h of training. The run went on to 20.0B (152.5 h, about 15.2M games). Picked 2026-12-07: first 20.0B
by the selection script, then switched to 19.0B the same day by the thesis rule (§3.4.2: if the K=1 intervals
overlap, the rating decides). Use 19.0B for every later evaluation.

## The run (`dqn_long_s1`)

Started 2026-11-30 15:44 with `results/ppo_long/run.sh` (evaluation every 0.5B steps). No crash. Speed: about
68k steps/s at the start and about 36k with a full pool (from about 17 h on).

- Against Alpha-Beta K=1 (player trades off, 1000 games): level with it at 3.0B (0.249), then 0.29 to 0.33 from
  6B on, with no further trend. The 2 h search winner scored 0.167.
- Against the 2 h search winner (trades on, 4000 games): 0.44 to 0.47 from 12B on.
- Against itself 3B steps earlier (trades on, 4000 games): 0.454 at 3.5B (against 0.5B), 0.32 to 0.35 from 4B
  to 7B, then 0.24 to 0.28 from 8B to the end. So it kept gaining slowly against its own past, but not against Alpha-Beta. Single lag
  results had a lower bound at or below 0.25 at 12.5B, 13.5B, 14.5B and 18.0B, and each time the next result was
  above.
- The stop rule fired at 20.0B (152.5 h, 2026-12-07 00:31): 19.5B 0.255 [0.247, 0.263] and 20.0B 0.244
  [0.236, 0.251]. The 168 h cap would have ended it 15 h later.
- Figure: `figures/learning.png`; rows: `curve.csv`.

Unlike both PPO runs, DQN never collapsed: no checkpoint after 6B is clearly worse than an earlier one.

## Selection (`select.sh`, `select.log`)

1. Crossplay over checkpoints 15.0B to 20.0B in 0.5B steps (11 checkpoints), 2000 games per pair, trades on
   (`crossplay.log`). Elo: 19.0B +12, 18.5B +12, 20.0B +7, 16.0B +3, 19.5B +2, 17.0B +1, 17.5B +1, 15.0B −6,
   16.5B −8, 15.5B −11, 18.0B −14. 18 intransitive triples. The whole range is within about 25 Elo, so the
   checkpoints are about equally strong (18.5B against 20.0B: 1022 of 2000 games).
2. The top 3 against Alpha-Beta K=1, player trades off, 4000 games each (8 processes, as for PPO):

   | checkpoint | vs AB K=1 (4000) |
   |---|---|
   | 20.0B | 0.315 [0.307, 0.322] |
   | 18.5B | 0.314 [0.306, 0.321] |
   | **19.0B** (final) | **0.308 [0.300, 0.315]** |

   A tie: the intervals overlap. `select.sh` took the best K=1 rate (20.0B). The thesis rule (§3.4.2), as in
   the PPO selection, lets the crossplay rating decide: 19.0B +12.5, 18.5B +11.9, 20.0B +7.2 (head to head,
   19.0B beat 20.0B in 1039 of 2000 games and 18.5B in 1019). **Final: 19.0B.** None of these differences is
   significant; the three checkpoints are equally strong within noise.
3. Against Alpha-Beta K=8, player trades off, 1000 games (10 processes): **19.0B 0.313 [0.298, 0.328]**;
   20.0B 0.323 [0.307, 0.337] (run first, when the script had picked it). 18.5B was started and stopped by hand
   without a result. The K=8 numbers did not take part in the choice.

## Compared with the final PPO model

| model | vs AB K=1 (4000) | vs AB K=8 (1000) |
|---|---|---|
| **DQN `dqn_long_s1` 19.0B (final)** | **0.308 [0.300, 0.315]** | **0.313 [0.298, 0.328]** |
| DQN `dqn_long_s1` 20.0B (last checkpoint) | 0.315 [0.307, 0.322] | 0.323 [0.307, 0.337] |
| PPO `ppo_big_s1` 6.0B (final) | 0.139 [0.132, 0.146] | 0.145 [0.132, 0.160] |
| DQN 2 h search winner (`runs/hp_dqn_s2_03/ckpt_000439744512.pt`) | 0.167 (1000 games) | – |

DQN beats Alpha-Beta at both K=1 and K=8; PPO loses to both. DQN barely trades (0.02 to 3 trades per game in the
hpsearch), so this is a no-trade result: in these matches player trades are off for every seat anyway. Against
PPO with trades on, PPO's mutual trading still mattered at 3.0B (DQN 0.215 with trades on, 0.356 with trades off);
the final models have not played each other yet (next: `evaluate.py crossplay` across the algorithms).

All matches are 2v2 on the boards of seed 2026 (split runs: process k on seed + 100 k). Rows are in
`results/eval.jsonl`.
