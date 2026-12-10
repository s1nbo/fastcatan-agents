# Final PPO model

**`runs/ppo_big_s1/ckpt_006000000000.pt`**: 2048 × 3 (config `results/ppo_long/big.json`: the hpsearch best
settings, pool 50, a new copy every 50k games), seed 1, 6.0B env steps, 50.3 h of training. Picked 2026-11-30.
It replaces `runs/ppo_long_s1/ckpt_004500000000.pt` (1024 × 3, picked 2026-11-27, section below).

## ppo_big_s1 (2048 × 3, pool 50)

The run met the stop rule at 7.0B steps (59.6 h). It got worse after 6.0B: against 6.0B, 6.1B 0.230, 6.2B 0.179,
6.3B 0.214; its lag results were 0.279 (6.0B), 0.227 (6.5B), 0.200 (7.0B).

1. Crossplay over its checkpoints 4.0B to 6.5B in 0.5B steps plus the previous final model, 2000 games per pair,
   trades on (`select_big.sh`, `crossplay_big.log`). Elo: **6.0B +35**, 4.5B +16, 5.0B +11, 5.5B +5, 4.0B −1,
   6.5B −30, previous final (ppo_long_s1 4.5B) −36. No intransitive triples.
2. The top 3 against Alpha-Beta K=1, player trades off, 4000 games each (`select_big.log`): 4.5B 0.140
   [0.134, 0.147], 6.0B 0.139 [0.132, 0.146], 5.0B 0.138 [0.132, 0.145]. A tie, so the crossplay decides: 6.0B.
   (The script takes the best of step 2 by rule; it ran K=8 for 4.5B: 0.138 [0.124, 0.152].)
3. Against Alpha-Beta K=8, player trades off, 1000 games: **6.0B 0.145 [0.132, 0.160]**.

Head to head against the previous final model, 4000 games, trades on: 6.0B 0.295 [0.288, 0.303]
(4.0B 0.279, 4.5B 0.277, 5.0B 0.282, 5.5B 0.261).

The bigger net and pool give a clearly stronger player against learned agents, but not against Alpha-Beta:

| model | vs AB K=1 (4000) | vs AB K=8 (1000) |
|---|---|---|
| **ppo_big_s1 6.0B (final)** | 0.139 [0.132, 0.146] | **0.145 [0.132, 0.160]** |
| ppo_long_s1 4.5B (previous final) | 0.142 [0.135, 0.149] | 0.143 [0.129, 0.157] |
| 2 h search winner (`runs/hp_ppo_s2_01/ckpt_000626786304.pt`) | 0.115 (1000 games) | 0.119 [0.106, 0.133] |

## ppo_long_s1 (1024 × 3, pool 20): the previous final model

**`runs/ppo_long_s1/ckpt_004500000000.pt`**: config `results/hpsearch_ppo_best.json`, seed 1, 4.5B env steps,
16.1 h of training.

`ppo_long_s1` met the stop rule at 8.0B steps (28.9 h), but it had collapsed from about 7.3B steps on.
Per-seat win rate against its own 6B checkpoint, 2000 games each (`collapse_scan.log`):

| ckpt | 6.5B | 7.0B | 7.2B | 7.4B | 7.5B | 7.6B | 7.8B | 8.0B |
|---|---|---|---|---|---|---|---|---|
| vs 6B | 0.220 | 0.237 | 0.235 | 0.168 | 0.157 | 0.109 | 0.088 | 0.083 |

1. Crossplay over checkpoints 3.0B to 7.0B in 0.5B steps, 2000 games per pair, trades on (`select.sh`,
   `crossplay.log`). Elo: 4.5B +27, 6.0B +14, 4.0B +5, 3.0B and 3.5B +3, 5.0B −1, 7.0B −16, 5.5B −17,
   6.5B −20. Seven intransitive triples, so the ranking alone is weak.
2. The top 3, plus 5.0B (the best against Alpha-Beta K=1 at 1000 games), against Alpha-Beta K=1, player
   trades off, 4000 games each (`final_ab.sh`, `final_ab.log`): **4.5B 0.142 [0.135, 0.149]**, 5.0B 0.131
   [0.124, 0.138], 4.0B 0.126 [0.120, 0.133], 6.0B 0.121 [0.115, 0.128].
3. 4.5B against Alpha-Beta K=8, 1000 games: 0.143 [0.129, 0.157].

All matches are 2v2 on the boards of seed 2026 (split runs: process k on seed + 100 k). Rows are in
`results/eval.jsonl`.
