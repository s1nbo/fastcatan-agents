# Final AlphaZero model

**`runs/az_long2_s1/ckpt_000400000000.pt`** (400M env steps, 40.7 h of training): Gumbel ISMCTS AlphaZero, 1024 × 5,
64 simulations (config `results/az_long/long.json`: the hpsearch best settings, pool 50, a new copy every 50k games),
seed 1. The run went on to 700M (69.8 h, about 440k games). Picked 2026-12-10 by the thesis rule (§3.4.2): the top 3
tied against Alpha-Beta K=1, so the crossplay rating decided. Use 400M for every later evaluation.

**Search setting at evaluation:** every evaluation here (the learning curve and the whole selection) used 64
simulations (from the checkpoint) and `alphazero.py`'s default TOP_K = 16, not the TOP_K = 8 the run trained with
(found by another session on 2026-12-10, see `CLAUDE.md`). It is the same for every checkpoint, so the ranking is
consistent, but later evaluations with TOP_K = 8 can give other numbers.

## The run (`az_long2_s1`)

Started 2026-12-07 00:36 with `results/ppo_long/run.sh` (a checkpoint every 100M steps, each one played against
itself 200M steps earlier, the 2 h search winner `runs/hp_az_s2_00/ckpt_000019787776.pt` and Alpha-Beta K=1, 1000
games each). Stopped by hand at 14.5 h for the speed fix (`results/training.md` §5) and resumed at 15:41; no crash.
Speed after the fix: 585 to 640M simulations per hour (about 12M env steps, 7.5 to 8k games per hour) with 1 to 8 pool
copies; matches running alongside roughly halved it.

| checkpoint | hours | vs itself 200M earlier | vs 2 h search winner | vs AB K=1 |
|---|---|---|---|---|
| 100M | 11.4 | 0.393 (vs 0) | 0.355 | 0.005 |
| 200M | 21.4 | 0.405 (vs 0) | 0.353 | 0.011 |
| 300M | 31.1 | 0.270 [0.254, 0.285] | 0.356 | 0.011 |
| 400M | 40.7 | 0.271 [0.256, 0.286] | 0.375 | 0.007 |
| 500M | 50.3 | 0.274 [0.259, 0.289] | 0.376 | 0.013 |
| 600M | 60.0 | 0.233 [0.217, 0.248] | 0.353 | 0.009 |
| 700M | 69.8 | 0.232 [0.216, 0.247] | 0.356 | 0.014 |

- It gained against its own past until 500M, peaked against the search winner at 400M to 500M, then got slightly
  worse: 600M lost to 400M and 700M lost to 500M. The stop rule fired at 700M (2026-12-10 01:16).
- Against Alpha-Beta K=1 it never got off the floor (0.5 to 1.4 % per seat).
- Figure: `figures/learning.png`; rows: `curve.csv`.

## Selection (`select.sh`, `select.log`)

1. Crossplay over checkpoints 300M to 700M (5 checkpoints), 2000 games per pair, trades on. `evaluate.py crossplay`
   runs in one process, too slow for AZ, so each pair was a split `vs` match (10 processes, boards seed 2026 + 100 k)
   and the Bradley-Terry ratings were fitted from those rows with `evaluate.elo` (`crossplay.log`, `elo.json`, and a
   `crossplay` row with `from_vs` in `results/eval.jsonl`). Elo: **400M +15.2**, 500M +12.2, 700M −1.7, 600M −5.5,
   300M −20.2. No intransitive triples. Head to head, 500M beat 400M narrowly (400M 0.243 per seat, 974 of 2000
   games); 400M beat 600M (0.265) and 700M (0.264) more clearly than 500M did (0.259, 0.255).
   Over the last four checkpoints only (400M to 700M) the order at the top is the same: 400M +7.9, 500M +7.1,
   700M −6.9, 600M −8.2.
2. The top 3 against Alpha-Beta K=1, player trades off, 4000 games each (8 processes, as for PPO and DQN):

   | checkpoint | vs AB K=1 (4000) |
   |---|---|
   | 500M | 0.013 [0.011, 0.016] |
   | **400M** (final) | **0.012 [0.010, 0.015]** |
   | 700M | 0.012 [0.010, 0.014] |

   A tie (all intervals overlap), so the crossplay rating decides: **400M**.
3. Against Alpha-Beta K=8, player trades off, 1000 games (10 processes): **400M 0.011 [0.008, 0.017]**.

## Does trading help it against Alpha-Beta? (`trade_check/`)

Asked by the user on 2026-12-10, run with 500M (the strongest checkpoint before the selection). Alpha-Beta K=1 alone
(trades off) against three AZ seats, `--seats 1v3` (AB in each seat in turn), 1000 games each, same boards:

| AZ seats | AB wins | AZ wins (any of its 3 seats) |
|---|---|---|
| player trades on | 0.896 [0.876, 0.913] | 104 |
| player trades off | 0.908 [0.888, 0.924] | 92 |

No measurable gain (12 games of 1000, p ≈ 0.37). The AZ seats made 4.3 offers and 0.95 trades per game among
themselves (`trade_check/on.w*.fcev`).

## Compared with the final PPO and DQN models

| model | vs AB K=1 (4000) | vs AB K=8 (1000) |
|---|---|---|
| **AZ `az_long2_s1` 400M (final)** | **0.012 [0.010, 0.015]** | **0.011 [0.008, 0.017]** |
| DQN `dqn_long_s1` 19.0B (final) | 0.308 [0.300, 0.315] | 0.313 [0.298, 0.328] |
| PPO `ppo_big_s1` 6.0B (final) | 0.139 [0.132, 0.146] | 0.145 [0.132, 0.160] |

All matches are 2v2 on the boards of seed 2026 (split runs: process k on seed + 100 k). Rows are in
`results/eval.jsonl`.

## Its value head memorized the games (found 2026-12-11)

The training value loss of az_long2_s1 was about 0.005 for the whole run, far too low for a 4-player dice game. Every
sample of a game has the same board and the same target (the final result), the replay holds only the last ~1500
games, and each sample is trained on about 8 times, so the net can recall "this board: seat 2 wins" instead of judging
the position. Checks on positions it never trained on (`value_check/`: `vcheck.py`, `vstart.py` and their logs;
the 163M net is az_big_s1's `resume.pt` of 2026-12-10 23:38, copied there):

| network | value error on 64 new games (constant guess 0.75) | empty boards where some seat gets > 75% to win |
|---|---|---|
| untrained (az_big_s1 step 0) | 1.086 | 11% |
| az_long2_s1 100M | | 59% |
| **az_long2_s1 400M (final)** | **0.996** | **67%** |
| az_long2_s1 700M | | 72% |
| az_big_s1 100M | 0.944 | 62% |
| az_big_s1 at 163M | 1.076 | 60% |

Value error: mean squared error of the value against the result, from every position of 64 games of each net's
policy without search. Empty boards: the first decision of 2000 new boards, before any move, where no one can know
the winner. So the search scores its leaves with values that carry no information, apart from game ends it reaches.
This fits the 1% against Alpha-Beta. The AlphaGo paper (Silver et al. 2016) reports the same overfitting for a value
network trained on all positions of whole games.

## Next

- `az_big_s1`: the same settings at 2048 × 3 (the PPO and DQN size; `results/az_long/big.json`), asked by the user
  on 2026-12-10, started 08:13 right after this selection by `start_big.sh` (log `az_big_s1.run.log`). 100M (8.1 h,
  TOP_K 8): 0.481 against step 0, 0.377 against the 2 h search winner, 0.008 against Alpha-Beta K=1. Stopped by hand
  2026-12-11 01:55 at 17.7 h because of the value memorization (`az_big_s1.stopped`).
- `az_boot_s1` (`boot.json` = big.json + `VALUE_TURNS` 4: the value target is the search's root value 4 turns later,
  the result if the game ends first): asked by the user on 2026-12-11, started 02:03 for at most 48 h (log
  `az_boot_s1.run.log`). The final AZ model is picked from it, or stays 400M, after its own selection.
