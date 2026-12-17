# Final AlphaZero model

**`runs/az_boot_s1/ckpt_001200000000.pt`** (1200M env steps, 90.5 h of training): Gumbel ISMCTS AlphaZero, 2048 × 3, 64
simulations, TOP_K 8, value target the search's root value 4 turns later (`VALUE_TURNS` 4; config `boot.json`), seed 1.
The run went on to 1800M (135.4 h) and was stopped by hand (user). Picked 2026-12-17 by the thesis rule (§3.4.2) over
600M to 1800M every 300M (`results/final/DEVIATIONS.md` 8; "Selection of az_boot_s1" below). It replaces az_long2_s1
400M, whose value head memorized its games (below). Use 1200M for every later evaluation.

## Earlier final model (2026-12-10 to 2026-12-17)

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
| az_boot_s1 100M (`VALUE_TURNS` 4) | 0.500 | 0% |
| az_boot_s1 200M | 0.530 | 0% |
| az_boot_s1 300M | 0.562 | 0% |
| az_boot_s1 400M | 0.620 | 0% |
| az_boot_s1 500M | 0.576 | 0% |
| az_boot_s1 600M | 0.613 | 0% |
| az_boot_s1 700M | 0.585 | 0% |
| az_boot_s1 800M | 0.575 | 0% |
| az_boot_s1 900M | 0.535 | 0% |
| az_boot_s1 1000M | 0.565 | 0% |
| az_boot_s1 1100M | 0.500 | 0% |
| az_boot_s1 1200M | 0.595 | 0% |
| az_boot_s1 1300M | 0.587 | 0% |
| az_boot_s1 1400M | 0.630 | 0% |
| az_boot_s1 1500M | 0.587 | 0% |
| az_boot_s1 1600M | 0.570 | 0% |
| az_boot_s1 1700M | 0.598 | 0% |
| az_boot_s1 1800M | 0.549 | 0% |

Value error: mean squared error of the value against the result, from every position of 64 games of each net's policy
without search (`vcross.py` scores several value heads on the games of one policy). Empty boards: the first decision of
2000 new boards, before any move, where no one can know the winner. So the search scores its leaves with values that
carry no information, apart from game ends it reaches. This fits the 1% against Alpha-Beta. The AlphaGo paper (Silver et
al. 2016) reports the same overfitting for a value network trained on all positions of whole games.

## The later runs (`az_big_s1`, `az_boot_s1`)

- `az_big_s1`: the same settings at 2048 × 3 (the PPO and DQN size; `results/az_long/big.json`), asked by the user
  on 2026-12-10, started 08:13 right after this selection by `start_big.sh` (log `az_big_s1.run.log`). 100M (8.1 h,
  TOP_K 8): 0.481 against step 0, 0.377 against the 2 h search winner, 0.008 against Alpha-Beta K=1. Stopped by hand
  2026-12-11 01:55 at 17.7 h because of the value memorization (`az_big_s1.stopped`).
- `az_boot_s1` (`boot.json` = big.json + `VALUE_TURNS` 4: the value target is the search's root value 4 turns later, the
  result if the game ends first): asked by the user on 2026-12-11, started 02:03 for at most 48 h, extended by the user
  to a week (168 h) at 16.1 h (restarted with `--resume` 18:11; log `az_boot_s1.run.log`). At 16.3 h (18:25) the user
  set `NUM_ENVS` 64 → 128 (games per actor process; 36% faster in their one-process test), restarted with `--resume`
  again; the replay buffer and games in progress were lost. The user wants the whole week, past the 16 Dec start limit
  of `EXPERIMENTS.md`: if the plateau rule fires, training is resumed (`rm az_boot_s1.stopped`, rerun), and the rule's
  result is noted. At 16.63 h (18:47) another session restarted it (`--resume`) with a faster tree search
  (`alphazero.py` `Node.select`, `AZAgent.search`, `AZAgent.simulate`: plain Python lists instead of small NumPy
  arrays): the same action, policy target and root value on 5895 of 5895 searched decisions, about 2.2× per process. The
  code at that restart: `runs/az_boot_s1/code.2026-12-11_1847.diff`. The final AZ model is picked from it, or stays
  400M, after its own selection. 100M (8.0 h, TOP_K 8): 0.471 against step 0, 0.330 [0.315, 0.344] against the 2 h
  search winner, 0.006 against Alpha-Beta K=1 (az_big_s1 at 100M: 0.481, 0.377, 0.008). Its value head generalizes
  (table above), but it learned slower at first: against the random anchor 0.22 at 1 h, 0.56 at 4 h, 0.82 at 7 h, about
  0.9 from 10 h (az_big_s1: 0.9 by 3 h). 200M (17.6 h): 0.499 [0.496, 0.500] against step 0 (998 of 1000 games), 0.458
  [0.449, 0.466] against the 2 h search winner and 0.020 [0.015, 0.027] against Alpha-Beta K=1, the best AZ results so
  far (az_long2_s1 at best 0.376 and 0.014). Its value is calibrated on empty boards (own mean −0.55, the true −0.5); on
  new games 0.67 in the first quarter, 0.35 in the last. Speed with `NUM_ENVS` 128 and the faster search: 18.4M env
  steps per hour without matches alongside (10.5M before), 10.9M with them. 300M (24.6 h): 0.417 [0.404, 0.427] against
  100M, 0.465 [0.456, 0.472] against the 2 h search winner, 0.033 [0.026, 0.041] against Alpha-Beta K=1; value error on
  new games 0.56 (0.68 first quarter, 0.37 last). 400M (31.8 h): 0.339 [0.324, 0.353] against 200M, 0.469 [0.460, 0.475]
  against the 2 h search winner, 0.044 [0.036, 0.054] against Alpha-Beta K=1; value error on new games 0.62 (0.75 first
  quarter, 0.42 last; still 0% 'sure' on empty boards). The value error rises with each checkpoint while the play gets
  stronger: possibly the games of a stronger policy are harder to call, not memorization. 500M (39.0 h): 0.313 [0.298,
  0.328] against 300M, 0.474 [0.466, 0.480] against the 2 h search winner, 0.039 [0.031, 0.048] against Alpha-Beta K=1;
  value error on new games 0.58 (0.71 first quarter, 0.39 last). 600M (46.3 h): 0.290 [0.275, 0.305] against 400M, 0.479
  [0.472, 0.484] against the 2 h search winner, 0.046 [0.037, 0.055] against Alpha-Beta K=1; value error on new games
  0.61. The value error rises because the games get harder to call, not because the value head gets worse
  (`value_check/vcross.py`, `vcross.log`: the value heads of 200M, 400M and 600M on the same 64 games): on 200M's games
  0.530, 0.514, 0.510; on 600M's games 0.636, 0.610, 0.613. 700M (53.6 h): 0.283 [0.268, 0.298] against 500M, 0.473
  [0.465, 0.479] against the 2 h search winner, 0.043 [0.035, 0.053] against Alpha-Beta K=1; value error on new games
  0.59. Against Alpha-Beta and the search winner it has been flat since 400M. 800M (60.9 h): 0.266 [0.250005, 0.281]
  against 600M (just above the stop rule's 0.25), 0.475 [0.467, 0.480] against the 2 h search winner, 0.036 [0.028,
  0.044] against Alpha-Beta K=1; value error on new games 0.58. 900M (68.3 h): 0.271 [0.256, 0.286] against 700M, 0.473
  [0.465, 0.479] against the 2 h search winner, 0.040 [0.032, 0.049] against Alpha-Beta K=1; value error on new games
  0.54. 1000M (75.7 h): 0.272 [0.256, 0.287] against 800M, 0.474 [0.466, 0.480] against the 2 h search winner, 0.045
  [0.036, 0.054] against Alpha-Beta K=1; value error on new games 0.57. 1100M (83.1 h): 0.277 [0.262, 0.292] against
  900M, 0.475 [0.467, 0.481] against the 2 h search winner, 0.046 [0.038, 0.056] against Alpha-Beta K=1; value error on
  new games 0.50. 1200M (90.5 h): 0.252 [0.236, 0.267] against 1000M (the first lag result at or below the stop rule's
  0.25), 0.474 [0.466, 0.480] against the 2 h search winner, 0.050 [0.041, 0.060] against Alpha-Beta K=1 (the best so
  far; 800M to 1200M: 0.036, 0.040, 0.045, 0.046, 0.050, intervals overlapping); value error on new games 0.60. 1300M
  (98.0 h): 0.252 [0.237, 0.267] against 1100M, 0.4725 [0.465, 0.479] against the 2 h search winner, 0.045 [0.037,
  0.055] against Alpha-Beta K=1; value error on new games 0.59. The second lag result in a row at or below 0.25: the
  plateau rule stopped the trainer on 2026-12-15 07:48 (101.7 h, 1339M steps; `az_boot_s1.stopped`, kept in
  `az_boot_s1.run.log`). Training resumed at 07:49 from `resume.pt` (07:42, 101.55 h, 1338M steps; replay buffer and
  games in progress lost), as the user asked. 1400M (105.8 h): 0.265 [0.2495, 0.280] against 1200M, 0.4725 [0.465,
  0.479] against the 2 h search winner, 0.047 [0.038, 0.056] against Alpha-Beta K=1; value error on new games 0.63. Its
  lag lower bound is just below 0.25, so the rule stopped the trainer again on 2026-12-15 15:33 (109.3 h); resumed 15:34
  from `resume.pt` (15:32). 1500M (113.1 h): 0.249 [0.234, 0.264] against 1300M, 0.463 [0.454, 0.470] against the 2 h
  search winner (the lowest since 200M; below 600M's interval), 0.0385 [0.031, 0.048] against Alpha-Beta K=1; value
  error on new games 0.59. The rule stopped the trainer again on 2026-12-15 23:00 (116.7 h); resumed 23:00 from
  `resume.pt` (22:53). 1600M (120.5 h): 0.2485 [0.233, 0.264] against 1400M, 0.465 [0.456, 0.472] against the 2 h search
  winner (with 1500M the two lowest since 300M; 500M-1400M 0.473-0.479), 0.040 [0.032, 0.049] against Alpha-Beta K=1;
  value error on new games 0.57. The rule stopped the trainer again on 2026-12-16 06:22 (123.9 h); resumed 06:23 from
  `resume.pt` (06:17). 1700M (127.7 h): 0.2675 [0.252, 0.283] against 1500M (no stop), 0.4705 [0.462, 0.477] against the
  2 h search winner, 0.0405 [0.033, 0.050] against Alpha-Beta K=1; value error on new games 0.60. The user stopped the
  run after the 1800M checkpoint ("after 1800 is done stop the run ... I feel like we dont have a clear improvement
  against the static opponents"): trainer killed 2026-12-16 17:55 (135.4 h, 1801M steps). 1800M (135.4 h): 0.251 [0.236,
  0.266] against 1600M, 0.460 [0.451, 0.468] against the 2 h search winner (the lowest since 200M), 0.0405 [0.033,
  0.050] against Alpha-Beta K=1; value error on new games 0.55. The final model is picked from 600M, 900M, 1200M, 1500M
  and 1800M (`select_boot.sh`, below).

## Selection of az_boot_s1 (`select_boot.sh`, `select_boot.log`)

1. Crossplay over 600M, 900M, 1200M, 1500M and 1800M, 2000 games per pair, trades on, each pair a split `vs` match
   (10 processes), ratings fitted with `evaluate.elo` (`crossplay_boot.log`, `elo_boot.json`, a `crossplay` row with
   `from_vs` in `results/eval.jsonl`). Elo: **1800M +9.7**, 1200M +4.8, 900M −1.3, 1500M −5.8, 600M −7.4; 2
   intransitive triples. Every pair was close (A's per-seat rate 0.228 to 0.259):

   | A | B | A per seat |
   |---|---|---|
   | 600M | 900M | 0.242 [0.232, 0.253] |
   | 600M | 1200M | 0.244 [0.234, 0.255] |
   | 900M | 1200M | 0.244 [0.233, 0.255] |
   | 600M | 1500M | 0.236 [0.225, 0.247] |
   | 900M | 1500M | 0.259 [0.248, 0.270] |
   | 1200M | 1500M | 0.254 [0.243, 0.265] |
   | 600M | 1800M | 0.251 [0.240, 0.261] |
   | 900M | 1800M | 0.235 [0.224, 0.246] |
   | 1200M | 1800M | 0.252 [0.241, 0.262] |
   | 1500M | 1800M | 0.228 [0.217, 0.239] |

2. The top 3 against Alpha-Beta K=1, player trades off, 4000 games each (8 processes):

   | checkpoint | vs AB K=1 (4000) |
   |---|---|
   | **1200M** (final) | **0.046 [0.042, 0.051]** (370 wins) |
   | 900M | 0.045 [0.041, 0.050] (362) |
   | 1800M | 0.037 [0.033, 0.042] (298) |

   1800M's interval ends below 1200M's (0.0415 against 0.0420), so it is out; 900M and 1200M tie, and the crossplay
   rating decides: **1200M**.
3. The pick's matches against Alpha-Beta K=8 (1000 games) and against az_long2_s1 400M (2000 games, trades on) were
   cut from the selection (user, 2026-12-17: speed it up); they run in the full rerun (`results/final/run_rerun.sh`).
4. Check between 1200M and 1800M (`boot_1v3/`, user, 2026-12-17: "just to see if 1200 really is better"), as
   `trade_check/`: Alpha-Beta K=1 alone (trades off) against three AZ seats with player trades on, `--seats 1v3`, 1000
   games each on the same boards (fastCatan 2.2.4, code 54c1fbc). The user's rule for it: the final model is the
   checkpoint against which Alpha-Beta wins fewer games.

   | AZ seats | AB wins | AZ wins (any of its 3 seats) |
   |---|---|---|
   | **1200M** (final) | **0.602 [0.571, 0.632]** | 398 |
   | 1800M | 0.610 [0.579, 0.640] | 390 |

   1200M stays the final model. The two differ by 8 games of 1000, well inside the intervals: the same direction as the
   K=1 matches above, but the check does not separate the two. Against az_long2_s1 500M, Alpha-Beta won 0.896 of the
   same kind of match (`trade_check/`, fastCatan 2.2.3).
