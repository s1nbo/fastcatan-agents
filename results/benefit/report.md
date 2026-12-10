# Q1 benefit: does trading help the agents that may trade?

Generated from `results/eval.jsonl` (rows with `events` under `results/benefit/logs/`) by the commands in `results/benefit/run.sh`.

**Protocol.** One checkpoint plays all four seats. Player trades are on for some seats and off for the others: a trade-off seat never builds or opens an offer and declines every offer, so the trade-on seats can only trade with each other. Bank and port trades stay allowed for everyone. Same boards (seed 2026; AZ: process k on seed 2026 + 100 k), every seating played. Per-seat win rate with a Wilson 95% interval, chance 0.25; truncated games count for nobody. *Ratio* = per-seat wins of a trade-on seat / per-seat wins of a trade-off seat. Trades per game are confirmed player trades (from the trade logs).

## Findings (written 2026-11-22 from the tables below)

**Yes, for agents that have learned to trade, and the benefit grows with how much they trade.**

1. **PPO (hpsearch winner).** Two trade-on seats against two trade-masked clones win 0.278
   [0.274, 0.283] per seat against 0.222 (1.26x as often), with only 2.3 trades per game between
   them. One excluded seat among three traders falls to 0.187 [0.179, 0.195] (the traders: 0.271,
   1.45x; 6.0 trades per game): exclusion costs the left-out seat 0.063 per seat, more than twice
   what a trading pair gains (+0.028 per seat).
2. **Dose-response over 44 trained agents (E3).** The trade-on win rate rises with trades per game
   (Spearman +0.87 over the 22 PPO agents, +0.78 over all 44). The 17 agents that (almost) never
   trade sit at chance, 0.249 [0.246, 0.251], so masking trades costs nothing by itself (a placebo);
   the 16 agents with at least one trade per game reach 0.277 [0.274, 0.280].
3. **Volume alone does not help.** Random agents trade as often as the best PPO (2.5 vs 2.3 trades
   per game) and gain nothing (0.252 [0.247, 0.257]): the benefit comes from which trades are made.
   With three random traders the excluded seat loses a little (0.232 [0.224, 0.240]).
4. **DQN** barely trades (at most 0.74 trades per game against masked seats) and gains nothing
   (pooled over 22 agents 0.249 [0.247, 0.252]).
5. **AZ.** The 24 h run trades little against masked seats (0.36 per game) and its trade-on pair
   gains nothing measurable (0.255 [0.245, 0.265]), but three AZ traders (1.2 trades per game) still
   push an excluded fourth below chance (0.222 [0.206, 0.239]). The 2 h hpsearch winner trades
   more (1.2 per game in 2v2) and gains (0.268 [0.254, 0.282]).
6. **Over PPO training (E4)** the benefit appears early (0.257 untrained, 0.291 at 100M steps with
   11 trades per game), then settles at 0.275-0.280 while trades fall to about 2.5 per game. Offers
   stay at about 60 per game but acceptance drops from 17% to 4-5%: trading becomes more selective
   and keeps most of its benefit.

## E1: two trade-on seats against two trade-off seats

| agent | run | steps | games | trade-on per seat | trade-off per seat | ratio | trades/game | offers/game | accepted | truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| PPO | `hp_ppo_s2_01` | 627M | 10000 | 0.278 [0.274, 0.283] | 0.222 [0.217, 0.226] | 1.26 | 2.29 | 66.4 | 0.038 | 0 |
| DQN | `hp_dqn_s2_03` | 440M | 10000 | 0.252 [0.248, 0.257] | 0.248 [0.243, 0.252] | 1.02 | 0.12 | 1.8 | 0.102 | 0 |
| AZ | `az_long_s1` | 159M | 2400 | 0.255 [0.245, 0.265] | 0.245 [0.235, 0.255] | 1.04 | 0.36 | 4.5 | 0.118 | 0 |
| random | `random` | - | 10000 | 0.252 [0.247, 0.257] | 0.248 [0.243, 0.253] | 1.01 | 2.49 | 35.4 | 0.141 | 0 |

## E2: one trade-off seat against three trade-on seats (being excluded)

| agent | run | steps | games | trade-off per seat | trade-on per seat | ratio | trades/game | truncated |
|---|---|---|---|---|---|---|---|---|
| PPO | `hp_ppo_s2_01` | 627M | 10000 | 0.187 [0.179, 0.195] | 0.271 [0.268, 0.274] | 1.45 | 5.96 | 0 |
| DQN | `hp_dqn_s2_03` | 440M | 10000 | 0.249 [0.241, 0.258] | 0.250 [0.247, 0.253] | 1.00 | 0.30 | 0 |
| AZ | `az_long_s1` | 159M | 2400 | 0.222 [0.206, 0.239] | 0.259 [0.254, 0.265] | 1.17 | 1.23 | 0 |
| random | `random` | - | 10000 | 0.232 [0.224, 0.240] | 0.256 [0.253, 0.259] | 1.10 | 6.71 | 0 |

## E3: every final hpsearch checkpoint (two trade-on against two trade-off seats)

| agent | run | steps | games | self-play trades/game | trades/game | trade-on per seat | ratio | truncated |
|---|---|---|---|---|---|---|---|---|
| PPO | `hp_ppo_s1_00` | 207M | 2000 | 18.14 | 3.67 | 0.282 [0.271, 0.293] | 1.29 | 0 |
| PPO | `hp_ppo_s1_01` | 308M | 2000 | 0.01 | 0.00 | 0.252 [0.241, 0.263] | 1.02 | 0 |
| PPO | `hp_ppo_s1_02` | 207M | 2000 | 15.78 | 4.29 | 0.280 [0.269, 0.291] | 1.28 | 0 |
| PPO | `hp_ppo_s1_03` | 115M | 2000 | 22.74 | 5.85 | 0.298 [0.288, 0.309] | 1.48 | 0 |
| PPO | `hp_ppo_s1_04` | 349M | 2000 | 0.00 | 0.00 | 0.255 [0.244, 0.266] | 1.04 | 0 |
| PPO | `hp_ppo_s1_05` | 306M | 2000 | 0.00 | 0.00 | 0.244 [0.233, 0.255] | 0.96 | 0 |
| PPO | `hp_ppo_s1_06` | 216M | 2000 | 17.03 | 3.05 | 0.263 [0.252, 0.274] | 1.11 | 0 |
| PPO | `hp_ppo_s1_07` | 118M | 2000 | 17.95 | 4.31 | 0.292 [0.282, 0.303] | 1.41 | 0 |
| PPO | `hp_ppo_s1_08` | 192M | 2000 | 17.18 | 1.95 | 0.256 [0.245, 0.266] | 1.04 | 0 |
| PPO | `hp_ppo_s1_09` | 216M | 2000 | 15.89 | 3.71 | 0.267 [0.256, 0.278] | 1.14 | 0 |
| PPO | `hp_ppo_s1_10` | 115M | 2000 | 17.11 | 4.01 | 0.287 [0.277, 0.298] | 1.35 | 0 |
| PPO | `hp_ppo_s1_11` | 347M | 2000 | 0.00 | 0.00 | 0.251 [0.240, 0.262] | 1.01 | 0 |
| PPO | `hp_ppo_s1_12` | 306M | 2000 | 0.00 | 0.00 | 0.249 [0.239, 0.260] | 1.00 | 0 |
| PPO | `hp_ppo_s1_13` | 115M | 2000 | 22.80 | 5.15 | 0.302 [0.291, 0.312] | 1.52 | 0 |
| PPO | `hp_ppo_s1_14` | 110M | 2000 | 21.95 | 5.19 | 0.272 [0.261, 0.283] | 1.19 | 0 |
| PPO | `hp_ppo_s1_15` | 373M | 2000 | 0.00 | 0.00 | 0.256 [0.245, 0.267] | 1.05 | 0 |
| PPO | `hp_ppo_s2_00` | 421M | 2000 | 10.54 | 2.80 | 0.281 [0.271, 0.292] | 1.29 | 0 |
| PPO | `hp_ppo_s2_01` | 627M | 2000 | 9.95 | 2.27 | 0.266 [0.255, 0.277] | 1.13 | 0 |
| PPO | `hp_ppo_s2_02` | 316M | 2000 | 12.43 | 2.31 | 0.263 [0.252, 0.274] | 1.11 | 0 |
| PPO | `hp_ppo_s2_03` | 274M | 2000 | 20.77 | 4.29 | 0.278 [0.267, 0.289] | 1.25 | 0 |
| PPO | `hp_ppo_s2_04` | 159M | 2000 | 13.07 | 3.10 | 0.273 [0.262, 0.284] | 1.21 | 0 |
| PPO | `hp_ppo_s2_05` | 112M | 2000 | 16.00 | 3.76 | 0.269 [0.258, 0.280] | 1.16 | 0 |
| DQN | `hp_dqn_s1_00` | 258M | 2000 | 1.15 | 0.19 | 0.253 [0.242, 0.264] | 1.02 | 0 |
| DQN | `hp_dqn_s1_01` | 240M | 2000 | 0.03 | 0.01 | 0.244 [0.233, 0.255] | 0.95 | 0 |
| DQN | `hp_dqn_s1_02` | 273M | 2000 | 0.65 | 0.11 | 0.241 [0.231, 0.252] | 0.93 | 0 |
| DQN | `hp_dqn_s1_03` | 147M | 2000 | 0.68 | 0.15 | 0.255 [0.244, 0.266] | 1.04 | 0 |
| DQN | `hp_dqn_s1_04` | 147M | 2000 | 0.20 | 0.02 | 0.238 [0.228, 0.249] | 0.91 | 0 |
| DQN | `hp_dqn_s1_05` | 258M | 2000 | 0.08 | 0.01 | 0.242 [0.231, 0.253] | 0.94 | 0 |
| DQN | `hp_dqn_s1_06` | 266M | 2000 | 3.21 | 0.74 | 0.237 [0.226, 0.248] | 0.90 | 0 |
| DQN | `hp_dqn_s1_07` | 272M | 2000 | 0.49 | 0.10 | 0.243 [0.232, 0.254] | 0.95 | 0 |
| DQN | `hp_dqn_s1_08` | 212M | 2000 | 0.39 | 0.06 | 0.249 [0.238, 0.260] | 0.99 | 0 |
| DQN | `hp_dqn_s1_09` | 198M | 2000 | 0.01 | 0.01 | 0.246 [0.235, 0.257] | 0.97 | 0 |
| DQN | `hp_dqn_s1_10` | 259M | 2000 | 0.04 | 0.01 | 0.249 [0.238, 0.260] | 0.99 | 0 |
| DQN | `hp_dqn_s1_11` | 261M | 2000 | 0.35 | 0.06 | 0.253 [0.242, 0.264] | 1.02 | 0 |
| DQN | `hp_dqn_s1_12` | 210M | 2000 | 0.02 | 0.00 | 0.251 [0.240, 0.262] | 1.01 | 0 |
| DQN | `hp_dqn_s1_13` | 245M | 2000 | 2.46 | 0.59 | 0.253 [0.242, 0.264] | 1.02 | 0 |
| DQN | `hp_dqn_s1_14` | 198M | 2000 | 0.06 | 0.01 | 0.245 [0.235, 0.256] | 0.96 | 0 |
| DQN | `hp_dqn_s1_15` | 146M | 2000 | 1.64 | 0.28 | 0.252 [0.241, 0.263] | 1.02 | 0 |
| DQN | `hp_dqn_s2_00` | 473M | 2000 | 2.90 | 0.57 | 0.254 [0.243, 0.265] | 1.03 | 0 |
| DQN | `hp_dqn_s2_01` | 521M | 2000 | 0.46 | 0.11 | 0.253 [0.242, 0.264] | 1.02 | 0 |
| DQN | `hp_dqn_s2_02` | 442M | 2000 | 2.74 | 0.68 | 0.265 [0.254, 0.275] | 1.12 | 0 |
| DQN | `hp_dqn_s2_03` | 440M | 2000 | 0.52 | 0.12 | 0.257 [0.246, 0.267] | 1.05 | 0 |
| DQN | `hp_dqn_s2_04` | 355M | 2000 | 0.51 | 0.09 | 0.250 [0.239, 0.261] | 1.00 | 0 |
| DQN | `hp_dqn_s2_05` | 309M | 2000 | 0.40 | 0.08 | 0.253 [0.242, 0.264] | 1.02 | 0 |

## E4: over training (two trade-on against two trade-off seats)

| agent | run | steps | games | trades/game | trade-on per seat | ratio | truncated |
|---|---|---|---|---|---|---|---|
| PPO | `hp_ppo_s2_01` | 0M | 4000 | 1.83 | 0.257 [0.250, 0.265] | 1.06 | 0 |
| PPO | `hp_ppo_s2_01` | 100M | 4000 | 10.95 | 0.291 [0.283, 0.299] | 1.39 | 0 |
| PPO | `hp_ppo_s2_01` | 200M | 4000 | 5.11 | 0.279 [0.271, 0.286] | 1.26 | 0 |
| PPO | `hp_ppo_s2_01` | 300M | 4000 | 3.57 | 0.278 [0.271, 0.286] | 1.26 | 0 |
| PPO | `hp_ppo_s2_01` | 400M | 4000 | 2.49 | 0.275 [0.267, 0.282] | 1.22 | 0 |
| PPO | `hp_ppo_s2_01` | 500M | 4000 | 2.70 | 0.280 [0.272, 0.288] | 1.27 | 0 |
| PPO | `hp_ppo_s2_01` | 600M | 4000 | 2.62 | 0.275 [0.268, 0.283] | 1.23 | 0 |
| DQN | `hp_dqn_s2_03` | 0M | 4000 | 0.29 | 0.150 [0.143, 0.157] | 0.96 | 1553 |
| DQN | `hp_dqn_s2_03` | 100M | 4000 | 0.13 | 0.245 [0.237, 0.253] | 0.96 | 0 |
| DQN | `hp_dqn_s2_03` | 200M | 4000 | 0.02 | 0.248 [0.240, 0.255] | 0.98 | 0 |
| DQN | `hp_dqn_s2_03` | 300M | 4000 | 0.83 | 0.252 [0.244, 0.259] | 1.01 | 0 |
| DQN | `hp_dqn_s2_03` | 400M | 4000 | 0.16 | 0.253 [0.245, 0.260] | 1.02 | 0 |
| AZ | `az_long_s1` | 100M | 1200 | 0.41 | 0.256 [0.242, 0.270] | 1.05 | 0 |
| AZ | `hp_az_s2_00` | 20M | 1200 | 1.18 | 0.268 [0.254, 0.282] | 1.16 | 0 |

## E3 summary

- PPO: Spearman correlation of trades per game with the trade-on per-seat win rate +0.87 (22 agents).
- DQN: Spearman correlation of trades per game with the trade-on per-seat win rate +0.45 (22 agents).
- PPO + DQN: Spearman correlation of trades per game with the trade-on per-seat win rate +0.78 (44 agents).
- Pooled over all 22 PPO agents: trade-on per-seat win rate 0.270 [0.268, 0.272] (44000 games).
- Pooled over all 22 DQN agents: trade-on per-seat win rate 0.249 [0.247, 0.252] (44000 games).
- Pooled over the 17 agents that (almost) never trade, < 0.1 trades/game: trade-on per-seat win rate 0.249 [0.246, 0.251] (34000 games).
- Pooled over the 11 agents with 0.1-1 trades/game: trade-on per-seat win rate 0.251 [0.248, 0.254] (22000 games).
- Pooled over the 16 agents with >= 1 trade/game: trade-on per-seat win rate 0.277 [0.274, 0.280] (32000 games).

## Figures

- `figures/main.pdf`: Per-seat win rate of trade-on seats (filled) and trade-off seats (hollow) when one checkpoint plays all four seats and only some of them may trade with players (Wilson 95% intervals; seats swapped on the same boards). Left: two traders (who can only trade with each other) against two non-traders. Right: one excluded non-trader against three traders.
- `figures/dose.pdf`: Benefit against trading: every final hpsearch checkpoint of PPO and DQN (2,000 games each), the AZ checkpoints and random, two trade-on against two trade-off seats. x: confirmed trades per game in those games (symlog axis); y: the trade-on seats' per-seat win rate (Wilson 95%).
- `figures/training.pdf`: Over training (each algorithm's best run; AZ = the 24 h run): the trade-on seats' per-seat win rate against trade-off clones (left, Wilson 95%) and how many trades the two traders make per game (right). Checkpoints with more than 5% truncated games are left out (untrained DQN: 39% of its games hit the turn limit; see the E4 table).

## Caveats

- The trade-off seats are the trade-trained policy with player trades masked, not agents trained without trades, so the benefit includes how much the policy relies on trading. An agent trained with `--no-trades` at equal hours is the cleaner control (needs a training run).
- The trade-on seats were trained against partners that may accept; here two (E1) of their three possible partners always decline, so they make many offers that cannot succeed.
- One training seed per configuration; E3 spreads over hyperparameters, not over seeds.
- AZ matches ran on other boards than PPO/DQN (seed 2026 + 100 k per process).
