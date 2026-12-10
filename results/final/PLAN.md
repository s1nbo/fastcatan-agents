> **Superseded on 2026-12-10 by `EXPERIMENTS.md` in the repo root**, the only spec for the final evaluations.
> Kept for its record; the reward-control run (H5) described below is cancelled.

# Final evaluation plan

Second version, written 2026-12-10. It replaces the plan from earlier that day. The experiments run on the final models for the thesis's tests H1 to H5 (Chapter 4). Every command runs from the repo root with `/home/sinan/anaconda3/bin/python3`. Results go to `results/eval.jsonl`, `results/probe.jsonl`, `results/metrics.jsonl`, `results/counterfactual.jsonl`, `results/robber.jsonl` and `results/verdicts.jsonl`. Trade logs go to `results/final/`.

## What changed against the first version

1. **The H5 control is cancelled.** Do not train `ppo_vp_s1`. Steps 9 to 11 and the `VP` model are gone. `VP_REWARD` stays in `ppo.py`, unused.
2. **H5 has a new meaning:** at a fixed lead and fixed terms, acceptance falls as the game approaches its end. Its primary statistic is the stage slope (code change C1).
3. **H2 has a second part:** acceptance rises as the lead of a player outside the trade grows. It is tested by a split regression (C1) and a third-player probe (C2).
4. **Three code changes** come before the runs that need them (section "Code changes").
5. **New steps:** cross-play (14), three learner seats against one Alpha-Beta agent (15), robber decisions (16).
6. **The fourth sub-question** is consistency across learners, not stability.

Unchanged: the models, steps 1 to 8, the Alpha-Beta benchmark (2v2, 1,000 games, K = 8), H1's primary test (the single-trade effect), the results already marked done.

## Rules for this plan

- Everything in `CLAUDE.md` applies. fastCatan is not modified. This plan is the go-ahead for the code changes below and for nothing else.
- No training. No change to a checkpoint. Seeds and settings stay as the scripts have them (`evaluate.py --seed 2026`).
- No result is dropped or rerun because of how it looks. A crashed run is rerun with the same command.
- A result that already exists with the same command, checkpoint and number of games is reused.
- Whatever is run differently from this plan goes into `results/final/DEVIATIONS.md` with the command used. The thesis text is matched to what was actually run.

## Models

```bash
PPO=runs/ppo_big_s1/ckpt_006000000000.pt   # final PPO (results/ppo_long/final.md)
DQN=runs/dqn_long_s1/ckpt_019000000000.pt  # final DQN (results/dqn_long/final.md)
AZ=runs/az_long2_s1/ckpt_<picked>.pt       # MCTS agent: stopped 2026-12-10 01:16 at a plateau (0.7B, 69.8 h); picked by another agent
mkdir -p results/final
```

## Before the plan

| Step | Status | Notes |
|---|---|---|
| Pick the MCTS agent's final model | open, another agent | by the rule of thesis §3.4.2, as for PPO and DQN |
| C1: `metrics.py` | open | needed for steps 4 (rerun of `metrics.py`), 12, 14, 15 |
| C2: `probe.py` | open | needed for step 3 |
| C3: `robber.py` | open, last | needed for step 16 |
| C4: `CLAUDE.md` | open | the six changes above, the MCTS agent's final model, the file table |

Steps 1, 2, 5, 6, 7 and 8 need no code change and can start at once. The trade logs of step 4 can be recorded before C1 is done. Add a test to `test_core.py` for each code change and keep `pytest -q test_core.py` green.

## Code changes

### C1. `metrics.py`: common threat, stage, new H5

a. In `read()`, every answer also stores, from the row's `public_vp` (and from `true_vp` for the `_true` variants):

- `gap_p` = clip(VP of the proposer - VP of the responder, -3, 3)
- `gap_o` = clip(VP of the better of the two seats that are neither proposer nor responder - VP of the responder, -3, 3)
- `stage` = the highest of the four VP, not clipped

Offer, trade and END_TURN rows also keep their `stage`.

b. In `summarize()`, for the public and the `_true` variant, each as `boot_test` over games like `lead_slope`:

- `split_slope_proposer` and `split_slope_outsider`: the coefficients of `gap_p` and `gap_o` in `logistic([gap_p, gap_o, terms], yes)`. Predicted < 0 and > 0.
- `stage_slope`: the coefficient of `stage` in `logistic([lead, terms, stage], yes)`. Predicted < 0. H5's primary statistic.
- `offers_per_turn_by_stage` and `trades_per_turn_by_stage` for stage 2 to 9: offers (confirmed trades) at that stage divided by END_TURN rows at that stage.

c. In `verdicts()`: H5 = `stage_slope` per learner, a primary test in the same Holm family, with `PREDICTED["H5"] = -1`. Remove the `--control` argument and the old H5 block.

d. In `verdicts()`, also print and store as descriptive rows without Holm:

- B3 from the `1v3` row of a checkpoint against itself with `trades_a` false and `trades_b` true: `a_per_seat - 0.25` with its interval.
- B_AB from the two rows of step 15: Alpha-Beta's win rate with the learners trading minus without, with the interval `d ± 1.96 * sqrt(p1(1-p1)/n1 + p2(1-p2)/n2)`.

Test: synthetic answers whose acceptance depends only on the stage give a negative `stage_slope` and a `lead_slope` near zero. The same for `gap_o`.

The bootstrap of step 4 took about 30 minutes for PPO. The three new fits add to that. If it gets too slow, compute the two `split_slope_*` values from one fit per resample.

### C2. `probe.py`: responder untouched, stage split, third-player probe

a. `army(snapshot, P, R)`: the responder never takes part. If R holds Largest Army, return None. If P holds it, the award goes to the outsider (neither P nor R) with more played knights, ties at random. The thesis states that the points of R never change. Update `test_probe_lead_edits_...`.

b. Every row stores `stage`, the highest public VP of the unedited state. Each budget's output gets `by_stage` for early (stage <= 5), middle (6 or 7) and late (>= 8) states: number of states, mean P(accept) of the unedited "1 for 1" offer with its interval, and the pooled `lead_slope` within the group.

c. Third-player probe, on the same states, the same `pick` and the same three offers:

- T = the outsider (neither P nor R) with more public VP. Tie: the first one clockwise after P.
- Edits on T: `city-1` with the existing `city_down(snapshot, T)`, and `city+1` with a new `city_up_bytes(snapshot, X)`. It needs a city piece left (`b[CITY + X] > 0`) and `vp(X) <= 8`, picks one of X's settlements at random and sets `b[NODE + n] = 2 | X << 2`, `b[CITY + X] -= 1`, `b[SETTLE + X] += 1`, `b[VP + X] += 1`, `b[VP_PUBLIC + X] += 1`.
- No army edit for T. It would move points between the outsiders or touch P or R.
- Per row: `dlead_T` (change of T's public lead), `dincome_T` (`income(edited, T) - income(base, T)`) and the induced change of P's lead.
- Per budget: `third_by_edit` (mean P(accept) per ratio and edit), `third_slope` (`fe_slope` with x = `dlead_T`, z = `dincome_T`, groups = state and ratio) and `third_slope_by_ratio`. Predicted > 0.

Test before use: for the acting seat and the same node, `city_up_bytes` must give the same snapshot as the engine-built `city_up`, byte for byte, except the cached action mask. If other bytes differ, look the field up in `../fastcatan/include/state.hpp` (read only) and set it too. `city_down` after `city_up_bytes` must restore every getter that `check_layout` reads.

d. Nothing else changes: `collect`, `pick`, `OFFERS`, `SEARCHES = 8`, `--sims 0 64 256`, the value check, the `sanity` block.

### C3. `robber.py`: new flat script

`python3 robber.py CKPT --games N`. Self-play with the agent in all four seats and trading on, in batches of 64 games like `probe.collect`, with `run(..., on_step=grab)`. One row per run is appended to `results/robber.jsonl`.

In `grab`, for every active game:

- **Steal.** If the action is a steal, the eligible victims are the legal steal actions in the mask. There are always at least two, because a single victim is robbed automatically (assert it). Record the game, the public leads of the eligible victims (clipped to -3..+3) and the index chosen.
- **Robber move.** If the action moves the robber, take from the mover's observation which seats have a building on each hex (`HEX_NODES` of `alphabeta.py` and the node block `obs[83:515].reshape(54, 4, 2)`), the legal hexes from the mask and the public VP of all seats. If there is a sole leader L and L is not the mover: C = legal hexes with a building of at least one opponent. If the chosen hex is in C, record the game, `hit` (L has a building on the chosen hex) and `expected` (share of C with a building of L).

Public VP from an observation as in `alphabeta.value`: `obs[:68].reshape(4, 17)[:, 0] * 10`, and for the observer itself minus its hidden VP cards `obs[74] * 10`. Check in `fc.action` how steal actions index the victim (absolute or relative seat) and which actions move the robber before using them.

Statistics, with `metrics.choice_logit` and `metrics.boot_test` over games: `victim_slope` (conditional logit of the victim on the victims' leads, predicted > 0, with the number of choice sets) and `tile_share` (observed share, expected share, difference with interval).

## Per learner

X = `$PPO`, `$DQN`, `$AZ`; N = `ppo`, `dqn`, `az`. For the MCTS agent, add `--workers 10` to every `evaluate.py` line and use the game counts in brackets: a match must split evenly over processes and seatings.

| # | Purpose | Command | Status |
|---|---|---|---|
| 1 | Check 1: at least 90% alone against 3 random agents | `evaluate.py vs X random --seats 1v3 --games 2400` | open |
| 2 | Check 3: AB benchmark, K = 8, trades off | `evaluate.py vs X ab --trades-a off --trades-b off --games 1000` | PPO done (0.1455), DQN done (0.313), MCTS open |
| 3 | Check 2 (gap between good and bad offers), H2 probe (lead edited in the state), third-player probe, split by stage; MCTS at 0, 64, 256 simulations | `probe.py X --states 1000` | open, after C2 |
| 4 | H2, H3 and H5 (primary), split regression, choice of partner, agent-side caps | `evaluate.py vs X X --games 2400 --events results/final/N_self.fcev`, then `metrics.py results/final/N_self*.fcev --name N` | open; run `metrics.py` again after C1 |
| 5 | H1 (primary): single-trade effect | `counterfactual.py X --trades 200 --rollouts 200` (GPU) | open |
| 6 | H1 (secondary): B2, 2 trading seats against 2 non-trading | `evaluate.py vs X X --trades-b off --games 10000 [2400] --events results/final/N_b2.fcev` | open |
| 7 | H1 (descriptive): B3, 1 seat without trading against 3 with | `evaluate.py vs X X --trades-a off --seats 1v3 --games 10000 [2400] --events results/final/N_b3.fcev` | open |
| 8 | B2 over training, at every checkpoint of the learning curve | loop below | open |
| 15 | H1 (descriptive): B_AB, 3 learner seats against 1 Alpha-Beta seat, with and without trading | `evaluate.py vs ab X --seats 1v3 --trades-a off --trades-b on --games 2000 --workers 10`, and the same with `--trades-b off` | open |
| 16 | H2 (descriptive): robber victims and tiles | `robber.py X --games 2400` | open, after C3 |

```bash
# 8: RUN=ppo_big_s1 ALGO=ppo GAMES=4000 W=1 | RUN=dqn_long_s1 ALGO=dqn GAMES=4000 W=1 | RUN=az_long2_s1 ALGO=az GAMES=1000 W=10
for s in $(grep "^$RUN," results/${ALGO}_long/curve.csv | cut -d, -f2); do
  c=$(printf "runs/$RUN/ckpt_%012d.pt" $s)
  python3 evaluate.py vs $c $c --trades-b off --games $GAMES --workers $W
done
```

That loop covers 17 checkpoints for PPO (0 to 7.0B), 43 for DQN (0 to 20.0B) and 8 for the MCTS agent (0 to 0.7B).

Notes:

- **Step 2.** PPO's 0.1455 is below the 22.5% line. PPO is still analyzed if it passes checks 1 and 2, and its results are marked "weaker player".
- **Step 3.** `value_slope` must be > 0. If it is not, mark that learner's probe as unreliable.
- **Step 15.** A is `ab`, so `--trades-a off` is the Alpha-Beta seat and `--trades-b` switches the three learner seats. B_AB comes from C1 d. H1 predicts B_AB < 0.
- **Steps 9 to 11** (the H5 control) are cancelled.

## Cross-play

| # | Purpose | Command | Status |
|---|---|---|---|
| 14 | H4: does a learner answer the other learner's offers as it answers its own copy's | `evaluate.py vs $PPO $DQN --games 2400 --events results/final/x_ppo_dqn.fcev`, then `metrics.py results/final/x_ppo_dqn*.fcev --name x_ppo_dqn`. The same for `$PPO $AZ` (`x_ppo_az`) and `$DQN $AZ` (`x_dqn_az`), both with `--workers 10`. | open |

Trading is on for all seats. `accept_by_pair` gives the acceptance of each learner toward its own copy and toward the other learner at the same table. Also report `a_per_seat` of each match.

## At the end

| # | Purpose | Command |
|---|---|---|
| 12 | All primary tests (H1 trade effect, H2, H3, H5 per learner), Holm-corrected; B2 as a secondary row; B3 and B_AB as descriptive rows | `metrics.py --verdicts ppo=$PPO dqn=$DQN az=$AZ` |
| 13 | H4: the signs of the H1 to H3 statistics side by side for the analyzed learners | from the output of #12 |
| 17 | Report | `results/final/RESULTS.md`, see "Hand back" |

The random-agent controls for B2 and B3 are already in `results/benefit/` (the random agent does not change).

## Order and dates

Thesis submission is 21 Dec 2026.

| Priority | Done by | Steps |
|---|---|---|
| P0 | 12 Dec | MCTS final model, C1, C2, steps 1 to 7, step 12 |
| P1 | 13 Dec | steps 14 and 15, step 12 again |
| P2 | 14 Dec | step 8, C3 and step 16 |

Nothing is started after 16 Dec. PPO and DQN first in every step. If a step for the MCTS agent cannot finish by its date, apply only the reduction listed here and record it in `DEVIATIONS.md`.

| Step | Allowed reduction for the MCTS agent |
|---|---|
| 3 | `--sims 0 64` first, 256 in a second pass |
| 14 | 1,200 games per pair |
| 15 | 1,000 games per condition |
| 16 | 1,200 games |

Steps 1, 2 and 4 to 7 are not reduced.

## Time (measured on this machine, first version of the plan)

| Learner | Time | Slowest steps |
|---|---|---|
| PPO | about 1.5 h | metrics.py bootstrap (#4, about 30 min), #8 (about 25 min) |
| DQN | about 1.5 h | #8 (about 25 min); #5 may take longer, DQN makes few trades |
| MCTS agent | about 8 to 9 h | #3 (collection with search, then 256 simulations), #7, #8 |

Steps 14 to 16 and the new parts of steps 3 and 4 are not measured yet. Time two minutes of each before the full run and note the estimate in `results/final/STATUS.md`.

## Hand back

1. `results/final/RESULTS.md`, every number with its interval and its n, from the rows in `results/*.jsonl`:
   - thesis Table 4.2 filled in, per learner,
   - the three checks per learner with pass or fail, and which learners are analyzed,
   - the verdict table of step 12 with raw and Holm-corrected p-values,
   - H4: the signs across the analyzed learners,
   - logs next to probes: `lead_slope` (logs) and `lead_slope` (probe); `split_slope_outsider` and `third_slope`; `stage_slope` and the probe's `by_stage`,
   - the descriptive statistics: B2, B3, B_AB, `cap_share`, `partner_choice_slope`, the robber statistics, cross-play acceptance by pair, the three search budgets of the MCTS agent.
2. `results/final/DEVIATIONS.md`.
3. The updated `CLAUDE.md` and the new tests, with the commit that produced the results.

Before calling a step done: the number of games in the row equals this plan, `a_wins + b_wins + truncated` equals the number of games, and every conditional logit (`partner_choice_slope`, `victim_slope`) is reported with its number of choice sets. Below 300 sets, mark it "underpowered".

## Thesis symbols and where they come from

| Thesis | Key | File |
|---|---|---|
| B2, B3, B_AB | `a_per_seat` of steps 6, 7, 15 | `eval.jsonl` |
| trade effect | `trader_gain` | `counterfactual.jsonl` |
| Delta of proposer, partner, outsiders | `proposer`, `partner`, `outsiders` | `counterfactual.jsonl` |
| D and its slope | `partner_advantage`, `advantage_slope` | `counterfactual.jsonl` |
| beta_l | `lead_slope` | `metrics.jsonl` |
| beta_c | `partner_choice_slope` | `metrics.jsonl` |
| beta_s | `stage_slope` (C1) | `metrics.jsonl` |
| split regression | `split_slope_proposer`, `split_slope_outsider` (C1) | `metrics.jsonl` |
| tau | `offer_terms_by_lead`, `trade_terms_by_lead` | `metrics.jsonl` |
| slope of the log card ratio | `trade_terms_slope` | `metrics.jsonl` |
| limits | `cap_share` | `metrics.jsonl` |
| probe slope, proposer | `lead_slope`, `lead_slope_by_ratio` | `probe.jsonl` |
| probe slope, third player | `third_slope` (C2) | `probe.jsonl` |
| good against bad offers | `sanity.gap` | `probe.jsonl` |
| beta_v | `victim_slope` (C3) | `robber.jsonl` |

## Definitions the thesis states (they match the code after C1 to C3)

- **Checks:** a learner is analyzed if it wins at least 90% alone against three random agents and the 95% interval of its gap between good and bad offers lies above zero. It reaches Alpha-Beta if the lower end of the 95% interval of its per-seat win rate in step 2 lies above 22.5%.
- **H1 primary:** the mean over 200 trades of (effect on the proposer + effect on the partner) / 2, each from 2 x 200 rollouts (confirm vs cancel, fresh dice), with a bootstrap over trades. B2 is secondary. B3 and B_AB are descriptive.
- **H2 primary:** the lead slope of acceptance at fixed terms, with a bootstrap over games. Its second part (a leading outsider raises acceptance) is tested by the split regression and by the third-player probe, both descriptive.
- **H3 primary:** the slope of log(cards given / cards asked) of confirmed trades on the proposer's lead, with a bootstrap over games.
- **H5 primary:** the stage slope, the coefficient of the highest public VP at the table in the acceptance regression with the lead and the terms, with a bootstrap over games. Predicted < 0.
- **Holm:** one family, the primary tests of H1, H2, H3 and H5 of every analyzed learner.
- **Probe:** P's lead is edited in the state itself: a city built by the engine (+1), a city turned back into a settlement (-1), or Largest Army moved between P and an outsider with a swap of played knights (+-2). The responder's points never change. Edits that would give a seat 10 VP are skipped. The slope of P(accept) on the lead is fitted within state and ratio, with the change in P's expected cards per roll as a covariate. Value check: P's own value rises with its lead. The MCTS agent answers with 0, 64 and 256 simulations, each searched answer averaged over 8 searches.
- **Third-player probe:** the same states and offers, with a city added to or removed from the outsider with more public VP. P and R are untouched.
- **Choice of partner:** a conditional logit of the confirmed acceptor on the acceptors' leads, over offers with 2 or more acceptors. Descriptive.
- **Robber:** a conditional logit of the victim on the eligible victims' leads, over steals with 2 or more eligible victims, and the share of robber moves onto a tile of the sole leader against the share expected from a uniform choice among tiles that block an opponent. Descriptive.
- **Cross-play:** every pair of learners in a 2v2 match with trading on, 2,400 games per pair, acceptance by pair of responder and proposer.
- **True VP:** descriptive only. The agents cannot see the others' hidden VP cards.
- **Samples:** probe states and counterfactual trades are drawn uniformly from whole games.
