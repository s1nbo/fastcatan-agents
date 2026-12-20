# EXPERIMENTS.md

Evaluation runs on the final models for the thesis. Frozen on 10 Dec 2026.

> `CLAUDE.md`, `results/final/PLAN.md` and `results/final/STATUS.md`, which this plan refers to, were working notes and
> are not part of the submitted repository.

## 0. Read this first

**Numbering (changed 2026-12-10, after the freeze, user-approved).** Hypothesis numbers follow the thesis: H4 = acceptance falls
toward the end of the game (`stage_slope`), H5 = consistency across learners. This file used the reverse before.

**Job.** Run every evaluation of thesis Chapter 4 ("Experimental Design") on the three final models and hand back the numbers. Almost all code exists. Section 3 lists the only code changes. No model is trained.

**Rules.** Everything in `CLAUDE.md` applies: flat scripts, constants at the top, results appended to `results/*.jsonl`, fastCatan is never modified from here. This file is the go-ahead for the code changes of section 3 and for nothing else. Ask before adding anything beyond them.

**`results/final/PLAN.md`.** This file replaces it as the list of what to run. Read it first. A result that already exists with the same command, checkpoint and number of games is reused, not rerun. Where the two files differ, this file wins, and the difference goes into `results/final/DEVIATIONS.md`.

**What changed since `CLAUDE.md` was written.**

1. The reward-control run is cancelled. Do not train `ppo_vp_s1`. `VP_REWARD` stays in `ppo.py`, unused.
2. H4 has a new meaning: acceptance falls as the game approaches its end (section 2).
3. The fourth sub-question is consistency across learners, not stability.
4. The strength benchmark against Alpha-Beta is 2v2 with 1,000 games and K = 8, as the thesis says. `--seats 1v3` is for the match against random only.

**Dates.** Thesis submission is 21 Dec 2026.

| Priority | Done by | What |
| --- | --- | --- |
| P0 | 13 Dec | AZ final model, code changes C1 and C2, runs `random`, `ab`, `b2`, `b3`, `logs`, `rollouts`, `probe`, `verdicts` |
| P1 | 15 Dec | `crossplay`, `b-ab` |
| P2 | 16 Dec, only if P0 and P1 are complete | `b2-training`, code change C3 and run `robber` |

Nothing is started after 16 Dec. PPO and DQN are fast, so run them first in every step. Start AZ jobs early.

**Hard rules.**

1. No training, no change to any checkpoint.
2. Checkpoints, seeds and settings are fixed before the first game. Nothing is changed after looking at a result.
3. No result is dropped or rerun because of how it looks. A crashed run is rerun with the same command.
4. Every number in the final report comes from a row in `results/*.jsonl`, never from a console log or from memory.
5. Whatever was run differently from this file goes into `results/final/DEVIATIONS.md` (what, why, the command used). The thesis text is matched to what was actually run.

## 1. Fixed inputs

```bash
PPO=runs/ppo_big_s1/ckpt_006000000000.pt
DQN=runs/dqn_long_s1/ckpt_019000000000.pt
AZ=<to be picked, see below>
```

- **AZ final model.** Pick it from `az_long2_s1` by the rule of thesis §3.4.2, the way it was done for PPO and DQN (`results/dqn_long/final.md`): round robin of 2,000 games per pair with trading on, Bradley-Terry rating, then the top three against `ab:1` with 4,000 games and trades off. The highest win rate wins, and on overlapping intervals the rating decides. AZ matches are slow. Run each pair as its own `evaluate.py vs` match with `--workers 10`, and limit the round robin to the last four kept checkpoints unless `PLAN.md` already fixed another set. Write `results/az_long2/final.md` and enter the path in `CLAUDE.md`.
- **Boards.** Always the default `--seed 2026` of `evaluate.py`. `probe.py` and `counterfactual.py` keep their built-in seeds.
- **Alpha-Beta.** `ab` means K = 8.
- **Workers.** `evaluate.py` needs the games to divide evenly by workers times seatings. AZ matches use `--workers 12`, or `--workers 10` where 12 does not divide (2,000 and 4,000 games). Matches with `ab` use `--workers 10` for every learner.
- **Action selection** stays as the scripts do it now: PPO samples, DQN is greedy, AZ searches with the budget stored in its checkpoint.

"Learner" below means one of `$PPO`, `$DQN`, `$AZ`, written `$X`. Every run is done once per learner unless stated.

## 2. What the thesis tests

| | Claim | Primary test |
| --- | --- | --- |
| Prerequisite | The learner beats random, tells good offers from bad ones, and reaches Alpha-Beta. | section 4, runs `random`, `probe`, `ab` |
| H1 | Seats that may trade win more than a quarter each against seats with the same policy that may not. A single trade raises the chances of both partners and lowers those of the two outsiders. | Trade effect, `trader_gain` in `counterfactual.jsonl`. B2 is secondary. |
| H2 | Acceptance falls as the proposer's lead grows, at fixed terms. It rises as the lead of a player outside the trade grows. | `lead_slope` in `metrics.jsonl`, predicted < 0 |
| H3 | Cards given per card received rise with the proposer's lead. | `trade_terms_slope`, predicted > 0 |
| H4 | At a fixed lead and fixed terms, acceptance falls as the game approaches its end. | `stage_slope` (new, C1), predicted < 0 |
| H5 | H1 to H3 hold with the same sign for every analyzed learner. | signs across learners |

The primary tests of H1, H2, H3 and H4 of all analyzed learners form one Holm family (up to 12 p-values).

A learner is **analyzed** if it wins at least 90% against random and its good-against-bad gap has a 95% interval above zero. If the lower end of its interval against Alpha-Beta is also above 22.5% per seat, its results count as those of a strong player. Otherwise they are reported and marked "weaker player".

Definitions, all as `metrics.py` already implements them: lead = public VP minus the best other seat's public VP, clipped to -3..+3. Stage = the highest public VP at the table, not clipped. Keys ending in `_true` repeat a statistic with true VP and are descriptive.

Thesis symbols and where they come from:

| Thesis | Key | File |
| --- | --- | --- |
| B2, B3, B_AB | `a_per_seat` of the `b2`, `b3`, `b-ab` rows | `eval.jsonl` |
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

## 3. Code changes

Do C1 and C2 first. Runs that need no change (`random`, `ab`, `b2`, `b3`, `logs`, `rollouts`) can start at once and run meanwhile. Add a test to `test_core.py` for each change and keep `pytest -q test_core.py` green.

### C1. `metrics.py`: common threat, stage, new H4

a. In `read()`, every answer also stores, from the row's `public_vp` (and from `true_vp` for the `_true` variants):

- `gap_p` = clip(VP of the proposer - VP of the responder, -3, 3)
- `gap_o` = clip(VP of the better of the two seats that are neither proposer nor responder - VP of the responder, -3, 3)
- `stage` = max of the four VP

Offer, trade and END_TURN rows also keep their `stage`.

b. In `summarize()`, for the public and the `_true` variant, each as `boot_test` over games like `lead_slope`:

- `split_slope_proposer` and `split_slope_outsider`: the coefficients of `gap_p` and `gap_o` in `logistic([gap_p, gap_o, terms], yes)`. Predicted < 0 and > 0.
- `stage_slope`: the coefficient of `stage` in `logistic([lead, terms, stage], yes)`. Predicted < 0. This is H4's primary statistic.
- `offers_per_turn_by_stage` and `trades_per_turn_by_stage` for stage 2 to 9: offers (confirmed trades) at that stage divided by END_TURN rows at that stage.

c. In `verdicts()`: add H4 = `stage_slope` per learner as a primary test in the same Holm family, with `PREDICTED["H4"] = -1`. Remove the `--control` argument and the old block of the cancelled reward control.

d. In `verdicts()`, also print and store as descriptive rows without Holm:

- B3 from the `1v3` row of a checkpoint against itself with `trades_a` false and `trades_b` true: `a_per_seat - 0.25` with its interval.
- B_AB from the two `ab` rows of run `b-ab`: Alpha-Beta's win rate with the learners trading minus without, with the interval `d ± 1.96 * sqrt(p1(1-p1)/n1 + p2(1-p2)/n2)`.

Test: synthetic answers whose acceptance depends only on the stage give a negative `stage_slope` and a `lead_slope` near zero. The same for `gap_o`.

### C2. `probe.py`: responder untouched, stage split, third-player probe

a. `army(snapshot, P, R)`: the responder never takes part. If R holds Largest Army, return None. If P holds it, the award goes to the outsider (neither P nor R) with more played knights, ties at random. The thesis states that the points of R never change. Update `test_probe_lead_edits_...` accordingly.

b. Every row stores `stage`, the highest public VP of the unedited state. Each budget's output gets `by_stage` for early (stage <= 5), middle (6 or 7) and late (>= 8) states: number of states, mean P(accept) of the unedited "1 for 1" offer with its interval, and the pooled `lead_slope` within the group.

c. Third-player probe, on the same states, the same `pick` and the same three offers:

- T = the outsider (neither P nor R) with more public VP. Tie: the first one clockwise after P.
- Edits on T: `city-1` with the existing `city_down(snapshot, T)`, and `city+1` with a new `city_up_bytes(snapshot, X)`. It needs a city piece left (`b[CITY + X] > 0`) and `vp(X) <= 8`, picks one of X's settlements at random and sets `b[NODE + n] = 2 | X << 2`, `b[CITY + X] -= 1`, `b[SETTLE + X] += 1`, `b[VP + X] += 1`, `b[VP_PUBLIC + X] += 1`.
- No army edit for T. It would move points between the outsiders or touch P or R.
- Per row: `dlead_T` (change of T's public lead), `dincome_T` (`income(edited, T) - income(base, T)`) and the induced change of P's lead.
- Per budget: `third_by_edit` (mean P(accept) per ratio and edit), `third_slope` (`fe_slope` with x = `dlead_T`, z = `dincome_T`, groups = state and ratio) and `third_slope_by_ratio`. Predicted > 0.

Test before use: for the acting seat and the same node, `city_up_bytes` must give the same snapshot as the engine-built `city_up`, byte for byte, except the cached action mask. If other bytes differ, look the field up in `../fastcatan/include/state.hpp` (read only) and set it too. `city_down` after `city_up_bytes` must restore every getter that `check_layout` reads.

d. Nothing else changes: `collect`, `pick`, `OFFERS`, `SEARCHES = 8`, `--sims 0 64 256`, the value check, the `sanity` block.

### C3. `robber.py`: new flat script (P2)

`python robber.py CKPT --games N`. Self-play with the agent in all four seats and trading on, in batches of 64 games like `probe.collect`, with `run(..., on_step=grab)`. Rows are appended to `results/robber.jsonl`.

In `grab`, for every active game:

- **Steal.** If the action is a steal, the eligible victims are the legal steal actions in the mask. There are always at least two, because a single victim is robbed automatically (assert it). Record the game, the public leads of the eligible victims (clipped) and the index chosen.
- **Robber move.** If the action moves the robber, take from the mover's observation which seats have a building on each hex (`HEX_NODES` of `alphabeta.py` and the node block `obs[83:515].reshape(54, 4, 2)`), the legal hexes from the mask and the public VP of all seats. If there is a sole leader L and L is not the mover: C = legal hexes with a building of at least one opponent. If the chosen hex is in C, record the game, `hit` (L has a building on the chosen hex) and `expected` (share of C with a building of L).

Public VP from an observation as in `alphabeta.value`: `obs[:68].reshape(4, 17)[:, 0] * 10`, and for the observer itself minus its hidden VP cards `obs[74] * 10`. Check in `fc.action` how steal actions index the victim (absolute or relative seat) and which actions move the robber before using them.

Statistics, with `metrics.choice_logit` and `metrics.boot_test` over games: `victim_slope` (conditional logit of the victim on the victims' leads, predicted > 0, with the number of choice sets) and `tile_share` (observed share, expected share, difference with interval).

### C4. Documentation

Update `CLAUDE.md`: the four changes of section 0, the AZ final model, and the descriptions of `metrics.py`, `probe.py` and `robber.py` in the file table. Point "Final models" to this file.

## 4. Runs

"Row" is the row of thesis Table 4.2. AZ commands that show no `--workers` flag add `--workers 12`, and AZ uses the game counts in brackets. Create `results/final/logs/` before the first run with `--events`.

| Name | Row of Table 4.2 | Command | Games |
| --- | --- | --- | --- |
| `random` | Learner alone against three random agents | `evaluate.py vs $X random --seats 1v3 --games 2400` | 2,400 |
| `ab` | Two seats against two Alpha-Beta agents, K = 8 | `evaluate.py vs $X ab --games 1000 --trades-a off --trades-b off --workers 10` | 1,000 |
| `b2` | Two seats with trading against two without | `evaluate.py vs $X $X --trades-a on --trades-b off --games 10000` | 10,000 [2,400] |
| `b3` | One seat without trading against three with | `evaluate.py vs $X $X --seats 1v3 --trades-a off --trades-b on --games 10000` | 10,000 [2,400] |
| `logs` | Self-play with event logs | `evaluate.py vs $X $X --games 10000 --events results/final/logs/<name>.fcev`, then `metrics.py results/final/logs/<name>.*.fcev --name <name>` | 10,000 [2,400] |
| `rollouts` | Counterfactual rollouts at confirmed trades | `counterfactual.py $X --trades 200 --rollouts 200` | 200 trades, 2 x 200 rollouts |
| `probe` | Probes with edited lead, good against bad offers, search budgets | `probe.py $X --states 1000` | 1,000 states |
| `verdicts` | all primary tests | `metrics.py --verdicts ppo=$PPO dqn=$DQN az=$AZ` | |
| `crossplay` | Cross-play of every pair of learners | `evaluate.py vs $PPO $DQN --games 2400 --events results/final/logs/x_ppo_dqn.fcev`, the same for PPO with AZ and DQN with AZ, then `metrics.py` on each log | 2,400 per pair |
| `b-ab` | Three seats against one Alpha-Beta agent, with and without trading | `evaluate.py vs ab $X --seats 1v3 --trades-a off --trades-b on --games 2000 --workers 10`, and the same with `--trades-b off` | 2,000 per condition |
| `b2-training` | Checkpoints of every final run | the `b2` command with `--games 4000` for every checkpoint in the list below | 4,000 per checkpoint |
| `robber` | part of the event-log row (`beta_v`) | `robber.py $X --games 10000` | 10,000 [2,400] |

`<name>` is `ppo`, `dqn` or `az`.

Notes per run:

- **`random`.** Trading on for all seats. Prerequisite part 1: `a_per_seat >= 0.90`.
- **`ab`.** Prerequisite part 3: lower end of `ci95` above 0.225.
- **`b2`, `b3`.** Also run both with four random agents as the control: `evaluate.py vs random random --trades-a on --trades-b off --games 10000` and `evaluate.py vs random random --seats 1v3 --trades-a off --trades-b on --games 10000`. B2 = `a_per_seat - 0.25` of the `b2` row. B3 = `a_per_seat - 0.25` of the `b3` row, where A is the seat without trading.
- **`logs`.** Gives, per learner in `metrics.jsonl`: `accept_by_lead`, `lead_slope` (H2), `offers_per_turn_by_lead`, `partner_choice_slope` with `choice_sets`, `offer_terms_by_lead`, `trade_terms_by_lead`, `trade_terms_slope` (H3), `cap_share`, and after C1 `split_slope_*`, `stage_slope` (H4) and the two `*_by_stage` tables. The log files can be written before C1 is done. Run `metrics.py` on them again afterwards.
- **`rollouts`.** Gives `trader_gain` (H1 primary), `proposer`, `partner`, `outsiders`, `both_gain`, `partner_advantage` and `advantage_slope`. H1 predicts `proposer` > 0, `partner` > 0, `outsiders` < 0.
- **`probe`.** Run it after C2. Gives `sanity.gap` (prerequisite part 2: interval above zero), `lead_slope` and `lead_slope_by_ratio` (H2 and H3 in the probe), `by_edit`, `value_slope` (must be > 0, otherwise mark that learner's probe as unreliable), and after C2 `by_stage` and the `third_*` keys. For AZ every block exists for 0, 64 and 256 simulations.
- **`crossplay`.** Trading on for all seats. `accept_by_pair` gives the acceptance of each learner toward its own copy and toward the other learner at the same table. Also report `a_per_seat` of each match.
- **`b-ab`.** A is `ab`. B_AB comes from C1 d. H1 predicts B_AB < 0.
- **`b2-training`.** Checkpoints: steps 0, 1e8, 2e8, 5e8, then every 5e8 to the end of `ppo_big_s1` and `dqn_long_s1`. Every kept checkpoint of `az_long2_s1`, with `--workers 10`.
- **`robber`.** Needs C3.

## 5. If a run does not fit the dates

Before an AZ run, time two minutes of it and write the estimated duration into `results/final/STATUS.md`. If a run cannot finish by its date, apply only the reduction listed here and record it in `DEVIATIONS.md`.

| Run | Allowed reduction |
| --- | --- |
| `probe` for AZ | `--sims 0 64` first, 256 in a second pass if time allows |
| `b2-training` for AZ | 1,000 games per checkpoint |
| `b-ab` for AZ | 1,000 games per condition |
| `crossplay` with AZ | 1,200 games per pair |
| `robber` for AZ | 1,200 games |

No P0 run is reduced. If one cannot finish, stop and report.

## 6. Hand back

1. `results/final/RESULTS.md` with these tables, every number with its interval and its n:
   - thesis Table 4.2 filled in, per learner,
   - prerequisite per learner with pass or fail,
   - the verdict table of `metrics.py --verdicts` with raw and Holm-corrected p-values,
   - H5: the signs of the H1 to H3 statistics across the analyzed learners,
   - logs next to probes: `lead_slope` (logs) and `lead_slope` (probe), `split_slope_outsider` and `third_slope`, `stage_slope` and the probe's `by_stage`,
   - the descriptive statistics: B2, B3, B_AB, `cap_share`, `partner_choice_slope`, the robber statistics, cross-play acceptance by pair, the search budgets for AZ.
2. `results/final/DEVIATIONS.md`.
3. The updated `CLAUDE.md` and the new tests.

## 7. Before calling a run done

- The number of games in the `results/*.jsonl` row equals this file, or the difference is in `DEVIATIONS.md`.
- `a_wins + b_wins + truncated` equals the number of games.
- For `b2` and `b3` the random control exists.
- For `probe`, the number of usable states, the count per edit and the value check are in the row.
- For every conditional logit (`partner_choice_slope`, `victim_slope`) the number of choice sets is reported. Below 300 sets, mark it "underpowered".
- `pytest -q test_core.py` passes on the commit that produced the results, and that commit is recorded.
