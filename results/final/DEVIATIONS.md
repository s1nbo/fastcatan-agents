# Deviations from EXPERIMENTS.md

Whatever was run differently from `EXPERIMENTS.md`: what, why, the command used.

1. **AZ root candidates (TOP_K).** `az_long2_s1` trained with TOP_K = 8 (`runs/az_long2_s1/config.json`), but
   `evaluate.py` loads AZ checkpoints with `alphazero.py`'s module default TOP_K = 16 (the checkpoint stores only
   `n_sims`). Every AZ evaluation before 2026-12-10 searched with 16 root candidates, including the AZ final-model
   selection (`results/az_long/select.sh`, started 2026-12-10 02:14). The user decided on 2026-12-10 that the final
   evaluations use 8, as trained; the selection keeps its 16. Consequence: the selection's last match
   (`evaluate.py vs $AZ ab --games 1000 --workers 10`) is not reused as the `ab` run; `ab` is rerun with TOP_K 8.
   Fixed on 2026-12-10 13:41: `AZAgent.load` now takes TOP_K, C_PUCT, C_VISIT and C_SCALE from the run's
   `config.json` (every AZ run so far trained with TOP_K 8, C_PUCT 1.5, C_VISIT 50, C_SCALE 0.1). Every AZ result
   of the final evaluations comes after the fix. `az_big_s1` was training then: its learning curve (`run.sh`: against
   itself 200M steps earlier, the 2 h search winner and `ab:1`) has checkpoint 0 searched with TOP_K 16 and every later
   checkpoint with 8, while az_long2_s1's whole curve used 16.
2. **AZ selection set and workers.** `select.sh` (started before this spec) plays the round robin over five
   checkpoints (300M to 700M), not the last four, and the top three against `ab:1` with `--workers 8` (the boards of
   the PPO and DQN selections), not 10.
3. **A model is trained before the evaluations.** EXPERIMENTS.md says no model is trained. On 2026-12-10 the user
   decided on one more AZ run with another network shape before the evaluations: `az_big_s1` (WIDTH 2048, DEPTH 3,
   the size of the PPO and DQN nets; otherwise the settings of az_long2_s1), started by `results/az_long/start_big.sh`
   once the az_long2_s1 selection ends. The evaluation runs start after it, so the P0 date (13 Dec) moves.
4. **`b2-training` for AZ: 1,000 games per checkpoint, not 4,000.** User decision 2026-12-10, so the run matches
   thesis Table 4.2. Command per kept checkpoint `$CK` of the final AZ run:
   `evaluate.py vs $CK $CK --trades-a on --trades-b off --games 1000 --workers 10`. PPO and DQN keep 4,000.
5. **`counterfactual.py` rollouts (user, 2026-12-10, before any `rollouts` run).** Two flaws the spec froze in:
   after a cancel the proposer could open another offer in the same turn, so the no-trade branch could still hold a
   trade (random agents in 640 rollout games: 120 offers and 21 confirmed trades in that turn), and the two branches
   ran on independent seeds. Now (a) in both branches no seat may add cards to an offer or open one for the rest of that
   turn (the agent-side offer counter is set to its cap; building, bank and port trades go on; later turns trade as usual), so the branches differ in this one
   trade; (b) pair j of a trade plays both branches with the same seeds: the engine's RNG and the uniform behind each
   move the agent samples (`Paired` over `agent.probs`, the agent's own distribution). Test
   `test_rollouts_trade_no_more_that_turn_and_pair_their_seeds`. (c) PPO and DQN: 1,000 trades x 40 rollout pairs
   (`--trades 1000 --rollouts 40`), not 200 x 200: the same 80,000 games per learner. The user asked to consider more
   trades with fewer rollouts each, since the interval is bootstrapped over trades. The choice comes from a design
   pilot that measured only variance components and costs, never an effect, on other boards (seed 50,000+) and other
   rollout seeds (`results/final/counterfactual_pilot.py`, rows in `counterfactual_pilot.jsonl`; 48 trades x 32 pairs
   each). With s2 = variance of one pair's difference in (proposer + partner) / 2 (CRN: 70% of PPO pairs and 76% of DQN
   pairs end the same), sigma_b2 = variance of the true per-trade effects, c_t and c_r = seconds per collected trade
   and per rollout game: PPO s2 0.073, sigma_b2 0.00075; DQN s2 0.060, sigma_b2 0.00090; the best pairs per trade,
   sqrt(s2 c_t / (2 sigma_b2 c_r)), is about 30 for both. Predicted standard error of `trader_gain`: PPO 0.0016
   (200 x 200: 0.0024), DQN 0.0016 (0.0025), for about 15-25% more time (the extra trades must be collected).
   `both_gain` counts trades whose estimated effects are both > 0, so with 40 pairs per trade it carries more noise
   than with 200 (descriptive only). AZ collects its trades with search, which makes a trade far dearer than a
   rollout: its counts follow its two-minute pilot (section 5) by the same rule, at 80,000 rollout games.
   (d) User, 2026-12-10: every interval of `counterfactual.py` (`trader_gain`, `proposer`, `partner`, `outsiders`,
   `partner_advantage`, `advantage_slope`) resamples the self-play games the trades come from, not single trades, since
   more trades per run means more trades from one game. Each trade row carries `game`; the summary has `games`. Test
   `test_counterfactual_intervals_resample_games`.
6. **PPO and DQN run on another machine, on the CPU.** User decision 2026-12-10: the PPO and DQN runs of section 4
   (`run_ppo_dqn.sh`, `run_b2_training.sh`) run on the user's MacBook (macOS, CPU only) while `az_big_s1` trains on
   the workstation, instead of on the workstation after it. Commands, checkpoints, game counts, seeds and workers are
   those of EXPERIMENTS.md. The checkpoints come from the Hugging Face repo `s1nbo/fastcatan-agents` (byte copies of
   `runs/`). Consequence: PPO samples its actions on the CPU from another random stream than on the GPU, so the games
   differ from those a workstation run would play, with the same distribution. DQN (greedy) and the random agents
   can differ only through floating-point ties. Machine and versions: `runlogs/env.txt`.
7. **Changes after the freeze, user-approved as an exception to C1-C4 (2026-12-10, before any final run).**
   (a) Hypothesis numbers follow the thesis: H4 = the stage slope (end of the game), H5 = consistency across learners
   (`metrics.py` labels, `PREDICTED`, `--verdicts` rows, `CLAUDE.md`, `EXPERIMENTS.md`, `README.md`). Statistics
   unchanged. (b) Choice sets are only those whose members differ in (clipped) lead, as the thesis defines them:
   `metrics.py` `choice_sets` / `choice_sets_true` (partner choice) and `robber.py` `choice_sets` (steals; `steals`
   keeps the count of all), and the 300-set "underpowered" mark uses them. Sets with equal leads add nothing to a
   conditional logit, so the estimates are the same; the bootstrap no longer draws games that hold only such sets.
   (c) `probe.jsonl`, `counterfactual.jsonl` and `robber.jsonl` rows record `fastcatan` (the version), as
   `eval.jsonl` does. Tests `test_metrics_choice_sets_are_offers_whose_acceptors_differ_in_lead` and the extended
   robber test.
8. **`az_big_s1` replaced by `az_boot_s1`: a new AZ value target (user, 2026-12-11).** A held-out check showed that the
   AZ value heads memorize their replay games: all ~1300 samples of a game share one board and one result, the replay
   holds only the last ~1500 games, and each sample is trained on ~8 times. Training value loss 0.005, but on 64 new
   games (policy-only self-play) the mean squared error against the result is 0.94-1.08, worse than a constant guess
   (0.75); on 2000 empty boards the trained nets give some seat > 75% to win on 59-72% of boards (az_long2_s1 400M:
   67%). This holds for the final AZ model az_long2_s1 400M too. The user asked for the change ("change it if u think
   the results will be better"). `alphazero.py` got `VALUE_TURNS` (default 0 = the old target, so earlier runs resume
   unchanged; K > 0 = the search's root value K turns later, the result if the game ends first) and test
   `test_az_value_targets_bootstrap_from_the_search_k_turns_later`; evaluation code paths are unchanged. `az_big_s1` was
   stopped at 17.7 h (`results/az_long/az_big_s1.stopped`; checkpoints 0 and 100M kept and evaluated). `az_boot_s1`
   (`results/az_long/boot.json` = big.json + `VALUE_TURNS` 4) started 2026-12-11 02:03: `HOURS=48 setsid nohup bash
   results/ppo_long/run.sh az_boot_s1 results/az_long/boot.json 100000000`; at 16.1 h (18:11) the user extended it to a
   week (restarted the same way with `HOURS=168`, `--resume`), and at 16.3 h (18:25) set `NUM_ENVS` 64 → 128 in
   `runs/az_boot_s1/config.json` and `boot.json` (the user's one-process test: 36% faster). The user wanted it to train
   the whole week (to 18 Dec), past the 16 Dec limit, without a plateau stop. At 16.63 h it was restarted with a faster
   tree search (same decisions on 5895 of 5895 checked searches: a speed change only, no change of method;
   `runs/az_boot_s1/code.2026-12-11_1847.diff`, commit 8a26efe). The plateau rule stopped it at 1300M (2026-12-15 07:48,
   101.7 h), at 1400M (15:33, 109.3 h), at 1500M (23:00, 116.7 h) and at 1600M (12-16 06:22, 123.9 h); each time it was
   resumed at once (`rm az_boot_s1.stopped`, same command), losing at most 7 min of training. The user stopped it after
   1800M (2026-12-16 17:55, 135.4 h, 1801M env steps; "I feel like we dont have a clear improvement against the static
   opponents": against Alpha-Beta K=1 0.036-0.050 and against the 2 h search winner 0.46-0.48 at every checkpoint from
   400M on). Its final model is picked by `results/az_long/select_boot.sh` (user, 2026-12-16): the thesis rule (§3.4.2:
   round robin at 2000 games per pair with trades on, the top 3 by rating against `ab:1` at 4000 games, on overlapping
   intervals the rating decides), but over 600M, 900M, 1200M, 1500M and 1800M, every 300M across the flat stretch, not
   the checkpoints around a peak (there is none). The selection was cut at the pick (user, 2026-12-17, for speed): the
   two matches it was to play next, the pick against `ab` (K=8, 1000 games, `--workers 10`, EXPERIMENTS.md's `ab` run)
   and, descriptive only, against the earlier final AZ model `az_long2_s1` 400M (2000 games, trades on), moved to
   `results/final/run_rerun.sh` (13, 15; the second was skipped there). The AZ evaluation runs start after the selection; the P0 date moves again.
   The pick was 1200M (02:05: against `ab:1` 1200M 0.046 [0.042, 0.051], 900M 0.045 [0.041, 0.050], 1800M 0.037
   [0.033, 0.042]; 900M and 1200M tied, rating 1200M +4.8, 900M -1.3; 1800M had the best rating, +9.7). The user then
   asked for a check of 1200M against 1800M and decided before its result (2026-12-17 ~02:25): the final AZ model is
   the checkpoint that does better in it. The check (`results/az_long/boot_1v3/`, fastCatan 2.2.4): `ab:1` (trades
   off) alone against 3 AZ seats (trades on), `--seats 1v3`, 1000 games, seed 2026; `ab:1` won 602 games against
   1200M (0.602 [0.571, 0.632]) and 610 against 1800M (0.610 [0.579, 0.640]). 1200M stays the final AZ model; the
   intervals overlap almost fully, so the check does not separate the two.
   (Written in the workstation checkout as item 6; it is 8 here because 6 and 7 were taken on this branch. The code
   (`alphazero.py` `VALUE_TURNS`, its test) joined this branch on 2026-12-11 with the merge of the workstation's work.)
9. **Exploratory tests for Chapter 5 (user, 2026-12-11, after the PPO and DQN results were seen).** The user asked for
   tests that explain why PPO and DQN differ, for the discussion in Chapter 5. New flat script `explain.py` and
   `results/final/run_explain.sh`. Rows go only to `results/explain.jsonl`: no primary file, statistic or test changes,
   and none of these tests enters the Holm family. They are reported as exploratory, chosen after the primary results.
   Tests: `margins` (decision margins at every real answer), `probe` (probe.py's states read as margins, plus a stage
   edit: every seat gets or loses a city), `greedy` (PPO playing its argmax), `profile` (strategy, trades on and off),
   `dynamics` and `margins` on 8 earlier checkpoints per run, `crossplay` (PPO vs DQN without player trades, and trade
   directions in the crossplay logs), `logfit` (the existing 10,000-game logs). Tests
   `test_explain_stage_edit_raises_the_stage_and_moves_no_lead` and
   `test_an_accept_the_responder_cannot_pay_is_logged_as_a_decline`.
   Found while writing them, and it changes how the primary acceptance statistics are read, not how they were
   computed: fastCatan offers `TRADE_ACCEPT` to every responder, also one that lacks the cards asked for, and turns
   such an accept into a decline (logged as `TRADE_DECLINE`). So `metrics.py`'s answers include offers the responder
   could not take (in a 64-game check about 67% of PPO's answers and 50% of DQN's). `accept_rate`, `accept_by_lead`,
   `lead_slope`, `split_slope_*` and `stage_slope` count accepted trades per answer: willingness and the ability to
   pay together. The logs hold each seat's hand size but not its cards, so they cannot separate the two. `probe.py` is
   not affected (its responder always holds the cards). `explain.py margins` reports willingness on the payable
   answers only. The thesis should define acceptance this way (accepted per answer, payable or not).
   (Written as item 8 in commit `5e5e065`, the commit `run_explain.sh` ran on; renumbered to 9 when this branch
   was merged with `9ffbf78`, whose item 8 above came first.)
   Added later the same night (user asked for the Chapter 5 text): `explain.py probesplit`, probe.py's own lead probe with
   the slope split by edit (city edits move the proposer's points and production together, the Largest Army edit only its
   points). Its two rows (PPO, DQN, 1,000 states each) were run in Claude's cloud workspace (Linux, CPU, torch 2.5.1,
   `host` = "vm" in the rows), not on the MacBook, because the MacBook's agent was not running. A copy is in
   `results/final/explain_runlogs/probesplit_rows_vm.jsonl`. `run_explain.sh` now holds the jobs `probesplit_ppo` and
   `probesplit_dqn`, so a MacBook rerun adds rows from that machine. PPO samples its self-play with another random stream
   there, so its states differ (604 usable here, 568 in probe.py's MacBook run). The pooled slopes match probe.py's
   (PPO -1.58 vs -1.66 points per point of lead, DQN +0.42 vs +0.49).
10. **Robustness checks after external feedback on Chapter 5 (user, 2026-12-11).** Exploratory, rows only to
   `results/explain.jsonl`, run with `results/final/run_robust.sh` (no training). The primary tests stay exactly as
   EXPERIMENTS.md defines them (hard rule 2): the checks are reported next to them, not in their place, and not in the
   Holm family. (a) `explain.py payable`: H2 and H4 recomputed on the answers the responder could pay, with the hand as
   covariate, next to `metrics.summarize`'s all-answers statistics on the same games (DEVIATIONS 9: an accept the
   responder cannot pay is logged as a decline). (b) Checkpoint robustness in place of more seeds: `payable` (2,000
   games; the final models 4,000) and `tradeeffect` (counterfactual.py's single-trade effect, 300 trades x 40 pairs)
   on PPO 4.0-6.5e9 and the DQN plateau 15.0-20.0e9. (c) `threat2x2`: cities for the stronger outsider T, the
   responder R, both or neither, to tell a common rival from the responder's own deficit. (d) `robberfit`: robber
   placement against the leader with the production a hex blocks as covariate, and the hit rate of a robber that always
   blocks the most production (the uniform null of robber.py ignores that leaders hold the productive hexes).
   (e) `probesplit` rerun on the MacBook (its first two rows came from another computer, DEVIATIONS 9). (f) Verdicts:
   `metrics.py --verdicts` for PPO and DQN alone, Holm over their 8 primary tests, before the MCTS agent; rerun with
   all learners if the MCTS agent is analyzed.
11. **Second external feedback on Chapter 5 (user, 2026-12-11).** Exploratory, rows only to `results/explain.jsonl`,
   jobs added to `results/final/run_robust.sh`. (a) `explain.py probesplit` now replays probe.py's loop exactly
   (third-player edits included, for the module RNG), so its rows are probe.py's rows and only the split by edit is
   new; rows carry `exact: true`. Checked on DQN (deterministic) in Claude's cloud workspace: 592 states, the same edit
   counts and the same pooled slope as probe.py's MacBook row. The earlier rows (DEVIATIONS 9, 10 e) drew other
   proposer/responder pairs from the same collected states. (b) `explain.py h4logs` (the existing 10,000-game logs,
   all answers) and `h4payable` (4,000 new games, payable answers): the test of Chapter 5's reading of H4, acceptance
   ~ lead + terms + stage + deficit + stage x deficit (+ hand), deficit = minus the responder's own lead, predicted
   stage x deficit > 0, plus acceptance by stage group x own-lead group.

12. **Acceptance counts only the answers the responder could pay (user, 2026-12-17, after the PPO and DQN results
   were seen, before any game of the rerun, 13).** The thesis contradicted itself: §2.7.4 says a responder can accept
   only if it holds the cards asked for, §5.3.1 that it can accept anyway (fastCatan offers TRADE_ACCEPT to every
   responder and turns an accept it cannot pay into a decline, DEVIATIONS 9). Such an answer is no decision, and in
   50-67% of the logged answers it was one of these no-op choices. That is also a rival explanation for DQN's
   reluctance to accept, which §5.10 attributes to the action gap. Changes (commit `98d7136`): in evaluation runs the
   agent-side trade rules let a responder accept only an offer whose cards it holds (`common.TradeRules.apply` with
   `obs`; `can_pay` reads the own hand and the offer from the observation, checked against the engine on 15,089 of
   15,089 answers), so an unpayable answer is a forced decline, written to the trade logs as `common.UNPAYABLE`
   (headers carry `meta.unpayable`). An unpayable accept and a decline leave the same state byte for byte (11,210 of
   11,210), so no game changes: with and without the rule, random agents played 64 of 64 and DQN 128 of 128 identical
   games. `metrics.py` computes every answer statistic (acceptance, `lead_slope` H2, `split_slope_*`, `stage_slope` H4,
   partner choice, reciprocity, by pair) on the payable answers; `answers` and `payable_share` say so, and
   `all_answers` repeats acceptance, H2, the split and H4 with every answer (the earlier definition). This changes the
   definition of two primary statistics (H2, H4) after their results on all answers were seen (hard rule 2); both
   definitions are reported, and the robustness run of DEVIATIONS 10 had already shown the payable versions. The
   trainers call `apply()` without `obs`: the final models were trained with fastCatan's rule, where an unpayable
   accept is a no-op, and they were not retrained. So the rival explanation of how DQN's reluctance arose in training
   still stands; only the measurement no longer counts no-op answers. `explain.py` reads its margins with accept
   allowed (the network's preference also where it is masked) and finds every answer by the always-legal decline.
   Test `test_an_offer_the_responder_cannot_pay_is_a_forced_decline_logged_as_unpayable` (replaces the test of 9).
   Since fastCatan 2.2.4 (16) the engine masks that accept itself; `TradeRules` then finds the unpayable answers by
   the legal decline (commit after `68a4ad4`), so the marks and the statistics are the same under both versions.
13. **Every final evaluation again, on the workstation, from one commit (user, 2026-12-17).** All runs of section 4 for
   PPO, DQN and the final AZ model, the random controls, and the exploratory runs of DEVIATIONS 9-11 (for AZ a subset,
   listed in 18), with `results/final/run_rerun.sh` (console logs `results/final/runlogs_ws/`, the commit in
   `runlogs_ws/commit.txt`). The thesis reports these rows, whatever they show. They replace the MacBook rows of PPO and
   DQN (DEVIATIONS 6, CPU) and the reused `ab` rows of 2026-11-30 and 2026-12-07, which stay in the files and are
   superseded; section 0's reuse rule is not applied. Reasons: one machine and one commit for all three learners, and
   12 changes what the logs count. Commands, game counts, seeds and workers are those of EXPERIMENTS.md (AZ: the
   bracketed counts, `--workers 12`, 10 where 12 does not divide; PPO and DQN keep 10,000 games for `logs` and
   `robber`, as in 6). Rows of the rerun are those dated from its start (STATUS.md) on.
14. **Rollout sensitivity: offers after the cancel (user, 2026-12-17).** In `rollouts` no seat may open an offer for the
   rest of the trade's turn (5a), so after the cancel the proposer cannot make another trade instead, and its measured
   gain is an upper bound; DQN uses all three offers in 46% of its turns with an offer. `counterfactual.py
   --offers-after free` plays the rest of that turn under the normal rules in both branches: every seat keeps the offers
   and cards it had used that turn (taken at the moment the trade was collected), so a proposer with offers left may
   go on offering, and one that used all three cannot. Same trades, counts and seeds as the primary run
   (`rollouts_free_<x>` in run_rerun.sh). Every trade row now records `offers_used` and `extra` (confirmed trades in the
   rest of that turn, mean over the copies with and without the trade); the summary has `offers_left` and
   `substitution` (extra trades without minus with it). Rows carry `offers_after` ("blocked" or "free"); the H1 verdict
   uses the blocked rows, as defined. Descriptive, outside the Holm family. `explain.py tradeeffect` takes the same flag
   and now rolls AZ out with its network, as `counterfactual.py` does (before, it would have searched every move).
   Commit `a911362`, test `test_rollouts_trade_no_more_that_turn_and_pair_their_seeds` (extended).
15. **Extra matches (user, 2026-12-17).** `abtrade`: two seats of each learner against two Alpha-Beta agents (K = 8),
   the learners trading with each other (`evaluate.py vs $X ab --trades-a on --trades-b off --games 1000 --workers
   10`); before only for PPO (2026-12-03, thesis §5.2.1). `vs_old_az`: the AZ pick against az_long2_s1 400M, 2,000
   games, trades on (dropped from `select_boot.sh`, which now ends at the pick). Both descriptive. The AZ `ab` run is
   part of the rerun, since the selection no longer plays it. `vs_old_az` was then skipped, before it started (user,
   2026-12-17 ~11:15: PPO and DQN have no such match): `runlogs_ws/vs_old_az.done` only says so, and no row exists.
16. **fastCatan 2.2.4 for the final evaluations (user, 2026-12-17, 02:30, half an hour into the rerun).** 2.2.4
   (fastCatan commit `b8ed720`, built from source into the workstation's Python; not yet on PyPI) masks TRADE_ACCEPT
   for a responder who cannot pay, which 2.2.3 turned into a decline; nothing else changes (observations, snapshot
   layout, events, determinize). Every model trained on 2.2.3, and the az_boot_s1 selection (1200M) ran on 2.2.3.
   With the agent-side rule of 12, random agents (64 of 64), DQN (128 of 128) and PPO (128 of 128) play the same
   games under both versions, with the same trade-log rows (checked before and after the install; 2.2.4 adds marks
   only for unpayable answers of trade-off seats, which metrics leaves out anyway). Alpha-Beta never trades. AZ's
   own answers at the root are the same, but inside its search tree a responder who cannot pay no longer has an
   accept child (2.2.3: a child with the same outcome as the decline), so AZ's searches, and with them its games,
   can differ slightly from 2.2.3. The rerun (13) was stopped after 30 min and restarted on 2.2.4; its 2.2.3 start
   (02:07-02:37) wrote three `eval.jsonl` rows (PPO `b2`, `b3` and the `logs` match, `"fastcatan": "2.2.3"`), which
   stay in the file and are superseded; its console logs are in `results/final/runlogs_ws_aborted_223/`. The rows of
   the rerun are those with `"fastcatan": "2.2.4"` (eval, probe, counterfactual, robber) or dated after its restart.
17. **Verdicts over the analyzed learners only (2026-12-17, after the rerun).** `run_rerun.sh` ran `metrics.py
   --verdicts` over all three learners without checking the prerequisites first. AZ 1200M wins 0.883 [0.869, 0.895]
   alone against three random agents, below the 0.90 of EXPERIMENTS.md section 2, so it is not analyzed: the Holm
   family holds the 8 primary tests of PPO and DQN (as DEVIATIONS 10f planned for this case), from a second verdict run
   (`results/final/runlogs_ws/verdicts_analyzed.log`, the last row of `results/verdicts.jsonl`). The verdicts and
   estimates of PPO and DQN are the same in both runs; only their Holm p-values differ. AZ's statistics are reported
   descriptively, with raw p-values from the three-learner row. `results/final/RESULTS.md` is written by
   `results/final/results_md.py` from the rows the rerun appended after its code commit `89ab7c9`.
18. **Strategy profile of AZ (user, 2026-12-17, after the results were known).** For the economies figure of Chapter 5
   the user asked for `explain.py profile` of the final AZ model (1200M), trades on and off, 2,000 games each: the
   calls, boards and seeds of the rerun's PPO and DQN profile rows, searched with the run's settings (64 simulations,
   TOP_K 8; forced moves are not searched, as in every AZ evaluation). Exploratory: rows only to
   `results/explain.jsonl`, no verdict changes, and AZ is not analyzed (17). Run by `results/final/run_profile_az.sh`
   (the job runner of `run_rerun.sh`; logs `results/final/runlogs_ws/ex_profile_az_*.log`) on the workstation, code
   `53e336d`, fastCatan 2.2.4, 2026-12-17 23:04 to 2026-12-18 00:52, 0 of 4,000 games truncated; no .py file changed
   (the "2 changed tracked files" in `env.txt` are the run's own `console.log` and `env.txt`). AZ's exploratory jobs
   in 13 were the trade effect and self-play logs at the kept checkpoints 300M before and after 1200M, `h4logs` and
   `logfit`. `margins`, `probe`, `threat2x2` (they read PPO's logits or DQN's Q values), `greedy` (PPO only) and the
   PPO-DQN `crossplay` cannot run on AZ; `profile`, `robberfit`, `dynamics`, `payable` and `h4payable` would have run
   unchanged but were not scheduled (13 said "those that need no new code"), and of these only `profile` has run.
