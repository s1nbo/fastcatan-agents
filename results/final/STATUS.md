# Status of the final evaluations

Spec: `EXPERIMENTS.md` (repo root, 2026-12-10). It replaces `PLAN.md`. Deviations: `DEVIATIONS.md` (this folder).

## Code changes

| Change | Status |
| --- | --- |
| C1 `metrics.py`: `gap_p`, `gap_o`, `stage`; `split_slope_*`, `stage_slope` (H4), `*_per_turn_by_stage`; H4 in `--verdicts`, `--control` removed; B3 and B_AB descriptive | done 2026-12-10, test `test_metrics_stage_and_common_threat_slopes` |
| C2 `probe.py`: army swap never touches R; `stage`, `by_stage`; third-player probe (`city_up_bytes`, `third_*`) | done 2026-12-10, tests `test_probe_lead_edits_...` (updated) and `test_probe_city_up_bytes_is_the_engine_city` |
| C3 `robber.py` | done 2026-12-10 (user: "do the p2 code now as well"), test `test_robber_reads_the_observation_and_finds_no_bias_in_a_uniform_choice`; `--workers` added for AZ (section 4: AZ commands add `--workers 12`) |
| C4 `CLAUDE.md` | done (the az_long2_s1 pick entered by the selection's session; the final AZ model after az_boot_s1, DEVIATIONS 8) |
| `counterfactual.py` rollouts (user, 2026-12-10): no offer in either branch for the rest of the trade's turn, the same seeds in both branches of a pair (common random numbers), several trades per batch; PPO and DQN 1,000 trades x 40 pairs; intervals resample games (DEVIATIONS 5) | done 2026-12-10, tests `test_rollouts_trade_no_more_that_turn_and_pair_their_seeds`, `test_counterfactual_intervals_resample_games` |
| AZ search settings: `AZAgent.load` (alphazero.py) sets TOP_K, C_PUCT, C_VISIT, C_SCALE from the checkpoint's run `config.json`, so `evaluate.py`, `probe.py`, `counterfactual.py` and `robber.py` all search with TOP_K 8 | done 2026-12-10 13:41 (user asked to do it now), test `test_az_checkpoints_search_with_their_runs_settings` |
| After the freeze (user-approved, DEVIATIONS 7): H4 = stage slope, H5 = consistency, as in the thesis; choice sets only where the leads differ (`metrics.py`, `robber.py`); `fastcatan` version in probe, counterfactual and robber rows | done 2026-12-10, test `test_metrics_choice_sets_are_offers_whose_acceptors_differ_in_lead`, robber test extended; pytest 22 of 23 on the workstation (`test_ppo_resume_after_a_crash` fails under az_big_s1's load as before), 23 of 23 on the MacBook's clean clone of aff8090, the commit of its PPO and DQN results (`runlogs/pytest.log`) |

`pytest -q test_core.py` on 2026-12-10 04:10: 17 of 18 pass. `test_ppo_resume_after_a_crash` failed on
`state["snapshots"] > 0`: no game finished in its 0.006 h budget while the AZ selection held ~20 cores
(`total_games 0`). Rerun when the machine is idle; it must pass on the commit that produces the results.
2026-12-10 ~18:30, after the `counterfactual.py` change: 20 of 21 pass, and the same test fails the same way
(`snapshots` 0) while az_big_s1 and its progress match hold the machine. ~19:00, after the game bootstrap
(DEVIATIONS 5d): 21 of 22 pass, the same test failing the same way.

## Runs

`$PPO` = `runs/ppo_big_s1/ckpt_006000000000.pt`, `$DQN` = `runs/dqn_long_s1/ckpt_019000000000.pt`, `$AZ` = pending.

| Run | PPO | DQN | AZ |
| --- | --- | --- | --- |
| `random` (1v3, 2,400) | done 2026-12-10 (MacBook): 1.000 [0.998, 1.000] | done: 0.999 [0.997, 1.000] | after az_boot_s1 and the AZ pick |
| `ab` (2v2, 1,000, K = 8, `--workers 10`) | **reuse** eval.jsonl 2026-11-30 16:25: 0.1455 | **reuse** eval.jsonl 2026-12-07 15:51: 0.313 | rerun after the AZ pick (the selection's own `ab` row searches with TOP_K 16) |
| `b2` (10,000 [2,400]) + random control | done: 0.332 [0.327, 0.336] | done: 0.264 [0.259, 0.269] | after az_boot_s1 and the AZ pick |
| `b3` (10,000 [2,400]) + random control | done: 0.107 [0.101, 0.113] | done: 0.224 [0.216, 0.232] | after az_boot_s1 and the AZ pick |
| `logs` (10,000 [2,400]) + `metrics.py` | done (`metrics.jsonl` `ppo`) | done (`metrics.jsonl` `dqn`) | after az_boot_s1 and the AZ pick |
| `rollouts` (PPO, DQN 1,000 trades x 2 x 40; AZ from its pilot, DEVIATIONS 5) | done: `trader_gain` 0.0111 [0.0083, 0.0139] | done: 0.0158 [0.0126, 0.0194] | after az_boot_s1 and the AZ pick |
| `probe` (1,000 states) | done: 568 usable states, `sanity.gap` 0.255 [0.228, 0.282] | done: 592 usable states, 0.184 [0.152, 0.216] | after az_boot_s1 and the AZ pick |
| `verdicts` | after AZ (one Holm family over all learners) | | |
| `crossplay` (P1, 2,400 per pair) | PPO-DQN done: PPO 0.132 [0.123, 0.141] (`metrics.jsonl` `x_ppo_dqn`) | | PPO-AZ, DQN-AZ |
| `b-ab` (P1, 2,000 per condition) | done: AB 0.219 [0.201, 0.238] (on), 0.464 [0.442, 0.485] (off) | done: 0.168 [0.152, 0.185] (on), 0.210 [0.193, 0.229] (off) | after az_boot_s1 and the AZ pick |
| `b2-training` (P2; per checkpoint: PPO, DQN 4,000; AZ 1,000, `--workers 10`, DEVIATIONS 4) | done: 17 checkpoints | done: 43 checkpoints (step 0: 1,569 of 4,000 truncated; step 1e8: 12) | |
| `robber` (P2, 10,000 [2,400]) | done: 58,091 choice sets | done: 45,039 choice sets | |

Thesis Table 4.2 (user, 2026-12-10): it said 2,400 games for the event logs and the robber moves of PPO and DQN.
The runs keep EXPERIMENTS.md's 10,000, and the user changes those two cells to 10,000. AZ stays at 2,400.

Random controls: `evaluate.py vs random random --trades-a on --trades-b off --games 10000` and
`evaluate.py vs random random --seats 1v3 --trades-a off --trades-b on --games 10000`.

## AZ selection (done 2026-12-10 08:13)

`az_long2_s1` pick: `runs/az_long2_s1/ckpt_000400000000.pt` (`results/az_long/final.md`, not `results/az_long2/final.md`
as section 1 says). Searched with TOP_K 16 throughout; its `ab` (K = 8) row, 0.011 [0.008, 0.017], is not the `ab` run.

## AZ selection of az_boot_s1 (running since 2026-12-16 17:56)

`results/az_long/select_boot.sh` (DEVIATIONS 8): 600M, 900M, 1200M, 1500M, 1800M; round robin 2000 games per pair,
top 3 vs `ab:1` 4000 games, the pick vs `ab` (K = 8) and vs az_long2_s1 400M. Log `results/az_long/select_boot.log`,
`crossplay_boot.log`, ratings `elo_boot.json`. `$AZ` = its pick.

## How the runs are started

**2026-12-10, user: one more AZ try first ("we are doing one more try with az with a different network
architecture. after that we can run our experiments").** `results/az_long/start_big.sh` waits for the selection
(`results/az_long/select.sh`) to exit, then trains `az_big_s1` (2048 x 3, otherwise az_long2_s1's settings,
`results/az_long/big.json`) with `results/ppo_long/run.sh` (stop rule, at most 168 h). No AZ run of this file starts
before that training ends. The AZ final model is then picked (az_long2_s1 or az_big_s1: user decision).

**2026-12-11: `az_big_s1` stopped at 17.7 h, replaced by `az_boot_s1` (DEVIATIONS 8).** The AZ value heads memorized
their replay games; `az_boot_s1` (`results/az_long/boot.json` = big.json + `VALUE_TURNS` 4) trains on the workstation
since 2026-12-11 02:03 for at most 48 h (until about 13 Dec 02:00). The AZ runs of this file start after it and its
selection; which AZ model is final is decided then. The `VALUE_TURNS` code is in the workstation checkout and joins
this branch with the sync after that run.

**2026-12-16: `az_boot_s1` stopped by hand after 1800M (user; 135.4 h, DEVIATIONS 8).** Extended to a week at 16.1 h,
it ran past the plateau rule four times (user) and was flat against the static opponents from 400M on. Its results
through 1800M joined this branch on 2026-12-17 (`results/az_long/`, `results/eval.jsonl`). The AZ runs start after
its selection (above). `results/final/run_az.sh` lists them with the AZ counts (`AZ=`, `CF_TRADES=`, `CF_PAIRS=`).

**2026-12-10, user: the PPO and DQN runs go on the MacBook now, while az_big_s1 trains on the workstation.** From a
clean clone, so the commit that produced the results is recorded and pushed (`runlogs/env.txt`, `commit.txt`):

```bash
git clone https://github.com/s1nbo/fastcatan-agents.git && cd fastcatan-agents
uv venv --python 3.12 && uv pip install -r requirements.txt
.venv/bin/hf download s1nbo/fastcatan-agents --local-dir runs \
  --include "ppo_big_s1/ckpt_0??[05]00000000.pt" --include "ppo_big_s1/ckpt_000[12]00000000.pt" \
  --include "dqn_long_s1/ckpt_0??[05]00000000.pt" --include "dqn_long_s1/ckpt_000[12]00000000.pt" \
  --include "ppo_big_s1/*.json*" --include "dqn_long_s1/*.json*"      # 60 checkpoints, 3.3 GB
caffeinate -i bash results/final/run_ppo_dqn.sh       # pytest, then P0 + P1 (19 jobs); rerun after a crash
caffeinate -i bash results/final/run_b2_training.sh   # P2, only once P0 and P1 are complete
git add results && git commit -m "PPO and DQN final evaluations (MacBook)" && git push
```

The pushed rows merge with the workstation's AZ rows (`.gitattributes`: `results/*.jsonl merge=union`). The trade logs
(`results/final/logs/*.fcev`, several GB) are not in git: keep them on the MacBook, `metrics.py` has already read them
into `results/metrics.jsonl`. The MacBook runs on the CPU: PPO samples its actions from another random stream than on
the workstation's GPU, so the games are not the same as a GPU run's, only equally distributed (DEVIATIONS 6).

1. The selection of az_long2_s1 runs to its end unchanged (its last match, the pick against `ab` K = 8 with
   TOP_K 16, is not used as the `ab` run; DEVIATIONS 1).
2. The TOP_K fix is in (`AZAgent.load`, 2026-12-10 13:41, while az_big_s1 trained). `pytest -q test_core.py`: 20 passed.
   The `counterfactual.py` fix (DEVIATIONS 5) is in; 22 tests, run them again on an idle machine before step 3.
3. `results/final/run_ppo_dqn.sh`: `pytest -q test_core.py`, then every PPO and DQN run of section 4 plus the random
   controls, P0 first, then P1 (`crossplay` PPO-DQN), JOBS at once (default: number of cores), then the four `b-ab`
   jobs one after the other (each splits over 10 processes). It records the machine and versions (`runlogs/env.txt`),
   the code it ran on (`runlogs/commit.txt` = HEAD, `runlogs/code.diff` = uncommitted changes) and one console log
   per job (`runlogs/<job>.log`, `<job>.done` once finished; a rerun skips finished jobs). Linux and macOS.
4. P2 `b2-training`: `results/final/run_b2_training.sh` (PPO 17 and DQN 43 checkpoints, 4,000 games each; with
   `AZRUN=<final AZ run>` every kept AZ checkpoint, 1,000 games, `--workers 10`; refuses AZ without the TOP_K fix).
   `robber`: `robber.py $X --games 10000` (AZ: `--games 2400 --workers 12`).
5. AZ: a two-minute pilot of each run, the estimates below, then the runs with `--workers 12` (10 where 12 does
   not divide), the bracketed game counts.

## PPO and DQN runs on the MacBook (done 2026-12-10 19:30 to 23:02)

Every PPO and DQN run of section 4 (P0, P1, P2) and the two random controls, from a clean clone of `thesis-release` at
`aff8090` (0 changed tracked files; `runlogs/env.txt`, `runlogs/commit.txt`). MacBook Pro, Apple M5 (10 cores, CPU
only), Python 3.12.13, torch 2.5.1, numpy 1.26.4, fastcatan 2.2.3 (PyPI wheel), checkpoints from Hugging Face
`s1nbo/fastcatan-agents`. `pytest -q test_core.py` on the idle machine: 23 of 23 passed (`runlogs/pytest.log`).

- `run_ppo_dqn.sh` (JOBS 10): 17 jobs, all done, none failed (19:30 to 21:15).
- Then, as one wrapper once every job of it was done: `JOBS=8 run_b2_training.sh` (60 checkpoints, all done) and
  alongside it `robber.py $PPO --games 10000` and `robber.py $DQN --games 10000` (`runlogs/robber_*.log`), 21:15 to 23:02.
- Every `eval.jsonl` row of these runs (75) has `a_wins + b_wins + truncated` = its games. Games per row: 2,400 (`random`,
  `crossplay`), 10,000 (`b2`, `b3`, `logs`, controls), 2,000 (`b-ab`), 4,000 (`b2-training`). Truncated games only in
  `b2-training` of DQN at step 0 (1,569) and 1e8 (12).
- The trade logs (`results/final/logs/*.fcev`, 2.1 GB) stay on the MacBook.

## AZ pilots (section 5: two minutes of each AZ run, estimated duration)

(none yet)

## Exploratory tests for Chapter 5 (explain.py, DEVIATIONS 9)

User, 2026-12-11: tests that explain why PPO and DQN differ. Commit `explain.py`, `test_core.py` and
`results/final/run_explain.sh` first, then on the MacBook: `caffeinate -i bash results/final/run_explain.sh` (44 jobs,
pytest first; console logs in `results/final/explain_runlogs/`; rows in `results/explain.jsonl`; trade logs of `greedy`
and `dynamics` in `results/final/logs/explain/`, not in git). Status: done 2026-12-11, commit `2aec05b` (code `5e5e065`, pytest 25 of 25, 44 of 44 jobs).

## Robustness checks after external feedback (DEVIATIONS 10)

User, 2026-12-11. Commit first, then `caffeinate -i bash results/final/run_robust.sh` (40 jobs, pytest first; logs in
`results/final/explain_runlogs/`; rows in `results/explain.jsonl`), then
`.venv/bin/python metrics.py --verdicts ppo=runs/ppo_big_s1/ckpt_006000000000.pt dqn=runs/dqn_long_s1/ckpt_019000000000.pt`.
Status: done 2026-12-11, commit `44a0ae6` (code `53b2d9e`, pytest 25 of 25, 40 of 40 jobs).

## Second feedback (DEVIATIONS 11)

User, 2026-12-11. Commit `explain.py` and `results/final/run_robust.sh`, then `caffeinate -i bash
results/final/run_robust.sh` (6 new jobs; finished jobs are skipped). Status: done 2026-12-11, commit `487aab9` (code `287972a`, pytest 26 of 26, 6 of 6 jobs).


## Full rerun on the workstation (DEVIATIONS 12-15)

User, 2026-12-17: every evaluation of all three learners again, here, from one commit, after the AZ pick
(`results/az_long/select_boot.sh`). These rows replace every earlier final-evaluation row (MacBook PPO and DQN, the
reused `ab` rows), whatever they show; the thesis numbers come from them. Before the first game:

- `98d7136`: a responder may accept only an offer it can pay; answer statistics count only payable answers (12).
- `a911362`: rollout sensitivity `--offers-after free` (14); `results/final/run_rerun.sh` (216 jobs: section 4 for
  PPO, DQN, AZ with the random controls, `abtrade` for all three (15), `vs_old_az`, the AZ rollout pilot, the
  exploratory jobs of run_explain.sh and run_robust.sh for PPO and DQN, for AZ the trade effect and logs at the kept
  checkpoints 300M before and after the pick and h4logs / logfit on its logs; then the verdicts).
- The worktree runs it with `runs/` linked to the main checkout's (`/runs` in `.git/info/exclude`):
  `AZ=<pick> nohup bash results/final/run_rerun.sh > results/final/runlogs_ws/console.log 2>&1 &` (pytest first).
  Trade logs in `results/final/logs/` (not in git).

- AZ pick (select_boot.sh, 2026-12-17 02:05): `runs/az_boot_s1/ckpt_001200000000.pt`.
- Started 02:07:40 on fastCatan 2.2.3 (commit `68a4ad4`, pytest 26 of 26), stopped 02:37 when the user asked for
  fastCatan 2.2.4 (DEVIATIONS 16): 3 rows superseded, logs in `runlogs_ws_aborted_223/`.
- fastCatan 2.2.4 installed 02:45 (source build of `b8ed720`), `dc8b071`: pytest 26 of 26, identical games and logs.

- AZ check (user: the final AZ is the one that does better): `ab:1` alone vs 3 AZ, trades on, 1000 games: 602 wins
  against 1200M, 610 against 1800M; 1200M stays (DEVIATIONS 8).
- Restarted 2026-12-17 03:21:56 on 2.2.4, code `89ab7c9` (pytest 26 of 26), fastCatan `b8ed720`; `vs_old_az` skipped
  (user, DEVIATIONS 15). Ended 20:35:57: 216 of 216 jobs, 0 failed; rows and logs in `b449b76`.
- AZ fails prerequisite 1 (random 0.883 < 0.90): verdicts over PPO and DQN only (DEVIATIONS 17).

Status: done. Results: `results/final/RESULTS.md` (`python3 results/final/results_md.py`).

## AZ strategy profile (DEVIATIONS 18)

User, 2026-12-17: `explain.py profile` of the final AZ model for the economies figure of Chapter 5, as for PPO and DQN.
Timed first (one 64-game batch: 200 s trades on, 43 s off, so about 2 h for both). `results/final/run_profile_az.sh`
(commit `53e336d`, fastCatan 2.2.4), started 2026-12-17 23:04; trades off done 23:27, trades on 2026-12-18 00:52.
2 rows in `results/explain.jsonl` (`profile`, trades true and false, 2,000 games each, 0 truncated).

Status: done.
