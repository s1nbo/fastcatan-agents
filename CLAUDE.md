# fastcatan-agents

Scripts for an MSc thesis (TU Berlin, DAI-Labor) on multi-agent RL in 4-player Catan with
player-to-player trading. The simulator is the separate `fastCatan` repo at `../fastcatan`.

**Research question:** when does trading benefit competing agents, and how does
competitive threat change their willingness and terms of cooperation? The four parts are
benefit, willingness (is the leader frozen out?), terms (does the leader pay worse
rates?), and consistency across learners (H5). H4: acceptance falls as the game nears its end.
Hypothesis numbers follow the thesis (MASTER-9, 2026-12-10).

## Rules

- **Keep it simple.** Flat scripts plus `common.py` and `league.py`. No package, framework or
  SLURM scripts. Settings are constants at the top of each file. Trainers take only
  `--name --seed --hours --no-trades --config --resume` (`--config` = JSON overrides of the
  constants, e.g. from `hpsearch.py`). Ask before adding structure.
- **Clean slate.** Don't copy code or results from earlier experiments. Catanatron is
  GPL-3.0: use only its ideas and numbers, never its code.
- **Leave fastCatan alone.** Never modify it from here. Missing features go under "Requests
  for fastCatan" below.
- **Stack.** No RLlib, JAX/JaxMARL, MuZero or Gym wrappers. Drive `fastcatan.BatchedEnv`
  directly with NumPy and torch.
- **Reward.** +1 for the winner, -1 for the others, 0 for everyone when a game hits the
  turn limit. No reward shaping (the thesis argues against it). `ppo.py`'s `VP_REWARD` (own final
  VP / 10) belonged to a reward-control run that was cancelled on 2026-12-10; it stays at 0, unused.
- **Trade rules** (`common.TradeRules`) apply to every agent, in training and evaluation.
  - Trading is on or off per seat. A trade-off seat never builds or opens an offer, and it
    declines every offer it gets.
  - Per seat per turn, counted on the agent side: at most 10 trade-building actions and 3
    offers.
  - Bank and port trades are always allowed.
  - Evaluation only (`apply(..., obs)`, since 2026-12-17): a responder may accept only an offer whose cards it holds.
    fastCatan 2.2.3 offers the accept anyway and turns it into a decline (same state; 2.2.4 masks it), so no game changes; such answers are
    logged as `common.UNPAYABLE`, and metrics count only payable answers (`results/final/DEVIATIONS.md` 12). The
    trainers don't pass `obs`, as the final models were trained.
- **Budget.** Training runs are compared at equal wall-clock hours (`--hours`).
  `metrics.jsonl` logs `env_steps`, `hours` and, for AZ, `sim_steps`.
- **Matches.** A plays seats 0 and 2, B plays seats 1 and 3, then the seats are swapped on
  the same boards. Report the per-seat win rate with a Wilson 95% CI against 25%. For
  strength (E0/E6), use `--seats 1v3`: A alone against 3 B, in each seat in turn.
- **Benefit** is measured in mixed games: trade-on seats against trade-off seats.
- **Alpha-Beta benchmark.**
  - 2v2, player trades off for all seats, 1000 games, K = 8 (`--seats 1v3` is for the match
    against random only).
  - AB is PIMC: K = 8 determinizations per move (also report K = 1). It never searches
    the true state.
- **AlphaZero search** is ISMCTS. It re-determinizes for every simulation, and leaves are
  evaluated from `write_obs(acting seat)` only.
- **Experiments.** Seed everything and keep every `ckpt_*.pt` (every `CKPT_EVERY` = 100M env
  steps, plus the final one). Evaluate fixed checkpoints in a separate run (`evaluate.py`),
  never during training beyond light monitoring.
- **Crashes.** Training is not on SLURM, so every trainer writes `resume.pt` every
  `RESUME_EVERY` = 600 s. `--resume` continues `runs/<name>/` from it with the run's own
  settings (or starts the run if it is new; `--hours` then sets a new total). Games in progress
  and replay buffers are not saved. Restart loop: `until python ppo.py --name X --resume; do sleep 60; done`.

## Setup

```bash
uv venv --python 3.12
uv pip install -r requirements.txt                    # pinned versions; fastcatan 2.2.4 (evaluations; training ran on 2.2.3)
uv pip install --reinstall --no-cache ../fastcatan    # only when testing a local fastCatan change
.venv/bin/python -m pytest -q test_core.py
```

Don't install with `-e`. On macOS the editable install breaks `import fastcatan`: the
venv's `.pth` files get the macOS hidden flag, and Python skips hidden `.pth` files.
The workstation has no `.venv`: it runs `~/anaconda3/bin/python3`. Scripts under `results/` take `PY`, or else
`.venv/bin/python`, or else `python3`.

**Weights** are not in git. Every run's kept checkpoints, `config.json`, `metrics.jsonl` and `code*.diff` are on
Hugging Face, [s1nbo/fastcatan-agents](https://huggingface.co/s1nbo/fastcatan-agents). That repo mirrors `runs/`, so
`hf download s1nbo/fastcatan-agents --local-dir runs --include ...` restores the paths (README, "Weights").
`results/hf/upload.sh` uploads them (one commit per run; re-run to resume or to add a run). `az_big_s1` goes up
once it has finished. `results/*.jsonl` merge with `merge=union` (`.gitattributes`), so a second machine can run part of
the evaluations and push its rows.

## Files

| File | What it is |
|---|---|
| `common.py` | `observe`, `TradeRules` / `trade_mask`, `play()` (batched matches; with `log_path`, viewer recordings one game at a time), `RandomAgent`, `wins`, `wilson`, `run_dir`, `resume_run` / `save_resume` (crash recovery), `log`, `Trunk` (the body of every net: `WIDTH` × `DEPTH`, residual layers with LayerNorm) |
| `league.py` | `League`: a pool of frozen past learners, at most `POOL_SIZE` = 20 (random eviction, random agent kept as anchor). `P_SELFPLAY` = 0.8 in every trainer (Catan rewards a mix of strategies more than countering specific ones). Every trainer adds a snapshot each `SNAPSHOT_EVERY` = 20k finished games (games, not steps: trading changes the steps per game). PFSP weights (1−p)²+0.05. Per-slot lineups: either pure self-play or the learner in {0,2}/{1,3} against one pool opponent. Only learner seats train. |
| `ppo.py` | masked PPO plus the league. Per-seat GAE: each seat's next state is its own next decision. (`VP_REWARD`: the cancelled reward-control run's reward, unused.) |
| `alphazero.py` | Gumbel-root ISMCTS AlphaZero for one CUDA GPU: `ACTORS` = 12 self-play processes (one CPU core each, network copy on the GPU) feed one GPU learner, which sends weights every `SYNC_EVERY` s together with the pool's snapshot ids (the learner decides the one shared pool, and actors exit if the learner dies). `ActorLeague`: an actor starts all its pool games against one opponent, drawn by PFSP every `OPPONENT_EVERY` = 600 s, and loads only the opponents still in play from `pool/<id>.pt` (a full pool per actor does not fit on the GPU). Pool games go to as few actors as possible (`selfplay_share`: 2 only pool games, 1 at 40%, 9 pure self-play), since a pool opponent in a step adds a forward pass per simulation round. Search generators batch leaves into one forward pass; `act_together` runs the searches of the learner and its pool opponents in a step together (one after the other, each opponent added `N_SIMS` rounds). Value head = one value per relative seat. `AZAgent.load` takes the search settings (TOP_K, C_PUCT, C_VISIT, C_SCALE) from the run's `config.json` next to the checkpoint; they are module globals, so one process can't mix AZ runs with different settings (it raises). Value target `VALUE_TURNS`: 0 (default, every run up to az_big_s1) = the game's result; K > 0 = the search's root value at the first sample K turns later, the result if the game ends first (n-step bootstrapping, `value_targets`). With 0, the value heads of az_long2_s1 and az_big_s1 memorized their replay games (board → winner) and do worse than a constant guess on new games (2026-12-11, `results/az_long/final.md`). |
| `dqn.py` | optional Double DQN with per-seat n-step returns, plus the league. |
| `alphabeta.py` | PIMC Alpha-Beta: depth 2, paranoid, with expectation over `enumerate_outcomes`. Our own value function, using Catanatron's feature list and weights. |
| `evaluate.py` | `vs A B` (`--seats 2v2` or `1v3`, Wilson CI) and `crossplay` (Bradley-Terry Elo, intransitive triples). Results go to `results/eval.jsonl`. `--events x.fcev` writes one trade log per seating (`x.A02.fcev`, ...). Each log's header names the agent in every seat, and `meta.trades` has the per-seat trade flags. `--workers N` splits a `vs` match over N processes (process k on the boards of seed + 100k; for AZ, ~100 games per process and seating). |
| `hpsearch.py` | two stages per algorithm: trial 00 = defaults plus random draws from `SPACE` at the default net size, then `--sizes` trains the winner at every `WIDTH` × `DEPTH` (large only). Equal-hours trials, one at a time; each final checkpoint plays trial 00 (ranking score), `ab:1` (trades off) and random, plus self-play trade stats (AZ: each match split over `EVAL_WORKERS` = 10 processes). Resumable (`--search NAME`). Writes `results/hpsearch_<algo>_<search>/` (`plan.json`, `trials.jsonl`, `results.csv`, `report.md`, `figures/`) and `results/hpsearch_<algo>_best.json`; `--report` redoes the tables and figures. |
| `probe.py` | Q1/Q3/Q4: scripted good vs bad offers at real states (drawn over whole games), and the proposer's VP changed in the game state itself (city+1 built by the engine, city-1, Largest Army swapped ±2 between P and an outsider, never the responder R; byte offsets of the snapshot checked against the getters), then offers at three ratios. Lead slope of P(accept) within state and ratio, with the change in expected income per roll as covariate; value check (P's own value rises with its lead); `by_stage` (early ≤ 5, middle 6-7, late ≥ 8). Third-player probe: T = the outsider with more VP gets city+1 (`city_up_bytes`) or city-1; `third_slope` (predicted > 0). AZ answers with 0, 64 and 256 simulations (`--sims`), each searched answer the improved policy averaged over 8 searches. |
| `counterfactual.py` | Q2: at trades about to be confirmed, N pairs of rollouts (confirm vs cancel). In both branches no seat may add cards to an offer or open one for the rest of that turn (building, bank and port trades go on), so they differ in this one trade only. Pair j plays both branches with the same seeds (common random numbers: the engine's RNG and, via `Paired` over `agent.probs`, the uniform behind every sampled move). The rollouts of several trades share a batch (`BATCH`). Gives the change in win probability for proposer, partner and outsiders, the trade effect (proposer + partner) / 2 (H1's primary test), and the slope of the partner's advantage D (partner − proposer) on the proposer's lead (descriptive). Trades are drawn from whole games, and every interval resamples those games (`game` per trade row). AZ collects the trades with search and rolls out with its network. `--offers-after free` (sensitivity, DEVIATIONS 14): the rest of that turn under the normal rules (each seat keeps the offers and cards it used that turn); rows carry `offers_after`, per trade `offers_used` and `extra` (trades later that turn per branch), summary `offers_left` and `substitution`; the verdict uses the blocked rows. |
| `metrics.py` | Q3/Q4/Q6 from trade logs (answer statistics on the answers the responder could pay; `all_answers` = every answer, DEVIATIONS 12): acceptance, offer rate and terms by lead; the lead slope of acceptance (H2), the split slopes on gap_p / gap_o (common threat), the stage slope (H4) and offers / trades per turn by stage, and the slope of log(give/ask) of trades (H3), each [estimate, CI, p, se] from a game bootstrap (logistic fits on answers collapsed per game and covariates); the choice among 2+ acceptors of one offer (conditional logit on their leads; `choice_sets` counts only offers whose acceptors differ in lead); how often the agent-side caps bind; `_true` keys repeat them with true VP (descriptive only); reciprocity; acceptance per agent pair. `--verdicts NAME=CKPT ...`: H1 (the counterfactual trade effect; the B2 binomial test is printed as secondary), H2, H3 and H4 per learner, Holm-corrected, plus B3 and B_AB as descriptive rows → `results/verdicts.jsonl`. |
| `robber.py` | H2 (descriptive) at robber decisions, in self-play (`--games`, `--workers`): `victim_slope` (conditional logit of the chosen victim on the eligible victims' public leads, fitted on and counted over the steals whose victims differ in lead (`choice_sets`; `steals` = all)) and `tile_share` (robber moves onto a tile of the sole leader against a uniform choice among tiles that block an opponent), from the mover's own observation → `results/robber.jsonl`. |
| `explain.py` | Exploratory tests for Ch. 5, why PPO and DQN differ (`results/final/DEVIATIONS.md` 9); rows only to `results/explain.jsonl`. `margins`: at every real answer in self-play, PPO's logit or DQN's Q of accept minus decline, on the answers the responder can pay (fastCatan turns an accept it cannot pay into a decline, so the logs mix willingness and ability to pay); `probe`: probe.py's states read as margins, plus a stage edit (every seat +-1 city: stage moves, no lead does); `greedy`: PPO playing its argmax (trade metrics, B2); `profile`: actions by type, setup production, the winner's points by source, trades on or off; `dynamics`: metrics.summarize of an earlier checkpoint; `crossplay`: PPO vs DQN without player trades, trade directions in the crossplay logs; `logfit`: stage and common threat with the responder's hand, from the existing logs; `probesplit`: probe.py's lead probe split by edit. Robustness checks (DEVIATIONS.md 10, `results/final/run_robust.sh`): `payable` (H2, H4 on payable answers next to the all-answers statistics), `tradeeffect` (single-trade effect of any checkpoint), `threat2x2` (common rival or own deficit), `robberfit` (robber against the leader with blocked production as covariate). Second feedback (DEVIATIONS.md 11): `probesplit` on probe.py's own rows, `h4logs` / `h4payable` (stage x own deficit). All runs: `results/final/run_explain.sh`, `results/final/run_robust.sh`. |
| `test_core.py` | 24 tests: per-seat GAE, trade rules, league, `enumerate_outcomes`, `determinize`, "AB never reads the true hidden state", MCTS, AZ searches of several agents together, AZ actor league (one opponent at a time), AZ search settings from the run's config, AZ value targets (n-step), per-seating logs, `probs()`, probe lead edits (legal states, only P's VP moves, R never), `city_up_bytes` = the engine's city, metrics stage and common-threat slopes on synthetic logs, robber (seats and hexes from the observation = the engine's; no bias in a uniform choice), counterfactual rollouts (no player trade for the rest of the turn, or the turn's own counters with `--offers-after free`; a pair with the same seeds and the same first move plays the same game; intervals resample games), explain.py's stage edit (every seat +1 VP, no lead moves), an offer the responder cannot pay is a forced decline logged as UNPAYABLE (and the engine's no-op accept), league state round trip, PPO resume after a crash |
| `ppo_demo.py` | the minimal standalone PPO example |

- **Agent interface:** `actions, values = agent.act(env, idx, obs, mask, seat, rules)` and
  `probs = agent.probs(...)` (action distribution, for probes). Search agents snapshot `env`
  at slot `i` into their own scratch `fc.Env`.
- **Trade logs are for analysis.** They keep trade, game and END_TURN rows only (END_TURN rows
  give per-turn VP for offer rates), so they can't be replayed.
- **Workflow:**
  1. `hpsearch.py <algo> --search s1`, then `hpsearch.py <algo> --search s2 --sizes`, for PPO, DQN and AZ.
  2. Train each best config for the same hours (`--config`).
  3. `evaluate.py crossplay` across the algorithms.
  4. Train the most promising one much longer.
- **Run outputs:** `runs/<name>/` holds `config.json` (constants, seed, fastCatan version,
  this repo's commit and dirty flag, fastCatan's commit, compiler, torch, GPU, host, OMP threads),
  `code.diff` (uncommitted changes to tracked files, if any), `metrics.jsonl`,
  `ckpt_<env steps>.pt` (kept), `pool/<id>.pt` (league snapshots, deleted when evicted),
  `resume.pt` and `games/*.jsonl.gz` (every `MONITOR_EVERY` = 3600 s).
- **Defaults are for multi-day runs** with large nets (1024 × 5; hpsearch only tries 1024–2048 wide,
  3–7 deep). Schedules that must scale with the run are fractions of `--hours` (DQN `EPS_DECAY`).
- **Viewing games:** `.venv/bin/fastcatan view`.

## Final models

The evaluations to run on them, and the only code changes allowed for them: `EXPERIMENTS.md` (repo root, 2026-12-10;
it replaces `results/final/PLAN.md`). Status, deviations and results: `results/final/`.

Use these checkpoints for every evaluation after training. They were picked by the thesis rule (§3.4.2): crossplay over
the checkpoints around the peak, the top 3 vs `ab:1` (4000 games, trades off), and on a tie (overlapping intervals)
the crossplay rating decides.

- **PPO:** `runs/ppo_big_s1/ckpt_006000000000.pt` (6.0B). Details: `results/ppo_long/final.md`.
- **DQN:** `runs/dqn_long_s1/ckpt_019000000000.pt` (19.0B, 144.6 h). Not the last checkpoint (20.0B): the K=1 results
  tied, and 19.0B had the best rating. The user fixed this choice on 2026-12-07. Details: `results/dqn_long/final.md`.
- **AZ:** `runs/az_boot_s1/ckpt_001200000000.pt` (1200M, 90.5 h; 2048 × 3, `VALUE_TURNS` 4). Picked 2026-12-17 by
  `results/az_long/select_boot.sh` from 600M-1800M every 300M: ratings 1800M +9.7, 1200M +4.8, 900M −1.3, 1500M −5.8,
  600M −7.4; the top 3 against `ab:1` (4000 games): 1200M 0.046 [0.042, 0.051], 900M 0.045 [0.041, 0.050], 1800M 0.037
  [0.033, 0.042], whose interval ends just below 1200M's; 900M and 1200M tied, and 1200M had the better rating. Details:
  `results/az_long/final.md`. `AZAgent.load` takes the search settings from the run's `config.json` (TOP_K 8).
- The earlier final AZ model, `runs/az_long2_s1/ckpt_000400000000.pt` (400M, 40.7 h; picked 2026-12-10, replaced
  2026-12-17), searched with alphazero.py's default TOP_K = 16 in every evaluation before 2026-12-10 13:41, its
  selection included. Its value head memorized the game results (DEVIATIONS 8).
- `az_big_s1` (AZ at 2048 × 3, `results/az_long/big.json`, user request 2026-12-10) was stopped by hand on
  2026-12-11 01:55 at 17.7 h: like az_long2_s1, its value head memorized the game results. It is replaced by
  `az_boot_s1` (`results/az_long/boot.json` = big.json + `VALUE_TURNS` 4), started 2026-12-11 02:03 for at most 48 h;
  at 16.1 h the user extended it to a week and set `NUM_ENVS` 64 → 128, and from 16.6 h it ran with a faster tree
  search (speed only, commit 8a26efe). The plateau rule fired at 1300M-1600M; each time it was resumed at once (user:
  the full week). The user stopped it by hand after 1800M (2026-12-16 17:55, 135.4 h): flat against the static
  opponents since 400M (Alpha-Beta K=1 0.036-0.050, the 2 h search winner 0.46-0.48). Its selection
  (`results/az_long/select_boot.sh`, `results/final/DEVIATIONS.md` 8) picked 1200M (above).
- **PPO and DQN final evaluations run on the user's MacBook (CPU) while AZ trains** (az_big_s1, then az_boot_s1) (user, 2026-12-10):
  `results/final/run_ppo_dqn.sh`, then `run_b2_training.sh` (steps in `results/final/STATUS.md`). The MacBook pushes
  its `results/*.jsonl` rows and `runlogs/` to git. The workstation runs only AZ. Superseded on 2026-12-17 (user): every
  final evaluation of the three models is rerun on the workstation from one commit (`results/final/run_rerun.sh`,
  `results/final/STATUS.md` "Full rerun").

## fastCatan notes (v2.2.3 for every training run, v2.2.4 for the final evaluations; OBS_VERSION 1)

- 2.2.4 (2026-12-17) only masks TRADE_ACCEPT when the responder cannot pay (2.2.3 turned such an accept into a
  decline); observations, snapshots and events are unchanged (`results/final/DEVIATIONS.md` 16).

- 286 actions (`fc.action`) and 1089 observation floats. Observations are seat-relative:
  the observer is always slot 0.
  - `nodes`: 54×4×2 (settlement, city per relative seat).
  - `edges`: 72×4.
  - Resource order: brick, lumber, wool, grain, ore.
  - Dev-card order: knight, VP, road building, year of plenty, monopoly.
- Batched reads fill NumPy arrays in place: `write_obs`, `write_obs_pov`,
  `write_masks_dense`, `write_actors`, `write_status`.
- `step` keeps finished games, so pass `NO_ACTION` for them. `step_autoreset` restarts
  them; read the result from `last_winner(i)`, where `NO_PLAYER` means the game hit the
  turn limit.
- The acting seat is often not the turn owner, for example during trade responses and
  discards.
- `Env.determinize(pov, seed)` works only on a scratch `Env` restored with
  `load_snapshot`. Its result depends only on what `pov` sees plus `seed`.
- `Env.enumerate_outcomes(action)` returns (probability, snapshot) pairs for dice, dev
  draws and steals.
- `fastcatan.tournament`, `fc.play` and `step_n` don't exist in 2.x, despite older notes.
- The viewer is `fastcatan.viz` (was the separate `fastcatan_viz` package before 2.2.3).
- **OpenMP threads.** fastCatan's batched reads, torch and MKL each bring an OpenMP pool with
  one thread per core; together they made `observe` 10-25x slower. Every entry script sets
  `OMP_NUM_THREADS=1` (unless already set) before its first import; keep that line first.

## Requests for fastCatan

- Runtime build info (compiler, flags, commit) for run logs.
- Batched VP reads (public and true) for metrics.
- Public card tracking in the observation: per opponent, the resources known from rolls, builds,
  trades and monopolies, with steals as unknown cards. `determinize` should sample hands consistent
  with it (today it only keeps hand sizes and per-resource totals). Behind a flag or a new
  `OBS_VERSION`, so 1089-float checkpoints still load.
- Viewer bug (`viz/gamelog.py`, `describe`): every TRADE_OPEN step reads "gives nothing for nothing",
  because it takes the offer from the state before the open, when no draft is visible. It should read
  `after["trade"]`.

## TODO

- **Memory ablation (later, after the hpsearches).** Today every agent is memoryless: it sees one
  `write_obs` vector, only the open offer, and opponents' hand sizes but not their cards. Add an
  on/off `MEMORY` constant (set via `--config`; off = today's 1089 inputs, so old checkpoints
  load). On = agent-side social memory per relative opponent, from the (actor, action) stream: robbed
  me, stole from me, declined / accepted my offers, trades done with me and their terms. Decayed per
  turn, reset each game. Question: do agents that remember who was "mean" retaliate, hold grudges or
  form alliances, and does that change trading with the leader? Compare on vs off at equal hours,
  both warm-started from the same checkpoint (new input weights start at zero). Test whether the
  policy uses the memory by editing those features in `probe.py`. AZ needs a rule change first,
  because its leaves are evaluated from `write_obs` only.

Compute: no SLURM. Runs are started by hand on a workstation (now an RTX 4070 12 GB, 24 threads,
~900 GB free disk), so trainers (`--resume`) and hpsearch (`--search`) survive crashes. Don't edit
the .py files while a search runs: every trial process imports them fresh.
