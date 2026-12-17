# How the agents were trained

Notes for the thesis's method chapter. Status as of 2026-12-01: PPO is finished, DQN's long run is still
training, and AlphaZero has had only its search and one 24 h run. File references are relative to the
repository root. The numbers come from `results/eval.jsonl` and from the reports linked in each section.

## 1. Overview

The pipeline is the same for every algorithm:

1. **Hyperparameter search** (`hpsearch.py`), in two stages of short runs at equal wall-clock time:
   - stage 1 tunes the learning settings at a fixed network size;
   - stage 2 tunes the network size.
2. **Long run** (`results/ppo_long/run.sh`). The winning configuration trains until it stops improving. Its
   checkpoints are evaluated while it trains.
3. **Final-model selection.** The final model is the best checkpoint, picked by a league among its checkpoints
   (crossplay) and by matches against Alpha-Beta. It is not simply the last checkpoint.

Everything runs on one workstation: an RTX 4070 (12 GB), 24 CPU threads, and no cluster. Runs execute one at
a time, so equal hours means equal compute. Training time is counted in wall-clock hours, without downtime
after a crash.

## 2. The game and the learning problem

- **Simulator:** fastCatan 2.2.3, a C++ simulator of 4-player Catan with player-to-player trading. It is
  driven directly from NumPy/PyTorch in batches of thousands of games, with no Gym wrapper.
- **Observation:** 1089 floats, always from the acting seat's point of view, so the observer is always
  relative seat 0. It covers the board, buildings, own hand, opponents' hand sizes, development cards and the
  open trade offer.
  - The agents have no memory: they see only the current observation.
  - The acting seat is often not the turn owner, for example when responding to a trade or discarding.
- **Actions:** 286 discrete actions with a legality mask. Illegal actions get a logit of −10⁸ (PPO) or a
  Q-value of −10⁹ (DQN).
  - A trade offer is built one card at a time (add one card to give or to want), then opened.
  - Other seats accept or decline, and the proposer confirms or cancels.
- **Trade rules** (`common.TradeRules`) apply in training and evaluation alike:
  - per seat and per turn, at most 10 card-adding actions and 3 offers;
  - a seat with trading off never builds or opens an offer and declines every offer;
  - bank and port trades are always allowed.

  All long runs train with trading on for every seat.
- **Reward:** +1 for the winner and −1 for each of the other three. If a game hits the turn limit, every seat
  gets 0. There is no reward shaping.
- **One shared network per run:** the same network plays every seat it controls.

## 3. Network

Every network uses the same body (`common.Trunk`):
- a linear layer from 1089 inputs to `WIDTH` units;
- then `DEPTH − 1` residual blocks, each `h ← h + Linear(ReLU(LayerNorm(h)))`;
- and finally `ReLU(LayerNorm(h))`.

Heads are plain linear layers on top. TF32 matrix multiplies are on.

| | heads |
|---|---|
| PPO | two separate networks: a policy (286 logits) and a value (1 output) |
| DQN | one Q-network (286 outputs) and a target copy |
| AlphaZero | one shared body with a policy head (286 logits) and a value head (one value per relative seat) |

## 4. League (the opponents during training)

All trainers use the same league (`league.py`):

- **Self-play share:** each game slot draws its lineup when a game starts. With probability `P_SELFPLAY` = 0.8,
  the learner plays all four seats. Otherwise it plays seats {0, 2} or {1, 3}, and one frozen pool opponent
  plays the other two.
- **Training data:** only the learner's own decisions are trained on.
- **Pool:**
  - Every `SNAPSHOT_EVERY` finished games, a frozen copy of the learner joins the pool. Counting in games
    rather than steps keeps the pools comparable across algorithms, because trading changes the number of
    steps per game.
  - The pool holds at most `POOL_SIZE` entries. When it is full, a random entry is replaced.
  - A uniformly random agent always stays in the pool as an anchor.
- **Opponent choice (PFSP):**
  - The learner's win share against each pool entry is tracked as an exponential moving average (factor 0.05).
  - An entry is picked with weight (1 − p)² + 0.05, so opponents the learner still loses to come up more often.
- **League settings changed between runs:**
  - The search and the first PPO long run used 20 copies, a new one every 20k games.
  - All later long runs use **50 copies, a new one every 50k games**.

  With PPO's speed, the old setting kept each copy only about 2.4 h, so the pool held only the last few hours.
  The new setting keeps a copy for about 2 days. The PPO long run that collapsed before stopping had the small
  pool (§8).

## 5. The algorithms

### PPO (`ppo.py`)
- **Rollouts:**
  - `NUM_ENVS` games run in parallel, and each update collects 128 steps from every game.
  - With 2048 games, that is 262,144 environment steps per update. Pool opponents move in their own seats.
- **Advantages:** generalized advantage estimation (GAE), computed per seat.
  - A seat's next state is its own next decision, not the next step of the game, because four seats take
    turns in one game.
  - The final reward reaches every seat's last decision.
  - Games still running at the end of a rollout are bootstrapped with the value network, evaluated from each
    seat's own point of view.
- **Update:**
  - Clipped surrogate objective with advantages normalized per minibatch.
  - Value loss coefficient 0.5, an entropy bonus, Adam (ε = 10⁻⁵), gradient norm clipped at 0.5.
  - `EPOCHS` passes over the rollout in minibatches of 16,384 rows.

### DQN (`dqn.py`)
- **Algorithm:** Double DQN with a Huber loss and a target network copied every `TARGET_EVERY` batched steps.
- **Returns:** n-step returns (`N_STEP` = 5) per seat stream.
  - A transition runs from one of a seat's decisions to its own 5th next decision.
  - The game result is given to each seat's last 5 decisions, discounted.
- **Replay:** a 1M-transition buffer, with learning starting after 100k transitions.
  - One gradient step (batch 1024) every 4 batched steps of 512 games.
  - So one gradient step per 2,048 environment steps.
- **Exploration:** ε-greedy over legal actions.
  - ε falls linearly from 1 to 0.05 over the first 2% of `--hours`, which is 3.4 h in a 168 h run.
  - Pool copies play with ε = 0.02.

### AlphaZero (`alphazero.py`)
- **Search:** Gumbel-root information-set MCTS (SO-ISMCTS, one shared tree).
  - Every simulation re-samples the cards the searching seat cannot see, using `Env.determinize`.
  - Leaves are evaluated only from the acting seat's own observation.
  - The root uses Gumbel top-k with sequential halving. Interior nodes use PUCT. The tree branches on dice.
- **Training targets:** the improved policy and, for each seat, the final result (every run up to az_big_s1) or,
  from az_boot_s1 on (`VALUE_TURNS` 4), the search's root value 4 turns later, the result if the game ends
  first (n-step bootstrapping): with the final result the value head memorized the games (§8).
- **Hardware split:** 12 self-play processes, one CPU core each, feed one GPU learner.
  - The learner sends new weights every 60 s and decides the shared pool.
- **League in the self-play processes** (changed 2026-12-03, before the long run):
  - Each process starts all its pool games against one opponent at a time, drawn by PFSP every 10 min (and
    at once when that copy leaves the pool). A game keeps its opponent to the end.
  - Only the opponents still in play are loaded on the GPU. Before, every process held the whole pool: 12
    processes × 50 copies do not fit in 12 GB.
  - The searches of the learner and of its pool opponents in one step run together, one network pass per
    network per simulation round. Before, each opponent searched after the learner, in small batches: the
    24 h run slowed from 500M to 222M simulations per hour as its pool grew to 3 copies.
  - Over time the opponents still follow PFSP, but the opponents of one process are correlated over 10 min,
    and the PFSP win rates are kept per process.
- **Speed fix** (2026-12-07, at 14.5 h of `az_long2_s1`): with its first pool copy the long run fell from about
  490M to 160–230M simulations per hour. Every process had about 13 of its 64 games against the copy, so nearly
  every simulation round needed a second network pass (and the opponent's own searches), in all 12 processes
  at once. Two changes, both leaving every search result bit for bit the same:
  - The pool games go to as few processes as possible: 2 play only pool games, 1 plays 40%, and 9 play pure
    self-play. Pool games are still 20% of the game slots overall. About 3 copies are in play at once, each
    for 10 min.
  - The search code is faster: the per-step trade-rule check and the PUCT selection in plain Python instead of
    small NumPy calls, and one copy back from the GPU per network pass.
  - Benchmark, 12 processes, 20% pool games, no learner: 379M learner simulations per hour before, 691M after
    (pure self-play before: 529M).

## 6. Hyperparameter search (`hpsearch.py`)

**Protocol, the same for PPO, DQN and AlphaZero:**
- **Stage 1:** 16 trials of 1 h each.
  - Trial 00 uses the hand-set defaults. The others are random draws from the search space.
  - All use the default net size of 1024 × 5.
- **Stage 2:** the stage-1 winner at every size of width {1024, 2048} × depth {3, 5, 7}, 2 h each.
- **Per trial:** one trial at a time, trading on, seed 1 for every trial, so all trials see the same boards
  and dice.
- **Evaluation:** each trial's final checkpoint plays 400 games, 2v2 with seats swapped, on fixed boards
  (seed 7000), against three opponents:
  - trial 00's final checkpoint (trades on), the ranking score, since head to head separates close agents best;
  - Alpha-Beta K=1 (player trades off);
  - random (trades on).

  It also plays 200 self-play games with trade logs.
- **Ranking:** by the head-to-head score, with ties broken by the other two.

**Search spaces:**

| | searched |
|---|---|
| PPO | LR (log 3·10⁻⁵ to 3·10⁻⁴), ENT_COEF (log 10⁻³ to 3·10⁻²), GAMMA {0.995, 0.999, 0.9995}, LAMBDA {0.9, 0.95, 0.98}, CLIP {0.1, 0.2, 0.3}, EPOCHS {2, 4, 8}, NUM_ENVS {512, 1024, 2048} |
| DQN | LR (log 10⁻⁵ to 3·10⁻⁴), N_STEP {3, 5, 10}, GAMMA {0.995, 0.999}, EPS_DECAY {0.01, 0.02, 0.05}, TARGET_EVERY {500, 2000, 5000}, BATCH {256, 512, 1024}, TRAIN_EVERY {1, 2, 4} |
| AlphaZero | N_SIMS {16, 32, 64}, C_PUCT {1.0, 1.5, 2.5}, LR (log 10⁻⁴ to 10⁻³), REPLAY_RATIO {2, 4, 8}, TOP_K {8, 16} |

**Winners** (`results/hpsearch_<algo>_best.json`, reports in `results/hpsearch_<algo>_s{1,2}/report.md`):

| | settings | size | vs AB K=1 after 2 h |
|---|---|---|---|
| PPO | LR 1.33·10⁻⁴, ENT_COEF 0.0081, GAMMA 0.9995, LAMBDA 0.98, CLIP 0.2, EPOCHS 4, NUM_ENVS 2048 | 1024 × 3 | 0.107 (400 games); 0.115 (1000) |
| DQN | LR 1.59·10⁻⁴, N_STEP 5, GAMMA 0.999, EPS_DECAY 0.02, TARGET_EVERY 2000, BATCH 1024, TRAIN_EVERY 4 | 2048 × 3 | 0.141 (400); 0.167 (1000) |
| AlphaZero | N_SIMS 64, C_PUCT 1.5, LR 2.18·10⁻⁴, REPLAY_RATIO 8, TOP_K 8 | 1024 × 5 | 0.001 (400) |

**Caveats for the write-up:**
- The trials are short, which favours settings that learn fast.
- Each trial has one seed.
- In 1–2 h trials the league pool holds only a few snapshots, and an AlphaZero trial often none.
- The PPO size result held at equal hours: smaller nets win because they take more steps per hour (1024 × 3
  ran at 87k steps/s, 2048 × 7 at 16k).

## 7. Long runs (`results/ppo_long/run.sh`, `curve.py`)

**Training:**
- The winning configuration trains with seed 1 for at most 168 h.
- A restart loop resumes it from `resume.pt`, written every 10 min.
- A checkpoint is kept every 100M environment steps.

**Evaluation while it trains:**
- A separate process evaluates the checkpoints at 0, 100M, 200M and 500M steps, then every `EVERY` steps.
- All matches are 2v2 on fixed boards (seed 2026):

| row | opponent | trades | games (PPO, DQN / AlphaZero) |
|---|---|---|---|
| lag | the run's own checkpoint LAG environment steps earlier | on | 4000 / 1000 |
| ref | the algorithm's 2 h search winner | on | 4000 / 1000 |
| ab | Alpha-Beta K=1 | player trades off | 1000 / 1000 |

- LAG is 3B steps for PPO and DQN, about a day of training (25 h in `ppo_big_s1`, 22 h in `dqn_long_s1`).
- AlphaZero makes about 1/15 as many environment steps per hour, because it searches every move, so its LAG
  is 200M (also about a day) and it is evaluated at every kept checkpoint (EVERY 100M). Its matches are slow,
  so they have 1000 games, split over 10 processes.

**Stop rule:** after at least 24 h of training, the run stops when two lag results in a row have a Wilson
lower bound ≤ 0.25. That means no measurable gain over the last LAG steps.

**Outputs:**
- `curve.py` draws the learning curves (`results/<algo>_long/figures/learning.pdf`) and writes `curve.csv`.
- The x-axis is training hours.

## 8. Final-model selection, and what happened in the long runs

The stop rule only notices a lack of progress. Both PPO runs had already peaked and got worse before it fired,
and DQN's checkpoints were about equally strong for a long time, so the final model is picked from the checkpoints:

1. **League ranking (crossplay):** a Bradley-Terry Elo over the candidate checkpoints, 2000 games per pair,
   trades on.
2. **Alpha-Beta K=1:** the top 3 play 4000 games each, player trades off. If this is a tie, the league
   ranking decides.
3. **Benchmark:** the winner plays Alpha-Beta K=8, 1000 games, player trades off.

**PPO run 1** (`ppo_long_s1`):
- Setup: 1024 × 3, pool 20, a copy every 20k games. It ran at about 80–94k steps/s.
- It improved until about 4–6B steps, then **collapsed from about 7.3B steps** (around 26 h).
- Against its own 6B checkpoint:

| checkpoint | 7.2B | 7.4B | 7.6B | 8.0B |
|---|---|---|---|---|
| vs 6B | 0.235 | 0.168 | 0.109 | 0.083 |

- Signs that came with the collapse:
  - win rate against the pool fell from 0.51 to 0.30;
  - policy entropy rose from about 1.02 to 1.16;
  - the policy-gradient loss shrank.
- The stop rule fired at 8.0B (28.9 h).
- Best checkpoint: 4.5B steps (16 h). Details in `results/ppo_long/final.md`.

**PPO run 2** (`ppo_big_s1`):
- Setup: 2048 × 3, pool 50, a copy every 50k games. It ran at 31–36k steps/s.
- It improved for longer and peaked at **6.0B steps (50 h)**. Against the 2 h search winner it reached 0.369;
  run 1 never got above 0.305.
- After 6.0B it got worse in the same way: 6.2B scored 0.179 against 6.0B, while entropy rose and the
  win rate against the pool fell.
- The stop rule fired at 7.0B (59.6 h).
- **Final PPO model: `runs/ppo_big_s1/ckpt_006000000000.pt`.**
  - In the league ranking: +35 Elo. Run 1's best checkpoint: −36.
  - Head to head against run 1's best: 0.295.
- Against Alpha-Beta, PPO did not improve:

| model | vs AB K=1 | vs AB K=8 |
|---|---|---|
| final PPO model (run 2, 6.0B) | 0.139 | 0.145 [0.132, 0.160] |
| run 1's best (4.5B) | 0.142 | 0.143 |

  The bigger net and pool made a stronger player against learned agents, but not against search.
- Likely causes of the collapse: the entropy bonus dominating once the advantage signal gets small, a
  learning rate that never decays, and (in run 1) a pool that forgets older strategies. This is not tested.

**DQN** (`dqn_long_s1`, 2026-11-30 to 2026-12-07; details in `results/dqn_long/final.md`):
- Setup: the search winner (2048 × 3) with pool 50 and a copy every 50k games.
- Speed: about 68k steps/s at the start, about 36k with a full pool. No crash.
- Against Alpha-Beta K=1 it rose fast and then levelled off:

| checkpoint | 0.5B | 1.0B | 2.0B | 3.0B | 6.0B | 10.0B | 15.0B | 20.0B |
|---|---|---|---|---|---|---|---|---|
| vs AB K=1 | 0.09 | 0.21 | 0.24 | 0.249 | 0.294 | 0.299 | 0.312 | 0.326 |

- Against itself 3B steps earlier it stayed at 0.24 to 0.28 from 8B on, so it kept gaining a little against its
  own past while its score against Alpha-Beta stayed at 0.29 to 0.33. The lower bound touched 0.25 four times
  before it did so twice in a row; the stop rule fired at **20.0B (152.5 h)**.
- Unlike PPO, DQN never collapsed: no checkpoint after 6B is clearly worse than an earlier one.
- Selection: in the league ranking over 15.0B to 20.0B (0.5B steps) all 11 checkpoints are within about 25 Elo,
  with 18 intransitive triples. The top 3 against Alpha-Beta K=1 (4000 games) tie: 20.0B 0.315, 18.5B 0.314,
  19.0B 0.308. By the step 2 rule the league ranking decides: 19.0B +12.5, 18.5B +11.9, 20.0B +7.2. (The
  selection script first took 20.0B, the best K=1 rate; switched to 19.0B on 2026-12-07 to follow the rule.)
- **Final DQN model: `runs/dqn_long_s1/ckpt_019000000000.pt` (19.0B, 144.6 h).** Not the last checkpoint.
  Use it for every later evaluation.

| model | vs AB K=1 (4000 games) | vs AB K=8 (1000 games) |
|---|---|---|
| final DQN model (19.0B) | 0.308 [0.300, 0.315] | **0.313 [0.298, 0.328]** |
| DQN last checkpoint (20.0B) | 0.315 [0.307, 0.322] | 0.323 [0.307, 0.337] |
| final PPO model (run 2, 6.0B) | 0.139 [0.132, 0.146] | 0.145 [0.132, 0.160] |

  DQN is the only algorithm that beats Alpha-Beta, at both K=1 and K=8. These matches are without player
  trades, and DQN barely trades anyway (0.02 to 3 trades per game in the search).
- Against PPO the result depends on whether trading is on (interim checkpoints, 4000 games):

| DQN checkpoint | trades off | trades on |
|---|---|---|
| 1.0B | 0.322 | 0.082 |
| 3.0B | 0.356 | 0.215 |

  PPO's edge over DQN comes from trading: the two PPO seats trade with each other, and DQN trades little.
  PPO was trained with trading on, so switching it off removes part of its strategy. Matches between
  algorithms should therefore be reported both with trades on and with trades off. The final models have not
  played each other yet.

**AlphaZero:**
- The search and one 24 h run (`az_long_s1`: 158.6M environment steps, about 79k games) never beat Alpha-Beta
  K=1: 0 to 2 wins in 400 games for every trial. The 2 h search winner scored 0.002 [0.001, 0.005] in 1000 games.
- Before a longer run, two problems were fixed (2026-12-03, see §5): every self-play process loaded each pool
  copy onto the GPU, so a pool of 50 did not fit in 12 GB, and every distinct pool opponent ran its own search
  after the learner's.
- The long run `az_long2_s1` (1024 × 5, 64 simulations, pool 50, a new copy every 50k games) started
  2026-12-07 00:36, right after the DQN run. Its evaluations are every 100M steps, against itself 200M steps
  earlier, with 1000 games. Its first pool copy came at 13.3 h (50k games) and slowed it down, so it was stopped
  at 14.5 h, sped up (§5) and resumed from `resume.pt` at 15:41 (the replay buffer and games in progress were
  lost; code at the restart in `runs/az_long2_s1/code.resume1.diff`). Afterwards it ran at 585 to 640M simulations
  per hour (about 12M environment steps, 7.5 to 8k games per hour) with 1 to 8 pool copies.

| checkpoint | 100M | 200M | 300M | 400M | 500M | 600M | 700M |
|---|---|---|---|---|---|---|---|
| hours | 11.4 | 21.4 | 31.1 | 40.7 | 50.3 | 60.0 | 69.8 |
| vs itself 200M earlier | 0.393 | 0.405 | 0.270 | 0.271 | 0.274 | 0.233 | 0.232 |
| vs the 2 h search winner | 0.355 | 0.353 | 0.356 | 0.375 | 0.376 | 0.353 | 0.356 |
| vs AB K=1 | 0.005 | 0.011 | 0.011 | 0.007 | 0.013 | 0.009 | 0.014 |

- It gained against its own past until 500M and peaked against the search winner at 400M to 500M. Then 600M lost
  to 400M and 700M to 500M, and the stop rule fired at **700M (69.8 h, 2026-12-10 01:16)**. Against Alpha-Beta it
  never got off the floor.
- Selection (2026-12-10): league ranking over 300M to 700M, each pair a 2000-game `vs` match split over 10
  processes (`evaluate.py crossplay` runs in one process): 400M +15.2, 500M +12.2, 700M −1.7, 600M −5.5, 300M −20.2,
  no intransitive triples. The top 3 against Alpha-Beta K=1 (4000 games) tie: 500M 0.013, 400M 0.012, 700M 0.012.
  By the step 2 rule the league ranking decides.
- **Final AlphaZero model until 2026-12-17: `runs/az_long2_s1/ckpt_000400000000.pt` (400M, 40.7 h).** Against
  Alpha-Beta K=8: 0.011 [0.008, 0.017]. Replaced by `az_boot_s1` 1200M (below). Details in `results/az_long/final.md`.
- All these AZ evaluations used 64 simulations and `alphazero.py`'s default TOP_K = 16, not the trained TOP_K = 8.
- With trading among its seats it still gains nothing against Alpha-Beta: Alpha-Beta K=1 alone against three
  AZ seats (500M, 1v3, 1000 games) wins 0.896 with AZ trading and 0.908 without (AZ: 0.95 trades per game).
- `az_big_s1` (2026-12-10, the user's request): the same settings at 2048 × 3, the PPO and DQN size
  (`results/az_long/big.json`). In the 2 h size search 2048 × 3 tied with 1024 × 5 at the same speed.
- `az_big_s1` reached 100M at 8.1 h: against itself at step 0 0.481, against the 2 h search winner 0.377
  [0.363, 0.389], against Alpha-Beta K=1 0.008 (searched with TOP_K 8). Its training value loss jumped from 0.005
  to about 0.15 at 9-11 h while the policy loss kept falling, which led to a check of the value heads.
- **The value heads memorized their games (2026-12-11).** Every sample of a game has the same board and the same
  target (the result), the replay holds only the last ~1500 games (2M samples, about 15 minutes of self-play) and
  each sample is trained on about 8 times. So the net can lower the loss by recognizing the board and recalling its
  winner, and the training value loss of 0.005 is far below what a 4-player dice game allows. Checks on positions
  the nets never trained on (`results/az_long/value_check/`):
  - 64 new games (each net's policy without search, mean squared error of the value against the result; a constant
    guess of "I lose" scores 0.75): untrained 1.086, az_big_s1 100M 0.944, az_big_s1 at 163M 1.076, **final AZ model
    az_long2_s1 400M 0.996**. Worse than the constant guess even in the last quarter of a game (0.71 to 0.92).
  - The first decision on 2000 new boards (no move yet, so no play-style effect): the trained nets give some seat
    over 75% to win on 59 to 72% of boards (az_long2_s1 400M: 67%; untrained: 11%). No one can know that.
  - So the search scores its leaves with values that carry no information, apart from real game ends it reaches.
    The policy learns to copy that search, so the agents learned little beyond finishing games, which fits their
    1% against Alpha-Beta. The AlphaGo paper (Silver et al. 2016) reports the same overfitting for a value network
    trained on all positions of whole games.
- `az_big_s1` was stopped by hand at 17.7 h (187M steps; 2026-12-11 01:55) and replaced by **`az_boot_s1`**
  (`results/az_long/boot.json`: az_big_s1's settings + `VALUE_TURNS` 4, see §5), started 02:03 for at most 48 h; at
  16.1 h the user extended it to a week (168 h, restarted with `--resume` at 18:11), and at 16.3 h (18:25) set
  `NUM_ENVS` 64 → 128 (user; 36% faster in their one-process test). At 16.63 h (18:47) it was restarted with a faster
  tree search (Python lists instead of small NumPy arrays in `Node.select` / `AZAgent.search` / `AZAgent.simulate`;
  identical decisions on 5895 of 5895 checked searches, about 2.2× per process; code in
  `runs/az_boot_s1/code.2026-12-11_1847.diff`). Its target changes along a game, so the board alone does not predict
  it. Its value head generalizes (error on new games 0.50-0.63, constant guess 0.75; 0% 'sure' calls on empty
  boards). It ran past the plateau rule at 1300M, 1400M, 1500M and 1600M (user: the full week) and was stopped by
  hand after 1800M (2026-12-16 17:55, 135.4 h; user): from 400M on, 0.46-0.48 against the 2 h search winner and
  0.036-0.050 against Alpha-Beta K=1 (az_long2_s1: at best 0.376 and 0.014). Details: `results/az_long/final.md`.
- **Final AlphaZero model: `runs/az_boot_s1/ckpt_001200000000.pt` (1200M, 90.5 h).** Selection (2026-12-17) over
  600M to 1800M every 300M: 1800M +9.7, 1200M +4.8, 900M −1.3, 1500M −5.8, 600M −7.4. The top 3 against Alpha-Beta
  K=1 (4000 games): 1200M 0.046 [0.042, 0.051], 900M 0.045 [0.041, 0.050], 1800M 0.037 [0.033, 0.042], just below
  1200M's interval; 900M and 1200M tie, and the rating decides.

## 9. Evaluation conventions (`evaluate.py`)

- **2v2 matches:** agent A plays seats 0 and 2, and B plays seats 1 and 3. Then the seats are swapped on the
  same boards.
- **Score:** A's per-seat win rate, with a Wilson 95% interval, against the 25% expected between equal agents.
  Games that hit the turn limit count for nobody.
- **Seeds:** boards are seeded (2026 in the long runs). A match split over N processes plays boards seed + 100k
  in process k.
- **Crossplay:** a Bradley-Terry Elo over all pairs, plus a count of intransitive triples (A beats B, B beats
  C, C beats A).
- **Alpha-Beta benchmark** (`alphabeta.py`):
  - Perfect-information Monte Carlo: K = 8 samples of the hidden cards per move (also reported with K = 1).
  - Depth-2 paranoid alpha-beta with expectation over dice, development-card draws and steals.
  - Our own value function, built on Catanatron's feature list and weights (no code copied).
  - Player trades are off for every seat, and every evaluation has at least 1000 games.

## 10. Reproducibility

- Each run's `config.json` records every constant, the seed, the hours, this repository's commit and dirty
  flag, versions, GPU and host.
- `code.diff` holds uncommitted changes. The long runs ran from commit f331800 plus a diff.
- fastCatan's commit is not recorded, because `../fastcatan` is not a git checkout on this machine. Its version,
  2.2.3, is recorded.
- Every 100M-step checkpoint is kept. Every evaluation is one row in `results/eval.jsonl`.
- Selection logs: `results/ppo_long/{crossplay,crossplay_big,collapse_scan,final_ab,select_big}.log` and
  `results/dqn_long/{crossplay,select}.log`, `results/az_long/{crossplay,select}.log`.
- A crash restart loses the games in progress and DQN's replay buffer. Only one long run crashed: an
  out-of-memory error at 5 h in `ppo_long_s1`, which resumed after 1 min.
