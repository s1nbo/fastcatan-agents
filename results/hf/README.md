---
license: mit
library_name: pytorch
tags:
  - reinforcement-learning
  - multi-agent-reinforcement-learning
  - self-play
  - catan
  - board-games
  - ppo
  - dqn
  - alphazero
---

# fastcatan-agents: weights

Trained agents of the master thesis **Reinforcement Learning in Stochastic Multi-Agent Environments: Mastering
Settlers of Catan** (Sinan Bove, TU Berlin, 2026). The thesis asks whether agents that are rewarded only for winning
learn to cooperate through player-to-player trades in 4-player Catan, and how the threat of a leading opponent
changes their trading.

- **Code, results and how to reproduce everything:** [github.com/s1nbo/fastcatan-agents](https://github.com/s1nbo/fastcatan-agents)
- **Simulator:** [fastCatan](https://github.com/s1nbo/fastcatan) (`pip install fastcatan`), 2.2.3 for training and
  2.2.4 for the final evaluations. 2.2.4 only masks an accept that the responder cannot pay.

## Final models

| Learner | Checkpoint | Training | vs 2 Alpha-Beta K=8, no trades |
|---|---|---|---|
| PPO | `ppo_big_s1/ckpt_006000000000.pt` | 6.0·10⁹ steps, 50.3 h | 14.4% [13.0, 15.8] |
| DQN | `dqn_long_s1/ckpt_019000000000.pt` | 1.9·10¹⁰ steps, 144.6 h | 30.4% [28.8, 31.8] |
| MCTS (AlphaZero-style) | `az_boot_s1/ckpt_001200000000.pt` | 1.2·10⁹ steps, 90.5 h | 5.3% [4.4, 6.3] |

All three use a 2048 × 3 network. Win rates are per seat over 1,000 games with a 95% Wilson interval, and 25% is an
even match. Each final model is the best checkpoint of its run, picked by a round robin around the peak and a match
against Alpha-Beta (thesis Section 3.5.4 and Appendix D).

## Runs

The repository mirrors the `runs/` folder of the code repository, so every path in the code works after a download
into `runs/`. These are the runs that the thesis uses:

| Runs | Thesis | What they are |
|---|---|---|
| `ppo_big_s1`, `dqn_long_s1`, `az_boot_s1` | 3.5.4, App. D | the final runs |
| `hp_<algo>_s1_00` … `_15` | 3.5.3, App. B | hyperparameter search, stage 1: defaults (00) and 15 random draws, 1 h each |
| `hp_<algo>_s2_00` … `_05` | 3.5.3, App. B | stage 2: the stage-1 winner at width {1024, 2048} × depth {3, 5, 7}, 2 h each |
| `az_long_s1`, `az_long2_s1`, `az_big_s1` | App. D.4 | the three earlier MCTS runs that led to the pool and value-target changes |
| `ppo_long_s1` | Ch. 3 | the first PPO run at the searched 1024 × 3, which stopped improving early, so all final runs use 2048 × 3 |

Every run folder holds:

```
ckpt_<env steps>.pt   weights, one every 10^8 environment steps plus the last one
config.json           every setting, the seed, hours, versions, code commit and GPU
metrics.jsonl         training log
code*.diff            uncommitted changes the run trained with, if any
```

## Download

```bash
pip install -U huggingface_hub
# the three final models
hf download s1nbo/fastcatan-agents --local-dir runs \
  --include "ppo_big_s1/ckpt_006000000000.pt" --include "dqn_long_s1/ckpt_019000000000.pt" \
  --include "az_boot_s1/ckpt_001200000000.pt" --include "*/config.json"
```

## Use

In a clone of the code repository (`pip install -r requirements.txt`):

```python
from evaluate import load                      # picks PPO, DQN or MCTS from the checkpoint
agent = load("runs/ppo_big_s1/ckpt_006000000000.pt")
```

```bash
python evaluate.py vs runs/ppo_big_s1/ckpt_006000000000.pt runs/dqn_long_s1/ckpt_019000000000.pt --games 400
```

A checkpoint is a plain `torch.save` dict that loads with `torch.load(path, weights_only=True)`. It holds `algo`,
`width`, `depth`, `env_steps` and the state dicts: `policy` and `value` (PPO), `q` (DQN), or `net` plus `n_sims`
(MCTS). The MCTS agent reads its search settings from the run's `config.json`, so keep that file next to the
checkpoint.

## Training in short

Self-play with trading on in every seat, against a pool of frozen past versions (80% pure self-play, PFSP opponents
otherwise). Reward +1 for the winner and −1 for the others, 0 for all at the turn limit, with no shaping. Seed 1, one
workstation (RTX 4070, 24 threads), budgets in wall-clock hours. Details are in Chapter 3 and Appendices B and D of
the thesis.

## License

MIT
