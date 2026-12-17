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

Every kept checkpoint of every training run of an MSc thesis (TU Berlin, DAI-Labor, 2026) on multi-agent
reinforcement learning in 4-player Catan with player-to-player trading. The research question: **when does trading
benefit competing agents, and how does competitive threat change their willingness and terms of cooperation?**

- **Code, results and how to reproduce everything:** [github.com/s1nbo/fastcatan-agents](https://github.com/s1nbo/fastcatan-agents/tree/main)
- **Simulator:** [fastCatan](https://github.com/s1nbo/fastcatan) 2.2.4 for the final evaluations (`pip install fastcatan==2.2.4`);
  training ran on 2.2.3, which differs only in that it offers an accept the responder cannot pay

## Final models

| | checkpoint | net | training | vs Alpha-Beta K=8 (2v2, 1,000 games) |
|---|---|---|---|---|
| PPO | `ppo_big_s1/ckpt_006000000000.pt` | 2048 × 3 | 6.0B env steps, 50.3 h | 0.144 [0.130, 0.158] |
| DQN | `dqn_long_s1/ckpt_019000000000.pt` | 2048 × 3 | 19.0B env steps, 144.6 h | 0.303 [0.288, 0.318] |
| AlphaZero | `az_boot_s1/ckpt_001200000000.pt` | 2048 × 3 | 1.2B env steps, 90.5 h | 0.053 [0.044, 0.063] |

The table gives the learner's per-seat win rate with a Wilson 95% interval, with player trades off. 0.25 is an even
match. Numbers from the full rerun of the final evaluations ([`results/final/RESULTS.md`](https://github.com/s1nbo/fastcatan-agents/blob/main/results/final/RESULTS.md)). The final models were picked from the checkpoints around each run's peak: a crossplay rating, then the top 3
against Alpha-Beta K=1. The AlphaZero model is from `az_boot_s1`, picked over 600M to 1800M every 300M (2026-12-17); it
replaced `az_long2_s1/ckpt_000400000000.pt` (1024 × 5, 0.011 [0.008, 0.017] against Alpha-Beta K=8), whose value head
memorized its training games.

## Layout

The repo mirrors the `runs/` folder of the code repo, so every path in the code works after a download into `runs/`:

```
<run>/ckpt_<env steps>.pt   weights, one every 100M environment steps plus the last one
<run>/config.json           every setting, seed, hours, versions, commit of the code, GPU
<run>/metrics.jsonl         training log (losses, steps per second, win rate against random, ...)
<run>/code*.diff            uncommitted changes the run trained with, if any
```

| runs | what they are |
|---|---|
| `ppo_big_s1`, `dqn_long_s1`, `az_boot_s1` | the long runs of the final models |
| `az_long2_s1` | the earlier final AlphaZero run (1024 × 5; its 400M was the final model until 2026-12-17) |
| `az_big_s1` | AlphaZero at 2048 × 3, stopped at 17.7 h: its value head memorized the training games |
| `ppo_long_s1` | the first PPO long run (1024 × 3, pool 20). It collapsed after about 7.3B steps |
| `az_long_s1` | the first 24 h AlphaZero run (before the pool and speed fixes) |
| `hp_<algo>_s1_00` … `_15` | hyperparameter search, stage 1: 16 trials of 1 h at 1024 × 5 (00 = defaults) |
| `hp_<algo>_s2_00` … `_05` | stage 2: the stage-1 winner at width {1024, 2048} × depth {3, 5, 7}, 2 h each |

## Download

```bash
pip install -U huggingface_hub
# the three final models
hf download s1nbo/fastcatan-agents --local-dir runs \
  --include "ppo_big_s1/ckpt_006000000000.pt" --include "dqn_long_s1/ckpt_019000000000.pt" \
  --include "az_boot_s1/ckpt_001200000000.pt" --include "*/config.json"
# everything (about 29 GB)
hf download s1nbo/fastcatan-agents --local-dir runs
```

## Use

In a clone of the code repo (`pip install -r requirements.txt`):

```python
from evaluate import load                      # picks PPO, DQN or AlphaZero from the checkpoint
agent = load("runs/ppo_big_s1/ckpt_006000000000.pt")
```

```bash
python evaluate.py vs runs/ppo_big_s1/ckpt_006000000000.pt runs/dqn_long_s1/ckpt_019000000000.pt --games 400
```

A checkpoint is a plain `torch.save` dict that loads with `torch.load(path, weights_only=True)`. It holds `algo`,
`width` and `depth`, `env_steps`, and the state dicts: `policy` and `value` (PPO), `q` (DQN), or `net` plus `n_sims`
(AlphaZero). Every net is `common.Trunk` (a linear layer from the 1089 observation floats, then residual LayerNorm
blocks) with linear heads over the 286 actions of fastCatan 2.2.3 (`OBS_VERSION` 1). AlphaZero also reads its
search settings from the run's `config.json`, so keep that file next to the checkpoint.

## Training in short

Self-play with trading on in every seat, against a league of frozen past versions (80% pure self-play, PFSP
opponents otherwise). Reward +1 for the winner and −1 for the others, 0 for all at the turn limit, with no shaping.
Seed 1, one workstation (RTX 4070, 24 threads), budgets in wall-clock hours. Details:
[`results/training.md`](https://github.com/s1nbo/fastcatan-agents/blob/main/results/training.md).

## License

MIT
