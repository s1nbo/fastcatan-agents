"""Robber decisions (C3 of EXPERIMENTS.md): does the agent rob the leader?

    python robber.py runs/a/ckpt_01000.pt --games 10000 [--workers 12]

Self-play with the agent in all four seats and trading on, in batches of BATCH games (batch b on the boards of
SEED + b, whatever the number of workers). Before every step, in every game:
- Steal: the eligible victims are the legal steal actions (fastCatan robs a single victim by itself, so there
  are always 2+). Recorded: the public leads of the eligible victims (VP minus the most VP among the other three
  seats, clipped to -3..+3) and the one chosen.
- Robber move: if one seat L has strictly the most public VP and L is not the mover, C = the legal hexes with a
  building of at least one of the mover's opponents. A move into C is recorded: hit = L has a building on the
  chosen hex, expected = the share of C with a building of L (the hit rate of a uniform choice in C).
Everything is read from the mover's own observation, as alphabeta.value reads it.
victim_slope: conditional logit of the chosen victim on the victims' leads (predicted > 0), fitted on the steals
whose victims differ in lead (the others carry no information), with their number as choice_sets (below 300:
underpowered); steals counts every steal choice. tile_share: observed and expected share of hits and their difference.
Both [estimate, 95% low, 95% high, p, se] from a bootstrap over games. Rows go to results/robber.jsonl.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy/torch/fastcatan load (see common.py)

import argparse
import json
import multiprocessing as mp

import fastcatan as fc
import numpy as np
import torch

from alphabeta import HEX_NODES
from common import ROOT, A, TradeRules, run
from evaluate import load
from metrics import boot_test, choice_logit

BATCH, SEED = 64, 3_000  # games per batch; batch b plays the boards of SEED + b
STEAL, ROBBER = A.STEAL_BASE, A.MOVE_ROBBER_BASE  # steal: + absolute victim seat; robber move: + hex


def public_vp(obs, me):
    """Public VP of seats 0-3 from `me`'s observation (slot k is seat me + k; its own VP minus its VP cards)."""
    vp = obs[:68].reshape(4, 17)[:, 0] * 10
    vp[0] -= obs[74] * 10
    return np.rint(np.roll(vp, me)).astype(int)


def on_hex(obs, me):
    """[hex, seat]: the seat has a settlement or city on the hex, from `me`'s observation."""
    built = obs[83:515].reshape(fc.NUM_NODES, 4, 2).sum(2) > 0  # [node, slot]
    return np.roll(HEX_NODES.T @ built > 0, me, axis=1)


def lead(vp, seat):
    return int(np.clip(vp[seat] - np.delete(vp, seat).max(), -3, 3))


def collect(agent, batches, games):
    """Steal choices (game, victims' leads, index chosen) and robber moves (game, hit, expected) of the batches."""
    steals, moves = [], []
    for b in batches:
        def grab(env, obs, mask, seat, status, actions):
            act = actions.astype(np.int64)
            active = status[:, 0] == 0
            for i in np.flatnonzero(active & (act >= STEAL) & (act < STEAL + 4)):
                victims = np.flatnonzero(mask[i, STEAL:STEAL + 4])
                assert len(victims) >= 2 and act[i] - STEAL in victims, "a single victim is robbed automatically"
                vp = public_vp(obs[i], seat[i])
                steals.append((b * BATCH + i, [lead(vp, v) for v in victims],
                               int(np.flatnonzero(victims == act[i] - STEAL)[0])))
            for i in np.flatnonzero(active & (act >= ROBBER) & (act < ROBBER + fc.NUM_HEXES)):
                me, vp = int(seat[i]), public_vp(obs[i], seat[i])
                L = int(np.argmax(vp))
                if L == me or (vp == vp[L]).sum() > 1:
                    continue
                where = on_hex(obs[i], me)
                C = mask[i, ROBBER:ROBBER + fc.NUM_HEXES].astype(bool) & np.delete(where, me, axis=1).any(1)
                if C[act[i] - ROBBER]:
                    moves.append((b * BATCH + i, bool(where[act[i] - ROBBER, L]), float(where[C, L].mean())))

        env = fc.BatchedEnv(min(BATCH, games - b * BATCH), seed=SEED + b)
        env.reset()
        run([agent] * 4, env, TradeRules(env.num_envs, True), on_step=grab)
    return steals, moves


def part(spec, batches, games, k):
    """One worker's batches (--workers): loads the agent itself."""
    torch.manual_seed(k)  # PPO samples its moves with torch's RNG
    return collect(load(spec), batches, games)


def summarize(steals, moves, games):
    informative = [x for x in steals if len(set(x[1])) > 1]  # victims that differ in lead
    out = dict(steals=len(steals), choice_sets=len(informative), underpowered=len(informative) < 300,
               victim_slope=None,
               victims_per_set=round(float(np.mean([len(s) for _, s, _ in informative])), 3) if informative else None)
    sets, chosen = [np.array(s) for _, s, _ in informative], [c for *_, c in informative]
    if len(informative) >= 20:
        full = choice_logit(sets, chosen)
        out["victim_slope"] = boot_test(np.array([g for g, *_ in informative]),
                                        lambda w: choice_logit(sets, chosen, w, full, iters=6))
    out["tile_share"] = None
    if moves:
        g, hit, expected = (np.array(x) for x in zip(*moves))
        hit = hit.astype(float)
        out["tile_share"] = dict(moves=len(moves), observed=round(float(hit.mean()), 4),
                                 expected=round(float(expected.mean()), 4),
                                 difference=boot_test(g, lambda w: (w * (hit - expected)).sum() / w.sum()))
    out["per_game"] = dict(steal_choices=round(len(steals) / games, 3), robber_moves=round(len(moves) / games, 3))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("agent")
    p.add_argument("--games", type=int, default=10000)
    p.add_argument("--workers", type=int, default=1, help="processes, each on every workers-th batch")
    args = p.parse_args()
    batches = list(range(-(-args.games // BATCH)))
    if args.workers == 1:
        steals, moves = part(args.agent, batches, args.games, 0)
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            parts = pool.starmap(part, [(args.agent, batches[k::args.workers], args.games, k)
                                        for k in range(args.workers)])
        steals, moves = (sum((x[j] for x in parts), []) for j in (0, 1))
    out = summarize(steals, moves, args.games)
    print(f"{args.agent}: {args.games} games, {out['steals']} steal choices, {out['choice_sets']} with victims that "
          f"differ in lead{' (underpowered: < 300)' if out['underpowered'] else ''}, {out['victims_per_set']} victims each")
    print(f"victim_slope (conditional logit on the victims' leads, predicted > 0): {out['victim_slope']}"
          "  [estimate, 95% CI, p, se]")
    print(f"tile_share (robber onto a tile of the sole leader): {out['tile_share']}")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "robber.jsonl", "a") as f:
        f.write(json.dumps(dict(agent=args.agent, games=args.games, workers=args.workers, seed=SEED, batch=BATCH,
                                fastcatan=fc.__version__, **out)) + "\n")


if __name__ == "__main__":
    main()
