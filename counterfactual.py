"""Per-trade counterfactuals (question 2): who gains from a trade?

    python counterfactual.py runs/a/ckpt_01000.pt --trades 1000 --rollouts 40

From the agent's own self-play, take moments where a proposer is about to confirm a trade. Each
moment is copied 2 x ROLLOUTS times: half confirm the trade, half cancel it, and every copy is
played to the end with the same agent in every seat. In both branches no seat may add cards to an
offer or open one for the rest of that turn (building, bank and port trades go on), so the branches
differ in this one trade (later turns trade as usual). Copy j plays both branches with the same seeds (common random numbers): the
engine's RNG (dice, dev cards, steals; one stream, so a pair's dice part once one branch draws
more) and the uniform behind every move the agent samples. A pair parts only where the trade makes
it part. The difference in win rate is the trade's effect on the proposer, on the partner and on
the two outsiders. Several trades share one batch of rollout games (BATCH). Search agents
collect the trades with search (the trades they really make) but play the rollouts with their
network alone (a full search per move would take days).
H1 (primary): the trade effect, the mean over trades of (effect on proposer + effect on partner) / 2,
as [estimate, 95% low, 95% high, p, se].
Terms in win probability (H3, descriptive): the partner's advantage D = effect on the partner -
effect on the proposer, and the least-squares slope of D on the proposer's lead (public VP, and
true VP, clipped to -3..+3).
Every interval resamples the self-play games the trades come from (`game`), not single trades:
trades of one game are not independent.
Sensitivity (user, 2026-12-17; DEVIATIONS 14): blocking offers after the cancel keeps the proposer from making
another trade instead, so its measured gain is an upper bound. `--offers-after free` plays the rest of that turn under
the normal rules in both branches: every seat keeps the offers and cards it had used that turn (the proposer may go on
offering up to its caps, and once it used all three offers nothing changes). Per trade `offers_used` (the proposer's
offers that turn, this one included) and `extra` (confirmed trades in the rest of that turn, mean over the copies,
with and without the trade), and in the summary `offers_left` (share of trades whose proposer had offers left) and
`substitution` (extra trades without minus with the trade). The primary H1 test uses the blocked rows.
Rows go to results/counterfactual.jsonl: the summary and every trade with its context and game, `offers_after`
"blocked" or "free".
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy/torch/fastcatan load (see common.py)

import argparse
import copy
import json

import fastcatan as fc
import numpy as np
import torch

from common import MAX_OFFERS, ROOT, A, TradeRules, run
from evaluate import load
from metrics import boot_test, ols_slope

BATCH = 512  # rollout games per BatchedEnv: the rollouts of several trades when --rollouts is small

rng = np.random.default_rng(0)


def collect(agent, n):
    """n trades about to be confirmed, with the turn of that moment and the game they come from, drawn uniformly
    from a quarter of all trades in whole games (every batch is played to the end, so late trades count)."""
    found, seed = [], 0
    while len(found) < n:
        rules = TradeRules(64, True)

        def grab(env, obs, mask, seat, status, actions):
            for i in np.flatnonzero((actions >= A.TRADE_CONFIRM_BASE) & (actions < A.TRADE_CONFIRM_BASE + 4)):
                if rng.random() < 0.25:  # spread over games
                    found.append(dict(snapshot=env.snapshot(int(i)), proposer=int(seat[i]),
                                      partner=int(actions[i] - A.TRADE_CONFIRM_BASE), turn=int(rules.turn[i]),
                                      game=64 * seed + int(i), offers=rules.offers[i].tolist(),
                                      adds=rules.adds[i].tolist()))  # what each seat used that turn

        env = fc.BatchedEnv(64, seed=5_000 + seed)
        env.reset()
        run([agent] * 4, env, rules, on_step=grab)
        seed += 1
    return [found[i] for i in sorted(rng.choice(len(found), n, replace=False))]


def mix(z):
    """splitmix64's finalizer, a bijection of uint64 (wraps around)."""
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


class Paired:
    """Plays `agent`'s own action distribution (agent.probs), drawing move n of game i from a uniform that
    depends only on seeds[i] and n: games with the same seed draw the same uniforms, move for move."""

    def __init__(self, agent, seeds):
        self.agent, self.key = agent, mix(seeds.astype(np.uint64) ^ np.uint64(0x243F6A8885A308D3))
        self.moves = np.zeros(len(seeds), np.uint64)

    def act(self, env, idx, obs, mask, seat, rules):
        cdf = np.cumsum(self.agent.probs(env, idx, obs, mask, seat, rules), 1, dtype=np.float64)
        u = (mix(self.key[idx] + self.moves[idx]) >> np.uint64(11)) * 2.0**-53  # in [0, 1)
        self.moves[idx] += np.uint64(1)
        actions = (cdf <= u[:, None] * cdf[:, -1:]).sum(1)  # the first action whose cdf passes u
        assert mask[np.arange(len(idx)), actions].all()
        return actions.astype(np.uint32), None


def branches(trades, k, first, free=False):
    """The rollout games of `trades`, before their first move: per trade k games that confirm it, then k that
    cancel it. Returns env, rules, the first moves and the seed of each game. Copy j of trade `first` + t has
    seed (first + t) * 1_000_003 + j in both branches. The rules allow no other offer for the rest of the turn,
    or with `free` the offers and cards each seat had left that turn."""
    n = 2 * k * len(trades)
    env = fc.BatchedEnv(n, seed=first)
    env.load_snapshots(np.stack([np.frombuffer(t["snapshot"], np.uint8) for t in trades]).repeat(2 * k, 0))
    seeds = (np.arange(first, first + len(trades), dtype=np.uint64)[:, None] * np.uint64(1_000_003)
             + np.tile(np.arange(k, dtype=np.uint64), 2)).ravel()
    env.reseed(seeds)
    moves = np.concatenate([np.r_[np.full(k, A.TRADE_CONFIRM_BASE + t["partner"]), np.full(k, A.TRADE_CANCEL)]
                            for t in trades]).astype(np.uint32)
    rules = TradeRules(n, True)
    rules.turn[:] = np.repeat([t["turn"] for t in trades], 2 * k)
    if free:  # the counters of that moment (TradeRules resets them when the turn ends)
        rules.offers[:] = np.repeat([t["offers"] for t in trades], 2 * k, 0)
        rules.adds[:] = np.repeat([t["adds"] for t in trades], 2 * k, 0)
    else:
        rules.offers[:] = MAX_OFFERS  # every seat, until the turn ends (TradeRules resets the counters then)
    return env, rules, moves, seeds


def rollout_agent(agent):
    """The agent that plays the rollouts: AlphaZero without search (its network), any other agent as it is."""
    if not getattr(agent, "n_sims", 0):
        return agent
    roll = copy.copy(agent)
    roll.n_sims = 0
    return roll


def effects(agent, trades, k, first, free=False):
    """Per trade, the win rate per seat with the trade minus without it, over k pairs of rollouts: (trades, 4),
    and the confirmed trades in the rest of that turn, mean over the copies with and without it: (trades, 2)."""
    env, rules, moves, seeds = branches(trades, k, first, free)
    env.step(moves, np.zeros(env.num_envs, np.uint8))
    turn, extra = rules.turn.copy(), np.zeros(env.num_envs)

    def count(env, obs, mask, seat, status, actions):
        extra[:] += ((status[:, 0] == 0) & (status[:, 2] == turn) & (actions >= A.TRADE_CONFIRM_BASE)
                     & (actions < A.TRADE_CONFIRM_BASE + 4))

    won = run([Paired(agent, seeds)] * 4, env, rules, on_step=count)[:, 1][:, None] == np.arange(4)
    won = won.reshape(len(trades), 2, k, 4).mean(2)
    return won[:, 0] - won[:, 1], extra.reshape(len(trades), 2, k).mean(2)


def trade_row(trade, d, extra):
    outsiders = [s for s in range(4) if s not in (trade["proposer"], trade["partner"])]
    return dict(context(trade), game=trade["game"], proposer=float(d[trade["proposer"]]),
                partner=float(d[trade["partner"]]), outsiders=float(d[outsiders].mean()),
                offers_used=trade["offers"][trade["proposer"]], extra=[round(float(e), 4) for e in extra])


def context(trade):
    env = fc.Env()
    env.load_snapshot(trade["snapshot"])
    public = [env.player_vp_public(s) for s in range(4)]
    true = [env.player_vp(s) for s in range(4)]
    lead = lambda vp, s: vp[s] - max(v for t, v in enumerate(vp) if t != s)
    return dict(turn=env.turn_count, proposer_lead=lead(public, trade["proposer"]),
                partner_lead=lead(public, trade["partner"]), proposer_lead_true=lead(true, trade["proposer"]),
                partner_lead_true=lead(true, trade["partner"]),
                gives=sum(env.trade_give(r) for r in range(5)), gets=sum(env.trade_want(r) for r in range(5)))


def summarize(rows):
    """Mean effects, the share of trades both partners gain from, and the partner's advantage D by lead, each
    interval from resampling whole games (metrics.boot_test)."""
    games = np.array([r["game"] for r in rows])
    mean = lambda x: lambda w: (w * x).sum() / w.sum()
    ci = lambda x: boot_test(games, mean(x))[:3]  # [mean, 95% low, 95% high]
    summary = {k: ci(np.array([r[k] for r in rows])) for k in ("proposer", "partner", "outsiders")}
    summary["both_gain"] = round(float(np.mean([r["proposer"] > 0 and r["partner"] > 0 for r in rows])), 3)
    summary["trader_gain"] = boot_test(games, mean(np.array([(r["proposer"] + r["partner"]) / 2 for r in rows])))
    D = np.array([r["partner"] - r["proposer"] for r in rows])
    summary["partner_advantage"] = ci(D)
    for sfx in ("", "_true"):
        lead = np.clip([r["proposer_lead" + sfx] for r in rows], -3, 3).astype(float)
        summary["advantage_slope" + sfx] = boot_test(games, lambda w: ols_slope(lead, D, w))
    summary["games"] = len(np.unique(games))
    if all("extra" in r for r in rows):
        summary["offers_left"] = round(float(np.mean([r["offers_used"] < MAX_OFFERS for r in rows])), 3)
        summary["extra_trades"] = {b: ci(np.array([r["extra"][j] for r in rows])) for j, b in enumerate(("with", "without"))}
        summary["substitution"] = ci(np.array([r["extra"][1] - r["extra"][0] for r in rows]))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("agent")
    p.add_argument("--trades", type=int, default=1000)
    p.add_argument("--rollouts", type=int, default=40, help="pairs per trade (one game per branch)")
    p.add_argument("--offers-after", choices=["blocked", "free"], default="blocked",
                   help="the rest of the trade's turn: no offers (primary), or the normal rules (sensitivity)")
    args = p.parse_args()
    torch.manual_seed(0)  # PPO samples its moves with torch's RNG
    agent = load(args.agent)
    roll = rollout_agent(agent)  # AlphaZero: the search picks the trades, the network plays the rollouts

    rows, trades = [], collect(agent, args.trades)
    m = max(1, BATCH // (2 * args.rollouts))  # trades per batch
    for c in range(0, len(trades), m):
        chunk = trades[c:c + m]
        for trade, d, x in zip(chunk, *effects(roll, chunk, args.rollouts, c, args.offers_after == "free")):
            rows.append(trade_row(trade, d, x))
        if (c + m) // 100 > c // 100 or c + m >= len(trades):
            print(f"{len(rows)} trades done", flush=True)
    summary = summarize(rows)
    print(f"{len(rows)} trades from {summary['games']} games; every interval resamples whole games")
    print("change in win probability from a trade [mean, 95% CI]:")
    for k in ("proposer", "partner", "outsiders"):
        print(f"  {k:>9}: {summary[k]}")
    print(f"  trades where proposer and partner both gain: {summary['both_gain']}")
    print(f"H1 trade effect, (proposer + partner) / 2 [estimate, 95% low, 95% high, p, se]: {summary['trader_gain']}")
    print(f"partner's advantage D = partner - proposer [mean, 95% CI]: {summary['partner_advantage']}")
    print(f"slope of D per VP of the proposer's lead [estimate, 95% low, 95% high, p]: "
          f"public {summary['advantage_slope']} | true {summary['advantage_slope_true']}")
    print(f"offers after the trade: {args.offers_after}; proposer had offers left in {summary['offers_left']} of "
          f"trades; trades later that turn with / without it {summary['extra_trades']}")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "counterfactual.jsonl", "a") as f:
        f.write(json.dumps(dict(agent=args.agent, fastcatan=fc.__version__, rollouts=args.rollouts,
                                offers_after=args.offers_after, summary=summary, trades=rows)) + "\n")


if __name__ == "__main__":
    main()
