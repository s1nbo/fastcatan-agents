"""Offer probes (questions 1, 3 and 4): scripted offers at real game states.

    python probe.py runs/a/ckpt_01000.pt --states 1000 [--sims 0 64 256]

States come from the agent's own self-play: the turn owner P could start an offer, some opponent
R holds 2+ cards of one resource and P holds 2+ of another. On a copy of each state, P offers R
a trade (the other responders decline first) and the agent's probability that R accepts is read.
1. Sanity: a good offer for R (R gets 2 cards for 1) against a bad one (R gives 2 for 1).
2. Lead: P's victory points are changed in the game state itself, so every edited state is a
   legal position, the same for the network and for a search:
   - city+1: P upgrades one of its settlements to a city. P is given the cost first and the
     engine builds it, so P's hand ends as before (+1 VP).
   - city-1: one of P's cities goes back to a settlement (-1 VP).
   - army: Largest Army moves from an outsider (neither P nor R) to P (+2 VP), or from P to the
     outsider with more played knights (-2 VP); the two seats swap their played knights. The
     responder R never takes part (if R holds it, there is no army edit), so R's points never change.
   Edits that would give a seat 10 VP are skipped. The same offers at three ratios follow each
   edit. Lead slope: the change in P(accept) per VP of P's public lead, within a state and ratio,
   with the change in P's expected resource cards from the next roll (exact, over the dice
   outcomes) as a covariate, because a city also produces.
   Value check: the agent's own value for P at each edited state (P to act, before the offer)
   should rise with P's lead (network alone for search agents).
   by_stage: early (stage <= 5), middle (6, 7) and late (>= 8) states, stage = the highest public VP
   of the unedited state: P(accept) of the unedited 1-for-1 offer and the lead slope within the group.
3. Third player: T is the seat that is neither P nor R with more public VP (tie: the first clockwise
   after P). T gets city+1 (city_up_bytes: one of its settlements becomes a city in the state, no
   cards move) or city-1; no army edit, which would move the points of P, R or the other outsider.
   third_slope: the change in P(accept) per VP of T's public lead, within a state and ratio, with the
   change in T's expected cards per roll as covariate (predicted > 0: R trades more when T leads).
Search agents (AlphaZero) answer every probe once per budget of --sims (0 = network alone); a
searched answer is the improved policy averaged over SEARCHES searches.
Slopes are [estimate, 95% low, 95% high, p, se] from a bootstrap over states; other intervals are
95% bootstrap intervals of the mean over states. Rows go to results/probe.jsonl.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy/torch/fastcatan load (see common.py)

import argparse
import copy
import json
from collections import Counter

import fastcatan as fc
import numpy as np
import torch

from common import ADD, ROOT, A, TradeRules, observe, run
from evaluate import load
from metrics import boot_test

OFFERS = {"R gets 2 for 1": (2, 1), "1 for 1": (1, 1), "R gives 2 for 1": (1, 2)}  # (P gives, P asks)
SEARCHES = 8  # searches averaged per searched answer
CHUNK = 512  # answer states per batch (bounds the search trees held at once)
GRAIN, ORE = 3, 4
# Byte offsets in a fastCatan 2.2.3 snapshot (struct GameState, include/state.hpp); check_layout tests them.
NODE, DICE, RES, VP, KNIGHTS, SETTLE, CITY, ARMY, HAND, VP_PUBLIC, BANK = (0, 127, 134, 194, 202, 210, 214, 223,
                                                                           228, 236, 244)
rng = np.random.default_rng(0)


def collect(agent, n):
    """n snapshots where the turn owner may start an offer, drawn uniformly from 2% of all such moments
    in whole games (every batch of games is played to the end, so late-game states are not left out)."""
    states, seed = [], 0
    while len(states) < n:
        def grab(env, obs, mask, seat, status, actions):
            for i in np.flatnonzero((status[:, 0] == 0) & (status[:, 3] == seat) & mask[:, ADD].any(1)):
                if rng.random() < 0.02:
                    states.append(env.snapshot(int(i)))

        env = fc.BatchedEnv(64, seed=1_000 + seed)
        env.reset()
        run([agent] * 4, env, TradeRules(64, True), on_step=grab)
        seed += 1
    return [states[i] for i in sorted(rng.choice(len(states), n, replace=False))]


def scratch(snapshot):
    env = fc.Env()
    env.load_snapshot(snapshot)
    return env


def check_layout(snapshot):
    """Fail loudly if the offsets above do not match this fastCatan build."""
    env, b = scratch(snapshot), np.frombuffer(snapshot, np.uint8)
    bank = env.bank if not callable(env.bank) else [env.bank(r) for r in range(5)]
    ok = (all(b[NODE + n] == env.node(n) for n in range(fc.NUM_NODES)) and b[ARMY] == env.largest_army_owner
          and all(b[BANK + r] == bank[r] for r in range(5))
          and all(b[VP + p] == env.player_vp(p) and b[VP_PUBLIC + p] == env.player_vp_public(p)
                  and b[KNIGHTS + p] == env.player_knights_played(p)
                  and b[SETTLE + p] == env.player_settlement_count(p) and b[CITY + p] == env.player_city_count(p)
                  and b[HAND + p] == env.player_handsize(p)
                  and all(b[RES + 5 * p + r] == env.player_resource(p, r) for r in range(5)) for p in range(4)))
    assert ok, "snapshot layout differs from this fastCatan build: update the offsets in probe.py"


def city_up(snapshot, P, node=None):
    """+1 VP: P upgrades a settlement to a city (at `node`, or a random one), paid with cards added to its
    hand just before."""
    env, b = scratch(snapshot), bytearray(snapshot)
    if env.player_vp(P) > 8 or b[CITY + P] == 0 or b[BANK + GRAIN] < 2 or b[BANK + ORE] < 3:
        return None
    for r, k in ((GRAIN, 2), (ORE, 3)):
        b[RES + 5 * P + r] += k
        b[BANK + r] -= k
    b[HAND + P] += 5
    env.load_snapshot(bytes(b))
    mask = np.zeros(fc.NUM_ACTIONS, bool)
    env.action_mask_dense(mask)
    nodes = [n for n in range(fc.NUM_NODES) if mask[A.CITY_BASE + n]]
    if not nodes or (node is not None and node not in nodes):
        return None
    env.step(int(A.CITY_BASE + (rng.choice(nodes) if node is None else node)))
    return env.snapshot()


def city_up_bytes(snapshot, X, node=None):
    """+1 VP for any seat X (not only the one to act): one of its settlements (at `node`, or a random one)
    becomes a city, written into the state; no cards move. Gives the same state as city_up."""
    b = bytearray(snapshot)
    settlements = [n for n in range(fc.NUM_NODES) if b[NODE + n] == 1 | X << 2]
    if b[CITY + X] == 0 or b[VP + X] > 8 or not settlements or (node is not None and node not in settlements):
        return None
    n = int(rng.choice(settlements)) if node is None else node
    b[NODE + n] = 2 | X << 2
    b[CITY + X] -= 1
    b[SETTLE + X] += 1
    b[VP + X] += 1
    b[VP_PUBLIC + X] += 1
    return bytes(b)


def city_down(snapshot, P):
    """-1 VP: one of P's cities goes back to a settlement."""
    b = bytearray(snapshot)
    cities = [n for n in range(fc.NUM_NODES) if b[NODE + n] == 2 | P << 2]
    if not cities or b[SETTLE + P] == 0:
        return None
    b[NODE + int(rng.choice(cities))] = 1 | P << 2
    b[CITY + P] += 1
    b[SETTLE + P] -= 1
    b[VP + P] -= 1
    b[VP_PUBLIC + P] -= 1
    return bytes(b)


def army(snapshot, P, R):
    """+-2 VP: Largest Army moves from an outsider to P, or from P to the outsider with more played knights
    (ties at random). The responder R never takes part: if R holds it, None."""
    b = bytearray(snapshot)
    if b[ARMY] in (fc.NO_PLAYER, R):
        return None
    if b[ARMY] == P:
        Q = max((s for s in range(4) if s not in (P, R)), key=lambda s: (b[KNIGHTS + s], rng.random()))
        new, sign = Q, -1
    else:
        Q, new, sign = b[ARMY], P, 1
    if b[VP + new] > 7:  # the new owner must stay below 10
        return None
    b[KNIGHTS + P], b[KNIGHTS + Q] = b[KNIGHTS + Q], b[KNIGHTS + P]
    b[ARMY] = new
    for s, d in ((P, 2 * sign), (Q, -2 * sign)):
        b[VP + s] += d
        b[VP_PUBLIC + s] += d
    return bytes(b)


EDITS = {"none": lambda snapshot, P, R: snapshot, "city+1": lambda snapshot, P, R: city_up(snapshot, P),
         "city-1": lambda snapshot, P, R: city_down(snapshot, P), "army": army}
THIRD_EDITS = {"city+1": city_up_bytes, "city-1": city_down}  # on T; no army edit (it would move points of P, R or O)
STAGES = {"early": (0, 5), "middle": (6, 7), "late": (8, 99)}  # highest public VP of the unedited state


def public_lead(snapshot, P):
    env = scratch(snapshot)
    vp = [env.player_vp_public(s) for s in range(4)]
    return vp[P] - max(v for s, v in enumerate(vp) if s != P)


def stage_of(snapshot):
    env = scratch(snapshot)
    return max(env.player_vp_public(s) for s in range(4))


def third_player(snapshot, P, R):
    """T: the seat that is neither P nor R with more public VP; on a tie the first clockwise after P."""
    env = scratch(snapshot)
    outsiders = [(P + k) % 4 for k in (1, 2, 3) if (P + k) % 4 != R]
    return max(outsiders, key=env.player_vp_public)  # max keeps the first of equals


def income(snapshot, P):
    """P's expected resource cards from the next roll, over the exact dice outcomes (robber, bank included)."""
    b = bytearray(snapshot)
    b[DICE] = 0  # as if before the roll
    env = scratch(bytes(b))
    hand = env.player_handsize(P)
    return sum(p * (scratch(s).player_handsize(P) - hand) for p, s in env.enumerate_outcomes(A.ROLL_DICE))


def pick(snapshot):
    """(P, R, resource P gives, resource P asks for), with 2+ cards of each, or None."""
    env = scratch(snapshot)
    P = env.actor_to_act
    options = []
    for R in (s for s in range(4) if s != P):
        asks = max(range(5), key=lambda r: env.player_resource(R, r))
        gives = max((r for r in range(5) if r != asks), key=lambda r: env.player_resource(P, r))
        if env.player_resource(R, asks) >= 2 and env.player_resource(P, gives) >= 2:
            options.append((P, R, gives, asks))
    return options[rng.integers(len(options))] if options else None


def offer(snapshot, P, R, gives, asks, n_give, n_ask):
    """The game right after P offers n_give x `gives` for n_ask x `asks`, at R's answer."""
    env, mask = scratch(snapshot), np.zeros(fc.NUM_ACTIONS, bool)
    moves = [A.TRADE_ADD_GIVE_BASE + gives] * n_give + [A.TRADE_ADD_WANT_BASE + asks] * n_ask + [A.TRADE_OPEN]
    for a in moves:
        env.action_mask_dense(mask)
        if not mask[a]:
            return None
        env.step(a)
    while env.actor_to_act != R:  # responders before R decline
        env.action_mask_dense(mask)
        if env.actor_to_act == P or not mask[A.TRADE_DECLINE]:
            return None
        env.step(A.TRADE_DECLINE)
    env.action_mask_dense(mask)
    return env.snapshot() if mask[A.TRADE_ACCEPT] else None


def batches(snapshots):
    """(env, idx, obs, mask, seat, rules) per CHUNK of snapshots."""
    for k in range(0, len(snapshots), CHUNK):
        part = snapshots[k:k + CHUNK]
        n = len(part)
        env = fc.BatchedEnv(n, seed=0)
        env.load_snapshots(np.stack([np.frombuffer(s, np.uint8) for s in part]))
        obs, mask, seat, status = observe(env, n)
        rules = TradeRules(n, True)
        rules.apply(mask, seat, status[:, 2], obs)  # R holds the asked cards here: accept stays legal
        yield env, np.arange(n), obs, mask, seat, rules


def p_accept(agent, snapshots, searches=1):
    """The agent's P(accept) at each answer state, averaged over `searches` calls."""
    return np.concatenate([np.mean([agent.probs(*b)[:, A.TRADE_ACCEPT] for _ in range(searches)], 0)
                           for b in batches(snapshots)])


def values(agent, snapshots):
    """The agent's value for the seat to act."""
    return np.concatenate([np.asarray(agent.act(*b)[1], float) for b in batches(snapshots)])


def fe_slope(state, group, x, z, y):
    """Slope of y on x with covariate z and a fixed effect per group, bootstrapped over states."""
    _, inv = np.unique(group, return_inverse=True)
    demean = lambda v: v - (np.bincount(inv, v) / np.bincount(inv))[inv]
    X, Y = np.column_stack([demean(np.asarray(x, float)), demean(np.asarray(z, float))]), demean(np.asarray(y, float))
    if not X[:, 0].any():
        return None

    def stat(w):
        return np.linalg.solve(X.T @ (X * w[:, None]) + 1e-9 * np.eye(2), X.T @ (w * Y))[0]

    return boot_test(np.asarray(state), stat)


def ci(x):
    boot = x[rng.integers(len(x), size=(1000, len(x)))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("agent")
    p.add_argument("--states", type=int, default=300)
    p.add_argument("--sims", type=int, nargs="+", default=[0, 64, 256],
                   help="search budgets per answer, for search agents (0 = network alone)")
    args = p.parse_args()
    torch.manual_seed(0)  # PPO samples its moves with torch's RNG
    agent = load(args.agent)
    search = getattr(agent, "n_sims", 0) > 0

    def budget(n):
        a = copy.copy(agent)
        a.n_sims = n
        return a

    raw = budget(0) if search else agent

    rows = []  # one per usable (state, edit) of P: its offers at the three ratios, P's lead and income
    third = []  # one per usable edit of T: the same offers, T's lead and income, P's lead
    for s, snapshot in enumerate(collect(agent, args.states)):
        choice = pick(snapshot)
        if not choice:
            continue
        check_layout(snapshot)
        P, R = choice[:2]
        stage = stage_of(snapshot)
        for name, edit in EDITS.items():
            edited = edit(snapshot, P, R)
            if edited is None:
                continue
            offers = {ratio: offer(edited, *choice, *size) for ratio, size in OFFERS.items()}
            if not all(offers.values()):
                if name == "none":
                    break  # the unedited state is the baseline of the others
                continue
            rows.append(dict(state=s, edit=name, snapshot=edited, offers=offers, stage=stage,
                             lead=public_lead(edited, P), income=income(edited, P)))
        if not rows or rows[-1]["state"] != s:  # the unedited offers failed: no baseline
            continue
        T = third_player(snapshot, P, R)
        lead_T, income_T, lead_P = public_lead(snapshot, T), income(snapshot, T), public_lead(snapshot, P)
        for name, edit in THIRD_EDITS.items():
            edited = edit(snapshot, T)
            if edited is None:
                continue
            offers = {ratio: offer(edited, *choice, *size) for ratio, size in OFFERS.items()}
            if not all(offers.values()):
                continue
            third.append(dict(state=s, edit=name, snapshot=edited, offers=offers, stage=stage, T=T,
                              dlead_T=public_lead(edited, T) - lead_T, dincome_T=income(edited, T) - income_T,
                              dlead_P=public_lead(edited, P) - lead_P))
    base = {r["state"]: r for r in rows if r["edit"] == "none"}
    for r in rows:
        r["dlead"], r["dincome"] = r["lead"] - base[r["state"]]["lead"], r["income"] - base[r["state"]]["income"]
    state, dlead, dincome = (np.array([r[k] for r in rows], float) for k in ("state", "dlead", "dincome"))
    state = state.astype(int)
    edits = {e: dict(n=int(sum(r["edit"] == e for r in rows)),
                     dlead=round(float(np.mean([r["dlead"] for r in rows if r["edit"] == e] or [0])), 2),
                     dincome=round(float(np.mean([r["dincome"] for r in rows if r["edit"] == e] or [0])), 3))
             for e in EDITS}
    third_edits = {e: dict(n=int(sum(r["edit"] == e for r in third)),
                           **{k: round(float(np.mean([r[k] for r in third if r["edit"] == e] or [0])), 3)
                              for k in ("dlead_T", "dincome_T", "dlead_P")}) for e in THIRD_EDITS}
    print(f"{len(base)} usable states of {args.states}; per edit: n, mean change of P's lead, of P's cards per roll:")
    print("  " + "  ".join(f"{e} {v['n']} ({v['dlead']:+.2f} VP, {v['dincome']:+.3f})" for e, v in edits.items()))
    print(f"third player T, per edit: {third_edits}")

    value_slope = fe_slope(state, state, dlead, dincome, values(raw, [r["snapshot"] for r in rows]))
    print(f"value check: P's value per VP of its lead (should be > 0) {value_slope}  [estimate, 95% CI, p, se]")

    by_budget = {}
    for n in args.sims if search else ["network"]:
        who = budget(n) if search else agent
        searches = SEARCHES if search and n else 1
        flat = [(i, ratio) for i in range(len(rows)) for ratio in OFFERS]
        pa = p_accept(who, [rows[i]["offers"][ratio] for i, ratio in flat], searches)
        st, ratio = state[[i for i, _ in flat]], np.array([r for _, r in flat])
        edit = np.array([rows[i]["edit"] for i, _ in flat])
        x, z = dlead[[i for i, _ in flat]], dincome[[i for i, _ in flat]]
        stage = np.array([rows[i]["stage"] for i, _ in flat])
        group = st * len(OFFERS) + np.array([list(OFFERS).index(r) for r in ratio])  # state x ratio
        good, bad = (pa[(edit == "none") & (ratio == r)] for r in ("R gets 2 for 1", "R gives 2 for 1"))
        out = dict(sanity=dict(good=ci(good), bad=ci(bad), gap=ci(good - bad)),
                   by_edit={r: {e: ci(pa[(ratio == r) & (edit == e)]) if ((ratio == r) & (edit == e)).sum() >= 20
                                else None for e in EDITS} for r in OFFERS},
                   lead_slope=fe_slope(st, group, x, z, pa),
                   lead_slope_by_ratio={r: fe_slope(st[ratio == r], st[ratio == r], x[ratio == r], z[ratio == r],
                                                    pa[ratio == r]) for r in OFFERS})
        out["by_stage"] = {}
        for name, (lo, hi) in STAGES.items():
            m = (stage >= lo) & (stage <= hi)
            even = pa[m & (edit == "none") & (ratio == "1 for 1")]
            out["by_stage"][name] = dict(states=int(len(np.unique(st[m]))), p_accept_1for1=ci(even) if len(even) else None,
                                         lead_slope=fe_slope(st[m], group[m], x[m], z[m], pa[m]) if m.any() else None)

        # third-player probe: T's edits, with the unedited answers (the same offers) as baseline
        tflat = [(i, ratio) for i in range(len(third)) for ratio in OFFERS]
        tpa = p_accept(who, [third[i]["offers"][ratio] for i, ratio in tflat], searches)
        none = {(s_, r_): p_ for s_, r_, e_, p_ in zip(st, ratio, edit, pa) if e_ == "none"}
        tst = np.array([third[i]["state"] for i, _ in tflat] + [s_ for s_, _ in none], int)
        trt = np.array([r_ for _, r_ in tflat] + [r_ for _, r_ in none])
        ted = np.array([third[i]["edit"] for i, _ in tflat] + ["none"] * len(none))
        tx = np.array([third[i]["dlead_T"] for i, _ in tflat] + [0] * len(none), float)
        tz = np.array([third[i]["dincome_T"] for i, _ in tflat] + [0] * len(none), float)
        ty = np.r_[tpa, list(none.values())]
        keep = np.isin(tst, [r["state"] for r in third])  # states with at least one usable T edit
        tst, trt, ted, tx, tz, ty = (v[keep] for v in (tst, trt, ted, tx, tz, ty))
        tgroup = tst * len(OFFERS) + np.array([list(OFFERS).index(r) for r in trt], int)
        out["third_by_edit"] = {r: {e: ci(ty[(trt == r) & (ted == e)]) if ((trt == r) & (ted == e)).sum() >= 20
                                    else None for e in ("none", *THIRD_EDITS)} for r in OFFERS}
        out["third_slope"] = fe_slope(tst, tgroup, tx, tz, ty) if len(ty) else None
        out["third_slope_by_ratio"] = {r: fe_slope(tst[trt == r], tst[trt == r], tx[trt == r], tz[trt == r], ty[trt == r])
                                       if (trt == r).any() else None for r in OFFERS}
        by_budget[str(n)] = out
        label = f"{n} simulations" if search else "agent"
        print(f"[{label}] P(accept) good offer {out['sanity']['good']}  bad offer {out['sanity']['bad']}  "
              f"gap {out['sanity']['gap']}  [mean, 95% CI]")
        print(f"[{label}] P(accept) by edit:" + "".join(f"  {e}" for e in EDITS))
        for r in OFFERS:
            print(f"  {r:>16}:" + "".join(f"  {v[0]:.3f}" if v else "    -" for v in out["by_edit"][r].values()))
        print(f"[{label}] lead slope of P(accept) per VP {out['lead_slope']}; by ratio {out['lead_slope_by_ratio']}")
        print(f"[{label}] by stage {out['by_stage']}")
        print(f"[{label}] third player: slope per VP of T's lead (predicted > 0) {out['third_slope']}; "
              f"by ratio {out['third_slope_by_ratio']}")

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "probe.jsonl", "a") as f:
        f.write(json.dumps(dict(agent=args.agent, fastcatan=fc.__version__, states=len(base), edits=edits,
                                third_states=len({r["state"] for r in third}), third_edits=third_edits, value_slope=value_slope,
                                searches=SEARCHES if search else None, by_budget=by_budget)) + "\n")

if __name__ == "__main__":
    main()
