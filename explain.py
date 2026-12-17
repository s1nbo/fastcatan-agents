"""Exploratory tests for thesis Chapter 5: why do PPO and DQN trade differently? (Not part of EXPERIMENTS.md.)

    python explain.py margins CKPT --games 2000
    python explain.py probe CKPT --states 1000
    python explain.py greedy CKPT --games 4000 --b2-games 4000          # PPO only
    python explain.py profile CKPT --games 2000 [--trades off]
    python explain.py dynamics CKPT --games 1000                        # one earlier checkpoint per call
    python explain.py crossplay PPO DQN --games 2400 --logs x.A02.fcev x.A13.fcev
    python explain.py logfit LOG.fcev [LOG.fcev ...] --name ppo
    python explain.py probesplit CKPT --states 1000
    python explain.py payable CKPT --games 4000
    python explain.py tradeeffect CKPT --n-trades 300 --rollouts 40
    python explain.py threat2x2 CKPT --states 1000
    python explain.py robberfit CKPT --games 2400
    python explain.py h4logs LOG.fcev [LOG.fcev ...] --name ppo
    python explain.py h4payable CKPT --games 4000

Every row goes to results/explain.jsonl (key "test"), never to the files of the primary tests, and every test is
reported as exploratory, outside the Holm family (results/final/DEVIATIONS.md, 9 and 10). Fixed on 2026-12-11, after the
primary PPO and DQN results were seen; each test states its hypothesis before it is run.

What each test asks:
- margins (action selection). A trade is worth about nothing to the partner (counterfactual.py: partner -0.2 pp
  for PPO, -0.1 pp for DQN), so most answers are close calls. PPO samples its answer from its policy, DQN takes
  the argmax: on close calls PPO accepts often, DQN almost never. At every real answer in self-play this reads the
  decision margin, PPO logit(accept) - logit(decline) and DQN Q(accept) - Q(decline) (the return is +1 / -1, so
  half of DQN's margin is about the change in win probability it expects), and whether accepting is the argmax
  (`greedy`). fastCatan lets a responder accept an offer it cannot pay and logs that as a decline, so most logged
  answers are not decisions at all: everything below is on the answers R could pay (`payable`), with the
  payable share and what the agent picks on the others reported first. Gives the margins' quantiles, acceptance
  as played and as the argmax would play, by the
  proposer's lead, the responder's own lead and the stage, the logistic slopes of metrics.py for both, and an OLS of the
  margin in SD units on gap_p, gap_o, terms, stage and the responder's hand: what each learner weighs, also
  where DQN's argmax hides it.
- probe. probe.py's states and offers (the same states as its run), read as margins and as P(accept), with a new
  stage edit: every seat gets a city (city_up_bytes; stage +1, every lead unchanged) or loses one. Slopes of
  margin and P(accept) on P's lead (P's city +-1), on T's lead (T's city +-1) and on the stage (all seats +-1).
- greedy (PPO). PPO playing the argmax of its policy: self-play with event logs (metrics.summarize) and B2. If
  greedy PPO trades like DQN, the action selection explains the difference.
- profile (strategy). Self-play: actions per seat and game by type, cards discarded on 7s, ports, what each seat's
  first two settlements produce (distinct resources, pips per resource), game length, and the winner's points by
  source. --trades off: the same games without player trades. Whose economy needs player trades?
- dynamics. metrics.summarize on self-play logs of an earlier checkpoint: when did the difference appear?
- crossplay. PPO against DQN without player trades (the crossplay run had them), and from the crossplay logs the
  offers, answers and trades between the two learners by direction: does DQN win the crossplay by playing better
  or by trading?
- logfit (existing logs, no new games). acceptance ~ gap_p + gap_o + terms + stage (+ the responder's hand): does
  H4's stage slope keep its sign once the common threat (the better outsider's lead) and the responder's hand are
  in the model? acceptance ~ the responder's own lead + terms, and acceptance by own lead: do players far behind
  accept more? (The logs have each seat's hand size but not its cards, so payability enters only through the hand.)
- probesplit (added 2026-12-11, after the other tests). probe.py's own lead probe (its states, offers and edits, Largest Army included), with the lead slope
  split by edit: city edits move the proposer's points and production together, the army edit moves only points.
  Which edit carries probe.py's lead slope? Also the raw change in P(accept) per edit against the unedited state.
Robustness checks after external feedback (2026-12-11, DEVIATIONS.md 10; results/final/run_robust.sh):
- payable. H2 and H4 again on the answers the responder could pay, with the hand as covariate, next to
  metrics.summarize's all-answers statistics (H2-H4 as defined, H3 included) on the same games. The primary tests stay
  as they were defined; this is a robustness column. On neighbouring checkpoints it stands in for more seeds.
- tradeeffect. counterfactual.py's single-trade effect for any checkpoint, rows to explain.jsonl.
- threat2x2. Common rival or own deficit: T, R, both or neither get a city.
- robberfit. Robber placement against the leader with the production a hex blocks as covariate, and the hit rate
  of a robber that always blocks the most opponent production.
Second feedback (2026-12-11, DEVIATIONS.md 11):
- probesplit now replays probe.py's loop exactly (third-player edits included, for the module RNG), so its rows are
  probe.py's rows and only the split is new (`exact` in the row).
- h4logs / h4payable. Test of Chapter 5's reading of H4 ("late in the game a player that is behind has nothing left
  to protect"): logistic acceptance ~ lead + terms + stage + deficit + stage x deficit (+ hand), deficit = minus the
  responder's own lead; predicted stage x deficit > 0. On the existing logs (all answers) and on payable answers.
Slopes are [estimate, 95% low, 95% high, p, se] from a bootstrap over games (probe: over states).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy/torch/fastcatan load (see common.py)

import argparse
import json
import math
import platform
import re
import time
from collections import defaultdict
from pathlib import Path

import fastcatan as fc
import numpy as np
import torch
from fastcatan.events import read_events

import probe as pr
from alphabeta import HEX_NODES
from common import ROOT, UNPAYABLE, A, TradeRules, one_hot, run
from evaluate import load, match, per_seat
from metrics import BOOT, F, E, boot_test, logistic, rate, summarize

BATCH, SEED = 64, 5_000  # self-play batches of margins and profile: batch b plays the boards of SEED + b
PAYABLE_SEED = 7_000  # boards of `payable` (one BatchedEnv of all its games)
EVAL_SEED = 2026  # evaluate.py's boards (greedy, dynamics, crossplay)
LEADS = range(-3, 4)
PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
CATS = {"settlement": range(A.SETTLE_BASE, A.CITY_BASE), "city": range(A.CITY_BASE, A.ROAD_BASE),
        "road": range(A.ROAD_BASE, A.ROLL_DICE), "discard": range(A.DISCARD_BASE, A.MOVE_ROBBER_BASE),
        "maritime": range(A.TRADE_BASE, A.BUY_DEV), "buy_dev": range(A.BUY_DEV, A.PLAY_KNIGHT),
        "knight": range(A.PLAY_KNIGHT, A.PLAY_ROAD_BUILDING), "other_dev": range(A.PLAY_ROAD_BUILDING, A.TRADE_ADD_GIVE_BASE),
        "offer": range(A.TRADE_OPEN, A.TRADE_ACCEPT), "accept": range(A.TRADE_ACCEPT, A.TRADE_DECLINE),
        "confirm": range(A.TRADE_CONFIRM_BASE, A.TRADE_CANCEL)}
CAT_OF = np.full(fc.NUM_ACTIONS, -1)
for k, r in enumerate(CATS.values()):
    CAT_OF[list(r)] = k


def save(row):
    (ROOT / "results").mkdir(exist_ok=True)
    row = dict(row, fastcatan=fc.__version__, torch=torch.__version__, host=platform.node(), date=time.strftime("%Y-%m-%d %H:%M"))
    with open(ROOT / "results" / "explain.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row)[:3000], flush=True)


def clip(x):
    return int(np.clip(x, -3, 3))


def answer_features(vp, P, R):
    """(gap_p, gap_o, proposer's lead, responder's own lead), as metrics.py defines them (public VP, clipped)."""
    out = max(vp[s] for s in range(4) if s not in (P, R))
    return (clip(vp[P] - vp[R]), clip(out - vp[R]), clip(vp[P] - max(vp[s] for s in range(4) if s != P)),
            clip(vp[R] - max(vp[s] for s in range(4) if s != R)))


def margin_fn(agent):
    """f(obs, mask) -> (accept minus decline: PPO logits or DQN Q-values, accepting is the argmax of the legal moves)."""
    net = getattr(agent, "policy", None) or getattr(agent, "q", None)
    if net is None:
        raise SystemExit("margins need a PPO or DQN checkpoint")
    dev = next(net.parameters()).device

    @torch.no_grad()
    def f(obs, mask):
        mask = mask.copy()  # the trade rules mask an accept R cannot pay (DEVIATIONS 12): read the net's margin anyway
        mask[:, A.TRADE_ACCEPT] |= mask[:, A.TRADE_DECLINE]
        out = net(torch.from_numpy(obs).to(dev)).masked_fill(~torch.from_numpy(mask).to(dev), -1e9).cpu().numpy()
        return out[:, A.TRADE_ACCEPT] - out[:, A.TRADE_DECLINE], out.argmax(1) == A.TRADE_ACCEPT

    return f


def boot_vec(groups, stat, k, reps=BOOT):
    """boot_test for a statistic with k components: one list [estimate, low, high, p, se] per component."""
    ids, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(0)
    est = np.asarray(stat(np.ones(len(groups))), float)
    boot = np.array([stat(rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))[inverse].astype(float))
                     for _ in range(reps)])
    out = []
    for j in range(k):
        se = boot[:, j].std()
        p = math.erfc(abs(est[j]) / se / math.sqrt(2)) if se > 0 else None  # as metrics.boot_test
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
        out.append([round(float(est[j]), 4), round(float(lo), 4), round(float(hi), 4),
                    None if p is None else float(f"{p:.3g}"), round(float(se), 5)])
    return out


def ols(game, X, y, reps=BOOT):
    """OLS coefficients of y on the columns of X (with a constant), each with a game bootstrap."""
    X1 = np.column_stack([np.ones(len(y)), X])

    def coef(w):
        return np.linalg.solve(X1.T @ (X1 * w[:, None]) + 1e-9 * np.eye(X1.shape[1]), X1.T @ (w * y))[1:]

    return boot_vec(game, coef, X.shape[1], reps)


def logit_fit(game, X, y, reps=BOOT):
    """Logistic coefficients of y on the columns of X, game bootstrap; rows with the same game and covariates are
    collapsed first (the same likelihood, as metrics.logistic_slopes does)."""
    if len(y) < 20 or not 0 < y.sum() < len(y):
        return None
    keys, inverse = np.unique(np.column_stack([game, X]), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = np.bincount(inverse).astype(float)
    yc, Xc, gc = np.bincount(inverse, y) / count, keys[:, 1:], keys[:, 0]
    full = logistic(Xc, yc, count)
    return boot_vec(gc, lambda w: logistic(Xc, yc, w * count, full, iters=8)[1:], X.shape[1], reps)


def by_value(x, yes, values):
    return {str(v): rate(int(yes[x == v].sum()), int((x == v).sum())) for v in values if (x == v).any()}


def selfplay(agent, games, on_step=None, trades=True, seed=SEED):
    """Self-play in batches of BATCH games, batch b on the boards of seed + b; on_step(b, env, obs, mask, seat,
    status, actions) before every step. Returns (batch, env, final status) per batch."""
    out = []
    for b in range(-(-games // BATCH)):
        n = min(BATCH, games - b * BATCH)
        env = fc.BatchedEnv(n, seed=seed + b)
        env.reset()
        step = None if on_step is None else (lambda *x, b=b: on_step(b, *x))
        out.append((b, env, run([agent] * 4, env, TradeRules(n, trades), on_step=step)))
    return out


# ---------------------------------------------------------------------------------------------------- margins
def margins(args):
    torch.manual_seed(0)
    agent = load(args.ckpt)
    f = margin_fn(agent)
    unit = "logit" if hasattr(agent, "policy") else "Q"
    rows = []  # game, margin, greedy, taken, payable, gap_p, gap_o, lead, own, terms, stage, hand of R

    def grab(b, env, obs, mask, seat, status, actions):
        idx = np.flatnonzero((status[:, 0] == 0) & mask[:, A.TRADE_DECLINE])  # every answer, payable or not
        if not len(idx):
            return
        snaps = np.empty((env.num_envs, len(env.snapshot(0))), np.uint8)
        env.save_snapshots(snaps)
        hands = snaps[:, pr.RES: pr.RES + 20].reshape(-1, 4, 5)  # [game, seat, resource]
        m, greedy = f(obs[idx], mask[idx])
        for k, i in enumerate(map(int, idx)):
            R, P = int(seat[i]), env.trade_proposer(i)
            assert P != R and mask[i, A.TRADE_DECLINE]
            vp = [env.player_vp_public(i, s) for s in range(4)]
            give, want = ([get(i, r) for r in range(5)] for get in (env.trade_give, env.trade_want))
            payable = all(hands[i, R, r] >= want[r] for r in range(5))  # else the engine turns an accept into a decline
            rows.append((b * BATCH + i, m[k], greedy[k], actions[i] == A.TRADE_ACCEPT, payable,
                         *answer_features(vp, P, R), np.log((sum(give) + 0.5) / (sum(want) + 0.5)), max(vp),
                         env.player_handsize(i, R)))

    selfplay(agent, args.games, grab)
    d = np.array(rows, float)
    pay = d[:, 4] == 1
    out = dict(test="margins", agent=args.ckpt, games=args.games, answers=len(d), unit=unit,
               payable_share=round(float(pay.mean()), 4),
               chose_accept=rate(int(d[:, 3].sum()), len(d)),  # an offer R cannot pay is a forced decline (DEVIATIONS 12)
               logged_accept=rate(int((d[:, 3] * pay).sum()), len(d)),  # what metrics.py counts as accepts
               unpayable=dict(chose_accept=rate(int(d[~pay, 3].sum()), int((~pay).sum())),
                              margin_quantiles={str(q): round(float(np.percentile(d[~pay, 1], q)), 4)
                                                for q in (5, 25, 50, 75, 95)} if (~pay).any() else None))
    d = d[pay]  # from here on: answers R could pay, the real decisions
    game, m, greedy, taken = d[:, 0].astype(int), d[:, 1], d[:, 2], d[:, 3]
    gap_p, gap_o, lead, own, terms, stage, hand = (d[:, j] for j in range(5, 12))
    sd = m.std()
    out.update(payable=len(d), accept_rate=rate(int(taken.sum()), len(d)), greedy_accept_rate=rate(int(greedy.sum()), len(d)),
               margin_mean=round(float(m.mean()), 4), margin_sd=round(float(sd), 4),
               margin_quantiles={str(q): round(float(np.percentile(m, q)), 4) for q in (5, 25, 50, 75, 95)},
               margin_positive=round(float((m > 0).mean()), 4))
    if unit == "Q":
        out["dwin_quantiles"] = {k: round(v / 2, 4) for k, v in out["margin_quantiles"].items()}  # ~ change in P(win)
        out["dwin_within"] = {str(t): round(float((np.abs(m) / 2 < t).mean()), 4) for t in (0.005, 0.01, 0.02)}
    else:
        p = 1 / (1 + np.exp(-m))  # P(accept) among accept and decline
        out["p_accept_quantiles"] = {str(q): round(float(np.percentile(p, q)), 4) for q in (5, 25, 50, 75, 95)}
        out["p_accept_within"] = {f"{lo}-{1 - lo:.1f}": round(float(((p > lo) & (p < 1 - lo)).mean()), 4) for lo in (0.1, 0.2, 0.3)}
    for name, y in (("taken", taken), ("greedy", greedy)):
        out[f"{name}_by_lead"] = by_value(lead, y, LEADS)
        out[f"{name}_by_own_lead"] = by_value(own, y, LEADS)
        out[f"{name}_by_stage"] = by_value(stage, y, range(2, 10))
        fits = logit_fit(game, np.column_stack([gap_p, gap_o, terms]), y, args.reps)
        out[f"{name}_split"] = dict(zip(("gap_p", "gap_o", "terms"), fits)) if fits else None
        fits = logit_fit(game, np.column_stack([lead, terms, stage]), y, args.reps)
        out[f"{name}_lead_stage"] = dict(zip(("lead", "terms", "stage"), fits)) if fits else None
    X = np.column_stack([gap_p, gap_o, terms, stage, hand])
    out["margin_ols_sd"] = dict(zip(("gap_p", "gap_o", "terms", "stage", "hand"), ols(game, X, m / sd, args.reps)))
    out["margin_ols_own_sd"] = dict(zip(("own_lead", "terms"), ols(game, np.column_stack([own, terms]), m / sd, args.reps)))
    save(out)


# ------------------------------------------------------------------------------------------------------ probe
def all_up(snapshot):
    """Every seat: one settlement becomes a city (city_up_bytes), so the stage rises by 1 and no lead changes."""
    for s in range(4):
        snapshot = snapshot and pr.city_up_bytes(snapshot, s)
    return snapshot


def all_down(snapshot):
    """Every seat: one city goes back to a settlement (city_down)."""
    for s in range(4):
        snapshot = snapshot and pr.city_down(snapshot, s)
    return snapshot


def probe(args):
    torch.manual_seed(0)  # as probe.py: its collect() then gives the same states
    agent = load(args.ckpt)
    f = margin_fn(agent)
    edits = {"none": lambda s, P, R, T: s, "P+1": lambda s, P, R, T: pr.city_up(s, P),
             "P-1": lambda s, P, R, T: pr.city_down(s, P), "T+1": lambda s, P, R, T: pr.city_up_bytes(s, T),
             "T-1": lambda s, P, R, T: pr.city_down(s, T), "all+1": lambda s, P, R, T: all_up(s),
             "all-1": lambda s, P, R, T: all_down(s)}
    rows = []
    for s, snapshot in enumerate(pr.collect(agent, args.states)):
        choice = pr.pick(snapshot)
        if not choice:
            continue
        P, R = choice[:2]
        T = pr.third_player(snapshot, P, R)
        base = None
        for name, edit in edits.items():
            edited = edit(snapshot, P, R, T)
            if edited is None:
                continue
            offers = {ratio: pr.offer(edited, *choice, *size) for ratio, size in pr.OFFERS.items()}
            if not all(offers.values()):
                if name == "none":
                    break
                continue
            x = dict(state=s, edit=name, offers=offers, lead_P=pr.public_lead(edited, P),
                     lead_T=pr.public_lead(edited, T), stage=pr.stage_of(edited),
                     **{f"income_{k}": pr.income(edited, X) for k, X in (("P", P), ("T", T), ("R", R))})
            base = base or x
            if name.startswith("all"):
                assert x["lead_P"] == base["lead_P"] and x["lead_T"] == base["lead_T"], "the stage edit moved a lead"
            rows.append(x)
    base = {r["state"]: r for r in rows if r["edit"] == "none"}
    for r in rows:
        b = base[r["state"]]
        r.update({f"d{k}": r[k] - b[k] for k in ("lead_P", "lead_T", "stage", "income_P", "income_T", "income_R")})
    flat = [(r, ratio) for r in rows for ratio in pr.OFFERS]
    snaps = [r["offers"][ratio] for r, ratio in flat]
    pa, mg = [], []
    for env, idx, obs, mask, seat, rules in pr.batches(snaps):
        pa.append(agent.probs(env, idx, obs, mask, seat, rules)[:, A.TRADE_ACCEPT])
        mg.append(f(obs, mask)[0])
    pa, mg = np.concatenate(pa), np.concatenate(mg)
    col = lambda k: np.array([r[k] for r, _ in flat])
    st, edit, ratio = col("state").astype(int), col("edit"), np.array([q for _, q in flat])
    group = st * len(pr.OFFERS) + np.array([list(pr.OFFERS).index(q) for q in ratio])
    out = dict(test="probe", agent=args.ckpt, states=len(base),
               edits={e: int((edit == e).sum() // len(pr.OFFERS)) for e in edits},
               by_edit_1for1={e: dict(p_accept=pr.ci(pa[(edit == e) & (ratio == "1 for 1")]),
                                      margin=pr.ci(mg[(edit == e) & (ratio == "1 for 1")]))
                              for e in edits if ((edit == e) & (ratio == "1 for 1")).sum() >= 20})
    for name, keep, x, z in (("lead", ("none", "P+1", "P-1"), "dlead_P", "dincome_P"),
                             ("third", ("none", "T+1", "T-1"), "dlead_T", "dincome_T"),
                             ("stage", ("none", "all+1", "all-1"), "dstage", "dincome_R")):
        m = np.isin(edit, keep) & np.isin(st, st[np.isin(edit, keep[1:])])  # states with a usable edit
        for label, y in (("p_accept", pa), ("margin", mg)):
            out[f"{name}_slope_{label}"] = pr.fe_slope(st[m], group[m], col(x)[m], col(z)[m], y[m]) if m.any() else None
    save(out)


# ----------------------------------------------------------------------------------------------------- greedy
class Greedy:
    """A PPO agent that plays the argmax of its policy instead of sampling from it."""

    def __init__(self, agent):
        self.agent, self.name = agent, agent.name + "_greedy"
        self.dev = next(agent.policy.parameters()).device

    @torch.no_grad()
    def logits(self, obs, mask):
        return self.agent.policy(torch.from_numpy(obs).to(self.dev)).masked_fill(
            ~torch.from_numpy(mask).to(self.dev), -1e9)

    def act(self, env, idx, obs, mask, seat, rules):
        return self.logits(obs, mask).argmax(1).cpu().numpy().astype(np.uint32), None

    def probs(self, env, idx, obs, mask, seat, rules):
        return one_hot(self.logits(obs, mask).argmax(1).cpu().numpy())


def greedy(args):
    agent = load(args.ckpt)
    if not hasattr(agent, "policy"):
        raise SystemExit("greedy is for PPO checkpoints (DQN already plays the argmax)")
    g, label = Greedy(agent), args.ckpt + ":greedy"
    path = ROOT / "results" / "final" / "logs" / "explain" / f"greedy_{Path(args.ckpt).parent.name}.fcev"
    path.parent.mkdir(parents=True, exist_ok=True)
    a, b, truncated, played = match(g, g, args.games, EVAL_SEED, events=str(path), labels=(label, label))
    out = dict(test="greedy", agent=args.ckpt, selfplay=dict(games=played, truncated=truncated),
               metrics=summarize(sorted(path.parent.glob(path.stem + ".A*.fcev")), "ppo_greedy"))
    a, b, truncated, played = match(g, g, args.b2_games, EVAL_SEED, True, False)
    p, ci = per_seat(a, played)
    out["b2"] = dict(games=played, a_wins=a, b_wins=b, truncated=truncated, a_per_seat=p, ci95=list(ci))
    save(out)


# ---------------------------------------------------------------------------------------------------- profile
def setup_profile(env):
    """Per seat, from its settlements once the setup is over: (distinct resources, pips per resource [5])."""
    out = []
    for s in range(4):
        pips = np.zeros(5)
        for n in range(fc.NUM_NODES):
            v = env.node(n)
            if v & 3 and v >> 2 == s:
                for h in np.flatnonzero(HEX_NODES[n]):  # HEX_NODES is [node, hex]
                    if env.hex_resource(int(h)) < 5:
                        pips[env.hex_resource(int(h))] += PIPS.get(env.hex_number(int(h)), 0)
        out.append(((pips > 0).sum(), pips))
    return out


def profile(args):
    torch.manual_seed(0)
    agent = load(args.ckpt)
    trades = args.trades == "on"
    counts = defaultdict(lambda: np.zeros((4, len(CATS))))  # game -> [seat, category]
    setup = {}  # game -> setup_profile

    def grab(b, env, obs, mask, seat, status, actions):
        for i in np.flatnonzero(status[:, 0] == 0):
            a, g = int(actions[i]), b * BATCH + int(i)
            if CAT_OF[a] >= 0:
                counts[g][seat[i], CAT_OF[a]] += 1
            if a == A.ROLL_DICE and g not in setup:
                setup[g] = setup_profile(pr.scratch(env.snapshot(int(i))))

    per_seat_rows, winner_rows, sources, vp_all, ports, turns, truncated = [], [], [], [], [], [], 0
    for b, env, status in selfplay(agent, args.games, grab, trades):
        for i in range(env.num_envs):
            g, w = b * BATCH + i, int(status[i, 1])
            e = pr.scratch(env.snapshot(i))
            turns.append(int(status[i, 2]))
            ports.extend(bin(e.player_ports(s)).count("1") for s in range(4))
            vp_all.extend(e.player_vp(s) for s in range(4))
            per_seat_rows.extend(counts[g])
            if status[i, 4] or not 0 <= w < 4:
                truncated += 1
                continue
            winner_rows.append(counts[g][w])
            nodes = [e.node(n) for n in range(fc.NUM_NODES)]
            S = sum(v & 3 == 1 and v >> 2 == w for v in nodes)
            C = sum(v & 3 == 2 and v >> 2 == w for v in nodes)
            army, road = 2 * (e.largest_army_owner == w), 2 * (e.longest_road_owner == w)
            sources.append((S, 2 * C, army, road, e.player_vp(w) - S - 2 * C - army - road))
    ps, wr, src = np.array(per_seat_rows), np.array(winner_rows).reshape(-1, len(CATS)), np.array(sources, float).reshape(-1, 5)
    dist = np.array([x[0] for v in setup.values() for x in v])
    pips = np.array([x[1] for v in setup.values() for x in v])
    out = dict(test="profile", agent=args.ckpt, trades=trades, games=args.games, truncated=truncated,
               turns_mean=round(float(np.mean(turns)), 1), final_vp_per_seat=round(float(np.mean(vp_all)), 2),
               per_seat={c: round(float(ps[:, k].mean()), 3) for k, c in enumerate(CATS)},
               winner={c: round(float(wr[:, k].mean()), 3) for k, c in enumerate(CATS)} if len(wr) else None,
               winner_vp_sources={c: round(float(src[:, k].mean()), 3) for k, c in
                                  enumerate(("settlements", "cities", "army", "road", "dev_vp"))} if len(src) else None,
               ports_per_seat=round(float(np.mean(ports)), 3),
               setup=dict(distinct_resources=round(float(dist.mean()), 3),
                          distinct_share={str(k): round(float((dist == k).mean()), 3) for k in range(1, 6)},
                          pips_per_resource=dict(zip(("brick", "lumber", "wool", "grain", "ore"),
                                                     np.round(pips.mean(0), 3).tolist())),
                          pips_total=round(float(pips.sum(1).mean()), 3)))
    save(out)


# --------------------------------------------------------------------------------------------------- dynamics
def dynamics(args):
    torch.manual_seed(EVAL_SEED)  # as evaluate.py (PPO samples its moves with torch's RNG)
    agent = load(args.ckpt)
    run_name, step = Path(args.ckpt).parent.name, int(re.findall(r"\d+", Path(args.ckpt).stem)[-1])
    path = ROOT / "results" / "final" / "logs" / "explain" / f"dyn_{run_name}_{step:012d}.fcev"
    path.parent.mkdir(parents=True, exist_ok=True)
    a, b, truncated, played = match(agent, agent, args.games, EVAL_SEED, events=str(path), labels=(args.ckpt, args.ckpt))
    save(dict(test="dynamics", agent=args.ckpt, run=run_name, step=step, truncated=truncated,
              metrics=summarize(sorted(path.parent.glob(path.stem + ".A*.fcev")), f"dyn_{run_name}_{step}")))


# -------------------------------------------------------------------------------------------------- crossplay
def crossplay(args):
    torch.manual_seed(EVAL_SEED)
    a, b = load(args.ppo, seed=1), load(args.dqn, seed=2)
    out = dict(test="crossplay", a=args.ppo, b=args.dqn)
    if args.games:
        aw, bw, truncated, played = match(a, b, args.games, EVAL_SEED, False, False)
        p, ci = per_seat(aw, played)
        out["no_player_trades"] = dict(games=played, a_wins=aw, b_wins=bw, truncated=truncated, a_per_seat=p,
                                       ci95=list(ci))
    if args.logs:  # who trades with whom in the crossplay logs (seat names = checkpoint paths)
        offers, answers, trades, games = defaultdict(int), defaultdict(lambda: [0, 0]), defaultdict(int), 0
        for path in args.logs:
            for game in read_events(path).games():
                games += 1
                names = game.agents
                for row in game.rows:
                    kind, P, X = row[F["event_type"]], row[F["proposer"]], row[F["actor"]]
                    if kind == E.TRADE_OPEN:
                        offers[names[P]] += 1
                    elif kind in (E.TRADE_ACCEPT, E.TRADE_DECLINE):
                        answers[f"{names[X]} <- {names[P]}"][0] += kind == E.TRADE_ACCEPT
                        answers[f"{names[X]} <- {names[P]}"][1] += 1
                    elif kind == E.TRADE_CONFIRM:
                        trades[f"{names[P]} -> {names[row[F['partner']]]}"] += 1
        out["logs"] = dict(games=games, offers_per_game={k: round(v / games, 2) for k, v in offers.items()},
                           accept={k: rate(*v) for k, v in answers.items()},
                           trades_per_game={k: round(v / games, 3) for k, v in trades.items()})
    save(out)


# ----------------------------------------------------------------------------------------------------- logfit
def logfit(args):
    rows, games = [], 0  # game, yes, gap_p, gap_o, lead, own, terms, stage, hand of R
    for path in args.logs:
        for game in read_events(path).games():
            on = game.meta.get("trades", [True] * 4)
            g, games = games, games + 1
            for row in game.rows:
                kind, P, R = row[F["event_type"]], row[F["proposer"]], row[F["actor"]]
                if kind not in (E.TRADE_ACCEPT, E.TRADE_DECLINE) or not on[R]:
                    continue
                vp = row[F["public_vp"]: F["public_vp"] + 4].astype(int)
                gets, gives = int(row[F["give"]: F["give"] + 5].sum()), int(row[F["want"]: F["want"] + 5].sum())
                rows.append((g, kind == E.TRADE_ACCEPT, *answer_features(vp, P, R), np.log((gets + 0.5) / (gives + 0.5)),
                             int(vp.max()), int(row[F["handsize"] + R])))
    d = np.array(rows, float)
    game, yes = d[:, 0].astype(int), d[:, 1]
    gap_p, gap_o, lead, own, terms, stage, hand = (d[:, j] for j in range(2, 9))
    out = dict(test="logfit", name=args.name, logs=[str(p) for p in args.logs], games=games, answers=len(d),
               accept_by_own_lead=by_value(own, yes, LEADS), accept_by_stage=by_value(stage, yes, range(2, 10)),
               hand_by_stage={str(s): round(float(hand[stage == s].mean()), 2) for s in range(2, 10) if (stage == s).any()})
    for key, cols, X in (("stage_threat", ("gap_p", "gap_o", "terms", "stage"), [gap_p, gap_o, terms, stage]),
                         ("stage_threat_hand", ("gap_p", "gap_o", "terms", "stage", "hand"),
                          [gap_p, gap_o, terms, stage, np.minimum(hand, 15)]),
                         ("own_lead", ("own_lead", "terms"), [own, terms])):
        fits = logit_fit(game, np.column_stack(X), yes, args.reps)
        out[key] = dict(zip(cols, fits)) if fits else None
    save(out)


# ------------------------------------------------------------------------------------------------- probesplit
def probesplit(args):
    """probe.py's lead probe split by edit, on probe.py's own dataset: the loop below is probe.py's (its states, its
    picks, its P edits and its third-player edits, in its order), so the module RNG draws the same numbers and every
    (state, edit, offer) row is probe.py's. Only the P edits are used here; the third-player edits run for the RNG."""
    torch.manual_seed(0)  # as probe.py
    agent = load(args.ckpt)
    rows = []
    for s, snapshot in enumerate(pr.collect(agent, args.states)):  # probe.py main(), unchanged order of RNG use
        choice = pr.pick(snapshot)
        if not choice:
            continue
        pr.check_layout(snapshot)
        P, R = choice[:2]
        for name, edit in pr.EDITS.items():
            edited = edit(snapshot, P, R)
            if edited is None:
                continue
            offers = {ratio: pr.offer(edited, *choice, *size) for ratio, size in pr.OFFERS.items()}
            if not all(offers.values()):
                if name == "none":
                    break
                continue
            rows.append(dict(state=s, edit=name, offers=offers, lead=pr.public_lead(edited, P), income=pr.income(edited, P)))
        if not rows or rows[-1]["state"] != s:
            continue
        T = pr.third_player(snapshot, P, R)
        for name, edit in pr.THIRD_EDITS.items():  # for the RNG only (probe.py's third-player probe)
            edited = edit(snapshot, T)
            if edited is not None:
                {ratio: pr.offer(edited, *choice, *size) for ratio, size in pr.OFFERS.items()}
    base = {r["state"]: r for r in rows if r["edit"] == "none"}
    for r in rows:
        r["dlead"], r["dincome"] = r["lead"] - base[r["state"]]["lead"], r["income"] - base[r["state"]]["income"]
    flat = [(r, q) for r in rows for q in pr.OFFERS]
    pa = pr.p_accept(agent, [r["offers"][q] for r, q in flat])
    st, edit = np.array([r["state"] for r, _ in flat]), np.array([r["edit"] for r, _ in flat])
    ratio = np.array([q for _, q in flat])
    x, z = (np.array([r[k] for r, _ in flat], float) for k in ("dlead", "dincome"))
    group = st * len(pr.OFFERS) + np.array([list(pr.OFFERS).index(q) for q in ratio])
    out = dict(test="probesplit", exact=True, agent=args.ckpt, states=len(base),
               edits={e: int((edit == e).sum() // len(pr.OFFERS)) for e in pr.EDITS},
               army_up=sum(r["edit"] == "army" and r["dlead"] > 0 for r in rows),
               army_down=sum(r["edit"] == "army" and r["dlead"] < 0 for r in rows))
    for name, keep in (("all", tuple(pr.EDITS)), ("cities", ("none", "city+1", "city-1")), ("army", ("none", "army"))):
        m = np.isin(edit, keep)
        out[f"lead_slope_{name}"] = pr.fe_slope(st[m], group[m], x[m], z[m], pa[m])
    none = {(s_, q_): p_ for s_, q_, e_, p_ in zip(st, ratio, edit, pa) if e_ == "none"}
    for e in ("city+1", "city-1", "army"):  # raw change of P(accept) per point of P's lead, no covariate
        m = edit == e
        d = np.array([(p_ - none[s_, q_]) / x_ for s_, q_, p_, x_ in zip(st[m], ratio[m], pa[m], x[m])])
        out[f"raw_per_point_{e}"] = pr.ci(d) if len(d) else None
    save(out)

# ------------------------------------------------------------------------------------------- robustness (feedback)
def ckpt_step(ckpt):
    return int(re.findall(r"\d+", Path(ckpt).stem)[-1])


def payable(args):
    """Self-play with event logs (metrics.summarize: the primary statistics as defined) and, in the same games, every
    answer with whether the responder could pay: the H2 and H4 fits again on the payable answers only."""
    torch.manual_seed(EVAL_SEED)  # PPO samples its moves with torch's RNG
    agent = load(args.ckpt)
    run_name, step = Path(args.ckpt).parent.name, ckpt_step(args.ckpt)
    path = ROOT / "results" / "final" / "logs" / "explain" / f"payable_{run_name}_{step:012d}_{args.games}.fcev"
    path.parent.mkdir(parents=True, exist_ok=True)
    n = args.games
    env = fc.BatchedEnv(n, seed=PAYABLE_SEED)
    env.enable_log(fc.log.LOG_ALL, capacity_per_env=256)
    env.reset()
    size, rows = len(env.snapshot(0)), []  # game, yes (accept chosen), payable, gap_p, gap_o, lead, own, terms, stage, hand

    def grab(env, obs, mask, seat, status, actions):
        idx = np.flatnonzero((status[:, 0] == 0) & mask[:, A.TRADE_DECLINE])  # every answer, payable or not
        if not len(idx):
            return
        snaps = np.empty((n, size), np.uint8)
        env.save_snapshots(snaps)
        hands = snaps[:, pr.RES: pr.RES + 20].reshape(-1, 4, 5)
        for i in map(int, idx):
            R, P = int(seat[i]), env.trade_proposer(i)
            vp = [env.player_vp_public(i, s) for s in range(4)]
            give, want = ([get(i, r) for r in range(5)] for get in (env.trade_give, env.trade_want))
            rows.append((i, actions[i] == A.TRADE_ACCEPT, all(hands[i, R, r] >= want[r] for r in range(5)),
                         *answer_features(vp, P, R), np.log((sum(give) + 0.5) / (sum(want) + 0.5)), max(vp),
                         env.player_handsize(i, R)))

    with fc.events.EventWriter(path, agents=[args.ckpt] * 4, meta=dict(trades=[True] * 4, unpayable=UNPAYABLE)) as writer:
        status = run([agent] * 4, env, TradeRules(n, True), events=writer, on_step=grab)
    m = summarize([path], f"payable_{run_name}_{step}")
    out = dict(test="payable", agent=args.ckpt, run=run_name, step=step, games=n, truncated=int(status[:, 4].sum()),
               all_answers={**{k: m[k] for k in ("offers_per_game", "trades_per_game", "trade_terms_slope",
                                                 "offer_terms_slope")}, **m["all_answers"]},  # metrics' all-answers fits
               metrics_payable={k: m[k] for k in ("payable_share", "accept_rate", "accept_by_lead", "lead_slope",
                                                  "split_slope_proposer", "split_slope_outsider", "stage_slope")})
    d = np.array(rows, float)
    pay = d[:, 2] == 1
    out["payable_share"] = round(float(pay.mean()), 4)
    hand15 = np.minimum(d[:, 9], 15)  # hand of R, capped as in logfit
    for name, keep, y in (("all_answers_with_hand", np.ones(len(d), bool), d[:, 1] * d[:, 2]),  # = what the logs count
                          ("payable", pay, d[:, 1])):
        g, yy = d[keep, 0].astype(int), y[keep]
        gap_p, gap_o, lead, own, terms, stage = (d[keep, j] for j in range(3, 9))
        hand = hand15[keep]
        res = dict(answers=int(keep.sum()), accept_rate=rate(int(yy.sum()), len(yy)),
                   accept_by_lead=by_value(lead, yy, LEADS), accept_by_stage=by_value(stage, yy, range(2, 10)))
        fits = (("h2", ("lead", "terms"), [lead, terms]), ("h2_hand", ("lead", "terms", "hand"), [lead, terms, hand]),
                ("h4", ("lead", "terms", "stage"), [lead, terms, stage]),
                ("h4_hand", ("lead", "terms", "stage", "hand"), [lead, terms, stage, hand]),
                ("split", ("gap_p", "gap_o", "terms"), [gap_p, gap_o, terms]))
        for key, cols, X in fits:
            if name == "all_answers_with_hand" and "hand" not in cols:
                continue  # the versions without the hand are metrics.summarize's (all_answers above)
            f = logit_fit(g, np.column_stack(X), yy, args.reps)
            res[key] = dict(zip(cols, f)) if f else None
        out[name] = res
    save(out)


def tradeeffect(args):
    """counterfactual.py's single-trade effect for one checkpoint, fewer trades, rows to explain.jsonl."""
    import counterfactual as cf

    torch.manual_seed(0)  # as counterfactual.py
    agent = load(args.ckpt)
    roll = cf.rollout_agent(agent)  # AZ: the network plays the rollouts, as in counterfactual.py
    trades, rows = cf.collect(agent, args.n_trades), []
    m = max(1, cf.BATCH // (2 * args.rollouts))
    for c in range(0, len(trades), m):
        chunk = trades[c:c + m]
        for trade, d, x in zip(chunk, *cf.effects(roll, chunk, args.rollouts, c, args.offers_after == "free")):
            rows.append(cf.trade_row(trade, d, x))
    save(dict(test="tradeeffect", agent=args.ckpt, run=Path(args.ckpt).parent.name, step=ckpt_step(args.ckpt),
              trades=len(rows), rollouts=args.rollouts, offers_after=args.offers_after, summary=cf.summarize(rows)))


def fe_ols(state, group, X, y, reps=BOOT):
    """OLS of y on the columns of X with a fixed effect per group, bootstrapped over states: [est, lo, hi, p, se] each."""
    _, inv = np.unique(group, return_inverse=True)
    demean = lambda v: v - (np.bincount(inv, v) / np.bincount(inv))[inv]
    Xd = np.column_stack([demean(np.asarray(x, float)) for x in X])
    yd = demean(np.asarray(y, float))

    def coef(w):
        return np.linalg.solve(Xd.T @ (Xd * w[:, None]) + 1e-9 * np.eye(Xd.shape[1]), Xd.T @ (w * yd))

    return boot_vec(np.asarray(state), coef, Xd.shape[1], reps)


def threat2x2(args):
    """Common rival or own deficit? On probe.py's states and offers, the stronger outsider T, the responder R, both or
    neither get a city (city_up_bytes). R's own deficit (most public VP among the others minus R's) and T's points
    move apart: T+1 raises both, R+1 lowers the deficit only, T+1 and R+1 raise T's points at an unchanged deficit.
    Fixed-effects regressions (state x ratio) of P(accept) and of the margin on the change of the deficit and of T's
    points, then also on the change of P's lead (PPO responds to it, and T+1 or R+1 can lower it), and with the
    changes in expected cards per roll of T and R as covariates (a city also produces). Only states where all four
    cells are usable."""
    torch.manual_seed(0)
    agent = load(args.ckpt)
    f = margin_fn(agent)
    cells = {"none": (0, 0), "T+1": (1, 0), "R+1": (0, 1), "TR+1": (1, 1)}
    rows = []
    for s, snapshot in enumerate(pr.collect(agent, args.states)):
        choice = pr.pick(snapshot)
        if not choice:
            continue
        P, R = choice[:2]
        T = pr.third_player(snapshot, P, R)
        state_rows = []
        for name, (dt, dr) in cells.items():
            edited = snapshot
            if dt:
                edited = edited and pr.city_up_bytes(edited, T)
            if dr:
                edited = edited and pr.city_up_bytes(edited, R)
            offers = edited and {q: pr.offer(edited, *choice, *size) for q, size in pr.OFFERS.items()}
            if not offers or not all(offers.values()):
                break
            e = pr.scratch(edited)
            vp = [e.player_vp_public(x) for x in range(4)]
            state_rows.append(dict(state=s, cell=name, offers=offers, deficit=max(vp[x] for x in range(4) if x != R) - vp[R],
                                   vp_T=vp[T], lead_P=pr.public_lead(edited, P),
                                   income_T=pr.income(edited, T), income_R=pr.income(edited, R)))
        if len(state_rows) == len(cells):
            rows.extend(state_rows)
    base = {r["state"]: r for r in rows if r["cell"] == "none"}
    for r in rows:
        r.update({f"d{k}": r[k] - base[r["state"]][k] for k in ("deficit", "vp_T", "lead_P", "income_T", "income_R")})
    flat = [(r, q) for r in rows for q in pr.OFFERS]
    pa, mg = [], []
    for env, idx, obs, mask, seat, rules in pr.batches([r["offers"][q] for r, q in flat]):
        pa.append(agent.probs(env, idx, obs, mask, seat, rules)[:, A.TRADE_ACCEPT])
        mg.append(f(obs, mask)[0])
    pa, mg = np.concatenate(pa), np.concatenate(mg)
    col = lambda k: np.array([r[k] for r, _ in flat], float)
    st, cell, ratio = col("state").astype(int), np.array([r["cell"] for r, _ in flat]), np.array([q for _, q in flat])
    group = st * len(pr.OFFERS) + np.array([list(pr.OFFERS).index(q) for q in ratio])
    out = dict(test="threat2x2", agent=args.ckpt, states=len(base),
               cell_means={c: dict(p_accept=pr.ci(pa[cell == c]), d_deficit=round(float(col("ddeficit")[cell == c].mean()), 3),
                                   d_vp_T=round(float(col("dvp_T")[cell == c].mean()), 3),
                                   d_lead_P=round(float(col("dlead_P")[cell == c].mean()), 3)) for c in cells})
    specs = (("deficit_threat", ("deficit", "vp_T"), [col("ddeficit"), col("dvp_T")]),
             ("with_lead_P", ("deficit", "vp_T", "lead_P"), [col("ddeficit"), col("dvp_T"), col("dlead_P")]),
             ("with_income", ("deficit", "vp_T", "lead_P", "income_T", "income_R"),
              [col("ddeficit"), col("dvp_T"), col("dlead_P"), col("dincome_T"), col("dincome_R")]))
    for key, names, X in specs:
        for label, y in (("p_accept", pa), ("margin", mg)):
            out[f"{key}_{label}"] = dict(zip(names, fe_ols(st, group, X, y, args.reps)))
    save(out)


def clogit(sets, chosen, weight=None, start=None, iters=25):
    """Conditional logit with several covariates: P(j chosen in set s) proportional to exp(beta . x_j).
    sets: one [candidates, k] array per choice; chosen: the index picked; weight per choice."""
    k = sets[0].shape[1]
    weight = np.ones(len(sets)) if weight is None else weight
    X = np.concatenate(sets)
    sid = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    xc = np.array([s[c] for s, c in zip(sets, chosen)])
    beta = np.zeros(k) if start is None else start.copy()
    for _ in range(iters):
        u = X @ beta
        e = np.exp(u - u.max())
        z = np.bincount(sid, e)
        p = e / z[sid]
        m1 = np.column_stack([np.bincount(sid, p * X[:, j]) for j in range(k)])
        grad = (weight[:, None] * (xc - m1)).sum(0)
        Xc = X - m1[sid]
        w = (weight[sid] * p)[:, None]
        info = (Xc * w).T @ Xc + 1e-9 * np.eye(k)
        beta = beta + np.linalg.solve(info, grad)
    return beta


def robberfit(args):
    """The robber null with production: at every robber move of the agent's self-play where one opponent L has the
    most public VP, among the legal hexes with a building of an opponent: the chosen hex against leader_on (L has a
    building there), opp_pips (opponents' buildings on the hex, a city counting twice, times the pips of its number:
    the production the robber blocks), own_on (the mover has a building there) and victims (opponents on the hex).
    Conditional logits with leader_on alone and with the production terms; and the hit rate on the leader of a
    robber that always blocks the most opponent production (ties shared), against the observed one."""
    torch.manual_seed(0)
    agent = load(args.ckpt)
    sets, chosen, games, hits, greedy_hits, uniform = [], [], [], [], [], []

    def grab(b, env, obs, mask, seat, status, actions):
        for i in np.flatnonzero((status[:, 0] == 0) & (actions >= A.MOVE_ROBBER_BASE) & (actions < A.STEAL_BASE)):
            i, me = int(i), int(seat[i])
            vp = np.array([env.player_vp_public(i, s) for s in range(4)])
            L = int(vp.argmax())
            if (vp == vp.max()).sum() > 1 or L == me:
                continue
            e = pr.scratch(env.snapshot(i))
            build = np.zeros((19, 4))  # building weight per hex and seat (settlement 1, city 2)
            for nd in range(fc.NUM_NODES):
                v = e.node(nd)
                if v & 3:
                    build[np.flatnonzero(HEX_NODES[nd]), v >> 2] += v & 3
            opp = [s for s in range(4) if s != me]
            cand = [h for h in range(19) if mask[i, A.MOVE_ROBBER_BASE + h] and build[h, opp].sum() > 0]
            pick_ = int(actions[i] - A.MOVE_ROBBER_BASE)
            if pick_ not in cand or len(cand) < 2:
                continue
            pips = np.array([PIPS.get(e.hex_number(h), 0) for h in cand], float)
            x = np.column_stack([build[cand, L] > 0, build[np.ix_(cand, opp)].sum(1) * pips / 10,
                                 build[cand, me] > 0, (build[np.ix_(cand, opp)] > 0).sum(1)]).astype(float)
            sets.append(x)
            chosen.append(cand.index(pick_))
            games.append(b * BATCH + i)
            hits.append(x[cand.index(pick_), 0])
            best = x[:, 1] == x[:, 1].max()
            greedy_hits.append(x[best, 0].mean())
            uniform.append(x[:, 0].mean())

    selfplay(agent, args.games, grab)
    games, hits, greedy_hits, uniform = (np.array(v, float) for v in (games, hits, greedy_hits, uniform))
    mean = lambda v: lambda w: (w * v).sum() / w.sum()
    out = dict(test="robberfit", agent=args.ckpt, games=args.games, moves=len(sets),
               hit_rate=boot_test(games, mean(hits))[:3], uniform_null=boot_test(games, mean(uniform))[:3],
               production_greedy_null=boot_test(games, mean(greedy_hits))[:3])
    for key, cols in (("leader_only", [0]), ("with_production", [0, 1, 2, 3])):
        S = [s[:, cols] for s in sets]
        full = clogit(S, chosen)
        out[key] = dict(zip([("leader_on", "opp_pips", "own_on", "victims")[c] for c in cols],
                            boot_vec(games, lambda w: clogit(S, chosen, w, full, iters=6), len(cols), args.reps)))
    save(out)



# ----------------------------------------------------------------------------------------------- H4 explanation
H4_STAGES = {"early": (0, 5), "middle": (6, 7), "late": (8, 99)}
H4_OWN = {"behind": (-3, -1), "level": (0, 0), "ahead": (1, 3)}


def h4fits(game, yes, lead, terms, stage, own, hand, reps):
    """Does the rise of acceptance toward the end come from players who are behind? deficit = -own lead (clipped);
    the reading "a player behind has nothing left to protect" predicts deficit x stage > 0."""
    deficit = -own
    out = dict(answers=len(yes), accept_rate=rate(int(yes.sum()), len(yes)), table={})
    for sn, (slo, shi) in H4_STAGES.items():
        for on, (olo, ohi) in H4_OWN.items():
            m = (stage >= slo) & (stage <= shi) & (own >= olo) & (own <= ohi)
            out["table"][f"{sn}/{on}"] = rate(int(yes[m].sum()), int(m.sum()))
    for key, cols, X in (("interaction", ("lead", "terms", "stage", "deficit", "stage_x_deficit"),
                          [lead, terms, stage, deficit, stage * deficit]),
                         ("interaction_hand", ("lead", "terms", "stage", "deficit", "stage_x_deficit", "hand"),
                          [lead, terms, stage, deficit, stage * deficit, np.minimum(hand, 15)])):
        f = logit_fit(game, np.column_stack(X), yes, reps)
        out[key] = dict(zip(cols, f)) if f else None
    return out


def h4logs(args):
    """The H4 interaction on existing event logs (all answers, as the primary tests count them)."""
    rows, games = [], 0
    for path in args.logs:
        for game in read_events(path).games():
            on = game.meta.get("trades", [True] * 4)
            g, games = games, games + 1
            for row in game.rows:
                kind, P, R = row[F["event_type"]], row[F["proposer"]], row[F["actor"]]
                if kind not in (E.TRADE_ACCEPT, E.TRADE_DECLINE) or not on[R]:
                    continue
                vp = row[F["public_vp"]: F["public_vp"] + 4].astype(int)
                gets, gives = int(row[F["give"]: F["give"] + 5].sum()), int(row[F["want"]: F["want"] + 5].sum())
                gp, go, lead, own = answer_features(vp, P, R)
                rows.append((g, kind == E.TRADE_ACCEPT, lead, np.log((gets + 0.5) / (gives + 0.5)), int(vp.max()), own,
                             int(row[F["handsize"] + R])))
    d = np.array(rows, float)
    save(dict(test="h4logs", name=args.name, logs=[str(p) for p in args.logs], games=games,
              **h4fits(d[:, 0].astype(int), d[:, 1], d[:, 2], d[:, 3], d[:, 4], d[:, 5], d[:, 6], args.reps)))


def h4payable(args):
    """The H4 interaction on the answers the responder could pay, from new self-play games (boards of PAYABLE_SEED,
    as `payable`)."""
    torch.manual_seed(EVAL_SEED)
    agent = load(args.ckpt)
    n = args.games
    env = fc.BatchedEnv(n, seed=PAYABLE_SEED)
    env.reset()
    size, rows = len(env.snapshot(0)), []

    def grab(env, obs, mask, seat, status, actions):
        idx = np.flatnonzero((status[:, 0] == 0) & mask[:, A.TRADE_DECLINE])  # every answer, payable or not
        if not len(idx):
            return
        snaps = np.empty((n, size), np.uint8)
        env.save_snapshots(snaps)
        hands = snaps[:, pr.RES: pr.RES + 20].reshape(-1, 4, 5)
        for i in map(int, idx):
            R, P = int(seat[i]), env.trade_proposer(i)
            give, want = ([get(i, r) for r in range(5)] for get in (env.trade_give, env.trade_want))
            if not all(hands[i, R, r] >= want[r] for r in range(5)):
                continue
            vp = [env.player_vp_public(i, s) for s in range(4)]
            gp, go, lead, own = answer_features(vp, P, R)
            rows.append((i, actions[i] == A.TRADE_ACCEPT, lead, np.log((sum(give) + 0.5) / (sum(want) + 0.5)), max(vp),
                         own, env.player_handsize(i, R)))

    status = run([agent] * 4, env, TradeRules(n, True), on_step=grab)
    d = np.array(rows, float)
    save(dict(test="h4payable", agent=args.ckpt, games=n, truncated=int(status[:, 4].sum()),
              **h4fits(d[:, 0].astype(int), d[:, 1], d[:, 2], d[:, 3], d[:, 4], d[:, 5], d[:, 6], args.reps)))

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="test", required=True)
    for name in ("margins", "probe", "greedy", "profile", "dynamics", "probesplit", "payable", "tradeeffect",
                 "threat2x2", "robberfit", "h4payable"):
        q = sub.add_parser(name)
        q.add_argument("ckpt")
        q.add_argument("--games", type=int, default=2000)
        q.add_argument("--states", type=int, default=1000)
        q.add_argument("--b2-games", type=int, default=4000)
        q.add_argument("--trades", choices=["on", "off"], default="on")
        q.add_argument("--reps", type=int, default=BOOT, help="bootstrap resamples")
        q.add_argument("--n-trades", type=int, default=300, help="tradeeffect: trades")
        q.add_argument("--rollouts", type=int, default=40)
        q.add_argument("--offers-after", choices=["blocked", "free"], default="blocked",
                       help="tradeeffect: the rest of the trade's turn without offers, or under the normal rules")
    q = sub.add_parser("crossplay")
    q.add_argument("ppo")
    q.add_argument("dqn")
    q.add_argument("--games", type=int, default=2400)
    q.add_argument("--logs", nargs="*", default=[])
    q = sub.add_parser("h4logs")
    q.add_argument("logs", nargs="+")
    q.add_argument("--name", required=True)
    q.add_argument("--reps", type=int, default=200, help="bootstrap resamples (10,000-game logs are large)")
    q = sub.add_parser("logfit")
    q.add_argument("logs", nargs="+")
    q.add_argument("--name", required=True)
    q.add_argument("--reps", type=int, default=200, help="bootstrap resamples (10,000-game logs are large)")
    args = p.parse_args()
    globals()[args.test](args)


if __name__ == "__main__":
    main()
