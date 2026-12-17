"""Trade metrics for the research question, from evaluation event logs.

    python evaluate.py vs A.pt A.pt --games 2400 --events results/a.fcev   # a.A02.fcev, a.A13.fcev
    python metrics.py results/a.A*.fcev --name a
    python metrics.py --verdicts a=A.pt b=B.pt   # primary tests, Holm-corrected

All files given form one dataset (run once per checkpoint / seed / algorithm for stability).
Threat is the proposer's lead: its public VP minus the best other seat's at that moment,
clipped to -3..+3. Keys ending in `_true` repeat a statistic with true VP (hidden VP cards
included); the agents cannot see others' hidden cards, so these are descriptive only.
Answers of trade-off seats are left out (they have to decline). So are, in logs written since 2026-12-17, the
answers to offers the responder could not pay (DEVIATIONS 12): its trade rules let a responder accept only
an offer whose cards it holds, so such an answer is a forced decline, logged as common.UNPAYABLE. Every
answer statistic below (acceptance, H2, the split, H4, partner choice, reciprocity, by pair) is over the
payable answers; `all_answers` repeats acceptance, H2 and H4 with every answer (a forced one as a decline).
- willingness: acceptance by lead (Wilson 95%); a logistic fit accept ~ lead + log(cards R gets /
  cards R gives), whose lead slope is H2's primary statistic; offers per turn by the turn owner's lead;
- common threat: accept ~ gap_p + gap_o + terms, gap_p = the proposer's VP minus the responder's and
  gap_o = the better outsider's VP minus the responder's (both clipped to -3..+3): split_slope_proposer
  (predicted < 0) and split_slope_outsider (predicted > 0);
- stage (the highest VP at the table, not clipped): accept ~ lead + terms + stage, whose stage slope is
  H4's primary statistic (predicted < 0); offers and confirmed trades per END_TURN by stage 2..9;
- choice of partner: when 2+ seats accept one offer and the proposer confirms one of them, a
  conditional logit of the choice on the acceptors' own leads (beta_c < 0: leaders are passed over).
  The terms are the same for every acceptor, so only the partner differs. Only offers whose acceptors
  differ in (clipped) lead count as choice sets (choice_sets, choice_sets_true): the others carry no
  information about beta_c;
- terms: cards the proposer gives per card it asks for, by lead, for offers and for trades; the
  least-squares slope of log(gives / asks) on lead over confirmed trades is H3's primary statistic
  (the same slope over offers is descriptive);
- reciprocity: acceptance when the proposer accepted an offer from this responder earlier in
  the same game, vs not;
- by agent: acceptance per (responder, proposer) pair, from the seat names in the logs;
- agent-side caps: share of turns with an offer in which the turn owner opened 3 offers (the cap),
  and in which its opened offers held 10+ cards (the compose cap; cards added to drafts it
  cancelled are not logged, so this share is a lower bound).
Slopes are [estimate, 95% low, 95% high, p, se]: the percentile interval and the two-sided p (normal
approximation with the bootstrap standard error se) come from BOOT resamples of whole games. Logistic
fits first collapse the answers with the same game and covariates into one row weighted by their count
(the same likelihood and fit, much faster on 10,000-game logs).
Benefit (trade-on vs trade-off seats) is printed from results/eval.jsonl. Rows go to
results/metrics.jsonl.

--verdicts NAME=CKPT ...: one row of primary tests per learner, Holm-corrected together
(results/verdicts.jsonl).
- H1: the single-trade effect, the mean change in win probability of the two trading partners
  (confirm vs cancel), from the counterfactual.py row of CKPT with the most trades (then the latest),
  bootstrapped over the games the trades come from. B2 (the 2v2 row of CKPT against itself in results/eval.jsonl with A
  trading and B not; exact binomial test among decided games) is printed as a secondary test.
- H2 (lead_slope), H3 (trade_terms_slope) and H4 (stage_slope): from the latest results/metrics.jsonl
  row named NAME.
- Descriptive, without a test: B3 (the 1v3 row of CKPT against itself, A alone without trading:
  a_per_seat - 0.25) and B_AB (Alpha-Beta alone against three CKPT, 1v3: its win rate with the learners
  trading minus without, interval d +- 1.96 sqrt(p1 (1 - p1) / n1 + p2 (1 - p2) / n2)).
"""

import argparse
import json
import math
from collections import defaultdict

import fastcatan as fc
import numpy as np
from fastcatan.events import read_events

from common import ROOT, UNPAYABLE, A, wilson

F = {k: v[0] for k, v in fc.EVENT_FIELDS.items()}
E = fc.log
LEADS = range(-3, 4)
BOOT = 1000  # bootstrap resamples of whole games
PREDICTED = {"H1": 1, "H2": -1, "H3": 1, "H4": -1}  # trade effect > 0, lead slope < 0, terms slope > 0, stage slope < 0


def lead(row, seat, field="public_vp"):
    vp = row[F[field]: F[field] + 4].astype(int)
    return int(np.clip(vp[seat] - np.delete(vp, seat).max(), -3, 3))


def leads(row, seat):
    """(public lead, true lead) of `seat`."""
    return lead(row, seat, "public_vp"), lead(row, seat, "true_vp")


def bundle(row, field):
    return int(row[F[field]: F[field] + 5].sum())


def stage(row, field="public_vp"):
    """The highest VP at the table (not clipped)."""
    return int(row[F[field]: F[field] + 4].max())


def gaps(row, proposer, responder, field="public_vp"):
    """(gap_p, gap_o): the proposer's VP and the better outsider's VP, each minus the responder's, clipped."""
    vp = row[F[field]: F[field] + 4].astype(int)
    outsider = max(vp[s] for s in range(4) if s not in (proposer, responder))
    return int(np.clip(vp[proposer] - vp[responder], -3, 3)), int(np.clip(outsider - vp[responder], -3, 3))


def read(paths):
    """Answers, offers, trades and turns over every game of every file.

    offers and trades: rows (game, lead, true lead, cards the proposer gives, cards it asks for, stage,
    true stage); turns: rows (game, lead, true lead, stage, true stage) of the turn owner at END_TURN;
    answers also hold gap_p, gap_o and stage (public and _true); choices: (game, acceptors'
    leads, their true leads, index of the one confirmed) for offers with 2+ acceptors;
    opened: (offers, cards) per (game, turn, proposer) with an offer."""
    answers, offers, trades, turns, choices, games = [], [], [], [], [], 0
    opened = defaultdict(lambda: [0, 0])
    for path in paths:
        for game in read_events(path).games():
            g, names, on = games, game.agents or ["?"] * 4, game.meta.get("trades", [True] * 4)
            marked = "unpayable" in game.meta  # logs since 2026-12-17 mark the answers R could not pay
            games += 1
            accepted = set()  # (i, j): i accepted an offer from j earlier in this game
            acceptors = []  # (seat, lead, true lead) of the accepts to the open offer
            for row in game.rows:
                kind, proposer, actor = row[F["event_type"]], row[F["proposer"]], row[F["actor"]]
                if kind == E.ACTION and row[F["action"]] == A.END_TURN:
                    turns.append((g, *leads(row, actor), stage(row), stage(row, "true_vp")))
                elif kind == E.TRADE_OPEN:
                    offers.append((g, *leads(row, proposer), bundle(row, "give"), bundle(row, "want"), stage(row),
                                   stage(row, "true_vp")))
                    acceptors = []
                    k = opened[g, row[F["turn"]], proposer]
                    k[0] += 1
                    k[1] += bundle(row, "give") + bundle(row, "want")
                elif kind in (E.TRADE_ACCEPT, E.TRADE_DECLINE, UNPAYABLE) and on[actor]:
                    yes = kind == E.TRADE_ACCEPT
                    public, true = leads(row, proposer)
                    gap_p, gap_o = gaps(row, proposer, actor)
                    gap_p_true, gap_o_true = gaps(row, proposer, actor, "true_vp")
                    answers.append(dict(game=g, lead=public, lead_true=true, yes=yes, gets=bundle(row, "give"),
                                        gives=bundle(row, "want"), reciprocal=(proposer, actor) in accepted,
                                        pair=(names[actor], names[proposer]), gap_p=gap_p, gap_o=gap_o,
                                        stage=stage(row), gap_p_true=gap_p_true, gap_o_true=gap_o_true,
                                        stage_true=stage(row, "true_vp"),
                                        payable=kind != UNPAYABLE if marked else None))
                    if yes:
                        accepted.add((actor, proposer))
                        acceptors.append((actor, *leads(row, actor)))
                elif kind == E.TRADE_CONFIRM:
                    trades.append((g, *leads(row, proposer), bundle(row, "give"), bundle(row, "want"), stage(row),
                                   stage(row, "true_vp")))
                    seats = [a[0] for a in acceptors]
                    if len(seats) >= 2 and row[F["partner"]] in seats:
                        choices.append((g, [a[1] for a in acceptors], [a[2] for a in acceptors],
                                        seats.index(row[F["partner"]])))
    return answers, offers, trades, turns, choices, list(opened.values()), games


def logistic(X, y, weight=None, start=None, iters=25):
    """Logistic regression weights [bias, ...] by Newton's method; `weight` per row (bootstrap counts)."""
    X = np.column_stack([np.ones(len(X)), X])
    weight = np.ones(len(X)) if weight is None else weight
    b = np.zeros(X.shape[1]) if start is None else start.copy()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve(X.T @ (X * (weight * p * (1 - p))[:, None]) + 1e-6 * np.eye(len(b)),
                             X.T @ (weight * (y - p)))
    return b


def logistic_slopes(game, X, yes, columns):
    """boot_test over games of the given coefficients (1 = first covariate) of logistic(X, yes).

    Answers with the same game and covariates are first collapsed into one row weighted by their count,
    with y = their share of accepts: the same likelihood, so the same fit, on far fewer rows."""
    keys, inverse = np.unique(np.column_stack([game, X]), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = np.bincount(inverse).astype(float)
    y, Xc, gc = np.bincount(inverse, yes) / count, keys[:, 1:], keys[:, 0]
    full = logistic(Xc, y, count)
    return [boot_test(gc, lambda w: logistic(Xc, y, w * count, full, iters=8)[j]) for j in columns]


def ols_slope(x, y, weight):
    """Weighted least-squares slope of y on x (nan if x does not vary)."""
    mean = lambda v: (weight * v).sum() / weight.sum()
    var = mean(x * x) - mean(x) ** 2
    return (mean(x * y) - mean(x) * mean(y)) / var if var > 1e-12 else float("nan")


def boot_test(groups, stat, reps=BOOT):
    """[estimate, 95% low, 95% high, two-sided p, se] of stat(row weights), resampling whole groups.

    stat gets one weight per row: ones for the estimate, how often the row's group was drawn for a
    resample. p uses the normal approximation with the bootstrap standard error."""
    ids, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(0)
    est = float(stat(np.ones(len(groups))))
    boot = np.array([stat(rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))[inverse].astype(float))
                     for _ in range(reps)])
    boot = boot[np.isfinite(boot)]
    if not np.isfinite(est) or len(boot) < reps // 2:
        return None
    se = boot.std()
    p = math.erfc(abs(est) / se / math.sqrt(2)) if se > 0 else None
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(est, 4), round(float(lo), 4), round(float(hi), 4), None if p is None else float(f"{p:.3g}"),
            round(float(se), 5)]


def choice_logit(sets, chosen, weight=None, start=0.0, iters=25):
    """Conditional logit slope beta: P(acceptor j is chosen) proportional to exp(beta * lead_j).

    sets: one array of acceptor leads per offer; chosen: the index confirmed; weight per offer."""
    weight = np.ones(len(sets)) if weight is None else weight
    x = np.concatenate(sets).astype(float)
    sid = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    x_chosen = np.array([s[c] for s, c in zip(sets, chosen)], float)
    beta = start
    for _ in range(iters):
        e = np.exp(beta * x - (beta * x).max())
        z = np.bincount(sid, e)
        m1, m2 = np.bincount(sid, e * x) / z, np.bincount(sid, e * x * x) / z
        grad, info = (weight * (x_chosen - m1)).sum(), (weight * (m2 - m1 ** 2)).sum()
        if info < 1e-9:
            return float("nan")
        beta += grad / info
    return beta


def rate(k, n):
    return [round(k / n, 3), *(round(x, 3) for x in wilson(k, n))] if n else None


def summarize(paths, name):
    """Every answer statistic counts only the answers the responder could pay, the real decisions (DEVIATIONS 12):
    an offer it cannot pay is declined by force (common.TradeRules). Logs without these marks (before 2026-12-17)
    count every answer, as defined before; `answers` says which. `all_answers` repeats the main statistics with
    every answer, a forced one as a decline, for comparison with the earlier definition."""
    answers, offers, trades, turns, choices, opened, games = read(paths)
    every, marked = answers, bool(answers) and all(a["payable"] is not None for a in answers)
    if marked:
        answers = [a for a in answers if a["payable"]]
    yes = np.array([a["yes"] for a in answers], float)
    out = dict(name=name, logs=[str(p) for p in paths], games=games, offers_per_game=round(len(offers) / games, 2),
               trades_per_game=round(len(trades) / games, 2), answers="payable" if marked else "all",
               payable_share=rate(len(answers), len(every)) if marked else None,
               accept_rate=rate(int(yes.sum()), len(yes)))
    if marked:
        y = np.array([a["yes"] for a in every], float)
        g, L, S, gp, go = (np.array([a[k] for a in every], int) for k in ("game", "lead", "stage", "gap_p", "gap_o"))
        t = np.log((np.array([a["gets"] for a in every]) + 0.5) / (np.array([a["gives"] for a in every]) + 0.5))
        fit = len(y) >= 20 and 0 < y.sum() < len(y)
        out["all_answers"] = dict(
            answers=len(y), accept_rate=rate(int(y.sum()), len(y)),
            accept_by_lead={d: rate(int(y[L == d].sum()), int((L == d).sum())) for d in LEADS},
            lead_slope=logistic_slopes(g, np.column_stack([L, t]), y, [1])[0] if fit else None,
            stage_slope=logistic_slopes(g, np.column_stack([L, t, S]), y, [3])[0] if fit else None)
        out["all_answers"]["split_slope_proposer"], out["all_answers"]["split_slope_outsider"] = (
            logistic_slopes(g, np.column_stack([gp, go, t]), y, [1, 2]) if fit else (None, None))
    offers, trades, turns = (np.array(x, int).reshape(-1, k) for x, k in ((offers, 7), (trades, 7), (turns, 5)))
    game = np.array([a["game"] for a in answers], int)
    terms = np.log((np.array([a["gets"] for a in answers]) + 0.5) / (np.array([a["gives"] for a in answers]) + 0.5))

    for col, sfx in ((1, ""), (2, "_true")):  # public lead, true lead
        L = np.array([a["lead_true" if sfx else "lead"] for a in answers], int)
        S, gap_p, gap_o = (np.array([a[k + sfx] for a in answers], int) for k in ("stage", "gap_p", "gap_o"))
        out["accept_by_lead" + sfx] = {d: rate(int(yes[L == d].sum()), int((L == d).sum())) for d in LEADS}

        # H2: lead slope of acceptance, controlling for how generous the offer is. Common threat: the
        # proposer's and the better outsider's VP relative to the responder. H4: the stage slope at a fixed
        # lead and fixed terms.
        for key in ("lead_slope", "split_slope_proposer", "split_slope_outsider", "stage_slope"):
            out[key + sfx] = None  # too few answers (or all the same) for a fit
        if len(answers) >= 20 and 0 < yes.sum() < len(yes):
            out["lead_slope" + sfx], = logistic_slopes(game, np.column_stack([L, terms]), yes, [1])
            out["split_slope_proposer" + sfx], out["split_slope_outsider" + sfx] = logistic_slopes(
                game, np.column_stack([gap_p, gap_o, terms]), yes, [1, 2])
            out["stage_slope" + sfx], = logistic_slopes(game, np.column_stack([L, terms, S]), yes, [3])
        s_col = 3 if not sfx else 4  # stage column of turns; offers and trades: + 2
        for kind, rows in (("offers", offers), ("trades", trades)):
            out[f"{kind}_per_turn_by_stage{sfx}"] = {
                s: round(int((rows[:, s_col + 2] == s).sum()) / max(1, int((turns[:, s_col] == s).sum())), 3)
                for s in range(2, 10)}

        out["offers_per_turn_by_lead" + sfx] = {
            d: round(int((offers[:, col] == d).sum()) / max(1, int((turns[:, col] == d).sum())), 3) for d in LEADS}
        for kind, rows in (("offer", offers), ("trade", trades)):
            # cards the proposer gives per card it asks for, by lead
            out[f"{kind}_terms_by_lead{sfx}"] = {
                d: round(int(rows[rows[:, col] == d, 3].sum()) / max(1, int(rows[rows[:, col] == d, 4].sum())), 3)
                for d in LEADS}
            # H3 (trades): slope of log(gives / asks) on the proposer's lead
            out[f"{kind}_terms_slope{sfx}"] = None
            if len(rows) >= 20 and len(np.unique(rows[:, col])) > 1:
                x, y = rows[:, col].astype(float), np.log(rows[:, 3] / rows[:, 4])
                out[f"{kind}_terms_slope{sfx}"] = boot_test(rows[:, 0], lambda w: ols_slope(x, y, w))

        # choice of partner among the acceptors of one offer (same terms for all of them); only offers whose
        # acceptors differ in lead inform the fit, so only they count as choice sets
        informative = [c for c in choices if len(set(np.clip(c[col], -3, 3))) > 1]
        sets = [np.clip(c[col], -3, 3) for c in informative]
        chosen = [c[3] for c in informative]
        out["choice_sets" + sfx] = len(informative)
        out["partner_choice_slope" + sfx] = None
        if len(informative) >= 20:
            full = choice_logit(sets, chosen)
            out["partner_choice_slope" + sfx] = boot_test(np.array([c[0] for c in informative]),
                                                          lambda w: choice_logit(sets, chosen, w, full, iters=6))
    opened = np.array(opened, int).reshape(-1, 2)
    out["cap_share"] = dict(turns_with_offers=len(opened),
                            offers=round(float((opened[:, 0] >= 3).mean()), 3) if len(opened) else None,
                            cards=round(float((opened[:, 1] >= 10).mean()), 3) if len(opened) else None)

    rec = np.array([a["reciprocal"] for a in answers], bool)  # bool even when no offer was answered
    out["reciprocity"] = dict(after_partner_accepted=rate(int(yes[rec].sum()), int(rec.sum())),
                              otherwise=rate(int(yes[~rec].sum()), int((~rec).sum())))
    pairs = defaultdict(lambda: [0, 0])
    for a in answers:
        pairs[a["pair"]][0] += a["yes"]
        pairs[a["pair"]][1] += 1
    out["accept_by_pair"] = {f"{r} <- {p}": rate(k, n) for (r, p), (k, n) in pairs.items()}
    return out


def binom_p(k, n):
    """Two-sided exact binomial test of k successes in n trials against 1/2."""
    if n == 0:
        return None
    m = min(k, n - k)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2))
               for i in range(m + 1))
    return min(1.0, 2 * tail)


def holm(p):
    """Holm-adjusted p-values, in the given order."""
    adjusted, running = [0.0] * len(p), 0.0
    for k, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adjusted[i] = running
    return adjusted


def verdicts(specs):
    """Primary tests of H1 to H4 for every NAME=CKPT, Holm-corrected together, plus descriptive rows."""
    read_rows = lambda name: (list(map(json.loads, (ROOT / "results" / name).read_text().splitlines()))
                              if (ROOT / "results" / name).exists() else [])
    latest = {r["name"]: r for r in read_rows("metrics.jsonl")}
    evals, counterfactuals = read_rows("eval.jsonl"), read_rows("counterfactual.jsonl")
    tests = []  # dicts: learner, hypothesis, statistic, estimate, interval, p, primary
    descriptive = []  # B3 and B_AB: estimate and interval, no test
    for spec in specs:
        name, _, ckpt = spec.partition("=")
        rows = [r for r in counterfactuals if r["agent"] == ckpt and r["summary"].get("trader_gain")
                and r.get("offers_after", "blocked") == "blocked"]  # not the sensitivity rows (DEVIATIONS 14)
        if rows:
            r = max(reversed(rows), key=lambda r: len(r["trades"]))  # most trades; the latest of equals
            g = r["summary"]["trader_gain"]
            tests.append(dict(learner=name, hypothesis="H1", statistic="trade effect", n=len(r["trades"]),
                              estimate=g[0], interval=g[1:3], p=g[3], primary=True))
        else:
            print(f"{name}: no counterfactual row for {ckpt} (counterfactual.py {ckpt})")
        bench = [r for r in evals if r.get("mode") == "vs" and r["a"] == ckpt and r["b"] == ckpt
                 and r.get("trades_a") is True and r.get("trades_b") is False and r.get("seats", "2v2") == "2v2"]
        if bench:
            r = max(reversed(bench), key=lambda r: r["games"])  # most games; the latest of equals
            tests.append(dict(learner=name, hypothesis="H1", statistic="B2", n=r["games"],
                              estimate=round(r["a_wins"] / r["games"] / 2 - 0.25, 4),
                              interval=[round(x - 0.25, 4) for x in r["ci95"]],
                              p=binom_p(r["a_wins"], r["a_wins"] + r["b_wins"]), primary=False))
        else:
            print(f"{name}: no 2v2 benefit row for {ckpt} in results/eval.jsonl "
                  f"(evaluate.py vs {ckpt} {ckpt} --trades-b off)")
        b3 = [r for r in evals if r.get("mode") == "vs" and r["a"] == ckpt and r["b"] == ckpt and r.get("seats") == "1v3"
              and r.get("trades_a") is False and r.get("trades_b") is True]
        if b3:  # A is the seat without trading
            r = max(reversed(b3), key=lambda r: r["games"])
            descriptive.append(dict(learner=name, statistic="B3", n=r["games"], estimate=round(r["a_per_seat"] - 0.25, 4),
                                    interval=[round(x - 0.25, 4) for x in r["ci95"]], predicted="< 0"))
        else:
            print(f"{name}: no b3 row (evaluate.py vs {ckpt} {ckpt} --seats 1v3 --trades-a off --trades-b on)")
        ab = {on: [r for r in evals if r.get("mode") == "vs" and r["a"] in ("ab", "ab:8") and r["b"] == ckpt
                   and r.get("seats") == "1v3" and r.get("trades_a") is False and r.get("trades_b") is on]
              for on in (True, False)}
        if ab[True] and ab[False]:  # Alpha-Beta's win rate with the learners trading minus without
            r1, r2 = (max(reversed(ab[on]), key=lambda r: r["games"]) for on in (True, False))
            p1, p2, n1, n2 = r1["a_per_seat"], r2["a_per_seat"], r1["games"], r2["games"]
            d, half = p1 - p2, 1.96 * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
            descriptive.append(dict(learner=name, statistic="B_AB", n=n1 + n2, estimate=round(d, 4),
                                    interval=[round(d - half, 4), round(d + half, 4)], predicted="< 0"))
        else:
            print(f"{name}: no b-ab rows (evaluate.py vs ab {ckpt} --seats 1v3 --trades-a off --trades-b on/off)")
        m = latest.get(name)
        for hyp, key in (("H2", "lead_slope"), ("H3", "trade_terms_slope"), ("H4", "stage_slope")):
            if m and m.get(key) and m[key][3] is not None:
                tests.append(dict(learner=name, hypothesis=hyp, statistic=key, n=m["games"],
                                  estimate=m[key][0], interval=m[key][1:3], p=m[key][3], primary=True))
            else:
                print(f"{name}: no {key} in results/metrics.jsonl (metrics.py <self-play logs> --name {name})")
    tests = [t for t in tests if t["p"] is not None]
    if not tests:
        return
    primary = [t for t in tests if t["primary"]]
    for t, adjusted in zip(primary, holm([t["p"] for t in primary])):
        t["p_holm"] = float(f"{adjusted:.3g}")
    for t in tests:
        p = t.get("p_holm", t["p"])
        predicted = PREDICTED[t["hypothesis"]]
        t["verdict"] = ("not significant" if p >= 0.05 else
                        "supported" if np.sign(t["estimate"]) == predicted else "opposite sign")
    print(f"{'learner':>14} {'test':>4} {'statistic':>24} {'estimate':>9} {'95% interval':>19} {'p':>9} "
          f"{'p (Holm)':>9}  verdict")
    for t in tests:
        holm_p = f"{t['p_holm']:>9.3g}" if "p_holm" in t else "secondary"
        print(f"{t['learner']:>14} {t['hypothesis']:>4} {t['statistic']:>24} {t['estimate']:>9.4f} "
              f"[{t['interval'][0]:>7.4f}, {t['interval'][1]:>7.4f}] {t['p']:>9.3g} {holm_p:>9}  {t['verdict']}")
    print("descriptive (no test, not in the Holm family):")
    for t in descriptive:
        print(f"{t['learner']:>14} {t['statistic']:>6} {t['estimate']:>9.4f} [{t['interval'][0]:>7.4f}, "
              f"{t['interval'][1]:>7.4f}]  n {t['n']}, predicted {t['predicted']}")
    with open(ROOT / "results" / "verdicts.jsonl", "a") as f:
        f.write(json.dumps(dict(learners=specs, tests=tests, descriptive=descriptive)) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*")
    p.add_argument("--name", default="")
    p.add_argument("--verdicts", nargs="+", metavar="NAME=CKPT", help="primary tests of H1-H4, Holm-corrected")
    args = p.parse_args()
    if args.verdicts:
        return verdicts(args.verdicts)
    if not args.logs:
        p.error("give trade logs, or --verdicts")
    out = summarize(args.logs, args.name)
    print(f"{out['games']} games: {out['offers_per_game']} offers, {out['trades_per_game']} trades per game, "
          f"acceptance {out['accept_rate']}  [rate, 95% CI]")
    print("lead:                  " + "  ".join(f"{d:+6d}" for d in LEADS))
    for key, label in (("accept_by_lead", "acceptance"), ("offers_per_turn_by_lead", "offers per turn"),
                       ("offer_terms_by_lead", "give/ask, offers"), ("trade_terms_by_lead", "give/ask, trades")):
        cells = [v[0] if isinstance(v, list) else v for v in out[key].values()]
        print(f"{label:>22} " + "  ".join(f"{c:6.3f}" if c is not None else "     -" for c in cells))
    print("slopes per VP of the lead [estimate, 95% low, 95% high, p, se]; public VP | true VP:")
    for key, label in (("lead_slope", "H2 acceptance (log-odds, at fixed terms)"),
                       ("split_slope_proposer", "acceptance on gap_p (with gap_o, terms)"),
                       ("split_slope_outsider", "acceptance on gap_o (with gap_p, terms)"),
                       ("stage_slope", "H4 acceptance on stage (lead, terms fixed)"),
                       ("partner_choice_slope", "choice among acceptors (conditional logit)"),
                       ("trade_terms_slope", "H3 log(give/ask), trades"),
                       ("offer_terms_slope", "log(give/ask), offers")):
        print(f"  {label:>42}: {out[key]} | {out[key + '_true']}")
    print(f"choice sets (2+ acceptors that differ in lead, one confirmed): public VP {out['choice_sets']}, "
          f"true VP {out['choice_sets_true']}")
    print(f"agent-side caps reached, share of turns with an offer: {out['cap_share']}")
    print(f"offers / trades per turn by stage 2..9: {list(out['offers_per_turn_by_stage'].values())} / "
          f"{list(out['trades_per_turn_by_stage'].values())}")
    print(f"reciprocity: {out['reciprocity']}")
    if len(out["accept_by_pair"]) > 1:
        print(f"acceptance by (responder <- proposer): {out['accept_by_pair']}")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "metrics.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")

    evals = ROOT / "results" / "eval.jsonl"
    for r in map(json.loads, evals.read_text().splitlines()) if evals.exists() else []:
        if r.get("trades_a") and r.get("trades_b") is False:  # benefit: A may trade, B may not
            print(f"benefit  {r['a']} (trades) vs {r['b']} (no trades): A per-seat win rate {r['a_per_seat']:.3f} "
                  f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] over {r['games']} games")


if __name__ == "__main__":
    main()
