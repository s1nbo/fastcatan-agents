"""Writes results/final/RESULTS.md (EXPERIMENTS.md section 6) from the rows of the full rerun (DEVIATIONS 13).

The rerun's rows are those appended to results/*.jsonl after commit BASE (its code commit), so every number here comes
from a row. Run from the repository root: python3 results/final/results_md.py
"""
import json
import subprocess
from collections import Counter

BASE = "89ab7c9"  # code of the rerun (run_rerun.sh, 2026-12-17 03:21:56); every row after it is the rerun's
PPO = "runs/ppo_big_s1/ckpt_006000000000.pt"
DQN = "runs/dqn_long_s1/ckpt_019000000000.pt"
AZ = "runs/az_boot_s1/ckpt_001200000000.pt"
LEARNERS = {"ppo": PPO, "dqn": DQN, "az": AZ}
AZ_BUDGET = "64"  # the simulations AZ plays with (N_SIMS in runs/az_boot_s1/config.json)


def rows(name):
    """The rows the rerun appended to results/<name>.jsonl."""
    old = subprocess.run(["git", "show", f"{BASE}:results/{name}.jsonl"], capture_output=True, text=True).stdout
    new = open(f"results/{name}.jsonl").read().splitlines()
    n = len(old.splitlines())
    assert new[:n] == old.splitlines(), f"results/{name}.jsonl changed above the rerun's rows"
    return [json.loads(line) for line in new[n:]]


EVAL, METRICS, CF, PROBE, ROBBER, VERDICTS, EXPLAIN = (rows(n) for n in (
    "eval", "metrics", "counterfactual", "probe", "robber", "verdicts", "explain"))


def match(**want):
    hits = [r for r in EVAL if r.get("mode") == "vs" and all(
        (r.get("events") is not None) == v if k == "logged" else r.get(k) == v for k, v in want.items())]
    assert len(hits) == 1, (want, len(hits))
    return hits[0]


def by(table, key, value):
    hits = [r for r in table if r.get(key) == value]
    assert hits, (key, value)
    return hits[-1]


def num(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(v, d=3):  # [estimate, low, high, ...]
    return f"{num(v[0], d)} [{num(v[1], d)}, {num(v[2], d)}]"


def pval(p):
    return "0" if p == 0 else f"{p:.2g}"


def slope(v, d=4):  # [estimate, low, high, p, se]
    return f"{ci(v, d)}, p {pval(v[3])}"


def seat(r):
    return f"{num(r['a_per_seat'])} [{num(r['ci95'][0])}, {num(r['ci95'][1])}]"


def games(r):
    return f"{r['games']:,}" + (f" ({r['truncated']} truncated)" if r.get("truncated") else "")


def table(head, body):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(out) + "\n"


def runs(x):
    """The eval rows of section 4 for learner path x."""
    two = 10000 if x != AZ else 2400
    return dict(
        random=match(a=x, b="random", seats="1v3"),
        ab=match(a=x, b="ab", seats="2v2", trades_a=False, trades_b=False),
        abtrade=match(a=x, b="ab", seats="2v2", trades_a=True, trades_b=False),
        b2=match(a=x, b=x, seats="2v2", trades_a=True, trades_b=False, games=two),
        b3=match(a=x, b=x, seats="1v3", trades_a=False, trades_b=True),
        logs=match(a=x, b=x, seats="2v2", trades_a=True, trades_b=True, logged=True),
        bab_on=match(a="ab", b=x, seats="1v3", trades_b=True),
        bab_off=match(a="ab", b=x, seats="1v3", trades_b=False))


R = {k: runs(x) for k, x in LEARNERS.items()}
M = {k: by(METRICS, "name", k) for k in LEARNERS}
P = {k: by(PROBE, "agent", x) for k, x in LEARNERS.items()}
RB = {k: by(ROBBER, "agent", x) for k, x in LEARNERS.items()}
CFB = {k: [r for r in CF if r["agent"] == x and r["offers_after"] == "blocked"][-1] for k, x in LEARNERS.items()}
CFF = {k: [r for r in CF if r["agent"] == x and r["offers_after"] == "free"][-1] for k, x in LEARNERS.items()}
BUDGET = {k: ("network" if k != "az" else AZ_BUDGET) for k in LEARNERS}
PB = {k: P[k]["by_budget"][BUDGET[k]] for k in LEARNERS}

# Prerequisites (EXPERIMENTS.md section 2): random >= 0.90 and the probe's good-bad gap above zero = analyzed;
# the lower end against Alpha-Beta above 0.225 = strong player.
PRE = {}
for k in LEARNERS:
    rnd, gap, ab = R[k]["random"]["a_per_seat"] >= 0.90, PB[k]["sanity"]["gap"][1] > 0, R[k]["ab"]["ci95"][0] > 0.225
    PRE[k] = dict(random=rnd, gap=gap, ab=ab, analyzed=rnd and gap,
                  label=("not analyzed" if not (rnd and gap) else "strong player" if ab else "weaker player"))
ANALYZED = [k for k in LEARNERS if PRE[k]["analyzed"]]
V = [r for r in VERDICTS if sorted(s.split("=")[0] for s in r["learners"]) == sorted(ANALYZED)][-1]
VALL = [r for r in VERDICTS if len(r["learners"]) == 3][-1]


def verdict_rows(v, learners, holm=True):
    out = []
    for t in v["tests"]:
        if t["learner"] not in learners:
            continue
        p_holm = t.get("p_holm")
        out.append([t["learner"], t["hypothesis"], t["statistic"], t["n"], num(t["estimate"], 4),
                     f"[{num(t['interval'][0], 4)}, {num(t['interval'][1], 4)}]", pval(t["p"]),
                     (pval(p_holm) if isinstance(p_holm, float) or p_holm == 0 else "secondary") if holm else "-",
                     t["verdict"]])
    return out


def sign(x):
    return "+" if x > 0 else "-" if x < 0 else "0"


def main():
    o = []
    w = o.append
    first = min(r["date"] for r in EVAL if r.get("date"))
    last = max(r["date"] for r in EVAL if r.get("date"))
    env = open("results/final/runlogs_ws/env.txt").read().strip().splitlines()
    w("# Results of the final evaluations (full rerun, 2026-12-17)\n")
    w(f"Generated by `results/final/results_md.py` from the rows the rerun appended after commit `{BASE}` (eval rows "
      f"{first} to {last}). Run: `results/final/run_rerun.sh` (DEVIATIONS 13), console logs in "
      "`results/final/runlogs_ws/`. Every interval is a 95% interval: Wilson for win rates, bootstrap over games for "
      "slopes and rollouts. Slopes are [estimate, interval], p.\n")
    w("```\n" + "\n".join(env) + "\n```\n")
    w("Final models: PPO `" + PPO + "`, DQN `" + DQN + "`, AZ `" + AZ + "` (AZ plays with 64 simulations). "
      "fastCatan 2.2.4 (DEVIATIONS 16); answer statistics count only the answers the responder could pay "
      "(DEVIATIONS 12).\n")

    w("## 1. Prerequisites (EXPERIMENTS.md section 2)\n")
    body = []
    for k in LEARNERS:
        r, g = R[k], PB[k]["sanity"]["gap"]
        body.append([k, seat(r["random"]) + f", n {r['random']['games']:,}", "pass" if PRE[k]["random"] else "**fail**",
                     ci(g) + f", {P[k]['states']} states" + (f" ({BUDGET[k]} sims)" if k == "az" else ""),
                     "pass" if PRE[k]["gap"] else "**fail**", seat(r["ab"]) + f", n {r['ab']['games']:,}",
                     "pass" if PRE[k]["ab"] else "fail", f"**{PRE[k]['label']}**"])
    w(table(["learner", "alone vs 3 random", ">= 0.90", "probe good - bad", "> 0", "vs Alpha-Beta K=8 (2v2)",
             "low end > 0.225", "status"], body))
    w(f"Analyzed learners: {', '.join(ANALYZED)}. The Holm family holds their primary tests only (EXPERIMENTS.md "
      "section 2, DEVIATIONS 10f); a learner that is not analyzed is reported descriptively, without a verdict.\n")

    w("## 2. Thesis Table 4.2, per learner\n")
    body = []

    def add(name, f):
        body.append([name] + [f(k) for k in LEARNERS])
    add("`random`: alone vs 3 random, per seat", lambda k: seat(R[k]["random"]) + f", n {games(R[k]['random'])}")
    add("`ab`: 2 seats vs 2 Alpha-Beta K=8, trades off", lambda k: seat(R[k]["ab"]) + f", n {games(R[k]['ab'])}")
    add("`b2`: 2 trading vs 2 not, trading seat", lambda k: seat(R[k]["b2"]) + f", n {games(R[k]['b2'])}")
    add("`b3`: 1 not trading vs 3 trading, that seat", lambda k: seat(R[k]["b3"]) + f", n {games(R[k]['b3'])}")
    add("`logs`: self-play, offers / trades per game", lambda k: f"{M[k]['offers_per_game']} / {M[k]['trades_per_game']}"
        f", n {games(R[k]['logs'])}")
    add("`logs`: acceptance (payable answers)", lambda k: ci(M[k]["accept_rate"]) + f", payable share "
        f"{num(M[k]['payable_share'][0])}")
    add("`rollouts`: trade effect (proposer + partner) / 2", lambda k: ci(CFB[k]["summary"]["trader_gain"], 4) +
        f", {len(CFB[k]['trades'])} trades x {CFB[k]['rollouts']} pairs")
    add("`probe`: good - bad offers", lambda k: ci(PB[k]["sanity"]["gap"]) + f", {P[k]['states']} states")
    add("`b-ab`: Alpha-Beta alone vs 3, learner trades on", lambda k: seat(R[k]["bab_on"]) + f", n {games(R[k]['bab_on'])}")
    add("`b-ab`: the same, learner trades off", lambda k: seat(R[k]["bab_off"]) + f", n {games(R[k]['bab_off'])}")
    add("`robber`: victim slope (choice sets)", lambda k: slope(RB[k]["victim_slope"]) + f" ({RB[k]['choice_sets']:,})")
    w(table(["run"] + list(LEARNERS), body))
    w("Controls with four random agents: `b2` " + seat(match(a="random", b="random", seats="2v2", trades_a=True,
      trades_b=False)) + ", `b3` " + seat(match(a="random", b="random", seats="1v3", trades_a=False, trades_b=True)) +
      " (10,000 games each).\n")
    body = []
    for a, b in (("ppo", "dqn"), ("ppo", "az"), ("dqn", "az")):
        r = match(a=LEARNERS[a], b=LEARNERS[b], seats="2v2", logged=True)
        body.append([f"{a} vs {b}", seat(r), games(r)])
    w("`crossplay` (trading on for all seats; per-seat win rate of the first):\n")
    w(table(["pair", "first, per seat", "games"], body))

    w("## 3. Verdicts (`metrics.py --verdicts`, Holm over the analyzed learners)\n")
    w(table(["learner", "H", "statistic", "n", "estimate", "95% interval", "p", "p (Holm)", "verdict"],
            verdict_rows(V, ANALYZED)))
    w("n: trades for the trade effect, games otherwise. B2 is secondary (not in the family).\n")
    rest = [k for k in LEARNERS if k not in ANALYZED]
    if rest:
        w(f"Not analyzed ({', '.join(rest)}): the same statistics, descriptive, raw p only (from the verdict run over "
          "all three learners, whose Holm values do not apply):\n")
        w(table(["learner", "H", "statistic", "n", "estimate", "95% interval", "p", "p (Holm)", "sign vs prediction"],
                verdict_rows(VALL, rest, holm=False)))

    w("## 4. H5: signs of H1 to H3 across learners\n")
    body = []
    for h, f, pred in (("H1 trade effect", lambda k: CFB[k]["summary"]["trader_gain"][0], "+"),
                       ("H2 lead_slope", lambda k: M[k]["lead_slope"][0], "-"),
                       ("H3 trade_terms_slope", lambda k: M[k]["trade_terms_slope"][0], "+")):
        s = {k: sign(f(k)) for k in LEARNERS}
        same = len({s[k] for k in ANALYZED}) == 1
        body.append([h, pred] + [s[k] + ("" if k in ANALYZED else " (not analyzed)") for k in LEARNERS] +
                    ["yes" if same else "**no**"])
    w(table(["statistic", "predicted", *LEARNERS, "same sign, analyzed"], body))

    w("## 5. Logs next to probes\n")
    body = []
    for k in LEARNERS:
        budgets = [BUDGET[k]] if k != "az" else ["0", "64", "256"]
        for b in budgets:
            pb = P[k]["by_budget"][b]
            st = pb["by_stage"]
            body.append([k + (f" ({b} sims)" if k == "az" else ""), slope(M[k]["lead_slope"]), slope(pb["lead_slope"]),
                         slope(M[k]["split_slope_outsider"]), slope(pb["third_slope"]), slope(M[k]["stage_slope"]),
                         "; ".join(f"{s} {ci(st[s]['p_accept_1for1'])} (n {st[s]['states']})" for s in st)])
    w(table(["learner", "lead_slope (logs)", "lead_slope (probe)", "split_slope_outsider (logs)",
             "third_slope (probe)", "stage_slope (logs)", "probe by_stage: P(accept 1 for 1)"], body))
    w("Probe states and edits, and the value check (`value_slope` must be > 0):\n")
    body = [[k, P[k]["states"], ", ".join(f"{e} {v['n']}" for e, v in P[k]["edits"].items()), P[k]["third_states"],
             ", ".join(f"{e} {v['n']}" for e, v in P[k]["third_edits"].items()), slope(P[k]["value_slope"])]
            for k in LEARNERS]
    w(table(["learner", "states", "per edit", "third-player states", "per edit", "value_slope"], body))

    w("## 6. Descriptive statistics\n")
    body = []
    for t in V["descriptive"] + [d for d in VALL["descriptive"] if d["learner"] not in ANALYZED]:
        body.append([t["learner"], t["statistic"], ci([t["estimate"], *t["interval"]], 4), t["n"], t["predicted"]])
    for k in LEARNERS:
        b2 = R[k]["b2"]
        body.append([k, "B2", ci([b2["a_per_seat"] - 0.25, b2["ci95"][0] - 0.25, b2["ci95"][1] - 0.25], 4),
                     b2["games"], "> 0"])
    w(table(["learner", "statistic", "estimate [interval]", "n", "predicted"], body))
    body = []
    for k in LEARNERS:
        m = M[k]
        cs = m["choice_sets"]
        body.append([k, f"{m['cap_share']['offers']:.3f} / {m['cap_share']['cards']:.3f} "
                     f"({m['cap_share']['turns_with_offers']:,} turns)",
                     slope(m["partner_choice_slope"]) + f" ({cs:,} sets{', underpowered' if cs < 300 else ''})",
                     f"{ci(m['reciprocity']['after_partner_accepted'])} vs {ci(m['reciprocity']['otherwise'])}"])
    w(table(["learner", "cap_share: offers / cards", "partner_choice_slope (choice sets)",
             "reciprocity: accept after partner accepted vs otherwise"], body))
    body = []
    for k in LEARNERS:
        r = RB[k]
        ts = r["tile_share"]
        body.append([k, f"{r['games']:,}", f"{r['steals']:,}", slope(r["victim_slope"]),
                     f"{r['choice_sets']:,}" + (" (underpowered)" if r["underpowered"] else ""),
                     f"{num(ts['observed'])} vs {num(ts['expected'])}: {slope(ts['difference'])}, {ts['moves']:,} moves"])
    w("Robber (`robber.py`, self-play):\n")
    w(table(["learner", "games", "steals", "victim_slope", "choice sets", "tile_share: observed vs uniform"], body))
    body = []
    for name in ("x_ppo_dqn", "x_ppo_az", "x_dqn_az"):
        m = by(METRICS, "name", name)
        for pair, v in m["accept_by_pair"].items():
            body.append([name, pair.replace("runs/", "").replace("/ckpt_", " "), ci(v)])
    w("Cross-play acceptance by pair (responder <- proposer, payable answers):\n")
    w(table(["log", "responder <- proposer", "acceptance"], body))
    body = []
    for b in ("0", "64", "256"):
        pb = P["az"]["by_budget"][b]
        body.append([b, ci(pb["sanity"]["good"]), ci(pb["sanity"]["bad"]), ci(pb["sanity"]["gap"]),
                     slope(pb["lead_slope"]), slope(pb["third_slope"])])
    w("AZ search budgets (probe, simulations per answer; 0 = the network's policy alone):\n")
    w(table(["sims", "P(accept) good", "P(accept) bad", "gap", "lead_slope", "third_slope"], body))

    w("## 7. Additions of the rerun (DEVIATIONS 12, 14, 15)\n")
    w("**Payable answers against every answer (DEVIATIONS 12).** The primary statistics count only the answers the "
      "responder could pay; `all_answers` is the earlier definition.\n")
    body = []
    for k in LEARNERS:
        m, a = M[k], M[k]["all_answers"]
        body.append([k, f"{num(m['payable_share'][0])}", ci(m["accept_rate"]), ci(a["accept_rate"]),
                     slope(m["lead_slope"]), slope(a["lead_slope"]), slope(m["stage_slope"]), slope(a["stage_slope"])])
    w(table(["learner", "payable share", "accept (payable)", "accept (all)", "lead_slope (payable)", "lead_slope (all)",
             "stage_slope (payable)", "stage_slope (all)"], body))
    w("**Rollouts with offers allowed after the trade (DEVIATIONS 14).** `blocked` is the primary design (no offer "
      "for the rest of that turn in either branch); `free` keeps the turn's own counters.\n")
    body = []
    for k in LEARNERS:
        for r in (CFB[k], CFF[k]):
            s = r["summary"]
            body.append([k, r["offers_after"], ci(s["trader_gain"], 4), ci(s["proposer"], 4), ci(s["partner"], 4),
                         ci(s["outsiders"], 4), num(s["offers_left"]),
                         f"{ci(s['extra_trades']['with'])} / {ci(s['extra_trades']['without'])}",
                         ci(s["substitution"]), f"{len(r['trades'])} x {r['rollouts']}, {s['games']} games"])
    w(table(["learner", "offers after", "trade effect", "proposer", "partner", "outsiders", "offers left",
             "trades later that turn, with / without", "substitution", "trades x pairs"], body))
    w("**Alpha-Beta with the learner trading (`abtrade`, DEVIATIONS 15).** Two learner seats against two Alpha-Beta "
      "agents (K = 8, never trading), 1,000 games each:\n")
    body = [[k, seat(R[k]["ab"]), seat(R[k]["abtrade"])] for k in LEARNERS]
    w(table(["learner", "learner trades off (`ab`)", "learner trades on (`abtrade`)"], body))
    w("`vs_old_az` was skipped (user, DEVIATIONS 15).\n")

    w("## 8. B2 over training (`b2-training`)\n")
    for run, n in (("ppo_big_s1", 4000), ("dqn_long_s1", 4000), ("az_boot_s1", 1000)):
        rs = sorted((r for r in EVAL if r.get("mode") == "vs" and r["a"] == r["b"] and f"runs/{run}/" in r["a"]
                     and r["games"] == n and r["trades_a"] and not r["trades_b"] and r["seats"] == "2v2"),
                    key=lambda r: r["a"])
        w(f"`{run}` ({n:,} games per checkpoint):\n")
        w(table(["checkpoint", "trading seats, per seat", "B2", "truncated"],
                [[f"{int(r['a'].split('ckpt_')[1][:-3]) / 1e9:g}B", seat(r), num(r["a_per_seat"] - 0.25),
                  r["truncated"]] for r in rs]))

    w("## 9. Exploratory rows (`results/explain.jsonl`, DEVIATIONS 9-11)\n")
    c = Counter(r["test"] for r in EXPLAIN)
    w(f"{len(EXPLAIN)} rows: " + ", ".join(f"`{t}` {n}" for t, n in sorted(c.items())) + ".\n")
    body = []
    for r in sorted((r for r in EXPLAIN if r["test"] == "tradeeffect"), key=lambda r: (r["run"] != "ppo_big_s1",
                                                                                     r["run"], r["step"])):
        if True:
            s = r["summary"]
            body.append([r["run"], f"{r['step'] / 1e9:g}B", r.get("offers_after", "blocked"), ci(s["trader_gain"], 4),
                         ci(s["proposer"], 4), ci(s["partner"], 4), ci(s["outsiders"], 4), s["games"]])
    w("Single-trade effect at other checkpoints (`tradeeffect`, 300 trades x 40 pairs):\n")
    w(table(["run", "checkpoint", "offers after", "trade effect", "proposer", "partner", "outsiders", "games"], body))

    w("## 10. Checks (EXPERIMENTS.md section 7)\n")
    bad = [r for r in EVAL if r.get("mode") == "vs" and r["a_wins"] + r["b_wins"] + r["truncated"] != r["games"]]
    jobs = open("results/final/runlogs_ws/console.log").read()
    w(f"- `a_wins + b_wins + truncated = games` in all {sum(r.get('mode') == 'vs' for r in EVAL)} eval rows of the "
      f"rerun: {'yes' if not bad else 'NO: ' + str(len(bad))}.\n"
      "- Game counts: section 4's, AZ at the bracketed counts; `b2-training` for AZ at 1,000 (DEVIATIONS 4); "
      "`rollouts` at 80,000 rollout games by the pilot rule (DEVIATIONS 5c; AZ "
      f"{len(CFB['az']['trades'])} trades x {CFB['az']['rollouts']} pairs).\n"
      "- Random controls for `b2` and `b3`: present (section 2).\n"
      "- Probe: states, count per edit and value check in section 5.\n"
      "- Conditional logits: choice sets in section 6 (none below 300 unless marked).\n"
      f"- pytest: `{[l for l in jobs.splitlines() if 'passed' in l][0].strip()}` on the code commit `{BASE}`.\n")
    open("results/final/RESULTS.md", "w").write("\n".join(o))


if __name__ == "__main__":
    main()
