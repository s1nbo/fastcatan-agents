"""Q1 benefit: tables and figures from the results/eval.jsonl rows of results/benefit/run.sh.

    python results/benefit/report.py    # writes results/benefit/{report.md, results.csv, trading.json, figures/}

Trading statistics come from each match's trade logs (metrics.summarize), cached in trading.json.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402

from common import wilson  # noqa: E402
from metrics import summarize  # noqa: E402

OUT = ROOT / "results" / "benefit"
FIGS = OUT / "figures"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"PPO": "#2a78d6", "DQN": "#eb6834", "AZ": "#1baf7a", "random": INK_2}
MARKER = {"PPO": "o", "DQN": "s", "AZ": "^", "random": "D"}
ORDER = ["PPO", "DQN", "AZ", "random"]


def algo(spec):
    if spec == "random":
        return "random"
    return {"ppo": "PPO", "dqn": "DQN", "az": "AZ"}[re.search(r"(ppo|dqn|az)", spec).group(1)]


def load_rows():
    rows = {}
    for r in map(json.loads, open(ROOT / "results" / "eval.jsonl")):
        if (r.get("events") or "").startswith("results/benefit/logs/"):
            rows[r["events"]] = r  # a rerun replaces the earlier row
    return list(rows.values())


def trading(rows):
    """metrics.summarize of each match's logs, cached in trading.json."""
    path = OUT / "trading.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    for r in rows:
        key = r["events"]
        if key not in cache or cache[key]["games"] != r["games"]:
            logs = sorted(Path(key).parent.glob(Path(key).stem + ".*.fcev"))
            s = summarize(logs, key)
            cache[key] = {k: s[k] for k in ("games", "offers_per_game", "trades_per_game", "accept_rate")}
            print(f"trading {key}: {cache[key]}", flush=True)
    path.write_text(json.dumps(cache, indent=1) + "\n")
    return cache


def selfplay_trades():
    """Self-play trades per game of each hpsearch final checkpoint (from trials.jsonl)."""
    out = {}
    for f in (ROOT / "results").glob("hpsearch_*_s?/trials.jsonl"):
        for r in map(json.loads, open(f)):
            out[r["ckpt"].split("fastcatan-agents/")[-1]] = r["trading"]["trades_per_game"]
    return out


def describe(r, trade, sp):
    a = r["a"]
    steps = int(re.search(r"ckpt_(\d+)", a).group(1)) if a != "random" else None
    run = Path(a).parent.name if a != "random" else "random"
    g, aw, bw = r["games"], r["a_wins"], r["b_wins"]
    if r["seats"] == "2v2":  # A = the two trade-on seats
        traders, others, k_t, k_o = aw, bw, 2, 2
    else:  # 1v3, A = the one trade-off seat
        traders, others, k_t, k_o = bw, aw, 3, 1
    t_lo, t_hi = wilson(traders, g)
    o_lo, o_hi = wilson(others, g)
    if r["seats"] == "2v2" and r["trades_a"]:
        exp = "E1" if g == 10000 or (algo(a) == "AZ" and run == "az_long_s1" and g == 2400) else (
            "E3" if g == 2000 else "E4")
    else:
        exp = "E2"
    return dict(exp=exp, algo=algo(a), run=run, steps=steps, ckpt=a, seats=r["seats"], games=g,
                workers=r.get("workers", 1), truncated=r["truncated"],
                trader=traders / g / k_t, trader_lo=t_lo / k_t, trader_hi=t_hi / k_t,
                other=others / g / k_o, other_lo=o_lo / k_o, other_hi=o_hi / k_o,
                ratio=(traders / k_t) / max(others / k_o, 1e-9),  # per-seat wins, trader / non-trader
                trades_per_game=trade["trades_per_game"], offers_per_game=trade["offers_per_game"],
                accept_rate=trade["accept_rate"][0] if trade["accept_rate"] else None,
                selfplay_trades_per_game=sp.get(a), events=r["events"])


def fmt(x, lo, hi):
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def figures(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
                         "figure.constrained_layout.use": True})
    captions = []

    def save(fig, name, caption):
        for ext in ("pdf", "png"):
            fig.savefig(FIGS / f"{name}.{ext}")
        plt.close(fig)
        captions.append((name, caption))

    def bar(ax, x, y, lo, hi, a, horizontal=False, **kw):
        err = [[y - lo], [hi - y]]
        xy, e = ((y, x), {"xerr": err}) if horizontal else ((x, y), {"yerr": err})
        ax.errorbar(*xy, **e, fmt=MARKER[a], color=COLOR[a], ms=5, elinewidth=1.4, capsize=0, mec="white",
                    mew=0.8, **kw)

    # 1. E1 and E2: the trader's and the non-trader's per-seat win rate, per agent.
    e1 = {r["algo"]: r for r in res if r["exp"] == "E1"}
    e2 = {r["algo"]: r for r in res if r["exp"] == "E2"}
    algos = [a for a in ORDER if a in e1 or a in e2]
    fig, axes = plt.subplots(1, 2, figsize=(7, 0.9 + 0.32 * len(algos)), sharey=True)
    for ax, table, title in ((axes[0], e1, "2 trade-on vs 2 trade-off seats"),
                             (axes[1], e2, "1 trade-off seat vs 3 trade-on seats")):
        for j, a in enumerate(algos):
            if a not in table:
                continue
            r = table[a]
            bar(ax, j - 0.12, r["trader"], r["trader_lo"], r["trader_hi"], a, horizontal=True)
            ax.errorbar(r["other"], j + 0.12, xerr=[[r["other"] - r["other_lo"]], [r["other_hi"] - r["other"]]],
                        fmt=MARKER[a], color=COLOR[a], mfc="white", ms=5, elinewidth=1.4, capsize=0, mew=1.2)
        ax.axvline(0.25, color=INK_2, lw=0.8, ls=(0, (3, 3)))
        ax.set_title(title, loc="left")
        ax.set_xlabel("per-seat win rate (chance 0.25)")
    axes[0].set_yticks(range(len(algos)), algos)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK_2, ms=5, mec="white", label="trade-on seat"),
                        Line2D([], [], marker="o", ls="", color=INK_2, mfc="white", ms=5, mew=1.2,
                               label="trade-off seat")], loc="outside upper right", ncol=2)
    save(fig, "main", "Per-seat win rate of trade-on seats (filled) and trade-off seats (hollow) when one checkpoint "
                      "plays all four seats and only some of them may trade with players (Wilson 95% intervals; "
                      "seats swapped on the same boards). Left: two traders (who can only trade with each other) "
                      "against two non-traders. Right: one excluded non-trader against three traders.")

    # 2. E3 (+ the AZ and random 2v2 matches): benefit against how much the traders trade.
    pts = [r for r in res if r["seats"] == "2v2" and (r["exp"] == "E3" or r["algo"] in ("AZ", "random"))]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for a in ORDER:
        sel = [r for r in pts if r["algo"] == a]
        for i, r in enumerate(sel):
            bar(ax, r["trades_per_game"], r["trader"], r["trader_lo"], r["trader_hi"], a,
                label=a if i == 0 else None)
    ax.axhline(0.25, color=INK_2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
    ax.set_xlim(left=-0.01)
    ax.set_xlabel("trades per game between the two traders")
    ax.set_ylabel("trade-on per-seat win rate")
    ax.legend(loc="upper left")
    save(fig, "dose", "Benefit against trading: every final hpsearch checkpoint of PPO and DQN (2,000 games each), "
                      "the AZ checkpoints and random, two trade-on against two trade-off seats. x: confirmed trades "
                      "per game in those games (symlog axis); y: the trade-on seats' per-seat win rate (Wilson 95%).")

    # 3. E4: over training.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.4))
    for a in ("PPO", "DQN", "AZ"):
        run = {"PPO": "hp_ppo_s2_01", "DQN": "hp_dqn_s2_03", "AZ": "az_long_s1"}[a]
        sel = sorted((r for r in res if r["run"] == run and r["seats"] == "2v2" and r["exp"] in ("E1", "E3", "E4")
                      and not (r["exp"] == "E3" and any(q["exp"] == "E1" and q["ckpt"] == r["ckpt"] for q in res))),
                     key=lambda r: r["steps"])
        sel = [r for r in sel if r["truncated"] <= 0.05 * r["games"]]  # see the caption
        if not sel:
            continue
        x = np.array([r["steps"] for r in sel]) / 1e6
        a1.plot(x, [r["trader"] for r in sel], color=COLOR[a], lw=1.2)
        for xi, r in zip(x, sel):
            bar(a1, xi, r["trader"], r["trader_lo"], r["trader_hi"], a)
        a2.plot(x, [r["trades_per_game"] for r in sel], color=COLOR[a], lw=1.2, marker=MARKER[a], ms=5,
                mec="white", mew=0.8, label=a)
        a1.annotate(a, (x[-1], sel[-1]["trader"]), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=7)
    a1.axhline(0.25, color=INK_2, lw=0.8, ls=(0, (3, 3)))
    a1.set_xlabel("env steps (millions)")
    a1.set_ylabel("trade-on per-seat win rate")
    a2.set_xlabel("env steps (millions)")
    a2.set_ylabel("trades per game (traders)")
    a2.legend()
    save(fig, "training", "Over training (each algorithm's best run; AZ = the 24 h run): the trade-on seats' per-seat "
                          "win rate against trade-off clones (left, Wilson 95%) and how many trades the two traders "
                          "make per game (right). Checkpoints with more than 5% truncated games are left out (untrained DQN: "
                          "39% of its games hit the turn limit; see the E4 table).")
    return captions


def spearman(x, y):
    rx, ry = (np.argsort(np.argsort(v)) for v in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1])


FINDINGS = """## Findings (written 2026-11-22 from the tables below)

**Yes, for agents that have learned to trade, and the benefit grows with how much they trade.**

1. **PPO (hpsearch winner).** Two trade-on seats against two trade-masked clones win 0.278
   [0.274, 0.283] per seat against 0.222 (1.26x as often), with only 2.3 trades per game between
   them. One excluded seat among three traders falls to 0.187 [0.179, 0.195] (the traders: 0.271,
   1.45x; 6.0 trades per game): exclusion costs the left-out seat 0.063 per seat, more than twice
   what a trading pair gains (+0.028 per seat).
2. **Dose-response over 44 trained agents (E3).** The trade-on win rate rises with trades per game
   (Spearman +0.87 over the 22 PPO agents, +0.78 over all 44). The 17 agents that (almost) never
   trade sit at chance, 0.249 [0.246, 0.251], so masking trades costs nothing by itself (a placebo);
   the 16 agents with at least one trade per game reach 0.277 [0.274, 0.280].
3. **Volume alone does not help.** Random agents trade as often as the best PPO (2.5 vs 2.3 trades
   per game) and gain nothing (0.252 [0.247, 0.257]): the benefit comes from which trades are made.
   With three random traders the excluded seat loses a little (0.232 [0.224, 0.240]).
4. **DQN** barely trades (at most 0.74 trades per game against masked seats) and gains nothing
   (pooled over 22 agents 0.249 [0.247, 0.252]).
5. **AZ.** The 24 h run trades little against masked seats (0.36 per game) and its trade-on pair
   gains nothing measurable (0.255 [0.245, 0.265]), but three AZ traders (1.2 trades per game) still
   push an excluded fourth below chance (0.222 [0.206, 0.239]). The 2 h hpsearch winner trades
   more (1.2 per game in 2v2) and gains (0.268 [0.254, 0.282]).
6. **Over PPO training (E4)** the benefit appears early (0.257 untrained, 0.291 at 100M steps with
   11 trades per game), then settles at 0.275-0.280 while trades fall to about 2.5 per game. Offers
   stay at about 60 per game but acceptance drops from 17% to 4-5%: trading becomes more selective
   and keeps most of its benefit.
"""


def main():
    rows = load_rows()
    trade, sp = trading(rows), selfplay_trades()
    res = sorted((describe(r, trade[r["events"]], sp) for r in rows),
                 key=lambda r: (r["exp"], ORDER.index(r["algo"]), r["run"], r["steps"] or 0))
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    captions = figures(res)

    md = ["# Q1 benefit: does trading help the agents that may trade?", "",
          "Generated from `results/eval.jsonl` (rows with `events` under `results/benefit/logs/`) by the commands in "
          "`results/benefit/run.sh`.", "",
          "**Protocol.** One checkpoint plays all four seats. Player trades are on for some seats and off for the "
          "others: a trade-off seat never builds or opens an offer and declines every offer, so the trade-on seats "
          "can only trade with each other. Bank and port trades stay allowed for everyone. Same boards (seed 2026; "
          "AZ: process k on seed 2026 + 100 k), every seating played. Per-seat win rate with a Wilson 95% interval, "
          "chance 0.25; truncated games count for nobody. *Ratio* = per-seat wins of a trade-on seat / per-seat "
          "wins of a trade-off seat. Trades per game are confirmed player trades (from the trade logs).", "",
          FINDINGS]

    def table(exp, title, cols):
        sel = [r for r in res if r["exp"] == exp]
        if not sel:
            return
        md.extend([f"## {title}", "", "| " + " | ".join(c for c, _ in cols) + " |",
                   "|" + "---|" * len(cols)])
        md.extend("| " + " | ".join(f(r) for _, f in cols) + " |" for r in sel)
        md.append("")

    steps = lambda r: "-" if r["steps"] is None else f"{r['steps'] / 1e6:.0f}M"
    base = [("agent", lambda r: r["algo"]), ("run", lambda r: f"`{r['run']}`"), ("steps", steps),
            ("games", lambda r: f"{r['games']}")]
    table("E1", "E1: two trade-on seats against two trade-off seats", base + [
        ("trade-on per seat", lambda r: fmt(r["trader"], r["trader_lo"], r["trader_hi"])),
        ("trade-off per seat", lambda r: fmt(r["other"], r["other_lo"], r["other_hi"])),
        ("ratio", lambda r: f"{r['ratio']:.2f}"), ("trades/game", lambda r: f"{r['trades_per_game']:.2f}"),
        ("offers/game", lambda r: f"{r['offers_per_game']:.1f}"),
        ("accepted", lambda r: "-" if r["accept_rate"] is None else f"{r['accept_rate']:.3f}"),
        ("truncated", lambda r: f"{r['truncated']}")])
    table("E2", "E2: one trade-off seat against three trade-on seats (being excluded)", base + [
        ("trade-off per seat", lambda r: fmt(r["other"], r["other_lo"], r["other_hi"])),
        ("trade-on per seat", lambda r: fmt(r["trader"], r["trader_lo"], r["trader_hi"])),
        ("ratio", lambda r: f"{r['ratio']:.2f}"), ("trades/game", lambda r: f"{r['trades_per_game']:.2f}"),
        ("truncated", lambda r: f"{r['truncated']}")])
    e3 = [("self-play trades/game", lambda r: "-" if r["selfplay_trades_per_game"] is None
           else f"{r['selfplay_trades_per_game']:.2f}")]
    table("E3", "E3: every final hpsearch checkpoint (two trade-on against two trade-off seats)", base + e3 + [
        ("trades/game", lambda r: f"{r['trades_per_game']:.2f}"),
        ("trade-on per seat", lambda r: fmt(r["trader"], r["trader_lo"], r["trader_hi"])),
        ("ratio", lambda r: f"{r['ratio']:.2f}"), ("truncated", lambda r: f"{r['truncated']}")])
    table("E4", "E4: over training (two trade-on against two trade-off seats)", base + [
        ("trades/game", lambda r: f"{r['trades_per_game']:.2f}"),
        ("trade-on per seat", lambda r: fmt(r["trader"], r["trader_lo"], r["trader_hi"])),
        ("ratio", lambda r: f"{r['ratio']:.2f}"), ("truncated", lambda r: f"{r['truncated']}")])

    e3 = [r for r in res if r["exp"] == "E3"]
    if e3:
        md.extend(["## E3 summary", ""])
        for name, sel in (("PPO", [r for r in e3 if r["algo"] == "PPO"]), ("DQN", [r for r in e3 if r["algo"] == "DQN"]),
                          ("PPO + DQN", e3)):
            if len(sel) > 2:
                md.append(f"- {name}: Spearman correlation of trades per game with the trade-on per-seat win rate "
                          f"{spearman([r['trades_per_game'] for r in sel], [r['trader'] for r in sel]):+.2f} "
                          f"({len(sel)} agents).")
        def pooled(sel):
            k = sum(round(r["trader"] * r["games"] * 2) for r in sel)
            n = sum(r["games"] for r in sel)
            lo, hi = wilson(k, n)
            return f"{fmt(k / n / 2, lo / 2, hi / 2)} ({n} games)"

        for a in ("PPO", "DQN"):
            sel = [r for r in e3 if r["algo"] == a]
            md.append(f"- Pooled over all {len(sel)} {a} agents: trade-on per-seat win rate {pooled(sel)}.")
        for label, sel in (("agents that (almost) never trade, < 0.1 trades/game",
                            [r for r in e3 if r["trades_per_game"] < 0.1]),
                           ("agents with 0.1-1 trades/game", [r for r in e3 if 0.1 <= r["trades_per_game"] < 1]),
                           ("agents with >= 1 trade/game", [r for r in e3 if r["trades_per_game"] >= 1])):
            if sel:
                md.append(f"- Pooled over the {len(sel)} {label}: trade-on per-seat win rate {pooled(sel)}.")
        md.append("")
    md.extend(["## Figures", ""])
    md.extend(f"- `figures/{n}.pdf`: {c}" for n, c in captions)
    md.extend(["", "## Caveats", "",
               "- The trade-off seats are the trade-trained policy with player trades masked, not agents trained "
               "without trades, so the benefit includes how much the policy relies on trading. An agent trained "
               "with `--no-trades` at equal hours is the cleaner control (needs a training run).",
               "- The trade-on seats were trained against partners that may accept; here two (E1) of their three "
               "possible partners always decline, so they make many offers that cannot succeed.",
               "- One training seed per configuration; E3 spreads over hyperparameters, not over seeds.",
               "- AZ matches ran on other boards than PPO/DQN (seed 2026 + 100 k per process).", ""])
    (OUT / "report.md").write_text("\n".join(md))
    print((OUT / "report.md").read_text())


if __name__ == "__main__":
    main()
