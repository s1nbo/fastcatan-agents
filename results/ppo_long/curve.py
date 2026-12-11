"""Learning curves of the long runs (results/ppo_long/run.sh), from their rows in results/eval.jsonl.

    python results/ppo_long/curve.py                        # writes results/<algo>_long/{curve.csv, figures/learning.*}
    python results/ppo_long/curve.py --plateau dqn_long_s1  # also exits 0 if that run's stop rule holds, 1 if not

One figure per algorithm (the run name's prefix: ppo_*, dqn_*, az_*), with all of its runs.

Every evaluated checkpoint has three rows, all 2v2 on the same boards (seed 2026):
  ab   vs Alpha-Beta K=1, player trades off (the benchmark), 1000 games
  ref  vs the algorithm's 2 h hpsearch winner, trades on, GAMES games
  lag  vs the run's own checkpoint LAG env steps earlier (step 0 for the first ones), trades on, GAMES games
(LAG, GAMES per algorithm: 3B, 4000 for PPO and DQN; 200M, 1000 for AlphaZero, as in run.sh.)
Stop rule: after MIN_HOURS of training, the run's last two lag results have a Wilson lower bound <= 0.25,
i.e. no measurable gain over the last LAG env steps. The final model is then picked from the
checkpoints (crossplay), not taken as the last one: a run can get worse before it stops.
x = training hours (downtime after a crash not counted), from each run's metrics.jsonl.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFS = {"ppo": "runs/hp_ppo_s2_01/ckpt_000626786304.pt",  # the 2 h hpsearch winners (as in run.sh)
        "dqn": "runs/hp_dqn_s2_03/ckpt_000439744512.pt",
        "az": "runs/hp_az_s2_00/ckpt_000019787776.pt"}
LAG = {"ppo": 3_000_000_000, "dqn": 3_000_000_000, "az": 200_000_000}  # env steps (as in run.sh)
GAMES = {"ppo": 4000, "dqn": 4000, "az": 1000}  # games of the lag and ref matches
MIN_HOURS = 24
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RUNS = {  # name: (label, color, marker); runs of one algorithm share a figure
    "ppo_long_s1": ("1024 × 3, pool 20 (new copy every 20k games)", "#2a78d6", "o"),
    "ppo_big_s1": ("2048 × 3, pool 50 (new copy every 50k games)", "#0d3a7a", "s"),
    "ppo_vp_s1": ("2048 × 3, pool 50, reward own VP / 10 (H5 control)", "#8a5cc2", "^"),
    "dqn_long_s1": ("2048 × 3, pool 50 (new copy every 50k games)", "#c4560c", "o"),
    "az_long2_s1": ("1024 × 5, 64 simulations, pool 50 (new copy every 50k games)", "#1f7a4d", "o"),
    "az_big_s1": ("2048 × 3, 64 simulations, pool 50 (new copy every 50k games)", "#0b4a2e", "s"),
    "az_boot_s1": ("2048 × 3, 64 simulations, pool 50, value target = search value 4 turns later", "#7fbf3f", "^"),
}


def algo(name):
    return name.split("_")[0]


def out_dir(name):
    return ROOT / "results" / f"{algo(name)}_long"


def step(path):
    return int(re.search(r"ckpt_(\d+)\.pt", path).group(1))


def hours_at(name, steps):
    """Training hours of run `name` at the given env-step counts."""
    xs, hs = [0], [0.0]
    for line in open(ROOT / "runs" / name / "metrics.jsonl"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # the line being written
            continue
        if "update" in r or "step" in r or "train_steps" in r:  # training rows (PPO: update, DQN: step, AZ: train_steps)
            xs.append(r["env_steps"])
            hs.append(r["hours"])
    return np.interp(steps, xs, hs)


def table(name, evals):
    """One dict per evaluated checkpoint of run `name`, by env steps."""
    pts, prefix, ref, lag = {}, f"runs/{name}/", REFS[algo(name)], LAG[algo(name)]
    for r in evals:
        if not r["a"].startswith(prefix):
            continue
        lagged = f"{prefix}ckpt_{max(0, step(r['a']) - lag) // 10**8 * 10**8:012d}.pt"  # other self-matches: not lag
        kind = "ab" if r["b"] == "ab:1" else "ref" if r["b"] == ref else "lag" if r["b"] == lagged else None
        if kind:
            t = pts.setdefault(step(r["a"]), dict(run=name, step=step(r["a"])))
            t.update({kind: r["a_per_seat"], f"{kind}_lo": r["ci95"][0], f"{kind}_hi": r["ci95"][1],
                      f"{kind}_truncated": r["truncated"] / r["games"]})
    rows = [pts[s] for s in sorted(pts)]
    for t, h in zip(rows, hours_at(name, [t["step"] for t in rows]) if rows else []):
        t["hours"] = round(float(h), 2)
    return rows


def plateau(rows):
    late = [t for t in rows if "lag" in t and t["step"] > LAG[algo(t["run"])] and t["hours"] >= MIN_HOURS]
    return len(late) >= 2 and all(t["lag_lo"] <= 0.25 for t in late[-2:])


def steps_label(x):
    return f"{x / 1e9:g}B" if x >= 1e9 else f"{x / 1e6:g}M"


def figure(tables, base, out, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "axes.titlelocation": "left",
                         "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
                         "figure.constrained_layout.use": True})
    panels = [("ab", "a  Against Alpha-Beta K=1 (player trades off, 1000 games)"),
              ("ref", f"b  Against the 2 h hyperparameter-search winner (trades on, {GAMES[a]} games)"),
              ("lag", f"c  Against itself {steps_label(LAG[a])} env steps earlier (trades on, {GAMES[a]} games): "
                      "above 0.25 = still improving")]
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 6.9), sharex=True)
    for ax, (kind, title) in zip(axes, panels):
        lo, hi = [0.25], [0.25]
        for name, rows in tables.items():
            label, color, marker = RUNS[name]
            sel = [t for t in rows if kind in t and (kind != "lag" or t["step"] > LAG[a])]  # lag: not vs the untrained net
            if not sel:
                continue
            x, y = [t["hours"] for t in sel], [t[kind] for t in sel]
            ax.fill_between(x, [t[f"{kind}_lo"] for t in sel], [t[f"{kind}_hi"] for t in sel], color=color,
                            alpha=0.15, lw=0)
            ax.plot(x, y, color=color, lw=1.4, marker=marker, ms=4, mec="white", mew=0.8,
                    label=label if kind == "ab" else None)
            ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points", color=INK,
                        fontsize=7, va="center")  # direct label: the latest value
            lo += [t[f"{kind}_lo"] for t in sel]
            hi += [t[f"{kind}_hi"] for t in sel]
        ax.axhline(0.25, color=INK_2, lw=0.8, ls=(0, (3, 3)))
        # reference label where the curves are not: a right/above, b right/below, c left/below
        text, x0, dy = dict(ab=("chance 0.25", 1, 2), ref=("equal strength 0.25", 1, -2), lag=("no gain 0.25", 0, -2))[kind]
        ax.annotate(text, (x0, 0.25), xycoords=("axes fraction", "data"), xytext=(-2 if x0 else 2, dy),
                    textcoords="offset points", color=INK_2, fontsize=7, ha="right" if x0 else "left",
                    va="bottom" if dy > 0 else "top")
        if kind == "ab" and base:
            ax.axhline(base["a_per_seat"], color=INK_2, lw=0.8, ls=(0, (1, 2)))
            ax.annotate(f"2 h search winner {base['a_per_seat']:.3f}", (1, base["a_per_seat"]),
                        xycoords=("axes fraction", "data"), xytext=(-2, 2), textcoords="offset points",
                        color=INK_2, fontsize=7, ha="right", va="bottom")
            lo.append(base["a_per_seat"])
        if kind == "lag":
            ax.axvline(MIN_HOURS, color=INK_2, lw=0.8, ls=(0, (1, 2)))
            ax.annotate(f"stop rule from {MIN_HOURS} h", (MIN_HOURS, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, -2), textcoords="offset points", color=INK_2, fontsize=7, va="top")
        ax.set_title(title, color=INK)
        ax.set_ylabel("per-seat win rate")
        ax.set_ylim(max(0, min(lo) - 0.02), max(hi) + 0.03)
    if len(tables) > 1:
        fig.legend(loc="outside upper left", ncol=1)
    axes[-1].set_xlabel("training hours")
    axes[-1].set_xlim(left=0)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"learning.{ext}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plateau", metavar="RUN", help="exit 0 if the stop rule holds for this run, else 1")
    args = p.parse_args()
    evals = [r for r in map(json.loads, open(ROOT / "results" / "eval.jsonl")) if r.get("mode") == "vs"]
    tables = {name: rows for name in RUNS if (ROOT / "runs" / name).exists() and (rows := table(name, evals))}
    keys = ["run", "step", "hours"] + [f"{k}{s}" for k in ("ab", "ref", "lag") for s in ("", "_lo", "_hi", "_truncated")]
    for a in sorted({algo(name) for name in tables}):
        mine = {name: rows for name, rows in tables.items() if algo(name) == a}
        out = out_dir(next(iter(mine)))
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "curve.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(t for rows in mine.values() for t in rows)
        base = next((r for r in reversed(evals) if r["a"] == REFS[a] and r["b"] == "ab:1"), None)
        figure(mine, base, out, a)
    for name, rows in tables.items():
        t = rows[-1]
        print(f"{name}: {len(rows)} checkpoints, latest {t['step'] / 1e9:.1f}B steps at {t['hours']:.1f} h: "
              + "  ".join(f"{k} {t[k]:.3f} [{t[k + '_lo']:.3f}, {t[k + '_hi']:.3f}]" for k in ("ab", "ref", "lag") if k in t)
              + ("  -> plateau" if plateau(rows) else ""))
    if args.plateau:
        raise SystemExit(0 if args.plateau in tables and plateau(tables[args.plateau]) else 1)


if __name__ == "__main__":
    main()
