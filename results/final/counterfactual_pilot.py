"""Design pilot (run: python results/final/counterfactual_pilot.py ppo runs/ppo_big_s1/ckpt_006000000000.pt 48 32)
for counterfactual.py counts: variance components of the H1 quantity and costs. Not a result.
Trades from other boards (seed 50_000+) and other rollout seeds (first = 100_000) than the final run."""
import os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo
sys.path.insert(0, ROOT)
import numpy as np, torch, fastcatan as fc
import counterfactual as cf
from common import run, TradeRules, A
from evaluate import load

def collect(agent, n, rng):
    found, seed, games = [], 0, 0
    while len(found) < n:
        rules = TradeRules(64, True)
        def grab(env, obs, mask, seat, status, actions):
            for i in np.flatnonzero((actions >= A.TRADE_CONFIRM_BASE) & (actions < A.TRADE_CONFIRM_BASE + 4)):
                if rng.random() < 0.25:
                    found.append(dict(snapshot=env.snapshot(int(i)), proposer=int(seat[i]),
                                      partner=int(actions[i] - A.TRADE_CONFIRM_BASE), turn=int(rules.turn[i])))
        env = fc.BatchedEnv(64, seed=50_000 + seed); env.reset()
        run([agent] * 4, env, rules, on_step=grab)
        seed += 1; games += 64
    return found[:n], games

if __name__ == "__main__":
    name, path, n, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    torch.manual_seed(0)
    agent = load(path)
    t0 = time.time(); trades, games = collect(agent, n, np.random.default_rng(1)); tc = time.time() - t0
    m = max(1, cf.BATCH // (2 * k)); g, gu, t0 = [], [], time.time()
    for c in range(0, n, m):
        ch = trades[c:c + m]
        env, rules, moves, seeds = cf.branches(ch, k, 100_000 + c)
        env.step(moves, np.zeros(env.num_envs, np.uint8))
        won = (run([cf.Paired(agent, seeds)] * 4, env, rules)[:, 1][:, None] == np.arange(4)).reshape(len(ch), 2, k, 4)
        for t, tr in enumerate(ch):
            pp = won[t][:, :, [tr["proposer"], tr["partner"]]].mean(2)  # (2, k): (prop + partner) / 2 per game
            g.append(pp[0] - pp[1])                                      # paired differences, k
        print(f"{name}: {min(c + m, n)} trades", flush=True)
    tr_ = time.time() - t0
    g = np.array(g)                       # (n, k)
    within = g.var(1, ddof=1).mean()      # s^2: variance of one pair's difference (CRN)
    between = g.mean(1).var(ddof=1) - within / k  # sigma_b^2: variance of the true per-trade effects
    out = dict(agent=name, trades=n, pairs=k, collect_s=tc, collect_games=games, rollout_s=tr_,
               s2_paired=float(within), sigma_b2=float(between),
               share_pairs_same=float((g == 0).mean()),
               c_t=tc / n, c_r=tr_ / (n * 2 * k))
    out["k_opt"] = float(np.sqrt(out["s2_paired"] * out["c_t"] / (2 * max(out["sigma_b2"], 1e-9) * out["c_r"])))
    print(json.dumps(out), flush=True)
    with open(os.path.join(ROOT, "results/final/counterfactual_pilot.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
