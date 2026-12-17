"""Value heads of several nets on the SAME games: MSE of v(obs) vs the final result. The games are played by the
policy of the first net (no search, trades on), so a change in MSE between nets is the value head, not the games.
    python vcross.py POLICY_CKPT VALUE_CKPT [VALUE_CKPT ...] [--games N] [--seed S]"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))  # the repo root
import argparse
import numpy as np, torch, fastcatan as fc
from common import observe, TradeRules
import alphazero as az

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("values", nargs="+")
ap.add_argument("--games", type=int, default=64); ap.add_argument("--seed", type=int, default=777)
args = ap.parse_args()
torch.set_num_threads(2)

def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = az.Net(ck["width"], ck["depth"]); net.load_state_dict(ck["net"]); return net.eval()

n, policy, values = args.games, load(args.policy), [load(p) for p in args.values]
env, rules = fc.BatchedEnv(n, seed=args.seed), TradeRules(n, True)
env.reset()
rng = np.random.default_rng(args.seed)
done, fin = np.zeros(n, np.uint8), np.zeros(n, bool)
recs = [[] for _ in range(n)]  # (one value vector per value net, seat, turn)
z, turns = np.zeros((n, 4)), np.zeros(n)
for t in range(30000):
    obs, mask, seat, status = observe(env, n)
    rules.apply(mask, seat, status[:, 2])
    with torch.no_grad():
        x = torch.from_numpy(obs)
        logits, _ = policy(x)
        vs = [net(x)[1].numpy() for net in values]
    logits = logits.numpy().astype(np.float64); logits[~mask] = -np.inf
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    a = (p.cumsum(1) > rng.random((n, 1))).argmax(1).astype(np.uint32)
    for i in np.flatnonzero(~fin):
        recs[i].append(([v[i] for v in vs], int(seat[i]), int(status[i, 2])))
    env.step_autoreset(a, done)
    rules.count(a, seat)
    for i in np.flatnonzero(done & ~fin):
        w = env.last_winner(int(i)); fin[i] = True; turns[i] = status[i, 2]
        z[i] = 0 if w == fc.NO_PLAYER else np.where(np.arange(4) == w, 1.0, -1.0)
    if fin.all():
        break
print(f"games by {args.policy}: {fin.sum()} games, mean turns {turns[fin].mean():.0f}")
for k, path in enumerate(args.values):
    err, frac = [], []
    for i in np.flatnonzero(fin):
        for v, s, tt in recs[i]:
            err.append(((v[k] - np.roll(z[i], -s)) ** 2).mean()); frac.append(tt / max(turns[i], 1))
    err, frac = np.array(err), np.array(frac)
    print(f"  value of {path}: MSE {err.mean():.3f}  by game progress:",
          "  ".join(f"{lo:.2f}: {err[(frac >= lo) & (frac < lo + .25 + 1e-9)].mean():.3f}" for lo in (0, .25, .5, .75)))
