"""Value head on fresh games: MSE of v(obs) vs the final result, from positions the net never trained on.
Policy-only self-play (no search), trades on, one game per slot. CPU only.
    python vcheck.py CKPT [GAMES] [SEED]"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))  # the repo root
import numpy as np, torch
import fastcatan as fc
from common import observe, TradeRules
import alphazero as az

torch.set_num_threads(2)
path, n, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64, int(sys.argv[3]) if len(sys.argv) > 3 else 777
ck = torch.load(path, map_location="cpu", weights_only=True)
net = az.Net(ck["width"], ck["depth"]); net.load_state_dict(ck["net"]); net.eval()
env, rules = fc.BatchedEnv(n, seed=seed), TradeRules(n, True)
env.reset()
rng = np.random.default_rng(seed)
done, fin = np.zeros(n, np.uint8), np.zeros(n, bool)
recs = [[] for _ in range(n)]  # (v vector, seat, turn)
z = np.zeros((n, 4)); turns = np.zeros(n)
for t in range(30000):
    obs, mask, seat, status = observe(env, n)
    rules.apply(mask, seat, status[:, 2])
    with torch.no_grad():
        logits, v = net(torch.from_numpy(obs))
    logits = logits.numpy().astype(np.float64); logits[~mask] = -np.inf
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    a = (p.cumsum(1) > rng.random((n, 1))).argmax(1).astype(np.uint32)
    for i in np.flatnonzero(~fin):
        recs[i].append((v[i].numpy(), int(seat[i]), int(status[i, 2])))
    env.step_autoreset(a, done)
    rules.count(a, seat)
    for i in np.flatnonzero(done & ~fin):
        w = env.last_winner(int(i)); fin[i] = True; turns[i] = status[i, 2]
        z[i] = 0 if w == fc.NO_PLAYER else np.where(np.arange(4) == w, 1.0, -1.0)
    if fin.all():
        break
err, frac = [], []
for i in range(n):
    if not fin[i]:
        continue
    for v, s, tt in recs[i]:
        err.append(((v - np.roll(z[i], -s)) ** 2).mean()); frac.append(tt / max(turns[i], 1))
err, frac = np.array(err), np.array(frac)
print(f"{path}: {fin.sum()} games, {len(err)} positions, truncated {int((np.abs(z[fin]).sum(1) == 0).sum())}, "
      f"mean turns {turns[fin].mean():.0f}")
print(f"  value MSE {err.mean():.3f} (constant predictor ~0.75)", "  by game progress:",
      "  ".join(f"{lo:.1f}-{lo + .25:.2f}: {err[(frac >= lo) & (frac < lo + .25 + 1e-9)].mean():.3f}" for lo in (0, .25, .5, .75)))
