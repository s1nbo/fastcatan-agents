"""Value head at the very first decision of 2000 new boards (no move played yet, so no play-style shift).
An honest net can't know the winner from an empty board: it should say about -0.5 for every seat."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))  # the repo root
import numpy as np, torch, fastcatan as fc
from common import observe
import alphazero as az
torch.set_num_threads(2)
env = fc.BatchedEnv(2000, seed=4242); env.reset()
obs, mask, seat, status = observe(env, 2000)
for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = az.Net(ck["width"], ck["depth"]); net.load_state_dict(ck["net"]); net.eval()
    with torch.no_grad():
        v = net(torch.from_numpy(obs))[1].numpy()
    print(f"{path}: own value mean {v[:, 0].mean():+.2f} sd {v[:, 0].std():.2f}, "
          f"|v| > 0.8 in {(np.abs(v) > 0.8).mean():.0%} of seat values, 'sure to win' (v > 0.5) for some seat on "
          f"{(v.max(1) > 0.5).mean():.0%} of boards")
