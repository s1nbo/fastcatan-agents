"""AlphaZero self-play with information-set search and a league, built for one CUDA GPU.

    python alphazero.py --name az_on_s1 --seed 1 --hours 2 [--no-trades] [--config best.json] [--resume]

The tree search is Python on the CPU, so ACTORS self-play processes (one CPU core each) run
searches in parallel, each with its own copy of the network on the GPU. One learner process
trains on the GPU from their finished games and sends new weights every SYNC_EVERY seconds.
The learner also decides the league: it writes each snapshot to <run>/pool/ and every weights
message names the pool, so all actors share one pool. The pool games go to as few actors as
possible (selfplay_share: with 12 actors and P_SELFPLAY 0.8, two play only pool games, one 40%,
the rest pure self-play). Each actor plays its new pool games against one opponent at a time,
drawn by PFSP every OPPONENT_EVERY seconds, and loads only the opponents still in play
(ActorLeague); the searches of the learner and its pool opponent in a step run together
(act_together). Run files and --resume as in ppo.py (the replay buffer is not saved). If
an actor dies, the learner stops too, so --resume can restart all. Set ACTORS to about the number
of free CPU cores.

Search, for each decision of the acting seat (SO-ISMCTS: one shared tree):
- every simulation re-samples the hidden cards from the root seat's view (Env.determinize)
  and walks the tree in that sampled world;
- leaves are evaluated from write_obs(acting seat), so the network never sees the sampled
  cards of other seats. Values are kept per seat; each seat picks what is best for itself;
- the tree branches on dice results; dev draws and steals are sampled by stepping;
- the root uses Gumbel top-k with sequential halving down to 2 candidates (N_SIMS
  simulations, the mctx schedule); interior nodes use PUCT.
Training targets: the improved Gumbel policy, and per seat either the final result of the game
(VALUE_TURNS = 0) or the search's value VALUE_TURNS turns later (n-step bootstrapping, see value_targets).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy/torch/fastcatan load (see common.py)

import argparse
import copy
import json
import math
import queue
import time

import fastcatan as fc
import numpy as np
import torch
from torch import nn

from common import (ADD, A, RandomAgent, TradeRules, Trunk, log, observe, one_hot, play, resume_run, run_dir,
                    save_resume, trade_mask, wins)
from league import League

ACTORS, NUM_ENVS, STEPS = 12, 64, 16  # self-play processes (12: fastest here); games in each; decisions per message
N_SIMS, TOP_K, C_PUCT, C_VISIT, C_SCALE = 32, 16, 1.5, 50, 0.1
LR, BATCH, REPLAY, REPLAY_RATIO = 3e-4, 1024, 2_000_000, 4  # each sample is trained on ~REPLAY_RATIO times
# Value target: 0 = the game's final result (every run up to az_big_s1). The value heads of az_long2_s1 and
# az_big_s1 memorized it: all ~1300 samples of a game share one board and one result, the replay holds only the
# last ~1500 games and each sample is trained on ~8 times, so a net can recall "this board: seat 2 wins" instead
# of judging the position (training value loss 0.005, worse than a constant guess on new games; 2026-12-11).
# K > 0: the search's root value at the first sample K turns later, the result if the game ends before (n-step
# bootstrapping as in MuZero). That target changes along a game, so the board alone does not predict it.
VALUE_TURNS = 0
P_SELFPLAY = 0.8  # share of pure self-play games (the same in every trainer)
WIDTH, DEPTH = 1024, 5  # hidden units per layer, hidden layers of the shared trunk
SNAPSHOT_EVERY = 20_000  # finished games (all actors) between league snapshots (the same in every trainer)
POOL_SIZE = 20  # most frozen past copies in the league pool, random anchor included (the same in every trainer)
CKPT_EVERY = 100_000_000  # env steps between kept checkpoints (the same in every trainer)
SYNC_EVERY, LOG_EVERY = 60, 60  # seconds
OPPONENT_EVERY = 600  # seconds an actor starts all its pool games against one opponent (then a new PFSP draw)
MONITOR_EVERY, RESUME_EVERY = 3600, 600  # seconds (the same in every trainer)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Net(nn.Module):
    """Policy logits over all actions and one value per seat, relative to the observer."""

    def __init__(self, width=None, depth=None):
        super().__init__()
        self.width, self.depth = width or WIDTH, depth or DEPTH
        self.trunk = Trunk(self.width, self.depth)
        self.policy, self.value = nn.Linear(self.width, fc.NUM_ACTIONS), nn.Linear(self.width, 4)

    def forward(self, obs):
        h = self.trunk(obs)
        return self.policy(h), torch.tanh(self.value(h))


class Node:
    """One tree node. The search visits nodes hundreds of thousands of times per second on lists of about
    ten numbers, where plain Python is several times faster than NumPy: W is a list, no NumPy per visit."""

    __slots__ = ("logits", "N", "W", "children", "legal", "p")

    def __init__(self):
        self.logits, self.N, self.W, self.children = None, 0, [0.0] * 4, {}
        self.legal = None  # the legal actions p (their prior) was last computed for

    def select(self, seat, legal):
        """PUCT among the actions (a list) legal in this sampled world."""
        if len(legal) == 1:
            return legal[0]
        if self.legal != legal:
            p = self.logits[legal]
            p = np.exp(p - p.max())
            self.legal, self.p = legal, (p / p.sum()).tolist()
        fpu = self.W[seat] / max(self.N, 1)  # unvisited actions start at this node's value
        kids = [self.children.get(a) for a in legal]
        c = C_PUCT * math.sqrt(max(sum([k.N for k in kids if k is not None]), 1))
        best, best_score = legal[0], -math.inf
        for a, k, p in zip(legal, kids, self.p):
            score = fpu + c * p if k is None or not k.N else k.W[seat] / k.N + c * p / (1 + k.N)
            if score > best_score:
                best, best_score = a, score
        return best


class AZAgent:
    name = "alphazero"

    def __init__(self, net=None, seed=0, n_sims=None):
        self.net = net if net is not None else Net().to(device)
        self.n_sims = N_SIMS if n_sims is None else n_sims
        self.rng, self.sims = np.random.default_rng(seed), 0
        self.env = fc.Env()  # scratch copy for the search; the real game is never searched
        self.obs = np.zeros(fc.OBS_SIZE, np.float32)
        self.mask = np.zeros(fc.NUM_ACTIONS, bool)

    def __deepcopy__(self, memo):  # for the league pool (an Env cannot be copied)
        return AZAgent(copy.deepcopy(self.net), int(self.rng.integers(2**31)), self.n_sims)

    def act(self, env, idx, obs, mask, seat, rules):
        """Search every row; the policy targets of searched rows are left in self.last."""
        if self.n_sims == 0:  # raw policy, no search
            with torch.no_grad():
                logits, v = self.net(torch.from_numpy(obs).to(device))
            logits = logits.masked_fill(~torch.from_numpy(mask).to(device), -1e8)
            return torch.distributions.Categorical(logits=logits).sample().cpu().numpy().astype(np.uint32), \
                v[:, 0].cpu().numpy()
        return act_together([(self, idx, obs, mask, seat)], env, rules)[0]

    def probs(self, env, idx, obs, mask, seat, rules):
        """The search policy (improved Gumbel policy); the network's policy when n_sims = 0."""
        if self.n_sims == 0:
            with torch.no_grad():
                logits, _ = self.net(torch.from_numpy(obs).to(device))
            return torch.softmax(logits.masked_fill(~torch.from_numpy(mask).to(device), -1e8), -1).cpu().numpy()
        actions, _ = self.act(env, idx, obs, mask, seat, rules)
        targets, searched, _ = self.last
        return np.where(searched[:, None], targets, one_hot(actions))

    def run(self, searches):
        """Drive the search generators together, batching their leaves into one forward pass."""
        return drive([(self, s) for s in searches])

    def search(self, snapshot, seat, legal, on, adds, offers, turn):
        """Generator: yields leaf observations, receives (logits, values).

        Returns (action, improved policy over all actions, the network's root value for `seat`, the search's root
        value per absolute seat: the mean over the simulations)."""
        root = Node()
        self.env.load_snapshot(snapshot)
        self.env.write_obs(seat, self.obs)
        root.logits, v = yield self.obs.copy()
        prior, gumbel = root.logits[legal], self.rng.gumbel(size=len(legal))
        actions, on, adds, offers, turn = legal.tolist(), on.tolist(), adds.tolist(), offers.tolist(), int(turn)
        cand = np.argsort(-(gumbel + prior))[:min(TOP_K, len(legal))]
        rounds, used = max(1, int(np.ceil(np.log2(len(cand))))), 0
        while used < self.n_sims:  # sequential halving down to 2 candidates, n_sims in all (as in mctx)
            visits = max(1, min(self.n_sims // (rounds * len(cand)), (self.n_sims - used) // len(cand)))
            for c in cand:
                for _ in range(visits):
                    yield from self.simulate(root, snapshot, seat, actions[c], on, adds[:], offers[:], turn)
            used += visits * len(cand)
            score = (gumbel + prior + self.sigma(root, legal, seat, 0.0))[cand]
            cand = cand[np.argsort(-score)][: max(2, len(cand) // 2)]
        target = np.zeros(fc.NUM_ACTIONS, np.float32)
        logits = prior + self.sigma(root, legal, seat, (v[0] + 1) / 2)
        target[legal] = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
        return legal[cand[0]], target, v[0], (np.array(root.W) / max(root.N, 1)).astype(np.float32)

    def sigma(self, root, legal, seat, default):
        """Gumbel's monotone transform of the root Q values (unvisited actions get `default`)."""
        kids = [root.children.get(a) for a in legal]
        q = np.array([(k.W[seat] / k.N + 1) / 2 if k and k.N else default for k in kids])
        return (C_VISIT + max((k.N for k in kids if k), default=0)) * C_SCALE * q

    def simulate(self, root, snapshot, root_seat, first, on, adds, offers, turn):
        """One simulation in a fresh determinization, starting with root action `first`.
        on, adds, offers: lists, one entry per seat; adds and offers are changed here (see Node on speed)."""
        env, mask = self.env, self.mask
        env.load_snapshot(snapshot)
        env.determinize(root_seat, int(self.rng.integers(2**63)))
        self.sims += 1
        path, node, a, seat = [root], root, first, root_seat
        while True:
            env.step(a)
            if ADD.start <= a < ADD.stop:
                adds[seat] += 1
            elif a == A.TRADE_OPEN:
                offers[seat] += 1
            node = node.children.get(a) or node.children.setdefault(a, Node())
            if a == A.ROLL_DICE:  # chance node: branch on the public dice result
                path.append(node)
                roll = env.dice_roll
                node = node.children.get(roll) or node.children.setdefault(roll, Node())
            path.append(node)
            if env.done:
                winner = env.winner
                values = [0.0] * 4 if env.truncated else [1.0 if s == winner else -1.0 for s in range(4)]
                break
            seat = env.actor_to_act
            if node.logits is None:  # new leaf: evaluated from the acting seat's own view
                env.write_obs(seat, self.obs)
                node.logits, v = yield self.obs.copy()
                v = v.tolist()
                values = v[-seat:] + v[:-seat] if seat else v  # relative -> absolute seats (np.roll(v, seat))
                break
            if env.turn_count != turn:
                adds, offers, turn = [0] * 4, [0] * 4, env.turn_count
            env.action_mask_dense(mask)
            a = node.select(seat, trade_mask(mask, on[seat], adds[seat], offers[seat]).nonzero()[0].tolist())
        v0, v1, v2, v3 = values
        for n in path:
            n.N += 1
            W = n.W
            W[0] += v0
            W[1] += v1
            W[2] += v2
            W[3] += v3

    def save(self, path, **extra):
        torch.save({"algo": "az", "width": self.net.width, "depth": self.net.depth, "net": self.net.state_dict(),
                    "n_sims": self.n_sims, **extra}, path)

    @classmethod
    def load(cls, path, n_sims=None):
        """n_sims: the budget the checkpoint was trained with, unless given. The other search settings come from
        the run's config.json next to the checkpoint (see search_settings)."""
        ckpt = torch.load(path, map_location=device, weights_only=True)
        net = Net(ckpt["width"], ckpt["depth"]).to(device)
        net.load_state_dict(ckpt["net"])
        search_settings(os.path.join(os.path.dirname(os.fspath(path)), "config.json"))
        return cls(net, n_sims=ckpt.get("n_sims", N_SIMS) if n_sims is None else n_sims)


SEARCH = ("TOP_K", "C_PUCT", "C_VISIT", "C_SCALE")  # search settings a checkpoint does not store
loaded_search = {}  # the ones set from a run's config.json in this process


def search_settings(config):
    """Search with the settings the run trained with: TOP_K, C_PUCT, C_VISIT and C_SCALE from its config.json
    (runs/<name>/config.json; a checkpoint without one, such as a pool snapshot, keeps the current ones). They
    are module globals, so every AZ agent of a process shares them: a run with other settings raises. Until
    2026-12-10 every AZ evaluation searched with the defaults above (TOP_K 16; results/final/DEVIATIONS.md)."""
    if not os.path.exists(config):
        return
    with open(config) as f:
        run = json.load(f)
    want = {k: run[k] for k in SEARCH if k in run}
    if any(loaded_search.get(k, v) != v for k, v in want.items()):
        raise ValueError(f"{config}: AZ search settings {want} differ from those loaded before {loaded_search}")
    if want != {k: loaded_search[k] for k in want if k in loaded_search}:
        print(f"AZ search settings from {config}: {want}", flush=True)
    loaded_search.update(want)
    globals().update(want)


def drive(jobs):
    """Run search generators to the end; jobs = [(agent, generator)] -> their results. Each round sends
    all pending leaves of one agent through its network in one forward pass, so searches of several
    agents take as many rounds as the longest one, not the sum. The passes of a round are all
    launched before the first result is read, and each comes back in one copy (fewer GPU waits)."""
    results, pending = [None] * len(jobs), {k: next(g) for k, (_, g) in enumerate(jobs)}
    while pending:
        groups = {}
        for k in pending:
            groups.setdefault(jobs[k][0], []).append(k)
        passes = []
        with torch.no_grad():
            for agent, ks in groups.items():
                logits, v = agent.net(torch.from_numpy(np.stack([pending[k] for k in ks])).to(device))
                passes.append((ks, torch.cat([logits, v], 1)))
        for ks, out in passes:
            out = out.cpu().numpy()
            for k, lg, vv in zip(ks, out[:, :-4], out[:, -4:]):
                try:
                    pending[k] = jobs[k][1].send((lg, vv))
                except StopIteration as stop:
                    results[k] = stop.value
                    del pending[k]
    return results


def act_together(calls, env, rules):
    """agent.act(env, idx, obs, mask, seat, rules) for several agents on their own rows of one step,
    calls = [(agent, idx, obs, mask, seat)], each agent at most once; returns [(actions, values)].
    The searches of all AZ agents run together (drive): one after the other, every pool opponent
    in a step added N_SIMS rounds of tiny batches to the learner's search (az_long_s1 slowed 2.3x
    with 3 snapshots in its pool). Together, each distinct agent still adds a forward pass per
    round (so the pool games go to few actors, see selfplay_share). Each AZ agent's policy targets
    are left in agent.last = (targets, searched rows, the search's root values per absolute seat)."""
    out, jobs, where = [], [], []
    for c, (agent, idx, obs, mask, seat) in enumerate(calls):
        if not isinstance(agent, AZAgent) or agent.n_sims == 0:  # no search, e.g. the random anchor
            out.append(agent.act(env, idx, obs, mask, seat, rules))
            continue
        out.append((np.zeros(len(idx), np.uint32), np.full(len(idx), np.nan, np.float32)))
        agent.last = np.zeros((len(idx), fc.NUM_ACTIONS), np.float32), np.zeros(len(idx), bool), \
            np.zeros((len(idx), 4), np.float32)
        for r, i in enumerate(idx):
            legal = np.flatnonzero(mask[r])
            if len(legal) == 1:  # forced move: no search, no training sample
                out[c][0][r] = legal[0]
                continue
            where.append((c, agent, r))
            jobs.append((agent, agent.search(env.snapshot(int(i)), int(seat[r]), legal, rules.on[i],
                                             rules.adds[i], rules.offers[i], rules.turn[i])))
    for (c, agent, r), (action, target, value, root_value) in zip(where, drive(jobs)):
        out[c][0][r], out[c][1][r] = action, value
        agent.last[0][r], agent.last[1][r], agent.last[2][r] = target, True, root_value
    return out


class ActorLeague(League):
    """One actor's part of the league. The learner decides the pool (snapshot ids, sent with the
    weights; the entries here are just ids). The actor starts all its pool games against one
    opponent, drawn by PFSP every OPPONENT_EVERY seconds (and at once when it leaves the pool), and
    loads it from <run>/pool/ then; a game keeps its opponent to the end, and an opponent no game
    uses any more is freed. So a step has few distinct opponents to search with, and only those are
    on the GPU (League draws one per game and holds every snapshot: 12 actors x a full pool do not
    fit). Over time the opponents still follow PFSP; its statistics are per actor."""

    def __init__(self, n, p_selfplay, size, seed, folder):
        self.folder, self.current, self.drawn = folder, None, -np.inf  # current: (entry, snapshot id, agent)
        self.playing = [None] * n  # per game slot: (snapshot id, agent) of its pool opponent
        super().__init__(n, p_selfplay, size, seed)

    def assign(self, i):
        """Draw the lineup of game slot i; a pool game is against the current opponent."""
        if self.rng.random() < self.p_selfplay:
            self.opponent[i], self.learner[i], self.playing[i] = -1, True, None
        else:
            j, id, agent = self.current or (0, None, self.pool[0])
            self.opponent[i], self.playing[i] = j, (id, agent)
            self.learner[i] = np.arange(4) % 2 == self.rng.integers(2)

    def draw(self, now):
        """Draw and load the next opponent if OPPONENT_EVERY seconds have passed or the current one
        left the pool. A file already gone (evicted since the last sync) means: draw again next time."""
        j, id, _ = self.current or (0, None, None)
        if self.p_selfplay >= 1 or now - self.drawn < OPPONENT_EVERY and self.ids[j] == id:
            return  # (an actor without pool games loads none)
        j = int(self.rng.choice(len(self.pool), p=self.pfsp()))
        try:
            agent = self.pool[0] if j == 0 else AZAgent.load(self.folder / f"{self.ids[j]}.pt")
        except FileNotFoundError:
            return
        self.current, self.drawn = (j, self.ids[j], agent), now

    def movers(self, learner, seat):
        """[(agent, rows)] of one step: the learner's rows first, then each pool opponent's."""
        mine = self.learner_rows(seat)
        groups = {learner: list(np.flatnonzero(mine))}
        for i in np.flatnonzero(~mine):
            groups.setdefault(self.playing[i][1], []).append(i)
        return [(agent, np.array(rows, np.int64)) for agent, rows in groups.items() if rows]

    def game_over(self, i, winner):
        """As League.game_over, but a game whose opponent left the pool meanwhile is not counted."""
        j = self.opponent[i]
        if j > 0 and self.ids[j] != self.playing[i][0]:
            self.opponent[i] = -1
        super().game_over(i, winner)


class Replay:
    """Ring buffer of (obs, legal mask, policy target, result per relative seat)."""

    def __init__(self, size):
        self.obs = np.zeros((size, fc.OBS_SIZE), np.float16)
        self.mask = np.zeros((size, fc.NUM_ACTIONS), bool)
        self.pi = np.zeros((size, fc.NUM_ACTIONS), np.float16)
        self.z = np.zeros((size, 4), np.float32)
        self.size, self.n, self.i = size, 0, 0

    def add(self, obs, mask, pi, z):
        """Add k samples (arrays with k rows)."""
        j = (self.i + np.arange(len(obs))) % self.size
        self.obs[j], self.mask[j], self.pi[j], self.z[j] = obs, mask, pi, z
        self.i, self.n = (self.i + len(obs)) % self.size, min(self.n + len(obs), self.size)

    def sample(self, k, rng):
        j = rng.integers(self.n, size=k)
        return [torch.from_numpy(x[j].astype(np.float32) if x.dtype == np.float16 else x[j]).to(device)
                for x in (self.obs, self.mask, self.pi, self.z)]


def value_targets(z, seats, q, turns, k=None):
    """Value targets of one finished game's samples (in play order), each relative to its sample's seat.
    z: the result per absolute seat; seats, q (the search's root value per absolute seat), turns: per sample.
    k = VALUE_TURNS: 0 -> z for every sample; k > 0 -> q of the first sample at least k turns later, z if none."""
    k = VALUE_TURNS if k is None else k
    target = np.tile(np.asarray(z, np.float32), (len(seats), 1))
    if k:
        j = np.searchsorted(turns, turns + k)  # turns never decrease within a game
        later = j < len(turns)
        target[later] = q[j[later]]
    return target[np.arange(len(seats))[:, None], (np.arange(4) + seats[:, None]) % 4]  # = np.roll(row, -seat)


def selfplay_share(rank):
    """Actor rank's share of pure self-play games. The pool games go to as few actors as possible,
    so the rest search with one network: a step with a pool opponent needs a second forward pass
    per simulation round (12 actors, 20% pool games: 5.4 instead of 4.3 ms per round, and as a
    second GPU client of every round in all actors it slowed az_long2_s1 from about 490M to
    160-230M simulations per hour). Over all ranks the share is P_SELFPLAY, as before."""
    return 1 - min(1.0, max(0.0, ACTORS * (1 - P_SELFPLAY) - rank))


def actor(rank, seed, trades, config, out, samples, weights, stop):
    """Self-play process: NUM_ENVS games with search; sends every finished game to the learner.
    Each weights message is (network weights, ids of the pool's snapshots in <run>/pool/)."""
    globals().update(config or {})
    torch.manual_seed(seed * 1000 + rank)  # seed * 1000 + rank: no stream shared with another run's actors
    torch.set_num_threads(1)
    agent = AZAgent(seed=seed * 1000 + rank)
    env = fc.BatchedEnv(NUM_ENVS, seed=seed * 1000 + rank)
    env.reset()
    rules = TradeRules(NUM_ENVS, trades)
    league = ActorLeague(NUM_ENVS, selfplay_share(rank), POOL_SIZE, seed * 1000 + rank, out / "pool")

    def sync():
        state, ids = weights.get()
        agent.net.load_state_dict(state)
        league.sync(ids, lambda id: id)  # just the ids: an opponent is loaded when drawn

    sync()
    pending = [[] for _ in range(NUM_ENVS)]  # samples of unfinished games, per slot
    done, steps_in_game = np.zeros(NUM_ENVS, np.uint8), np.zeros(NUM_ENVS, np.int64)
    learner = os.getppid()
    running = lambda: not stop.is_set() and os.getppid() == learner  # a killed learner leaves no orphans
    while running():
        if not weights.empty():  # newer weights and pool from the learner
            sync()
        league.draw(time.time())
        sims, games, lengths = agent.sims, [], []
        for _ in range(STEPS):  # the learner searches, pool opponents move in their seats
            obs, mask, seat, status = observe(env, NUM_ENVS)
            rules.apply(mask, seat, status[:, 2])
            calls = [(a, idx, obs[idx], mask[idx], seat[idx]) for a, idx in league.movers(agent, seat)]
            actions = np.zeros(NUM_ENVS, np.uint32)
            for (_, idx, *_), (a, _) in zip(calls, act_together(calls, env, rules)):
                actions[idx] = a
            if calls and calls[0][0] is agent:  # the learner's searched rows are training samples
                idx = calls[0][1]
                for r in np.flatnonzero(agent.last[1]):  # copies: a row view would keep the whole step alive
                    i = idx[r]
                    pending[i].append((obs[i].astype(np.float16), mask[i].copy(), agent.last[0][r].astype(np.float16),
                                       int(seat[i]), agent.last[2][r].copy(), int(status[i, 2])))
            env.step_autoreset(actions, done)
            rules.count(actions, seat)
            steps_in_game += 1
            for i in np.flatnonzero(done):
                winner = env.last_winner(int(i))
                z = np.zeros(4) if winner == fc.NO_PLAYER else np.where(np.arange(4) == winner, 1.0, -1.0)
                if pending[i]:
                    o, m, pi, s, q, t = zip(*pending[i])
                    games.append((np.array(o, np.float16), np.array(m), np.array(pi, np.float16),
                                  value_targets(z, np.array(s), np.array(q), np.array(t))))
                pending[i] = []
                league.game_over(i, winner)
                lengths.append((int(steps_in_game[i]), int(status[i, 2])))
                steps_in_game[i] = 0
        msg = dict(games=games, lengths=lengths, env_steps=STEPS * NUM_ENVS, sims=agent.sims - sims,
                   pool_winrate=float(np.mean(league.winrate)) if league.p_selfplay < 1 else None)
        while running():
            try:
                samples.put(msg, timeout=1)
                break
            except queue.Full:
                pass
    samples.cancel_join_thread()  # exit without waiting for unread messages


def train(name, seed=1, hours=None, trades=True, config=None, resume=False):
    """Learner: trains on the GPU from the games of ACTORS self-play processes. resume: as in ppo.train."""
    resumed = resume_run(name, hours) if resume else None
    if resumed:
        out, saved, state = resumed
        seed, trades, hours = saved["seed"], saved["trades"], saved["hours"]
        config = {k: v for k, v in saved.items() if k.isupper()}
    else:
        state, hours = None, 1.0 if hours is None else hours
    if unknown := set(config or {}) - {k for k in globals() if k.isupper()}:
        raise ValueError(f"--config has unknown constants: {sorted(unknown)}")
    globals().update(config or {})  # overrides of the constants above, e.g. from hpsearch.py
    resumes = state["resumes"] + 1 if state else 0
    rs = seed + 10_007 * resumes  # fresh random streams after each resume
    torch.manual_seed(rs)
    np.random.seed(rs)
    if not state:
        constants = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}
        out = run_dir(name, dict(algo="az", seed=seed, hours=hours, trades=trades, **constants))
    rng = np.random.default_rng(rs)
    agent, rnd = AZAgent(seed=rs), RandomAgent(rs)
    opt = torch.optim.Adam(agent.net.parameters(), lr=LR, weight_decay=1e-4)
    replay = Replay(REPLAY)
    pool = League(0, P_SELFPLAY, size=POOL_SIZE, seed=rs)  # which snapshots are in the pool; the actors hold the agents
    elapsed, env_steps, sim_steps, steps, total_games = 0.0, 0, 0, 0, 0
    snapshots = last_snapshot = 0  # snapshots taken; total_games at the last one
    if state:
        agent.net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        pool.load_state(state["league"], lambda id: id)  # the ids stand in for agents: the learner plays no games
        elapsed = state["elapsed"]
        env_steps, sim_steps, steps, total_games, snapshots, last_snapshot = (
            state[k] for k in ("env_steps", "sim_steps", "train_steps", "total_games", "snapshots", "last_snapshot"))
        log(out, dict(resumed=resumes, hours=elapsed / 3600, env_steps=env_steps))
    else:
        agent.save(out / f"ckpt_{0:012d}.pt", train_steps=0, env_steps=0)

    def message():
        return {k: v.detach().cpu() for k, v in agent.net.state_dict().items()}, list(pool.ids)

    ctx = torch.multiprocessing.get_context("spawn")
    samples, stop = ctx.Queue(maxsize=4 * ACTORS), ctx.Event()
    weights = [ctx.Queue() for _ in range(ACTORS)]
    for q in weights:
        q.put(message())
    actors = [ctx.Process(target=actor, args=(r, rs, trades, config, out, samples, weights[r], stop), daemon=True)
              for r in range(ACTORS)]
    for a in actors:
        a.start()

    start = time.time() - elapsed

    def save_state():
        save_resume(out, dict(resumes=resumes, elapsed=time.time() - start, env_steps=env_steps, sim_steps=sim_steps,
                              train_steps=steps, total_games=total_games, snapshots=snapshots,
                              last_snapshot=last_snapshot, net=agent.net.state_dict(), opt=opt.state_dict(),
                              league=pool.state()), pool.ids)

    save_state()
    next_ckpt = (env_steps // CKPT_EVERY + 1) * CKPT_EVERY
    now = time.time()
    last = dict(sync=now, log=now, monitor=now, resume=now)
    owed, losses, lengths, winrates = 0.0, [], [], []
    try:
        while time.time() - start < hours * 3600:
            if not all(a.is_alive() for a in actors):
                raise RuntimeError("an actor process died (its traceback is above); continue with --resume")
            try:
                msg = samples.get(timeout=1)
            except queue.Empty:
                msg = None
            if msg:
                for g in msg["games"]:
                    replay.add(*g)
                    owed = min(owed + len(g[0]) * REPLAY_RATIO / BATCH, 1000)
                env_steps, sim_steps = env_steps + msg["env_steps"], sim_steps + msg["sims"]
                lengths += msg["lengths"]
                total_games += len(msg["lengths"])
                if msg["pool_winrate"] is not None:  # actors with pool games only
                    winrates.append(msg["pool_winrate"])
            if total_games - last_snapshot >= SNAPSHOT_EVERY:  # the actors load it with the next weights
                snapshots, last_snapshot = snapshots + 1, total_games
                agent.save(out / "pool" / f"{snapshots}.pt", train_steps=steps, env_steps=env_steps)
                pool.add(None, snapshots)
            while owed >= 1 and replay.n >= 4 * BATCH:  # each sample is used about REPLAY_RATIO times
                obs, mask, pi, z = replay.sample(BATCH, rng)
                logits, v = agent.net(obs)
                logp = torch.log_softmax(logits.masked_fill(~mask, -1e8), -1)
                p_loss, v_loss = -(pi * logp).sum(-1).mean(), (v - z).pow(2).mean()
                opt.zero_grad()
                (p_loss + v_loss).backward()
                opt.step()
                losses.append((p_loss.item(), v_loss.item()))
                owed, steps = owed - 1, steps + 1

            now = time.time()
            if now - last["sync"] > SYNC_EVERY:
                update = message()
                for q in weights:
                    if q.empty():
                        q.put(update)
                last["sync"] = now
            if env_steps >= next_ckpt:  # kept for good, unlike the pool snapshots
                agent.save(out / f"ckpt_{next_ckpt:012d}.pt", train_steps=steps, env_steps=env_steps)
                next_ckpt = (env_steps // CKPT_EVERY + 1) * CKPT_EVERY
            if now - last["resume"] > RESUME_EVERY:
                save_state()
                last["resume"] = time.time()
            if now - last["log"] > LOG_EVERY:
                row = dict(train_steps=steps, env_steps=env_steps, sim_steps=sim_steps, hours=(now - start) / 3600,
                           games=len(lengths), total_games=total_games, replay=replay.n,
                           steps_per_turn=sum(s for s, _ in lengths) / max(1, sum(t for _, t in lengths)),
                           p_loss=float(np.mean([p for p, _ in losses])) if losses else None,
                           v_loss=float(np.mean([v for _, v in losses])) if losses else None,
                           pool_winrate=float(np.mean(winrates)) if winrates else None)
                if now - last["monitor"] > MONITOR_EVERY:
                    raw = AZAgent(agent.net, rs, n_sims=0)  # raw policy: cheap to play many games
                    row["vs_random_raw"] = wins(play([raw, rnd, raw, rnd], 50, 10_000, trades), [0, 2]) / 50
                    play([agent] * 4, 1, 20_000, trades, log_path=out / "games" / f"step_{steps:07d}.jsonl.gz")
                    last["monitor"] = time.time()
                log(out, row)
                losses, lengths, winrates, last["log"] = [], [], [], time.time()
    finally:
        stop.set()
        for a in actors:
            a.join(timeout=30)
            if a.is_alive():
                a.terminate()
    agent.save(out / f"ckpt_{env_steps:012d}.pt", train_steps=steps, env_steps=env_steps)
    save_state()  # --resume --hours <more> trains on


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hours", type=float, help="wall-clock training budget (default 1); with --resume: a new total")
    p.add_argument("--no-trades", action="store_true", help="block player trades for every seat")
    p.add_argument("--config", help="JSON file overriding the constants above (e.g. hpsearch's best)")
    p.add_argument("--resume", action="store_true",
                   help="continue runs/<name>/ from resume.pt with its own settings, or start it if it is new")
    args = p.parse_args()
    train(args.name, args.seed, args.hours, not args.no_trades,
          json.load(open(args.config)) if args.config else None, args.resume)
