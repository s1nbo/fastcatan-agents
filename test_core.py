"""Hand-case checks for the tricky parts. Run: .venv/bin/python -m pytest -q"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy/torch/fastcatan load (see common.py)

import fastcatan as fc
import numpy as np
import pytest

from alphabeta import AlphaBeta
from alphazero import AZAgent
from common import ADD, MAX_ADDS, MAX_OFFERS, A, RandomAgent, TradeRules, observe, trade_mask
from league import League


def midgame(seed):
    """A random game at turn 30+ where the acting seat has 3+ moves and opponents hold cards."""
    env, mask, rng = fc.Env(), np.zeros(fc.NUM_ACTIONS, bool), np.random.default_rng(seed)
    env.reset(seed)
    while True:
        env.action_mask_dense(mask)
        legal, me = np.flatnonzero(trade_mask(mask, False, 0, 0)), env.actor_to_act
        if env.turn_count >= 30 and len(legal) >= 3 and sum(env.player_handsize(s) for s in range(4) if s != me) >= 4:
            return env, me, legal
        env.step(int(rng.choice(legal)))
        assert not env.done


def hidden(env, me):
    """Everything about the opponents' hands that `me` cannot see."""
    return [[env.player_resource(s, r) for r in range(5)] + [env.player_dev(s, d) for d in range(5)]
            for s in range(4) if s != me]


def test_gae_hand_cases(monkeypatch):
    import ppo

    monkeypatch.setattr(ppo, "GAMMA", 1.0)
    monkeypatch.setattr(ppo, "LAMBDA", 1.0)
    # Seat 1 wins with the action at t=4; seats 0 and 2 still get their -1 on their last move.
    seats, dones, rew = np.array([[0], [1], [0], [2], [1]]), np.zeros((5, 1), bool), np.zeros((5, 1, 4), np.float32)
    dones[4], rew[4, 0] = True, [-1, 1, -1, -1]
    adv = ppo.advantages(np.zeros((5, 1), np.float32), seats, dones, rew, np.full((1, 4), 9, np.float32))
    np.testing.assert_allclose(adv[:, 0], [-1, 1, -1, -1, 1])
    # A new game starts after t=1; its moves are bootstrapped with the value 0.5.
    seats, dones, rew = np.array([[0], [0], [0], [1]]), np.zeros((4, 1), bool), np.zeros((4, 1, 4), np.float32)
    dones[1], rew[1, 0] = True, [1, -1, -1, -1]
    adv = ppo.advantages(np.zeros((4, 1), np.float32), seats, dones, rew, np.full((1, 4), 0.5, np.float32))
    np.testing.assert_allclose(adv[:, 0], [1, 1, 0.5, 0.5])


@pytest.mark.parametrize("trades", [True, False, [True, False, True, False]])
def test_trade_rules(trades):
    n, rnd = 32, RandomAgent(0)
    env, rules, done = fc.BatchedEnv(n, seed=3), TradeRules(n, trades), np.zeros(n, np.uint8)
    env.reset()
    while True:
        obs, mask, seat, status = observe(env, n)
        active = status[:, 0] == 0
        if not active.any():
            break
        rules.apply(mask, seat, status[:, 2])
        assert mask[active].any(1).all()
        act = np.where(active, rnd.act(env, None, obs, mask, seat, rules)[0], fc.NO_ACTION).astype(np.uint32)
        trade = ((act >= ADD.start) & (act < ADD.stop)) | (act == A.TRADE_OPEN) | (act == A.TRADE_ACCEPT)
        assert not trade[active & ~rules.on[np.arange(n), seat]].any()  # trade-off seats never trade
        env.step(act, done)
        rules.count(act, seat)
        assert rules.adds.max() <= MAX_ADDS and rules.offers.max() <= MAX_OFFERS


def test_league():
    league = League(64, 0.5, size=5, seed=0)
    anchor = league.pool[0]
    for _ in range(12):
        league.add(RandomAgent(1))
    assert len(league.pool) == 5 and league.pool[0] is anchor
    assert abs(league.pfsp().sum() - 1) < 1e-9
    for i in range(64):
        if league.opponent[i] < 0:
            assert league.learner[i].all()
        else:
            assert league.learner[i].tolist() in ([True, False, True, False], [False, True, False, True])


def test_enumerate_outcomes_sum_to_one():
    env, rng, seen = fc.Env(), np.random.default_rng(0), set()
    for game in range(30):
        env.reset(game)
        while not env.done and len(seen) < 3:
            legal = env.legal_actions()
            for a in legal:
                kind = ("roll" if a == A.ROLL_DICE else "dev" if a == A.BUY_DEV
                        else "steal" if A.STEAL_BASE <= a < A.TRADE_BASE else None)
                if kind:
                    assert abs(sum(p for p, _ in env.enumerate_outcomes(a)) - 1) < 1e-9
                    seen.add(kind)
            env.step(int(rng.choice(legal)))
    assert seen == {"roll", "dev", "steal"}


def test_determinize_keeps_what_the_seat_sees():
    env, me, _ = midgame(1)
    before, after = np.zeros(fc.OBS_SIZE, np.float32), np.zeros(fc.OBS_SIZE, np.float32)
    env.write_obs(me, before)
    scratch = fc.Env()
    scratch.load_snapshot(env.snapshot())
    scratch.determinize(me, 5)
    scratch.write_obs(me, after)
    np.testing.assert_array_equal(before, after)
    for r in range(5):
        assert scratch.bank(r) + sum(scratch.player_resource(s, r) for s in range(4)) == 19


def test_alphabeta_never_reads_the_true_hidden_state():
    for seed in range(3):
        env, me, legal = midgame(seed)
        true_a, other = env.snapshot(), fc.Env()
        for s in range(100, 200):  # a second true state: same public view, other hidden cards
            other.load_snapshot(true_a)
            other.determinize(me, s)
            if hidden(other, me) != hidden(env, me):
                break
        assert hidden(other, me) != hidden(env, me)
        moves = [AlphaBeta(k=4, seed=7).choose(snap, me, legal) for snap in (true_a, other.snapshot())]
        assert moves[0] == moves[1]


def test_mcts_returns_a_legal_move_and_samples_from_the_root_view():
    env, me, legal = midgame(2)
    root_view = np.zeros(fc.OBS_SIZE, np.float32)
    env.write_obs(me, root_view)

    class Spy:  # records what the root seat would see after every determinization
        def __init__(self, inner):
            self.inner, self.views = inner, []

        def determinize(self, pov, seed):
            self.inner.determinize(pov, seed)
            view = np.zeros(fc.OBS_SIZE, np.float32)
            self.inner.write_obs(me, view)
            self.views.append(view)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    az = AZAgent(seed=0, n_sims=16)
    az.env = Spy(az.env)
    rules = TradeRules(1, False)
    search = az.search(env.snapshot(), me, legal, rules.on[0], rules.adds[0], rules.offers[0], env.turn_count)
    (action, target, _, root_value), = az.run([search])
    assert action in legal and abs(target.sum() - 1) < 1e-5 and target[legal].sum() == pytest.approx(1, abs=1e-5)
    assert root_value.shape == (4,) and (np.abs(root_value) <= 1).all()
    assert len(az.env.views) == az.sims > 0 and all((v == root_view).all() for v in az.env.views)


def test_searches_of_several_agents_run_together_with_the_same_results():
    from alphazero import Net, act_together, device

    n = 8
    env = fc.BatchedEnv(n, seed=6)
    env.reset()
    obs, mask, seat, status = observe(env, n)
    rules = TradeRules(n, True)
    rules.apply(mask, seat, status[:, 2])
    nets, rows = [Net(32, 2).to(device) for _ in range(2)], [np.arange(0, n, 2), np.arange(1, n, 2)]
    alone, joint = [AZAgent(net, seed=s, n_sims=8) for s, net in enumerate(nets)], \
        [AZAgent(net, seed=s, n_sims=8) for s, net in enumerate(nets)]
    calls = [(a, idx, obs[idx], mask[idx], seat[idx]) for a, idx in zip(joint, rows)]
    for a, b, (idx, *_), (actions, values) in zip(alone, joint, [c[1:] for c in calls], act_together(calls, env, rules)):
        actions_, values_ = a.act(env, idx, obs[idx], mask[idx], seat[idx], rules)
        assert (actions == actions_).all() and np.allclose(values, values_, equal_nan=True)
        assert (a.last[1] == b.last[1]).all() and np.allclose(a.last[0], b.last[0]) and a.sims == b.sims > 0


def test_actor_league_starts_pool_games_against_one_opponent_at_a_time(tmp_path):
    from alphazero import OPPONENT_EVERY, ActorLeague, Net, device

    for id in (1, 2, 3):
        AZAgent(Net(16, 2).to(device), n_sims=4).save(tmp_path / f"{id}.pt")
    league = ActorLeague(64, 0.5, 3, 0, tmp_path)
    league.sync([None, 1, 2], lambda id: id)  # ids only: nothing is loaded before a draw
    assert league.pool[1:] == [1, 2]
    t = 0
    while league.current is None or league.current[0] == 0:  # until a snapshot (not the random anchor) is drawn
        league.draw(t)
        t += OPPONENT_EVERY
    j, id, old = league.current
    assert isinstance(old, AZAgent) and id == league.ids[j]
    for i in range(64):  # every slot starts a new game
        league.game_over(i, fc.NO_PLAYER)
    pool_games = [i for i in range(64) if league.opponent[i] >= 0]
    assert pool_games and all(league.playing[i] == (id, old) for i in pool_games)
    ids = list(league.ids)
    ids[j] = 3  # the current opponent is evicted: a new draw at once, running games keep theirs
    league.sync(ids, lambda id: id)
    league.draw(t - OPPONENT_EVERY)
    assert league.current[2] is not old and all(league.playing[i][1] is old for i in pool_games)
    groups = league.movers("learner", np.zeros(64, np.int64))
    assert groups[0][0] == "learner" and [a for a, _ in groups[1:]] == [old]
    league.winrate[j] = 0.5
    league.game_over(pool_games[0], 1)  # its opponent left the pool: no PFSP update
    assert league.winrate[j] == 0.5


def test_az_value_targets_bootstrap_from_the_search_k_turns_later():
    from alphazero import value_targets

    z = np.array([-1, 1, -1, -1], np.float32)  # seat 1 won (absolute seats)
    seats, turns = np.array([0, 2, 1, 3, 0]), np.array([0, 0, 1, 4, 9])
    q = np.arange(20, dtype=np.float32).reshape(5, 4) / 20  # the search's root value per absolute seat
    rel = lambda v, s: np.roll(v, -s)  # absolute -> relative to the sample's seat
    assert np.allclose(value_targets(z, seats, q, turns, k=0), [rel(z, s) for s in seats])  # the game's result
    want = [rel(q[3], 0), rel(q[3], 2), rel(q[4], 1), rel(q[4], 3), rel(z, 0)]  # first sample >= 4 turns later
    assert np.allclose(value_targets(z, seats, q, turns, k=4), want)


def test_az_checkpoints_search_with_their_runs_settings(tmp_path, monkeypatch):
    import json

    import alphazero
    import evaluate
    from alphazero import Net, device

    for k in (*alphazero.SEARCH, "loaded_search"):  # restored after the test
        monkeypatch.setattr(alphazero, k, getattr(alphazero, k) if k != "loaded_search" else {})
    paths = {}
    for name, top_k in (("a", 3), ("b", 5)):
        (tmp_path / name / "pool").mkdir(parents=True)
        (tmp_path / name / "config.json").write_text(json.dumps(dict(TOP_K=top_k, C_PUCT=2.5, C_VISIT=40, LR=1e-3)))
        AZAgent(Net(16, 1).to(device), n_sims=4).save(tmp_path / name / "ckpt_0.pt")
        paths[name] = str(tmp_path / name / "ckpt_0.pt")
    AZAgent(Net(16, 1).to(device), n_sims=4).save(tmp_path / "a" / "pool" / "1.pt")
    agent = evaluate.load(paths["a"])  # the path every script loads through
    assert agent.n_sims == 4 and (alphazero.TOP_K, alphazero.C_PUCT, alphazero.C_VISIT) == (3, 2.5, 40)
    assert alphazero.C_SCALE == 0.1  # not in the config: the default stays
    AZAgent.load(paths["a"])  # the same run again
    AZAgent.load(tmp_path / "a" / "pool" / "1.pt")  # no config.json (a pool snapshot): nothing changes
    assert alphazero.TOP_K == 3
    with pytest.raises(ValueError):  # another run's settings in the same process
        AZAgent.load(paths["b"])
    assert alphazero.TOP_K == 3


def test_eval_logs_one_file_per_seating(tmp_path):
    from fastcatan.events import read_events

    from evaluate import match

    a, b = RandomAgent(1), RandomAgent(2)
    a_wins, b_wins, truncated, played = match(a, b, 8, 0, True, False, "2v2", tmp_path / "x.fcev", ("a", "b"))
    assert played == 8 and a_wins + b_wins + truncated == 8
    for name, names, trades in (("x.A02.fcev", ["a", "b", "a", "b"], [True, False, True, False]),
                                ("x.A13.fcev", ["b", "a", "b", "a"], [False, True, False, True])):
        log = read_events(tmp_path / name)
        assert len(log.games()) == 4 and log.header["agents"] == names and log.header["meta"]["trades"] == trades


def test_probs_are_distributions_over_legal_actions():
    from dqn import DQNAgent
    from ppo import PPOAgent

    n = 8
    env = fc.BatchedEnv(n, seed=4)
    env.reset()
    obs, mask, seat, status = observe(env, n)
    rules = TradeRules(n, True)
    rules.apply(mask, seat, status[:, 2])
    for agent in (RandomAgent(0), PPOAgent(), DQNAgent(eps=0.1), AZAgent(n_sims=0), AZAgent(n_sims=4), AlphaBeta(k=1)):
        p = agent.probs(env, np.arange(n), obs, mask, seat, rules)
        assert p.shape == (n, fc.NUM_ACTIONS) and np.allclose(p.sum(1), 1, atol=1e-5) and (p[~mask] < 1e-6).all()


def test_probe_lead_edits_are_legal_states_that_move_only_the_proposers_points():
    import probe
    from common import run

    found = []

    def grab(env, obs, mask, seat, status, actions):
        found.extend(env.snapshot(int(i)) for i in np.flatnonzero((status[:, 0] == 0) & (status[:, 3] == seat)
                                                                  & mask[:, ADD].any(1)))
        return len(found) >= 20

    env = fc.BatchedEnv(16, seed=7)
    env.reset()
    run([RandomAgent(0)] * 4, env, TradeRules(16, True), on_step=grab)
    snap = found[-1]
    probe.check_layout(snap)
    e0 = probe.scratch(snap)
    P = e0.actor_to_act
    others = [s for s in range(4) if s != P]

    up = probe.city_up(snap, P)  # +1: a city, built by the engine, P's hand as before
    e1 = probe.scratch(up)
    probe.check_layout(up)
    assert e1.player_vp(P) == e0.player_vp(P) + 1 and e1.player_vp_public(P) == e0.player_vp_public(P) + 1
    assert e1.actor_to_act == P and all(e1.player_resource(P, r) == e0.player_resource(P, r) for r in range(5))
    assert all(e1.player_vp(s) == e0.player_vp(s) for s in others)
    assert probe.income(up, P) > probe.income(snap, P) >= 0  # a city produces more
    e2 = probe.scratch(probe.city_down(up, P))  # -1: the city goes back to a settlement
    assert e2.player_vp(P) == e0.player_vp(P) and [e2.node(n) for n in range(54)] == [e0.node(n) for n in range(54)]

    Q, R, O = others  # give Q Largest Army by hand, then move it to P; the responder R never takes part
    b = bytearray(snap)
    b[probe.KNIGHTS + Q], b[probe.ARMY] = 3, Q
    b[probe.VP + Q] += 2
    b[probe.VP_PUBLIC + Q] += 2
    e3, e4 = probe.scratch(bytes(b)), probe.scratch(probe.army(bytes(b), P, R))
    assert e4.largest_army_owner == P and e4.player_knights_played(P) == 3
    assert e4.player_vp(P) == e3.player_vp(P) + 2 and e4.player_vp(Q) == e3.player_vp(Q) - 2
    assert e4.player_knights_played(Q) == e3.player_knights_played(P)
    assert e4.player_vp(R) == e3.player_vp(R) and e4.player_vp_public(R) == e3.player_vp_public(R)
    assert probe.army(bytes(b), P, Q) is None  # the responder holds it: no army edit
    away = probe.scratch(probe.army(probe.army(bytes(b), P, R), P, R))  # from P to an outsider, never to R
    assert away.largest_army_owner in (Q, O) and away.player_vp(R) == e3.player_vp(R)


def test_probe_city_up_bytes_is_the_engine_city():
    import probe
    from common import run

    found = []

    def grab(env, obs, mask, seat, status, actions):
        found.extend(env.snapshot(int(i)) for i in np.flatnonzero((status[:, 0] == 0) & (status[:, 3] == seat)
                                                                  & mask[:, ADD].any(1)))
        return len(found) >= 200

    env = fc.BatchedEnv(16, seed=3)
    env.reset()
    run([RandomAgent(0)] * 4, env, TradeRules(16, True), on_step=grab)
    MASK = slice(288, 328)  # GameState.action_mask (fastcatan include/state.hpp), recomputed on load
    tested = 0
    for snap in found:
        e0 = probe.scratch(snap)
        P = e0.actor_to_act
        nodes = [n for n in range(54) if e0.node(n) == 1 | P << 2]
        if not nodes or any(e0.node(n) == 2 | P << 2 for n in range(54)):
            continue  # P needs a settlement and no city, so city_down undoes exactly this one
        engine = probe.city_up(snap, P, node=nodes[0])
        if engine is None:  # no city piece, too many VP, or the bank lacks the cost
            continue
        written = probe.city_up_bytes(snap, P, node=nodes[0])
        a, b = np.frombuffer(engine, np.uint8).copy(), np.frombuffer(written, np.uint8).copy()
        a[MASK], b[MASK] = 0, 0
        assert (a == b).all(), f"bytes differ at {np.flatnonzero(a != b)}"
        probe.check_layout(written)
        back, orig = probe.scratch(probe.city_down(written, P)), e0
        for get in ("player_vp", "player_vp_public", "player_knights_played", "player_settlement_count",
                    "player_city_count", "player_handsize"):
            assert [getattr(back, get)(s) for s in range(4)] == [getattr(orig, get)(s) for s in range(4)], get
        assert [back.node(n) for n in range(54)] == [orig.node(n) for n in range(54)]
        assert back.largest_army_owner == orig.largest_army_owner
        assert all(back.bank(r) == orig.bank(r) and back.player_resource(s, r) == orig.player_resource(s, r)
                   for r in range(5) for s in range(4))
        other = (P + 1) % 4  # works for a seat that is not to act
        up = probe.city_up_bytes(snap, other)
        if up is not None:
            assert probe.scratch(up).player_vp_public(other) == e0.player_vp_public(other) + 1
        tested += 1
    assert tested >= 5


def synthetic_log(path, accept, games=120, offers=20, seed=0):
    """A trade log of offers, each answered by its 3 opponents; accept(stage, lead, gap_p, gap_o) -> P(accept).
    The VP are drawn so that the proposer's lead, the stage and the two gaps vary independently."""
    F = {k: v[0] for k, v in fc.EVENT_FIELDS.items()}
    rng, rows = np.random.default_rng(seed), []
    for g in range(games):
        for k in range(offers):
            P = int(rng.integers(4))
            others = [s for s in range(4) if s != P]
            R, O1, O2 = (int(x) for x in rng.permutation(others))
            stage, lead = int(rng.integers(4, 10)), int(rng.integers(-3, 4))
            vp = np.zeros(4, int)  # the stage is the highest VP; P's lead is set independently of it
            vp[P] = stage if lead >= 0 else stage + lead
            best_other = stage - lead if lead >= 0 else stage
            vp[O1] = best_other
            vp[R] = max(0, best_other - int(rng.integers(0, 3)))
            vp[O2] = max(0, best_other - int(rng.integers(0, 3)))
            row = np.zeros(fc.EVENT_INTS, np.int32)
            row[F["env_idx"]], row[F["turn"]], row[F["proposer"]], row[F["actor"]] = g, k, P, P
            row[F["give"]], row[F["want"] + 1] = 1, 1
            row[F["public_vp"]: F["public_vp"] + 4] = row[F["true_vp"]: F["true_vp"] + 4] = vp
            row[F["event_type"]] = fc.log.TRADE_OPEN
            rows.append(row.copy())
            for r in others:
                gp, go = (np.clip(vp[x] - vp[r], -3, 3) for x in (P, max((s for s in others if s != r), key=lambda s: vp[s])))
                row[F["actor"]] = r
                row[F["event_type"]] = (fc.log.TRADE_ACCEPT if rng.random() < accept(stage, lead, gp, go)
                                        else fc.log.TRADE_DECLINE)
                rows.append(row.copy())
    with fc.events.EventWriter(path, agents=["x"] * 4, meta=dict(trades=[True] * 4)) as writer:
        writer.write(np.array(rows))
    return path


def test_metrics_stage_and_common_threat_slopes(tmp_path):
    import metrics

    sigmoid = lambda z: 1 / (1 + np.exp(-z))
    out = metrics.summarize([synthetic_log(tmp_path / "stage.fcev", lambda s, l, gp, go: sigmoid(2 - 0.5 * s))], "s")
    assert out["stage_slope"][2] < 0 and abs(out["stage_slope"][0] + 0.5) < 0.15  # [est, lo, hi, p, se]
    assert abs(out["lead_slope"][0]) < 0.1  # near zero (an interval can miss zero by chance)
    out = metrics.summarize([synthetic_log(tmp_path / "gap.fcev", lambda s, l, gp, go: sigmoid(0.6 * go - 1))], "g")
    assert out["split_slope_outsider"][1] > 0 and abs(out["split_slope_outsider"][0] - 0.6) < 0.15
    assert abs(out["split_slope_proposer"][0]) < 0.1
    assert out["offers_per_turn_by_stage"] and out["trades_per_turn_by_stage"]
    # collapsing equal answers into counts leaves the fit unchanged
    X, y = np.array([[0, 1.0], [0, 1.0], [1, 0.5], [2, 0.5], [2, 0.5]]), np.array([1, 0, 1, 0, 1.0])
    full = metrics.logistic(X, y)
    game = np.zeros(5)
    keys, inv = np.unique(np.column_stack([game, X]), axis=0, return_inverse=True)
    n = np.bincount(inv.ravel()).astype(float)
    assert np.allclose(metrics.logistic(keys[:, 1:], np.bincount(inv.ravel(), y) / n, n), full)


def test_metrics_choice_sets_are_offers_whose_acceptors_differ_in_lead(tmp_path):
    import metrics

    F = {k: v[0] for k, v in fc.EVENT_FIELDS.items()}
    rows, vp = [], np.array([5, 5, 3, 0])  # leads: seats 0 and 1 tie at 0, seat 2 is at -2; seat 3 proposes
    for k, (a, b) in enumerate([(0, 1)] * 30 + [(0, 2)] * 25):  # 30 sets without information, 25 with
        row = np.zeros(fc.EVENT_INTS, np.int32)
        row[F["env_idx"]], row[F["turn"]], row[F["proposer"]] = k, 0, 3
        row[F["give"]], row[F["want"] + 1] = 1, 1
        row[F["public_vp"]: F["public_vp"] + 4] = row[F["true_vp"]: F["true_vp"] + 4] = vp
        for kind, actor in ((fc.log.TRADE_OPEN, 3), (fc.log.TRADE_ACCEPT, a), (fc.log.TRADE_ACCEPT, b),
                            (fc.log.TRADE_CONFIRM, 3)):
            row[F["event_type"]], row[F["actor"]] = kind, actor
            row[F["partner"]] = (a if k % 3 else b) if kind == fc.log.TRADE_CONFIRM else 0
            rows.append(row.copy())
    with fc.events.EventWriter(tmp_path / "c.fcev", agents=["x"] * 4, meta=dict(trades=[True] * 4)) as writer:
        writer.write(np.array(rows))
    out = metrics.summarize([tmp_path / "c.fcev"], "c")
    assert out["choice_sets"] == out["choice_sets_true"] == 25
    assert out["partner_choice_slope"] is not None

def test_robber_reads_the_observation_and_finds_no_bias_in_a_uniform_choice():
    import robber
    from alphabeta import HEX_NODES
    from common import run

    checked = []

    def grab(env, obs, mask, seat, status, actions):  # seats and hexes from the mover's view = the engine's
        for i in np.flatnonzero(status[:, 0] == 0):
            e, me = fc.Env(), int(seat[i])
            e.load_snapshot(env.snapshot(int(i)))
            assert list(robber.public_vp(obs[i], me)) == [e.player_vp_public(s) for s in range(4)]
            owner = np.zeros((fc.NUM_NODES, 4), bool)
            for v in range(fc.NUM_NODES):
                if e.node(v):
                    owner[v, e.node(v) >> 2] = True
            assert (robber.on_hex(obs[i], me) == (HEX_NODES.T @ owner > 0)).all()
            checked.append(i)
        return len(checked) >= 1000

    env = fc.BatchedEnv(16, seed=5)
    env.reset()
    run([RandomAgent(0)] * 4, env, TradeRules(16, True), on_step=grab)
    steals, moves = robber.collect(RandomAgent(0), range(4), 256)  # uniform choices: no slope, no excess hits
    assert all(len(s) >= 2 and 0 <= c < len(s) for _, s, c in steals)
    out = robber.summarize(steals, moves, 256)
    assert out["choice_sets"] > 300 and abs(out["victim_slope"][0]) < 0.1
    tied = robber.summarize(steals + [(10**6, [1, 1], 0)] * 50, moves, 256)  # victims with the same lead
    assert tied["steals"] == out["steals"] + 50 and tied["choice_sets"] == out["choice_sets"] <= out["steals"]
    assert tied["victim_slope"] == out["victim_slope"]  # sets without information are left out of the fit
    assert out["tile_share"]["moves"] > 1000 and abs(out["tile_share"]["difference"][0]) < 0.03


def test_rollouts_trade_no_more_that_turn_and_pair_their_seeds():
    import counterfactual as cf
    from common import run

    found, rules0 = [], TradeRules(16, True)

    def grab(env, obs, mask, seat, status, actions):  # moments where a proposer confirms a trade
        for i in np.flatnonzero((actions >= A.TRADE_CONFIRM_BASE) & (actions < A.TRADE_CONFIRM_BASE + 4)):
            found.append(dict(snapshot=env.snapshot(int(i)), proposer=int(seat[i]),
                              partner=int(actions[i] - A.TRADE_CONFIRM_BASE), turn=int(status[i, 2]),
                              offers=rules0.offers[i].tolist(), adds=rules0.adds[i].tolist()))
        return len(found) >= 3

    env = fc.BatchedEnv(16, seed=7)
    env.reset()
    run([RandomAgent(0)] * 4, env, rules0, on_step=grab)
    trades, k = found[:3], 8
    player = np.r_[ADD.start:ADD.stop, A.TRADE_OPEN, A.TRADE_ACCEPT, A.TRADE_DECLINE, A.TRADE_CANCEL,
                   A.TRADE_CONFIRM_BASE:A.TRADE_CONFIRM_BASE + 4]
    later = []

    def no_trade(env, obs, mask, seat, status, actions):  # the trade's turn: no player-trade move is legal
        now = (status[:, 0] == 0) & (status[:, 2] == turn)
        assert not mask[now][:, player].any()
        later.append(((status[:, 2] > turn) & (actions == A.TRADE_OPEN)).sum())

    env, rules, moves, seeds = cf.branches(trades, k, 0)
    turn = rules.turn.copy()
    assert (moves[:k] == A.TRADE_CONFIRM_BASE + trades[0]["partner"]).all() and (moves[k:2 * k] == A.TRADE_CANCEL).all()
    env.step(moves, np.zeros(env.num_envs, np.uint8))
    run([cf.Paired(RandomAgent(0), seeds)] * 4, env, rules, on_step=no_trade)
    assert sum(later) > 0  # later turns trade as usual

    env, rules, moves, seeds = cf.branches(trades, k, 0)
    moves[:] = A.TRADE_CANCEL  # both branches cancel: with the same seeds, each pair plays the same game
    env.step(moves, np.zeros(env.num_envs, np.uint8))
    status = run([cf.Paired(RandomAgent(0), seeds)] * 4, env, rules).reshape(3, 2, k, -1)
    assert (status[:, 0] == status[:, 1]).all()
    assert len({tuple(r) for r in status[0, 0]}) > 1  # while the copies of one branch differ
    d, extra = cf.effects(RandomAgent(0), trades, k, 0)
    assert d.shape == (3, 4) and extra.shape == (3, 2) and (extra == 0).all()  # blocked: no trade later that turn

    # sensitivity (--offers-after free): the counters of that moment, so the proposer may go on offering
    env, rules, moves, seeds = cf.branches(trades, k, 0, free=True)
    assert all((rules.offers[2 * k * t: 2 * k * (t + 1)] == trades[t]["offers"]).all() for t in range(3))
    assert all((rules.adds[2 * k * t: 2 * k * (t + 1)] == trades[t]["adds"]).all() for t in range(3))
    opened = []
    env.step(moves, np.zeros(env.num_envs, np.uint8))
    run([cf.Paired(RandomAgent(0), seeds)] * 4, env, rules, on_step=lambda env, obs, mask, seat, status, actions:
        opened.append(int(((status[:, 0] == 0) & (status[:, 2] == turn) & (actions == A.TRADE_OPEN)).sum())))
    if any(t["offers"][t["proposer"]] < MAX_OFFERS for t in trades):
        assert sum(opened) > 0
    d, extra = cf.effects(RandomAgent(0), trades, k, 0, free=True)
    assert d.shape == (3, 4) and extra.shape == (3, 2) and (extra >= 0).all()
    row = cf.trade_row(dict(trades[0], game=0), d[0], extra[0])
    assert row["offers_used"] == trades[0]["offers"][trades[0]["proposer"]] and len(row["extra"]) == 2


def test_counterfactual_intervals_resample_games():
    import counterfactual as cf

    rng = np.random.default_rng(0)
    once = [dict(game=g, proposer=float(p), partner=float(q), outsiders=0.0, proposer_lead=int(l), proposer_lead_true=int(l))
            for g, (p, q, l) in enumerate(zip(rng.normal(0.02, 0.1, 60), rng.normal(0.01, 0.1, 60), rng.integers(-3, 4, 60)))]
    four = [r for r in once for _ in range(4)]  # every game's trade four times: no new information
    a, b = cf.summarize(once), cf.summarize(four)
    for k in ("trader_gain", "advantage_slope", "proposer", "partner_advantage"):
        assert a[k] == b[k], k
    assert a["games"] == b["games"] == 60
    naive = cf.summarize([dict(r, game=i) for i, r in enumerate(four)])  # the copies taken as separate games
    width = lambda s: s["trader_gain"][2] - s["trader_gain"][1]
    assert width(naive) < 0.6 * width(b)


def test_explain_stage_edit_raises_the_stage_and_moves_no_lead():
    import explain
    import probe
    from common import run

    found = []

    def grab(env, obs, mask, seat, status, actions):
        found.extend(env.snapshot(int(i)) for i in np.flatnonzero((status[:, 0] == 0) & (status[:, 2] >= 20)))
        return len(found) >= 40

    env = fc.BatchedEnv(8, seed=11)
    env.reset()
    run([RandomAgent(0)] * 4, env, TradeRules(8, True), on_step=grab)
    tested = 0
    for snap in found:
        up = explain.all_up(snap)
        if up is None:
            continue
        e0, e1 = probe.scratch(snap), probe.scratch(up)
        assert [e1.player_vp(p) - e0.player_vp(p) for p in range(4)] == [1] * 4
        assert [probe.public_lead(up, p) for p in range(4)] == [probe.public_lead(snap, p) for p in range(4)]
        assert probe.stage_of(up) == probe.stage_of(snap) + 1
        down = explain.all_down(up)  # every seat has a city now
        assert down is not None and [probe.public_lead(down, p) for p in range(4)] == [probe.public_lead(snap, p) for p in range(4)]
        tested += 1
    assert tested >= 20


def test_an_offer_the_responder_cannot_pay_is_a_forced_decline_logged_as_unpayable(tmp_path):
    """fastCatan offers TRADE_ACCEPT also to a responder that lacks the cards asked for, and turns that accept into a
    decline: the same state, byte for byte. The trade rules (run() passes obs) mask such an accept, can_pay reads it
    from the observation, the trade log writes those answers as UNPAYABLE, and metrics counts only the payable ones
    (DEVIATIONS 12)."""
    import probe
    from common import UNPAYABLE, can_pay, run
    from metrics import E, F, summarize

    found = []  # (snapshot, responder, accept legal after the rules, can_pay from its observation)

    def grab(env, obs, mask, seat, status, actions):
        for i in np.flatnonzero((status[:, 0] == 0) & mask[:, A.TRADE_DECLINE]):  # every answer
            found.append((env.snapshot(int(i)), int(seat[i]), bool(mask[i, A.TRADE_ACCEPT]), bool(can_pay(obs[i]))))
            assert mask[i, A.TRADE_ACCEPT] or actions[i] == A.TRADE_DECLINE

    env = fc.BatchedEnv(8, seed=12)
    env.enable_log(fc.log.LOG_ALL, capacity_per_env=256)
    env.reset()
    path = tmp_path / "u.fcev"
    with fc.events.EventWriter(path, agents=["x"] * 4, meta=dict(trades=[True] * 4, unpayable=UNPAYABLE)) as writer:
        run([RandomAgent(0)] * 4, env, TradeRules(8, True), events=writer, on_step=grab)
    seen, same, masked, engine = set(), 0, 0, np.zeros(fc.NUM_ACTIONS, bool)
    for snap, R, legal, pay in found[:400]:
        e = probe.scratch(snap)
        payable = all(e.player_resource(R, r) >= e.trade_want(r) for r in range(5))
        assert pay == payable == legal
        seen.add(payable)
        e.action_mask_dense(engine)
        if not payable and engine[A.TRADE_ACCEPT]:  # fastCatan 2.2.3: the engine's accept is a no-op decline
            accept, decline = probe.scratch(snap), probe.scratch(snap)
            accept.step(A.TRADE_ACCEPT)
            decline.step(A.TRADE_DECLINE)
            assert bytes(accept.snapshot()) == bytes(decline.snapshot())
            same += 1
        masked += not payable and not engine[A.TRADE_ACCEPT]  # 2.2.4 on: the engine masks it as well
    assert seen == {True, False} and (same > 0) != (masked > 0)  # one engine rule or the other
    kinds = np.concatenate([g.rows[:, F["event_type"]] for g in fc.events.read_events(path).games()])
    unpayable = sum(not pay for _, _, _, pay in found)
    assert (kinds == UNPAYABLE).sum() == unpayable > 0
    assert np.isin(kinds, [E.TRADE_ACCEPT, E.TRADE_DECLINE]).sum() == len(found) - unpayable
    m = summarize([path], "u")
    assert m["answers"] == "payable" and m["payable_share"][0] == round((len(found) - unpayable) / len(found), 3)
    assert m["all_answers"]["answers"] == len(found)
    assert m["accept_rate"][0] > m["all_answers"]["accept_rate"][0] > 0


def test_league_state_round_trip():
    league = League(8, 0.5, size=4, seed=0)
    for i in range(1, 7):  # 6 snapshots into 3 slots: random evictions
        league.add(RandomAgent(i), id=i)
    league.winrate[1], league.games = 0.9, 42
    copy_ = League(8, 0.5, size=4, seed=1)
    copy_.load_state(league.state(), lambda id: RandomAgent(id))
    assert copy_.ids == league.ids and copy_.winrate == league.winrate and copy_.games == 42
    partial = League(8, 0.5, size=4, seed=1)  # a missing file stops the sync; the rest waits for the next one
    partial.sync(league.ids, lambda id: None if id == league.ids[2] else RandomAgent(id))
    assert partial.ids == league.ids[:2]


def test_ppo_resume_after_a_crash(tmp_path, monkeypatch):
    import json

    import torch

    import common
    import ppo

    monkeypatch.setattr(common, "ROOT", tmp_path)
    for k in [k for k in vars(ppo) if k.isupper()]:  # train() overrides the module constants
        monkeypatch.setattr(ppo, k, getattr(ppo, k))
    cfg = dict(NUM_ENVS=128, STEPS=16, WIDTH=32, DEPTH=1, SNAPSHOT_EVERY=5, RESUME_EVERY=1, CKPT_EVERY=50_000)
    ppo.train("r", 3, 0.002, True, cfg)
    run = tmp_path / "runs" / "r"
    with open(run / "metrics.jsonl", "a") as f:  # the crash: a row after the last save, a line cut off
        f.write(json.dumps(dict(update=10**6, hours=99.0)) + '\n{"upd')
    (run / "pool" / "999.pt").write_bytes(b"")  # a snapshot the saved league no longer holds

    ppo.train("r", hours=0.004, resume=True)
    rows = [json.loads(line) for line in open(run / "metrics.jsonl")]
    hours = [r["hours"] for r in rows]
    assert hours == sorted(hours) and max(hours) < 99 and sum("resumed" in r for r in rows) == 1
    state = torch.load(run / "resume.pt", weights_only=True)
    assert state["resumes"] == 1 and state["elapsed"] >= 0.004 * 3600 and state["snapshots"] > 0
    assert json.loads((run / "config.json").read_text())["seed"] == 3
    on_disk = {int(p.stem) for p in (run / "pool").glob("*.pt")}
    assert on_disk == {i for i in state["league"]["ids"] if i is not None}
    ckpts = sorted(p.name for p in run.glob("ckpt_*.pt"))
    assert ckpts[0] == f"ckpt_{0:012d}.pt" and ckpts[-1] == f"ckpt_{state['env_steps']:012d}.pt" and len(ckpts) > 2
