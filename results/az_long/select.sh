#!/bin/bash
# Final-model selection for runs/az_long2_s1 (stopped 2026-12-10 at 700M / 69.8 h by the plateau rule: 600M lost to
# 400M (0.233) and 700M to 500M (0.232); against the 2 h search winner best at 400M-500M (0.375-0.376)), as
# dqn_long/select.sh and ppo_long/select_big.sh: crossplay over the checkpoints 300M..700M, 2000 games per pair,
# trades on; the 3 best against Alpha-Beta K=1, player trades off, 4000 games; if their K=1 intervals overlap, the
# crossplay rating decides (thesis §3.4.2); the pick against Alpha-Beta K=8, 1000 games.
# AZ searches in Python, and `evaluate.py crossplay` runs in one process, so each pair is a split `vs` match
# (10 workers, two pairs at a time) and the ratings are fitted here with evaluate.elo from those rows.
# Worker counts 8 (K=1) and 10 (K=8) as for PPO and DQN, so the Alpha-Beta boards are the same.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
OUT=results/az_long
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ck() { printf "runs/az_long2_s1/ckpt_%012d.pt" $(( $1 * 100000000 )); }
C=""; for s in 3 4 5 6 7; do C="$C $(ck $s)"; done
ls $C > /dev/null || exit 1
set -- $C
pairs=()
for ((i = 1; i <= $#; i++)); do for ((j = i + 1; j <= $#; j++)); do pairs+=("${!i} ${!j}"); done; done

echo "$(date '+%F %T') crossplay: ${#pairs[@]} pairs, 2000 games each, two at a time"
for ((p = 0; p < ${#pairs[@]}; p += 2)); do
  for q in $p $((p + 1)); do
    [ $q -lt ${#pairs[@]} ] || continue
    ( r=$($PY evaluate.py vs ${pairs[$q]} --trades-a on --trades-b on --games 2000 --workers 10 2>&1 | tail -1)
      echo "$(date '+%F %T') ${pairs[$q]}: $r" ) &
  done
  wait
done | tee $OUT/crossplay.log

$PY - $C <<'PYEOF' | tee -a $OUT/crossplay.log
import json, sys
import numpy as np
import evaluate
C = sys.argv[1:]
rows = [r for r in map(json.loads, open("results/eval.jsonl")) if r.get("mode") == "vs" and r["a"] in C and r["b"] in C
        and r["games"] == 2000 and r["seats"] == "2v2" and r["trades_a"] and r["trades_b"]]
W = np.zeros((len(C), len(C)))
for r in rows:  # the latest row per pair
    i, j = C.index(r["a"]), C.index(r["b"])
    W[i, j], W[j, i] = r["a_wins"], r["b_wins"]
assert all(W[i, j] + W[j, i] > 0 for i in range(len(C)) for j in range(len(C)) if i != j), "a pair is missing"
ratings = evaluate.elo(W)
share = W / np.maximum(W + W.T, 1)
cycles = sum(1 for i in range(len(C)) for j in range(len(C)) for k in range(len(C)) if len({i, j, k}) == 3
             and share[i, j] > 0.5 and share[j, k] > 0.5 and share[k, i] > 0.5) // 3
for spec, r, w in zip(C, ratings, W.sum(1)):
    print(f"{r:7.1f}  {int(w):5d} wins  {spec}")
print(f"intransitive triples (A>B>C>A): {cycles}")
evaluate.save(dict(mode="crossplay", agents=C, games_per_pair=2000, seed=2026, trades=True, wins=W.tolist(),
                   elo=ratings.tolist(), intransitive_triples=cycles, from_vs=True, workers=10))
json.dump(dict(zip(C, ratings.tolist())), open("results/az_long/elo.json", "w"), indent=1)
PYEOF
[ -s $OUT/elo.json ] || { echo "rating fit FAILED"; exit 1; }

top=$($PY -c "import json; e = json.load(open('$OUT/elo.json')); print(*sorted(e, key=e.get, reverse=True)[:3])")
echo "$(date '+%F %T') top 3 by rating: $top; each vs ab:1, 4000 games, at once"
for c in $top; do
  ( r=$($PY evaluate.py vs $c ab:1 --trades-a off --trades-b off --games 4000 --workers 8 2>&1 | tail -1)
    echo "$(date '+%F %T') $c vs ab:1: $r" ) &
done
wait

best=$($PY - $top <<'PYEOF'
import json, sys
top = sys.argv[1:]
elo = json.load(open("results/az_long/elo.json"))
rows = {r["a"]: r for r in map(json.loads, open("results/eval.jsonl"))
        if r.get("mode") == "vs" and r["a"] in top and r["b"] == "ab:1" and r["games"] == 4000}
k1 = max(rows.values(), key=lambda r: r["a_per_seat"])
tied = [a for a, r in rows.items() if r["ci95"][1] >= k1["ci95"][0]]  # intervals overlapping the best K=1 one
print(max(tied, key=elo.get))
print(f"K=1 best {k1['a']}; overlapping: {' '.join(tied)}; pick by rating among them", file=sys.stderr)
PYEOF
)
echo "final pick: $best"
echo "$(date '+%F %T') $best vs ab (K=8)"
$PY evaluate.py vs $best ab --trades-a off --trades-b off --games 1000 --workers 10 2>&1 | tail -1
echo "$(date '+%F %T') done"
