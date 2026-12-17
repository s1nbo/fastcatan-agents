#!/bin/bash
# Final-model selection for runs/az_boot_s1 (stopped by hand after 1800M, 2026-12-16, user: "after 1800 is done stop
# the run ... I feel like we dont have a clear improvement against the static opponents"), as select.sh did for
# az_long2_s1 (thesis §3.4.2). Against the static opponents the run was flat from 400M on (the 2 h search winner
# 0.46-0.48, best 600M; Alpha-Beta K=1 0.036-0.050, best 1200M); against itself 200M earlier it won clearly up to
# 1100M and tied from 1200M on. Candidates (user, 2026-12-16): 600M, 900M, 1200M, 1500M, 1800M, every 300M across that
# whole stretch, not the last four (DEVIATIONS).
#   1. crossplay: every pair, 2000 games, trades on, each pair a split `vs` match (10 workers, two pairs at a time;
#      the pairs with 1800M last, while run.sh still plays 1800M's own three matches); Bradley-Terry ratings fitted
#      here with evaluate.elo -> results/az_long/elo_boot.json, crossplay_boot.log
#   2. the 3 best against Alpha-Beta K=1, player trades off, 4000 games, --workers 8 (the boards of every selection)
#   3. the pick: best K=1 win rate; if the K=1 intervals overlap, the best rating among the overlapping ones
#   4. the pick against Alpha-Beta K=8, 1000 games, --workers 10 (the `ab` run of EXPERIMENTS.md, same command), and
#      against the earlier final AZ model az_long2_s1 400M, 2000 games, trades on, --workers 10 (at once)
# Waits first until the 1800M checkpoint exists and the trainer has stopped. Log: results/az_long/select_boot.log.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
OUT=results/az_long
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1
OLD=runs/az_long2_s1/ckpt_000400000000.pt
ck() { printf "runs/az_boot_s1/ckpt_%012d.pt" $(( $1 * 100000000 )); }
C=""; for s in 6 9 12 15 18; do C="$C $(ck $s)"; done

while [ ! -e $(ck 18) ] || pgrep -f '^/home/sinan/anaconda3/bin/python3 alphazero.py --name az_boot_s1' > /dev/null; do
  sleep 60
done
sleep 60  # the checkpoint fully written
ls $C $OLD > /dev/null || exit 1
set -- $C
pairs=()
for ((i = 1; i <= $# - 1; i++)); do for ((j = i + 1; j <= $# - 1; j++)); do pairs+=("${!i} ${!j}"); done; done
for ((i = 1; i <= $# - 1; i++)); do pairs+=("${!i} ${!#}"); done  # the pairs with the last checkpoint at the end

echo "$(date '+%F %T') crossplay: ${#pairs[@]} pairs, 2000 games each, two at a time"
for ((p = 0; p < ${#pairs[@]}; p += 2)); do
  for q in $p $((p + 1)); do
    [ $q -lt ${#pairs[@]} ] || continue
    ( r=$($PY evaluate.py vs ${pairs[$q]} --trades-a on --trades-b on --games 2000 --workers 10 2>&1 | tail -1)
      echo "$(date '+%F %T') ${pairs[$q]}: $r" ) &
  done
  wait
done | tee $OUT/crossplay_boot.log

$PY - $C <<'PYEOF' | tee -a $OUT/crossplay_boot.log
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
json.dump(dict(zip(C, ratings.tolist())), open("results/az_long/elo_boot.json", "w"), indent=1)
PYEOF
[ -s $OUT/elo_boot.json ] || { echo "rating fit FAILED"; exit 1; }

top=$($PY -c "import json; e = json.load(open('$OUT/elo_boot.json')); print(*sorted(e, key=e.get, reverse=True)[:3])")
echo "$(date '+%F %T') top 3 by rating: $top; each vs ab:1, 4000 games, at once"
for c in $top; do
  ( r=$($PY evaluate.py vs $c ab:1 --trades-a off --trades-b off --games 4000 --workers 8 2>&1 | tail -1)
    echo "$(date '+%F %T') $c vs ab:1: $r" ) &
done
wait

best=$($PY - $top <<'PYEOF'
import json, sys
top = sys.argv[1:]
elo = json.load(open("results/az_long/elo_boot.json"))
rows = {r["a"]: r for r in map(json.loads, open("results/eval.jsonl"))
        if r.get("mode") == "vs" and r["a"] in top and r["b"] == "ab:1" and r["games"] == 4000}
assert len(rows) == len(top), "a K=1 match is missing"
k1 = max(rows.values(), key=lambda r: r["a_per_seat"])
tied = [a for a, r in rows.items() if r["ci95"][1] >= k1["ci95"][0]]  # intervals overlapping the best K=1 one
print(max(tied, key=elo.get))
print(f"K=1 best {k1['a']}; overlapping: {' '.join(tied)}; pick by rating among them", file=sys.stderr)
PYEOF
)
[ -n "$best" ] || { echo "pick FAILED"; exit 1; }
echo "final pick: $best"
echo "$(date '+%F %T') $best vs ab (K=8) and vs $OLD, at once"
( r=$($PY evaluate.py vs $best ab --trades-a off --trades-b off --games 1000 --workers 10 2>&1 | tail -1)
  echo "$(date '+%F %T') $best vs ab: $r" ) &
( r=$($PY evaluate.py vs $best $OLD --trades-a on --trades-b on --games 2000 --workers 10 2>&1 | tail -1)
  echo "$(date '+%F %T') $best vs $OLD: $r" ) &
wait
echo "$(date '+%F %T') done"
