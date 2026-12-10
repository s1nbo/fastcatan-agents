#!/bin/bash
# Final-model selection for runs/dqn_long_s1 (stopped 2026-12-07 at 20.0B by the plateau rule; against Alpha-Beta K=1
# flat at 0.29-0.33 since 6B, its lag results stayed near 0.26 until 19.5B), as ppo_long/select_big.sh did for PPO:
# crossplay over its checkpoints 15.0B..20.0B in 0.5B steps, 2000 games per pair, trades on (GPU); then the 3 best
# against Alpha-Beta K=1, player trades off, 4000 games, and the best of those against Alpha-Beta K=8, 1000 games (CPU).
# Worker counts as for PPO (8 and 10), so the boards are the same.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
OUT=results/dqn_long
ck() { printf "runs/dqn_long_s1/ckpt_%012d.pt" $(( $1 * 100000000 )); }
C=""; for s in 150 155 160 165 170 175 180 185 190 195 200; do C="$C $(ck $s)"; done
ls $C > /dev/null || exit 1
echo "$(date '+%F %T') crossplay"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY evaluate.py crossplay $C \
  --games 2000 > $OUT/crossplay.log 2>&1 || { echo "crossplay FAILED"; exit 1; }
cat $OUT/crossplay.log
top=$(grep -E "^ +-?[0-9]+ .*runs/dqn_long_s1/" $OUT/crossplay.log | sort -k1,1nr | head -3 | awk '{print $NF}')
export CUDA_VISIBLE_DEVICES=  # the Alpha-Beta matches on the CPU
for c in $top; do
  echo "$(date '+%F %T') $c vs ab:1"
  $PY evaluate.py vs $c ab:1 --trades-a off --trades-b off --games 4000 --workers 8 2>&1 | tail -1
done
best=$($PY - $top <<'PYEOF'
import json, sys
rows = [r for r in map(json.loads, open("results/eval.jsonl"))
        if r.get("mode") == "vs" and r["a"] in sys.argv[1:] and r["b"] == "ab:1" and r["games"] == 4000]
print(max(rows, key=lambda r: r["a_per_seat"])["a"])
PYEOF
)
echo "best vs ab:1: $best"
echo "$(date '+%F %T') $best vs ab (K=8)"
$PY evaluate.py vs $best ab --trades-a off --trades-b off --games 1000 --workers 10 2>&1 | tail -1
echo "$(date '+%F %T') done"
