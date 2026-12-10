#!/bin/bash
# Final-model selection for runs/ppo_big_s1 (stopped 2026-11-29 at 7.0B; it got worse after 6.0B), as select.sh and
# final_ab.sh did for ppo_long_s1: crossplay over its checkpoints 4.0B..6.5B plus the current final model
# (ppo_long_s1 4.5B), 2000 games per pair, trades on (GPU); then the 3 best ppo_big_s1 checkpoints against
# Alpha-Beta K=1, player trades off, 4000 games, and the best of those against Alpha-Beta K=8, 1000 games (CPU).
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
OUT=results/ppo_long
ck() { printf "runs/ppo_big_s1/ckpt_%012d.pt" $(( $1 * 100000000 )); }
C=""; for s in 40 45 50 55 60 65; do C="$C $(ck $s)"; done
ls $C > /dev/null || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY evaluate.py crossplay $C runs/ppo_long_s1/ckpt_004500000000.pt \
  --games 2000 > $OUT/crossplay_big.log 2>&1 || { echo "crossplay FAILED"; exit 1; }
cat $OUT/crossplay_big.log
top=$(grep -E "^ +-?[0-9]+ .*runs/ppo_big_s1/" $OUT/crossplay_big.log | sort -k1,1nr | head -3 | awk '{print $NF}')
export CUDA_VISIBLE_DEVICES=  # the Alpha-Beta matches on the CPU
for c in $top; do
  echo "$(date '+%F %T') $c vs ab:1"
  $PY evaluate.py vs $c ab:1 --trades-a off --trades-b off --games 4000 --workers 8 2>&1 | tail -1
done
best=$($PY - $top <<'EOF'
import json, sys
rows = [r for r in map(json.loads, open("results/eval.jsonl"))
        if r.get("mode") == "vs" and r["a"] in sys.argv[1:] and r["b"] == "ab:1" and r["games"] == 4000]
print(max(rows, key=lambda r: r["a_per_seat"])["a"])
EOF
)
echo "best vs ab:1: $best"
echo "$(date '+%F %T') $best vs ab (K=8)"
$PY evaluate.py vs $best ab --trades-a off --trades-b off --games 1000 --workers 10 2>&1 | tail -1
echo "$(date '+%F %T') done"
