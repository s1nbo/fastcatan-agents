#!/bin/bash
# Final model of runs/ppo_long_s1: crossplay top 3 (4.5B, 6.0B, 4.0B) plus 5.0B (best ab:1 at 1000 games)
# play AB K=1 for 4000 games; the best one plays AB K=8 for 1000 games, and so does the 2 h winner for comparison.
# On the CPU (CUDA_VISIBLE_DEVICES empty), so the GPU stays free for ppo_big_s1.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
export CUDA_VISIBLE_DEVICES=
ck() { printf "runs/ppo_long_s1/ckpt_%012d.pt" $(( $1 * 100000000 )); }
C=""; for s in 45 60 40 50; do C="$C $(ck $s)"; done
ls $C > /dev/null || exit 1
for c in $C; do
  echo "$(date '+%F %T') $c vs ab:1"
  $PY evaluate.py vs $c ab:1 --trades-a off --trades-b off --games 4000 --workers 8 2>&1 | tail -1
done
best=$($PY - $C <<'EOF'
import json, sys
rows = [r for r in map(json.loads, open("results/eval.jsonl"))
        if r.get("mode") == "vs" and r["a"] in sys.argv[1:] and r["b"] == "ab:1" and r["games"] == 4000]
print(max(rows, key=lambda r: r["a_per_seat"])["a"])
EOF
)
echo "best vs ab:1: $best"
for c in $best runs/hp_ppo_s2_01/ckpt_000626786304.pt; do
  echo "$(date '+%F %T') $c vs ab (K=8)"
  $PY evaluate.py vs $c ab --trades-a off --trades-b off --games 1000 --workers 10 2>&1 | tail -1
done
echo "$(date '+%F %T') done"
