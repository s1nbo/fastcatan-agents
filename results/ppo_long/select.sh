#!/bin/bash
# Final-model selection for runs/ppo_long_s1: crossplay 3B..7B and a collapse scan (6.5B..8B vs 6B).
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
ck() { printf "runs/ppo_long_s1/ckpt_%012d.pt" $(( $1 * 100000000 )); }
C=""; for s in 30 35 40 45 50 55 60 65 70; do C="$C $(ck $s)"; done
ls $C > /dev/null || exit 1
$PY evaluate.py crossplay $C --games 2000 > results/ppo_long/crossplay.log 2>&1 &
for s in 65 70 72 74 75 76 77 78 79 80; do
  echo "$s: $($PY evaluate.py vs $(ck $s) $(ck 60) --games 2000 2>&1 | tail -1)"
done > results/ppo_long/collapse_scan.log
wait
