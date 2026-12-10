#!/bin/bash
# 2026-12-10, user: "check mcts approach with trading on 3v1 against alpha beta k=1 just to see if trading helps".
# Alpha-Beta K=1 alone (trades off) against 3 x AZ az_long2_s1 500M (the strongest checkpoint so far: 600M and
# 700M lost to their lag checkpoints; not the final pick), AZ seats with player trades on vs off. --seats 1v3:
# AB in each seat in turn, same boards (seed 2026, process k on seed + 100 k). Both matches run at once, after
# the az_long2_s1 driver and trainer have exited. The on run logs trades (on.wNN.A<seat>.fcev).
cd "$(dirname "$0")/../../.." || exit 1
while kill -0 1209721 2>/dev/null || kill -0 1209727 2>/dev/null; do sleep 30; done
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
AZ=runs/az_long2_s1/ckpt_000500000000.pt
OUT=results/az_long/trade_check
echo "$(date '+%F %T') start (az_long2_s1 exited)"
$PY evaluate.py vs ab:1 $AZ --seats 1v3 --trades-a off --trades-b on --games 1000 --workers 10 --events $OUT/on.fcev > $OUT/on.log 2>&1 &
$PY evaluate.py vs ab:1 $AZ --seats 1v3 --trades-a off --trades-b off --games 1000 --workers 10 > $OUT/off.log 2>&1 &
wait
echo "$(date '+%F %T') done"
tail -n 1 $OUT/on.log $OUT/off.log
