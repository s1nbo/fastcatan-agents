#!/bin/bash
# 2026-12-17, user: "one run 1000 games 3v1 1200M and 1800M against ab and trading on just to see if 1200 really is
# better" (after the selection picked 1200M: 1800M had the best rating, but the lower ab:1 rate). Exploratory, not part
# of the selection. As trade_check/ (az_long2_s1 500M): Alpha-Beta K=1 alone (player trades off) against 3 x AZ with
# player trades on among the AZ seats, --seats 1v3 (AB in each seat in turn), 1000 games, the same boards for both
# checkpoints (seed 2026, --workers 10: process k on seed + 100 k). Both matches at once. A = Alpha-Beta: a lower rate
# means a stronger AZ. Runs on the fastCatan installed at the start (logged; 2.2.4 masks TRADE_ACCEPT a responder
# cannot pay, 2.2.3 did not).
cd "$(dirname "$0")/../../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results/az_long/boot_1v3
echo "$(date '+%F %T') start, fastcatan $($PY -c 'import fastcatan; print(fastcatan.__version__)'), commit $(git rev-parse --short HEAD)"
for s in 12 18; do
  $PY evaluate.py vs ab:1 runs/az_boot_s1/ckpt_00${s}00000000.pt --seats 1v3 --trades-a off --trades-b on --games 1000 \
    --workers 10 > $OUT/${s}00M.log 2>&1 &
done
wait
echo "$(date '+%F %T') done"
tail -n 1 $OUT/1200M.log $OUT/1800M.log
