#!/bin/bash
# 2026-12-10, user: "once the evaluation is finished I want u to run az approach with a different kind of Neural
# network. the same size as the other 2 approaches 3x2048". Waits for the az_long2_s1 final-model selection
# (results/az_long/select.sh, pid 2935491) to exit, then starts the long run az_big_s1 with results/az_long/big.json
# (az_long2_s1's settings, WIDTH 2048, DEPTH 3) and the same protocol (EVERY 100M, lag 200M, stop rule, 168 h cap).
cd "$(dirname "$0")/../.." || exit 1
while kill -0 2935491 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') selection exited; starting az_big_s1"
exec bash results/ppo_long/run.sh az_big_s1 results/az_long/big.json 100000000
