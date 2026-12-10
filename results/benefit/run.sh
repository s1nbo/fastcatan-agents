#!/bin/bash
# Q1 benefit: does trading improve the outcomes of the agents that may trade? (started 2026-11-21)
#
# Every match: one checkpoint in all four seats, trades on for A's seats and off for B's (a trade-off
# seat never offers and declines every offer). Same boards (seed 2026), seats swapped. Each row
# goes to results/eval.jsonl; its trade log to results/benefit/logs/ (git-ignored).
#   E1  2v2  A = 2 trade-on seats vs 2 trade-off seats    best PPO, best DQN, AZ 24 h, random
#   E2  1v3  A = 1 trade-off seat vs 3 trade-on seats      the same agents (cost of being excluded)
#   E3  2v2  as E1, every final hpsearch checkpoint (PPO, DQN): benefit vs how much agents trade
#   E4  2v2  as E1, the best runs' checkpoints over training, AZ at 100M steps and at 2 h
# PPO/DQN/random run in one process, AZ split over 12 (--workers), both jobs at once.
# Rerun to continue after a crash: a match whose row is in eval.jsonl is skipped.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
L=results/benefit/logs
mkdir -p $L

PPO=runs/hp_ppo_s2_01/ckpt_000626786304.pt  # PPO hpsearch winner, 1024 x 3, 2 h
DQN=runs/hp_dqn_s2_03/ckpt_000439744512.pt  # DQN hpsearch winner, 2048 x 3, 2 h
AZ=runs/az_long_s1/ckpt_000158627840.pt     # AZ hpsearch winner, 1024 x 5, 24 h

# bench <agent> <A trades> <B trades> <seats> <games> <workers>
bench() {
  local spec=$1 a=$2 b=$3 seats=$4 games=$5 workers=$6 tag
  if [ "$spec" = random ]; then tag=random; else tag=$(basename "$(dirname "$spec")")_$(basename "$spec" .pt | sed 's/ckpt_0*\([0-9]\)/s\1/'); fi
  local log=$L/${tag}_${seats}_A${a}_${games}.fcev
  if grep -qF "\"events\": \"$log\"" results/eval.jsonl 2>/dev/null; then echo "skip $log"; return; fi
  echo "$(date '+%F %T') $log"
  $PY evaluate.py vs "$spec" "$spec" --trades-a "$a" --trades-b "$b" --seats "$seats" --games "$games" \
    --workers "$workers" --events "$log" || echo "FAILED $log"
}

fast() {
  for x in $PPO $DQN random; do bench $x on off 2v2 10000 1; done      # E1
  for x in $PPO $DQN random; do bench $x off on 1v3 10000 1; done      # E2
  for r in runs/hp_ppo_s1_?? runs/hp_ppo_s2_?? runs/hp_dqn_s1_?? runs/hp_dqn_s2_??; do  # E3
    bench "$(ls $r/ckpt_*.pt | tail -1)" on off 2v2 2000 1
  done
  for x in $(ls $(dirname $PPO)/ckpt_*.pt $(dirname $DQN)/ckpt_*.pt); do  # E4 (final ckpts are in E1)
    [ "$x" = $PPO ] || [ "$x" = $DQN ] || bench "$x" on off 2v2 4000 1
  done
}

az() {
  bench $AZ on off 2v2 2400 12                                     # E1
  bench $AZ off on 1v3 2400 12                                     # E2
  bench runs/az_long_s1/ckpt_000100000000.pt on off 2v2 1200 12   # E4
  bench runs/hp_az_s2_00/ckpt_000019787776.pt on off 2v2 1200 12  # E4: the 2 h hpsearch winner
}

fast > results/benefit/fast.log 2>&1 &
az > results/benefit/az.log 2>&1
wait
echo "$(date '+%F %T') done"
