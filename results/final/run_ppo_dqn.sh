#!/bin/bash
# EXPERIMENTS.md section 4: the runs of PPO and DQN (and the random controls), P0 first, then P1. Each line is
# one job; JOBS run at once (one CPU core each; PPO and DQN put their nets on the GPU). The `ab` runs of PPO and
# DQN are reused (results/final/STATUS.md). AZ runs follow the TOP_K fix and their pilots (section 5), separately.
# Console output per job: results/final/runlogs/<job>.log. Every number comes from results/*.jsonl.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-/home/sinan/anaconda3/bin/python3}
JOBS=${JOBS:-8}
PPO=runs/ppo_big_s1/ckpt_006000000000.pt
DQN=runs/dqn_long_s1/ckpt_019000000000.pt
L=results/final/logs
R=results/final/runlogs
mkdir -p $L $R
ls $PPO $DQN > /dev/null || exit 1
git rev-parse HEAD > $R/commit.txt; git diff HEAD > $R/code.diff  # the code that produced the results

jobs() {  # name|command; the long ones first
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    echo "logs_$x|$PY evaluate.py vs $X $X --games 10000 --events $L/$x.fcev && $PY metrics.py $L/$x.*.fcev --name $x"
    echo "b2_$x|$PY evaluate.py vs $X $X --trades-a on --trades-b off --games 10000"
    echo "b3_$x|$PY evaluate.py vs $X $X --seats 1v3 --trades-a off --trades-b on --games 10000"
    echo "rollouts_$x|$PY counterfactual.py $X --trades 1000 --rollouts 40"
    echo "probe_$x|$PY probe.py $X --states 1000"
    echo "random_$x|$PY evaluate.py vs $X random --seats 1v3 --games 2400"
  done
  echo "b2_control|$PY evaluate.py vs random random --trades-a on --trades-b off --games 10000"
  echo "b3_control|$PY evaluate.py vs random random --seats 1v3 --trades-a off --trades-b on --games 10000"
  # P1
  echo "crossplay_ppo_dqn|$PY evaluate.py vs $PPO $DQN --games 2400 --events $L/x_ppo_dqn.fcev && $PY metrics.py $L/x_ppo_dqn.*.fcev --name x_ppo_dqn"
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    for t in on off; do
      echo "b-ab_${x}_$t|$PY evaluate.py vs ab $X --seats 1v3 --trades-a off --trades-b $t --games 2000 --workers 10"
    done
  done
}

echo "$(date '+%F %T') start, $JOBS at once, commit $(cat $R/commit.txt) + $(wc -l < $R/code.diff) diff lines"
jobs | xargs -d '\n' -P $JOBS -I{} bash -c '
  name=${1%%|*}; cmd=${1#*|}
  echo "$(date "+%F %T") start $name"
  if bash -c "$cmd" > '"$R"'/$name.log 2>&1; then echo "$(date "+%F %T") done  $name: $(tail -1 '"$R"'/$name.log)"
  else echo "$(date "+%F %T") FAILED $name (see '"$R"'/$name.log)"; fi' _ {}
echo "$(date '+%F %T') all done"
