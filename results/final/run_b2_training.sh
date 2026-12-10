#!/bin/bash
# EXPERIMENTS.md section 4, `b2-training` (P2): the `b2` match (two seats with trading against two without, the same
# checkpoint in all four) over training.
# PPO (ppo_big_s1) and DQN (dqn_long_s1): steps 0, 1e8, 2e8, 5e8, then every 5e8 to the end; 4,000 games each,
# JOBS at once. AZ (AZRUN=<the final AZ run>, e.g. az_long2_s1): every kept checkpoint, 1,000 games (DEVIATIONS 4),
# --workers 10, one at a time, alongside; needs the TOP_K fix in AZAgent.load. Logs: results/final/runlogs/b2t_*.log.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-/home/sinan/anaconda3/bin/python3}
JOBS=${JOBS:-8}
R=results/final/runlogs
mkdir -p $R
ck() { printf "runs/%s/ckpt_%012d.pt" $1 $2; }
steps() { echo 0 100000000 200000000; for ((s = 500000000; s <= $1; s += 500000000)); do echo $s; done; }

jobs() {  # name|command
  for x in ppo_big_s1:7000000000 dqn_long_s1:20000000000; do
    for s in $(steps ${x#*:}); do
      c=$(ck ${x%%:*} $s)
      echo "b2t_${x%%:*}_$s|$PY evaluate.py vs $c $c --trades-a on --trades-b off --games 4000"
    done
  done
}
jobs | cut -d'|' -f2 | awk '{print $4}' | xargs ls > /dev/null || exit 1

if [ -n "$AZRUN" ]; then
  grep -q "def search_settings" alphazero.py || { echo "alphazero.py lacks the TOP_K fix (STATUS.md); not starting"; exit 1; }
  ( for c in $(ls runs/$AZRUN/ckpt_*.pt | sort); do
      n=b2t_${AZRUN}_$(basename $c .pt | sed 's/ckpt_0*//; s/^$/0/')
      echo "$(date '+%F %T') start $n"
      if $PY evaluate.py vs $c $c --trades-a on --trades-b off --games 1000 --workers 10 > $R/$n.log 2>&1; then
        echo "$(date '+%F %T') done  $n: $(tail -1 $R/$n.log)"; else echo "$(date '+%F %T') FAILED $n (see $R/$n.log)"; fi
    done ) &
fi

echo "$(date '+%F %T') start, $(jobs | wc -l) PPO/DQN checkpoints, $JOBS at once${AZRUN:+, AZ: $AZRUN}"
jobs | xargs -d '\n' -P $JOBS -I{} bash -c '
  name=${1%%|*}; cmd=${1#*|}
  echo "$(date "+%F %T") start $name"
  if bash -c "$cmd" > '"$R"'/$name.log 2>&1; then echo "$(date "+%F %T") done  $name: $(tail -1 '"$R"'/$name.log)"
  else echo "$(date "+%F %T") FAILED $name (see '"$R"'/$name.log)"; fi' _ {}
wait
echo "$(date '+%F %T') all done"
