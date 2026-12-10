#!/bin/bash
# EXPERIMENTS.md section 4, `b2-training` (P2): the `b2` match (two seats with trading against two without, the same
# checkpoint in all four) over training. Runs on Linux and macOS, like run_ppo_dqn.sh.
# PPO (ppo_big_s1) and DQN (dqn_long_s1): steps 0, 1e8, 2e8, 5e8, then every 5e8 to the end (17 + 43 checkpoints,
# README "Weights" downloads exactly these); 4,000 games each, JOBS at once (default: number of cores).
# AZ (AZRUN=<the final AZ run>, e.g. az_long2_s1): every kept checkpoint, 1,000 games (DEVIATIONS 4), --workers 10,
# one at a time, alongside; needs the TOP_K fix in AZAgent.load. NO_PPO_DQN=1 runs only the AZ part.
# Logs: results/final/runlogs/b2t_*.log (+ .done once finished; a rerun skips finished jobs).
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}  # one BLAS/OpenMP thread per job (run_ppo_dqn.sh)
R=results/final/runlogs
export R
mkdir -p $R
ck() { printf "runs/%s/ckpt_%012d.pt" $1 $2; }
steps() { echo 0 100000000 200000000; for ((s = 500000000; s <= $1; s += 500000000)); do echo $s; done; }

jobs() {  # name|command
  [ -n "$NO_PPO_DQN" ] && return
  for x in ppo_big_s1:7000000000 dqn_long_s1:20000000000; do
    for s in $(steps ${x#*:}); do
      c=$(ck ${x%%:*} $s)
      echo "b2t_${x%%:*}_$s|$PY evaluate.py vs $c $c --trades-a on --trades-b off --games 4000"
    done
  done
}
run() {  # the jobs on stdin ("name|command" lines), $1 at once; skips finished ones
  tr '\n' '\0' | xargs -0 -n 1 -P "$1" bash -c '
    name=${1%%|*}; cmd=${1#*|}
    if [ -e "$R/$name.done" ]; then echo "skip  $name (done): $(tail -1 "$R/$name.log")"; exit 0; fi
    echo "$(date "+%F %T") start $name"
    if bash -c "$cmd" > "$R/$name.log" 2>&1; then touch "$R/$name.done"; echo "$(date "+%F %T") done  $name: $(tail -1 "$R/$name.log")"
    else echo "$(date "+%F %T") FAILED $name (see $R/$name.log)"; fi' _
}
for c in $(jobs | cut -d'|' -f2 | awk '{print $4}'); do
  [ -e $c ] || { echo "missing $c: download the weights first (README, \"Weights\")"; exit 1; }
done

if [ -n "$AZRUN" ]; then
  grep -q "def search_settings" alphazero.py || { echo "alphazero.py lacks the TOP_K fix (STATUS.md); not starting"; exit 1; }
  for c in $(ls runs/$AZRUN/ckpt_*.pt | sort); do
    echo "b2t_${AZRUN}_$(basename $c .pt | sed 's/ckpt_0*//; s/^$/0/')|$PY evaluate.py vs $c $c --trades-a on --trades-b off --games 1000 --workers 10"
  done | run 1 &
fi

echo "$(date '+%F %T') start, $(jobs | wc -l | tr -d ' ') PPO/DQN checkpoints, $JOBS at once${AZRUN:+, AZ: $AZRUN}"
jobs | run "$JOBS"
wait
echo "$(date '+%F %T') all done"
