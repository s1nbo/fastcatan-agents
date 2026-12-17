#!/bin/bash
# Long runs (PPO, DQN, AlphaZero), each trained until it stops improving (first one started 2026-11-25).
#
#   results/ppo_long/run.sh NAME CONFIG [EVERY]     the trainer is the name's prefix: ppo_* -> ppo.py, dqn_* -> dqn.py,
#                                                   az_* -> alphazero.py
#   ppo_long_s1  results/hpsearch_ppo_best.json (1024 x 3, pool 20), EVERY 1B      2026-11-25, stopped at 28.9 h
#   ppo_big_s1   results/ppo_long/big.json (2048 x 3, pool 50, copy every 50k games), EVERY 0.5B
#                                                                                  2026-11-27, stopped at 59.6 h
#   dqn_long_s1  results/dqn_long/long.json (hpsearch best 2048 x 3, pool 50, copy every 50k games), EVERY 0.5B
#   az_long2_s1  results/az_long/long.json (hpsearch best 1024 x 5, 64 simulations, pool 50, copy every 50k games),
#                EVERY 100M (az_long_s1 was the 24 h run of 2026-11-12, with the old pool code)
#                                                                                  2026-12-07, stopped at 69.8 h
#   az_big_s1    results/az_long/big.json (az_long2_s1's settings at 2048 x 3, the PPO and DQN size), EVERY 100M
#                (user, 2026-12-10; started by results/az_long/start_big.sh after the az_long2_s1 selection)
#                                                                 2026-12-10, stopped by hand at 17.7 h (memorized values)
#   az_boot_s1   results/az_long/boot.json (az_big_s1 + VALUE_TURNS 4: value target = the search's value 4 turns
#                later, not the game's result), EVERY 100M; fix asked by the user 2026-12-11. Started with HOURS=48, restarted
#                (--resume) 2026-12-11 18:11 with HOURS=168 at 16.1 h, 176M steps: the user extended it to a week.
#                18:25 restarted again at 16.3 h with NUM_ENVS 128 (was 64; runs/az_boot_s1/config.json and boot.json):
#                the user's one-process test was 36% faster
#                18:47 restarted (--resume) by another session with a faster search in alphazero.py (speed only,
#                runs/az_boot_s1/code.2026-12-11_1847.diff). 2026-12-15 07:48 stopped by the plateau rule at 1300M
#                (101.7 h); restarted at once (rm .stopped, HOURS=168): the user wants the full week, no plateau stop
#                Again at 1400M (2026-12-15 15:33, 109.3 h), 1500M (23:00, 116.7 h) and 1600M (12-16 06:22, 123.9 h),
#                each time restarted the same way. 2026-12-16 17:55 stopped by hand after the 1800M checkpoint
#                (135.4 h; user); final model picked by results/az_long/select_boot.sh
#   ppo_vp_s1    results/ppo_long/vp.json (ppo_big_s1's settings + VP_REWARD 1: own final VP / 10, the H5 control),
#                EVERY 0.5B, HOURS=60 (ppo_big_s1's final model came at 50.3 h, it stopped at 59.6 h)
#
# Trains runs/NAME (seed 1) for at most HOURS (env HOURS, default 168) in a restart loop (--resume) and meanwhile evaluates its
# kept checkpoints as they appear: 0, 100M, 200M, 500M, then every EVERY env steps (and the final one),
# on the same boards (seed 2026), 2v2, rows in results/eval.jsonl:
#   lag  vs its own checkpoint LAG env steps earlier (step 0 at first), trades on, GAMES games
#   ref  vs the algorithm's 2 h hpsearch winner, trades on, GAMES games
#   ab   vs Alpha-Beta K=1, player trades off, 1000 games (the benchmark)
# PPO, DQN: LAG 3B, GAMES 4000. AlphaZero searches every move, so it makes ~1/15 of their env steps per hour and
# its matches are slow: LAG 200M (about a day of training, as 3B was for ppo_big_s1 and dqn_long_s1), GAMES 1000,
# each match split over WORKERS processes.
# After each evaluated checkpoint, curve.py redraws results/<algo>_long/{figures/learning.*, curve.csv}.
# Stop rule (curve.py --plateau NAME): after 24 h of training, two lag results in a row with a Wilson
# lower bound <= 0.25. Then the trainer is stopped and results/<algo>_long/NAME.stopped written. The final
# model is then picked from the checkpoints (crossplay): both PPO runs got worse before they stopped.
# After a crash or reboot: rerun; training resumes, evaluated checkpoints are skipped (DQN: empty replay buffer).
# To train on after a plateau stop: rm results/<algo>_long/NAME.stopped and rerun.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
NAME=${1:?run name} CONFIG=${2:?config json} EVERY=${3:-1000000000}
ALGO=${NAME%%_*}
RUN=runs/$NAME OUT=results/${ALGO}_long
HOURS=${HOURS:-168} LAG=3000000000 GAMES=4000 WORKERS=1
case $ALGO in  # trainer; REF = the 2 h hpsearch winner (stage 2 winner's final checkpoint)
  ppo) TRAINER=ppo.py REF=runs/hp_ppo_s2_01/ckpt_000626786304.pt ;;
  dqn) TRAINER=dqn.py REF=runs/hp_dqn_s2_03/ckpt_000439744512.pt ;;
  az) TRAINER=alphazero.py REF=runs/hp_az_s2_00/ckpt_000019787776.pt LAG=200000000 GAMES=1000 WORKERS=10 ;;
  *) echo "unknown trainer for $NAME"; exit 1 ;;
esac
mkdir -p $OUT
[ -e $OUT/$NAME.stopped ] && { cat $OUT/$NAME.stopped; exit 0; }

# expandable segments: less fragmentation (ppo_long_s1 hit one CUDA out-of-memory at 5 h with 6.9 GB reserved unused)
setsid env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash -c \
  "until $PY $TRAINER --name $NAME --seed 1 --hours $HOURS --config $CONFIG --resume; do sleep 60; done" \
  >> $OUT/$NAME.train.log 2>&1 < /dev/null &
TRAIN=$!  # leads its own process group (setsid)
echo "$(date '+%F %T') $NAME: trainer loop pid/pgid $TRAIN"

# vs <A> <B> <trades on|off> <games>: one match, skipped if its row is already in eval.jsonl
vs() {
  grep -qF "\"a\": \"$1\", \"b\": \"$2\"" results/eval.jsonl 2>/dev/null && return
  echo "$(date '+%F %T') $1 vs $2"
  $PY evaluate.py vs "$1" "$2" --trades-a $3 --trades-b $3 --games $4 --workers $WORKERS || echo "FAILED $1 vs $2"
  new=1
}

vs $REF ab:1 off 1000  # the reference line of the AB panel
while true; do
  kill -0 $TRAIN 2>/dev/null || { finished=1; sleep 90; }  # trainer finished: wait for the final checkpoint
  last=$(ls $RUN/ckpt_*.pt 2>/dev/null | tail -1)
  for f in $(find $RUN -maxdepth 1 -name 'ckpt_*.pt' -mmin +1 2>/dev/null | sort); do  # -mmin +1: fully written
    s=$((10#$(basename $f .pt | cut -d_ -f2)))
    case " 0 100000000 200000000 500000000 " in
      *" $s "*) ;;
      *) [ $((s % EVERY)) -eq 0 ] || { [ -n "$finished" ] && [ "$f" = "$last" ]; } || continue ;;
    esac
    l=$(( s > LAG ? (s - LAG) / 100000000 * 100000000 : 0 ))
    [ $s -gt 0 ] && vs $f $(printf "$RUN/ckpt_%012d.pt" $l) on $GAMES
    vs $f $REF on $GAMES
    vs $f ab:1 off 1000
  done
  if [ -n "$new" ]; then
    new=
    if $PY results/ppo_long/curve.py --plateau $NAME; then
      kill -- -$TRAIN 2>/dev/null
      echo "$(date '+%F %T') $NAME stopped at a plateau: two lag results in a row without a measurable gain" \
           "(last evaluated: $(grep "^$NAME," $OUT/curve.csv | tail -1 | cut -d, -f2) env steps); pick the final model by crossplay" \
        | tee $OUT/$NAME.stopped
      break
    fi
  fi
  [ -n "$finished" ] && break
  sleep 300
done
echo "$(date '+%F %T') $NAME done"
