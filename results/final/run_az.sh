#!/bin/bash
# EXPERIMENTS.md section 4: every run of the final AZ model, as run_ppo_dqn.sh and run_b2_training.sh did for PPO and
# DQN, with the AZ game counts (the bracketed ones) and workers (--workers 12, 10 where 12 does not divide). Workstation
# (CUDA). Needs the final AZ checkpoint, the PPO and DQN final checkpoints and every kept checkpoint of the AZ run.
#
#   AZ=runs/az_boot_s1/ckpt_....pt CF_TRADES=.. CF_PAIRS=.. bash results/final/run_az.sh
#   DRY=1 AZ=... CF_TRADES=.. CF_PAIRS=.. bash results/final/run_az.sh     # only list the jobs
#
# CF_TRADES x CF_PAIRS: the `rollouts` counts from AZ's design pilot (results/final/counterfactual_pilot.py, DEVIATIONS
# 5c): pairs per trade by the pilot's rule, 80,000 rollout games in all.
# 1. `pytest -q test_core.py` (SKIP_TESTS=1 skips it).
# 2. `probe` and `rollouts` (one process each, the longest) start first and run alongside everything else.
# 3. The split matches, MULTI at once (default 2; each runs 10 or 12 processes): P0 (`random`, `b2`, `b3`, `logs`),
#    P1 (`crossplay` PPO-AZ and DQN-AZ, `b-ab`), P2 (`robber`, then `b2-training`: every kept checkpoint of the AZ
#    run, 1,000 games, DEVIATIONS 4). `ab` is the selection's own match (results/az_long/select_boot.sh: the same
#    command), reused if its row exists, else run here.
# 4. Once every job is done: `metrics.py --verdicts ppo=$PPO dqn=$DQN az=$AZ` (one Holm family over all learners).
# Console output per job: results/final/runlogs/<job>.log, and <job>.done once it succeeded; a rerun skips finished
# jobs. runlogs/env.txt gets the machine, versions and commit of every start; runlogs/commit_az.txt and code_az.diff
# the code of the last start. Every number comes from results/*.jsonl.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
MULTI=${MULTI:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AZ=${AZ:?AZ=<the final AZ checkpoint>}
CF_TRADES=${CF_TRADES:?CF_TRADES=<rollouts: trades, from the pilot>} CF_PAIRS=${CF_PAIRS:?CF_PAIRS=<pairs per trade>}
AZRUN=$(basename $(dirname $AZ))
PPO=runs/ppo_big_s1/ckpt_006000000000.pt
DQN=runs/dqn_long_s1/ckpt_019000000000.pt
L=results/final/logs
R=results/final/runlogs
export R

single() {  # name|command; one process each
  echo "probe_az|$PY probe.py $AZ --states 1000"
  echo "rollouts_az|$PY counterfactual.py $AZ --trades $CF_TRADES --rollouts $CF_PAIRS"
}
multi() {  # name|command; each splits over 10 or 12 processes
  grep -qF "\"a\": \"$AZ\", \"b\": \"ab\", \"trades_a\": false, \"trades_b\": false, \"seats\": \"2v2\", \"games\": 1000" \
    results/eval.jsonl 2> /dev/null || echo "ab_az|$PY evaluate.py vs $AZ ab --games 1000 --trades-a off --trades-b off --workers 10"
  echo "random_az|$PY evaluate.py vs $AZ random --seats 1v3 --games 2400 --workers 12"
  echo "b2_az|$PY evaluate.py vs $AZ $AZ --trades-a on --trades-b off --games 2400 --workers 12"
  echo "b3_az|$PY evaluate.py vs $AZ $AZ --seats 1v3 --trades-a off --trades-b on --games 2400 --workers 12"
  echo "logs_az|$PY evaluate.py vs $AZ $AZ --games 2400 --events $L/az.fcev --workers 12 && $PY metrics.py $L/az.*.fcev --name az"
  # P1
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    echo "crossplay_${x}_az|$PY evaluate.py vs $X $AZ --games 2400 --events $L/x_${x}_az.fcev --workers 12 && $PY metrics.py $L/x_${x}_az.*.fcev --name x_${x}_az"
  done
  for t in on off; do
    echo "b-ab_az_$t|$PY evaluate.py vs ab $AZ --seats 1v3 --trades-a off --trades-b $t --games 2000 --workers 10"
  done
  # P2
  echo "robber_az|$PY robber.py $AZ --games 2400 --workers 12"
  for c in $(ls runs/$AZRUN/ckpt_*.pt | sort); do  # names as run_b2_training.sh
    echo "b2t_${AZRUN}_$(basename $c .pt | sed 's/ckpt_0*//; s/^$/0/')|$PY evaluate.py vs $c $c --trades-a on --trades-b off --games 1000 --workers 10"
  done
}

if [ -n "$DRY" ]; then single; multi; exit 0; fi
for c in $AZ $PPO $DQN; do [ -e $c ] || { echo "missing $c"; exit 1; }; done
grep -q "def search_settings" alphazero.py || { echo "alphazero.py lacks the TOP_K fix (STATUS.md); not starting"; exit 1; }
mkdir -p $L $R
{ echo "== $(date '+%F %T') run_az.sh start, AZ $AZ, rollouts $CF_TRADES x $CF_PAIRS, MULTI $MULTI"
  echo "host $(hostname), $(uname -sm), $(getconf _NPROCESSORS_ONLN) cores"
  $PY -c "import platform, torch, numpy, fastcatan; print('python', platform.python_version(), '| torch', torch.__version__,
'| numpy', numpy.__version__, '| fastcatan', fastcatan.__version__, '| cuda', torch.cuda.is_available())"
  echo "commit $(git rev-parse HEAD), $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') changed tracked files"
} | tee -a $R/env.txt
git rev-parse HEAD > $R/commit_az.txt; git diff HEAD > $R/code_az.diff  # the code that produced the results

if [ -z "$SKIP_TESTS" ]; then
  echo "$(date '+%F %T') pytest -q test_core.py"
  if ! $PY -m pytest -q test_core.py > $R/pytest_az.log 2>&1; then
    echo "$(tail -1 $R/pytest_az.log); rerunning the failed tests alone"
    $PY -m pytest -q test_core.py --lf >> $R/pytest_az.log 2>&1 || { tail -5 $R/pytest_az.log; echo "tests FAILED (see $R/pytest_az.log)"; exit 1; }
  fi
  tail -1 $R/pytest_az.log
fi

run() {  # the jobs on stdin ("name|command" lines), $1 at once; skips finished ones
  tr '\n' '\0' | xargs -0 -n 1 -P "$1" bash -c '
    name=${1%%|*}; cmd=${1#*|}
    if [ -e "$R/$name.done" ]; then echo "skip  $name (done): $(tail -1 "$R/$name.log")"; exit 0; fi
    echo "$(date "+%F %T") start $name"
    if bash -c "$cmd" > "$R/$name.log" 2>&1; then touch "$R/$name.done"; echo "$(date "+%F %T") done  $name: $(tail -1 "$R/$name.log")"
    else echo "$(date "+%F %T") FAILED $name (see $R/$name.log)"; fi' _
}
single | run 2 &
multi | run "$MULTI"
wait
n=$( (single; multi) | cut -d'|' -f1 | while read -r j; do [ -e $R/$j.done ] || echo $j; done | wc -l | tr -d ' ')
if [ "$n" = 0 ]; then
  echo "$(date '+%F %T') verdicts"
  $PY metrics.py --verdicts ppo=$PPO dqn=$DQN az=$AZ > $R/verdicts.log 2>&1 && touch $R/verdicts.done
  tail -3 $R/verdicts.log
fi
echo "$(date '+%F %T') all done, $n jobs not finished$([ "$n" = 0 ] || echo ': rerun the script')"
