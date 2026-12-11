#!/bin/bash
# Robustness checks after external feedback on Chapter 5 (explain.py; DEVIATIONS.md 10). Exploratory, rows only to
# results/explain.jsonl. Runs on macOS (CPU) and Linux, like run_explain.sh. No training.
#
#   caffeinate -i bash results/final/run_robust.sh     # JOBS = number of cores
#   DRY=1 bash results/final/run_robust.sh             # only list the jobs
#
# 1. payable: H2 and H4 again on the answers the responder could pay (with the hand as covariate), next to the
#    all-answers statistics of metrics.summarize on the same games. Final models 4,000 games, neighbours 2,000.
# 2. Checkpoint robustness, in place of more seeds: payable + tradeeffect (300 trades x 40 pairs) on the PPO
#    checkpoints 4.0-6.5e9 and the DQN plateau 15.0-20.0e9.
# 3. threat2x2: common rival or own deficit (cities for T, for R, for both).
# 4. robberfit: robber placement against the leader with the blocked production as covariate.
# 5. probesplit on this machine (its two rows so far came from another computer, DEVIATIONS.md 9).
# 6. DEVIATIONS.md 11: probesplit_exact (probe.py's own rows), h4logs and h4payable (stage x own deficit).
# Console output per job: results/final/explain_runlogs/<job>.log, <job>.done once it succeeded. Rerun after a crash.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
PPO=runs/ppo_big_s1/ckpt_006000000000.pt
DQN=runs/dqn_long_s1/ckpt_019000000000.pt
R=results/final/explain_runlogs
export R
PPO_STEPS="004000000000 004500000000 005000000000 005500000000 006000000000 006500000000"
DQN_STEPS="015000000000 015500000000 016000000000 016500000000 017000000000 017500000000 018000000000 018500000000 019000000000 019500000000 020000000000"

jobs() {  # name|command; the long ones first
  for s in $PPO_STEPS; do echo "te_ppo_$s|$PY explain.py tradeeffect runs/ppo_big_s1/ckpt_$s.pt --n-trades 300 --rollouts 40"; done
  for s in $DQN_STEPS; do echo "te_dqn_$s|$PY explain.py tradeeffect runs/dqn_long_s1/ckpt_$s.pt --n-trades 300 --rollouts 40"; done
  for s in $PPO_STEPS; do
    C=runs/ppo_big_s1/ckpt_$s.pt; G=$([ $C = $PPO ] && echo 4000 || echo 2000)
    echo "pay_ppo_$s|$PY explain.py payable $C --games $G"
  done
  for s in $DQN_STEPS; do
    C=runs/dqn_long_s1/ckpt_$s.pt; G=$([ $C = $DQN ] && echo 4000 || echo 2000)
    echo "pay_dqn_$s|$PY explain.py payable $C --games $G"
  done
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    echo "robberfit_$x|$PY explain.py robberfit $X --games 2400"
    echo "threat2x2_$x|$PY explain.py threat2x2 $X --states 1000"
    echo "probesplit_$x|$PY explain.py probesplit $X --states 1000"
    # second feedback (DEVIATIONS.md 11): the split on probe.py's own rows, and the test of the H4 reading
    echo "probesplit_exact_$x|$PY explain.py probesplit $X --states 1000"
    echo "h4logs_$x|$PY explain.py h4logs results/final/logs/$x.A02.fcev results/final/logs/$x.A13.fcev --name $x"
    echo "h4payable_$x|$PY explain.py h4payable $X --games 4000"
  done
}

if [ -n "$DRY" ]; then jobs; exit 0; fi
for s in $PPO_STEPS; do [ -e runs/ppo_big_s1/ckpt_$s.pt ] || { echo "missing runs/ppo_big_s1/ckpt_$s.pt"; exit 1; }; done
for s in $DQN_STEPS; do [ -e runs/dqn_long_s1/ckpt_$s.pt ] || { echo "missing runs/dqn_long_s1/ckpt_$s.pt"; exit 1; }; done
mkdir -p $R
{ echo "== $(date '+%F %T') run_robust.sh start, JOBS $JOBS"
  echo "host $(hostname), $(uname -sm), $(getconf _NPROCESSORS_ONLN) cores"
  $PY -c "import platform, torch, numpy, fastcatan; print('python', platform.python_version(), '| torch', torch.__version__,
'| numpy', numpy.__version__, '| fastcatan', fastcatan.__version__)"
  echo "commit $(git rev-parse HEAD 2> /dev/null), $(git status --porcelain --untracked-files=no 2> /dev/null | wc -l | tr -d ' ') changed tracked files"
} | tee -a $R/env.txt
cp explain.py $R/explain_robust.py

if [ -z "$SKIP_TESTS" ]; then
  echo "$(date '+%F %T') pytest -q test_core.py"
  if ! $PY -m pytest -q test_core.py > $R/pytest_robust.log 2>&1; then
    echo "$(tail -1 $R/pytest_robust.log); rerunning the failed tests alone"
    $PY -m pytest -q test_core.py --lf >> $R/pytest_robust.log 2>&1 || { tail -5 $R/pytest_robust.log; echo "tests FAILED"; exit 1; }
  fi
  tail -1 $R/pytest_robust.log
fi

jobs | tr '\n' '\0' | xargs -0 -n 1 -P "$JOBS" bash -c '
  name=${1%%|*}; cmd=${1#*|}
  if [ -e "$R/$name.done" ]; then echo "skip  $name (done)"; exit 0; fi
  echo "$(date "+%F %T") start $name"
  if bash -c "$cmd" > "$R/$name.log" 2>&1; then touch "$R/$name.done"; echo "$(date "+%F %T") done  $name"
  else echo "$(date "+%F %T") FAILED $name (see $R/$name.log)"; fi' _
n=$(jobs | cut -d'|' -f1 | while read -r j; do [ -e $R/$j.done ] || echo $j; done | wc -l | tr -d ' ')
echo "$(date '+%F %T') all done, $n jobs not finished$([ "$n" = 0 ] || echo ': rerun the script')"
