#!/bin/bash
# Exploratory tests for thesis Chapter 5 (explain.py; DEVIATIONS.md 8): why do PPO and DQN trade differently?
# Not part of EXPERIMENTS.md. Rows go to results/explain.jsonl only. Runs on macOS (CPU) and Linux, like
# run_ppo_dqn.sh, and needs the checkpoints that run_ppo_dqn.sh and run_b2_training.sh downloaded.
#
#   caffeinate -i bash results/final/run_explain.sh     # JOBS = number of cores
#   DRY=1 bash results/final/run_explain.sh             # only list the jobs
#
# Console output per job: results/final/explain_runlogs/<job>.log, and <job>.done once it succeeded. After a crash,
# rerun the script: finished jobs are skipped. explain_runlogs/env.txt records the machine, versions and commit, and
# explain_runlogs/explain.py the exact script that ran (commit explain.py first, so commit.txt names it).
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}  # one BLAS/OpenMP thread per job (CLAUDE.md, "OpenMP threads")
PPO=runs/ppo_big_s1/ckpt_006000000000.pt
DQN=runs/dqn_long_s1/ckpt_019000000000.pt
L=results/final/logs
R=results/final/explain_runlogs
export R
PPO_STEPS="000100000000 000500000000 001000000000 002000000000 003000000000 004000000000 005000000000 006000000000"
DQN_STEPS="000100000000 000500000000 001000000000 002500000000 005000000000 010000000000 015000000000 019000000000"

jobs() {  # name|command; the long ones first
  echo "greedy_ppo|$PY explain.py greedy $PPO --games 4000 --b2-games 4000"
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    echo "margins_$x|$PY explain.py margins $X --games 2000"
    echo "profile_${x}_on|$PY explain.py profile $X --games 2000 --trades on"
    echo "profile_${x}_off|$PY explain.py profile $X --games 2000 --trades off"
    echo "probe_$x|$PY explain.py probe $X --states 1000"
    echo "logfit_$x|$PY explain.py logfit $L/$x.A02.fcev $L/$x.A13.fcev --name $x"
  done
  echo "crossplay|$PY explain.py crossplay $PPO $DQN --games 2400 --logs $L/x_ppo_dqn.A02.fcev $L/x_ppo_dqn.A13.fcev"
  for s in $PPO_STEPS; do
    echo "dyn_ppo_$s|$PY explain.py dynamics runs/ppo_big_s1/ckpt_$s.pt --games 1000"
    echo "mdyn_ppo_$s|$PY explain.py margins runs/ppo_big_s1/ckpt_$s.pt --games 500 --reps 200"
  done
  for s in $DQN_STEPS; do
    echo "dyn_dqn_$s|$PY explain.py dynamics runs/dqn_long_s1/ckpt_$s.pt --games 1000"
    echo "mdyn_dqn_$s|$PY explain.py margins runs/dqn_long_s1/ckpt_$s.pt --games 500 --reps 200"
  done
}

if [ -n "$DRY" ]; then jobs; exit 0; fi
for s in $PPO_STEPS; do [ -e runs/ppo_big_s1/ckpt_$s.pt ] || { echo "missing runs/ppo_big_s1/ckpt_$s.pt"; exit 1; }; done
for s in $DQN_STEPS; do [ -e runs/dqn_long_s1/ckpt_$s.pt ] || { echo "missing runs/dqn_long_s1/ckpt_$s.pt"; exit 1; }; done
for f in $L/ppo.A02.fcev $L/dqn.A02.fcev $L/x_ppo_dqn.A02.fcev; do
  [ -e $f ] || { echo "missing $f (the trade logs of run_ppo_dqn.sh)"; exit 1; }
done
mkdir -p $R
{ echo "== $(date '+%F %T') start, JOBS $JOBS"
  echo "host $(hostname), $(uname -sm), $(getconf _NPROCESSORS_ONLN) cores"
  $PY -c "import platform, torch, numpy, fastcatan; print('python', platform.python_version(), '| torch', torch.__version__,
'| numpy', numpy.__version__, '| fastcatan', fastcatan.__version__, '| cuda', torch.cuda.is_available())"
  if git rev-parse HEAD > /dev/null 2>&1; then
    echo "commit $(git rev-parse HEAD), $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') changed tracked files"
    git ls-files --error-unmatch explain.py > /dev/null 2>&1 || echo "WARNING: explain.py is not committed (a copy is kept in $R)"
  else echo "WARNING: not a git checkout"; fi
} | tee -a $R/env.txt
git rev-parse HEAD > $R/commit.txt 2> /dev/null; git diff HEAD > $R/code.diff 2> /dev/null
cp explain.py $R/explain.py

if [ -z "$SKIP_TESTS" ]; then
  echo "$(date '+%F %T') pytest -q test_core.py"
  if ! $PY -m pytest -q test_core.py > $R/pytest.log 2>&1; then
    echo "$(tail -1 $R/pytest.log); rerunning the failed tests alone"
    $PY -m pytest -q test_core.py --lf >> $R/pytest.log 2>&1 || { tail -5 $R/pytest.log; echo "tests FAILED (see $R/pytest.log)"; exit 1; }
  fi
  tail -1 $R/pytest.log
fi

jobs | tr '\n' '\0' | xargs -0 -n 1 -P "$JOBS" bash -c '
  name=${1%%|*}; cmd=${1#*|}
  if [ -e "$R/$name.done" ]; then echo "skip  $name (done)"; exit 0; fi
  echo "$(date "+%F %T") start $name"
  if bash -c "$cmd" > "$R/$name.log" 2>&1; then touch "$R/$name.done"; echo "$(date "+%F %T") done  $name"
  else echo "$(date "+%F %T") FAILED $name (see $R/$name.log)"; fi' _
n=$(jobs | cut -d'|' -f1 | while read -r j; do [ -e $R/$j.done ] || echo $j; done | wc -l | tr -d ' ')
echo "$(date '+%F %T') all done, $n jobs not finished$([ "$n" = 0 ] || echo ': rerun the script')"
