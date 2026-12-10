#!/bin/bash
# EXPERIMENTS.md section 4: every run of PPO and DQN (and the random controls), P0 first, then P1. The `ab` runs of
# PPO and DQN are reused (results/final/STATUS.md). AZ runs follow separately, after az_big_s1 and the AZ pick.
# Runs on Linux (CUDA or CPU) and on macOS (CPU). It needs the two checkpoints below in runs/ (README, "Weights").
#
#   bash results/final/run_ppo_dqn.sh                   # JOBS = number of cores
#   JOBS=6 bash results/final/run_ppo_dqn.sh            # fewer at once
#   caffeinate -i bash results/final/run_ppo_dqn.sh     # macOS: keep the laptop awake until it is done
#   DRY=1 bash results/final/run_ppo_dqn.sh             # only list the jobs
#
# 1. `pytest -q test_core.py` (EXPERIMENTS.md section 7: it must pass on the commit that produces the results;
#    SKIP_TESTS=1 skips it).
# 2. The single-process jobs, JOBS at once (one core each; with CUDA, PPO and DQN put their nets on the GPU).
# 3. The Alpha-Beta jobs (`b-ab`), one after the other: each splits over 10 processes itself (--workers 10, the
#    boards of every other `ab` run), so running them together would put 40 processes on the machine.
# Console output per job: results/final/runlogs/<job>.log, and <job>.done once it succeeded. After a crash or reboot,
# rerun the script: finished jobs are skipped, a failed or interrupted job reruns with the same command.
# runlogs/env.txt records the machine, versions and commit of every start. Every number comes from results/*.jsonl.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
# One BLAS/OpenMP thread per job. metrics.py does not set it itself: with a thread per core its bootstrap fits took
# 19+ min instead of 8 s on 40 games while other jobs ran (CLAUDE.md, "OpenMP threads").
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
PPO=runs/ppo_big_s1/ckpt_006000000000.pt
DQN=runs/dqn_long_s1/ckpt_019000000000.pt
L=results/final/logs
R=results/final/runlogs
export R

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
}
ab_jobs() {  # P1, `b-ab`: one Alpha-Beta seat against three learner seats, with and without their trading
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    for t in on off; do
      echo "b-ab_${x}_$t|$PY evaluate.py vs ab $X --seats 1v3 --trades-a off --trades-b $t --games 2000 --workers 10"
    done
  done
}

if [ -n "$DRY" ]; then jobs; ab_jobs; exit 0; fi
for c in $PPO $DQN; do
  [ -e $c ] || { echo "missing $c: download the weights first (README, \"Weights\")"; exit 1; }
done
mkdir -p $L $R
{ echo "== $(date '+%F %T') start, JOBS $JOBS"
  echo "host $(hostname), $(uname -sm), $(getconf _NPROCESSORS_ONLN) cores"
  $PY -c "import platform, torch, numpy, fastcatan; print('python', platform.python_version(), '| torch', torch.__version__,
'| numpy', numpy.__version__, '| fastcatan', fastcatan.__version__, '| cuda', torch.cuda.is_available())"
  if git rev-parse HEAD > /dev/null 2>&1; then
    echo "commit $(git rev-parse HEAD), $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') changed tracked files"
  else echo "WARNING: not a git checkout, the code version is not recorded (clone the repo instead)"; fi
} | tee -a $R/env.txt
git rev-parse HEAD > $R/commit.txt 2> /dev/null; git diff HEAD > $R/code.diff 2> /dev/null  # the code that produced the results

if [ -z "$SKIP_TESTS" ]; then
  echo "$(date '+%F %T') pytest -q test_core.py"
  if ! $PY -m pytest -q test_core.py > $R/pytest.log 2>&1; then
    # test_ppo_resume_after_a_crash needs a few finished games in 0.006 h: on a busy machine it can fail (STATUS.md)
    echo "$(tail -1 $R/pytest.log); rerunning the failed tests alone"
    $PY -m pytest -q test_core.py --lf >> $R/pytest.log 2>&1 || { tail -5 $R/pytest.log; echo "tests FAILED (see $R/pytest.log)"; exit 1; }
  fi
  tail -1 $R/pytest.log
fi

run() {  # the jobs on stdin ("name|command" lines), $1 at once
  tr '\n' '\0' | xargs -0 -n 1 -P "$1" bash -c '
    name=${1%%|*}; cmd=${1#*|}
    if [ -e "$R/$name.done" ]; then echo "skip  $name (done): $(tail -1 "$R/$name.log")"; exit 0; fi
    echo "$(date "+%F %T") start $name"
    if bash -c "$cmd" > "$R/$name.log" 2>&1; then touch "$R/$name.done"; echo "$(date "+%F %T") done  $name: $(tail -1 "$R/$name.log")"
    else echo "$(date "+%F %T") FAILED $name (see $R/$name.log)"; fi' _
}
jobs | run "$JOBS"
ab_jobs | run 1
n=$( (jobs; ab_jobs) | cut -d'|' -f1 | while read -r j; do [ -e $R/$j.done ] || echo $j; done | wc -l | tr -d ' ')
echo "$(date '+%F %T') all done, $n jobs not finished$([ "$n" = 0 ] || echo ': rerun the script')"
