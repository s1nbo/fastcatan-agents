#!/bin/bash
# Every final evaluation again, for PPO, DQN and AZ, on the workstation from one commit (user, 2026-12-17;
# DEVIATIONS 13). Its rows replace the earlier ones (PPO and DQN on the MacBook, DEVIATIONS 6), whatever they show.
#
#   AZ=runs/az_boot_s1/ckpt_....pt nohup bash results/final/run_rerun.sh > results/final/runlogs_ws/console.log 2>&1 &
#   DRY=1 AZ=... bash results/final/run_rerun.sh          # only list the jobs
#
# Since 98d7136 a responder may accept only an offer it can pay, and every answer statistic counts only the payable
# answers (DEVIATIONS 12). Jobs:
# - EXPERIMENTS.md section 4 for all three learners (P0, P1, P2; AZ with the bracketed counts and --workers 12, 10
#   where 12 does not divide), the random controls, plus `abtrade`: two seats with trading against two Alpha-Beta
#   (K = 8), the learners trading with each other (user, 2026-12-17; before only for PPO, 2026-12-03).
# - AZ `rollouts`: first the design pilot (counterfactual_pilot.py, 48 trades x 32 pairs), then pairs per trade =
#   round(k_opt), at most 200, and 80,000 rollout games in all (DEVIATIONS 5c).
# - Rollout sensitivity (user, 2026-12-17; DEVIATIONS 14): the same rollouts with `--offers-after free`, the rest of
#   the trade's turn under the normal rules, so the proposer may make another trade after the cancel.
# - The exploratory jobs of thesis Ch. 5 (run_explain.sh, run_robust.sh) for PPO and DQN, and for AZ what needs no
#   new code: the trade effect (300 trades x 40 pairs) and self-play logs (1,200 games) at the kept checkpoints
#   300M before and after $AZ, h4logs and logfit on its logs.
# - Then `metrics.py --verdicts ppo=$PPO dqn=$DQN az=$AZ` (one Holm family).
# PPO and DQN go first in both pools (2026-12-17: the AZ pick could still change). Two pools at once: the matches split
# over processes (MULTI at once, default 2) and the single-process jobs (JOBS,
# default 3); GPU memory (12 GB) bounds both. Console output per job: results/final/runlogs_ws/<job>.log, <job>.done
# once it succeeded (<job>.failed if not). A rerun of this script skips finished jobs. env.txt records machine,
# versions and commit; every number comes from results/*.jsonl.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python3}
MULTI=${MULTI:-2}
JOBS=${JOBS:-3}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AZ=${AZ:?AZ=<the final AZ checkpoint>}
PPO=runs/ppo_big_s1/ckpt_006000000000.pt
DQN=runs/dqn_long_s1/ckpt_019000000000.pt
AZRUN=$(basename $(dirname $AZ))
AZSTEP=$((10#$(basename $AZ .pt | sed 's/ckpt_//')))
L=results/final/logs
R=results/final/runlogs_ws
export R
ck() { printf "runs/%s/ckpt_%012d.pt" $1 $2; }
after() { echo "until [ -e $R/$1.done ]; do [ -e $R/$1.failed ] && exit 1; sleep 60; done;"; }  # wait for a job
NB=""  # AZ neighbours: the kept checkpoints 300M before and after, else 600M before
for s in $((AZSTEP - 300000000)) $((AZSTEP + 300000000)) $((AZSTEP - 600000000)); do
  [ $s -gt 0 ] && [ -e $(ck $AZRUN $s) ] && [ $(echo $NB | wc -w) -lt 2 ] && NB="$NB $s"
done

split() {  # name|command; each splits over 10 or 12 processes
  echo "random_az|$PY evaluate.py vs $AZ random --seats 1v3 --games 2400 --workers 12"
  echo "ab_az|$PY evaluate.py vs $AZ ab --games 1000 --trades-a off --trades-b off --workers 10"
  echo "b2_az|$PY evaluate.py vs $AZ $AZ --trades-a on --trades-b off --games 2400 --workers 12"
  echo "b3_az|$PY evaluate.py vs $AZ $AZ --seats 1v3 --trades-a off --trades-b on --games 2400 --workers 12"
  echo "logs_az|$PY evaluate.py vs $AZ $AZ --games 2400 --events $L/az.fcev --workers 12 && $PY metrics.py $L/az.*.fcev --name az"
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    echo "ab_$x|$PY evaluate.py vs $X ab --games 1000 --trades-a off --trades-b off --workers 10"
  done
  for x in az ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || ([ $x = dqn ] && echo $DQN || echo $AZ))
    echo "abtrade_$x|$PY evaluate.py vs $X ab --games 1000 --trades-a on --trades-b off --workers 10"
  done
  # P1
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    echo "crossplay_${x}_az|$PY evaluate.py vs $X $AZ --games 2400 --events $L/x_${x}_az.fcev --workers 12 && $PY metrics.py $L/x_${x}_az.*.fcev --name x_${x}_az"
  done
  for x in az ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || ([ $x = dqn ] && echo $DQN || echo $AZ))
    for t in on off; do
      echo "b-ab_${x}_$t|$PY evaluate.py vs ab $X --seats 1v3 --trades-a off --trades-b $t --games 2000 --workers 10"
    done
  done
  # P2
  echo "robber_az|$PY robber.py $AZ --games 2400 --workers 12"
  for c in $(ls runs/$AZRUN/ckpt_*.pt | sort); do
    echo "b2t_${AZRUN}_$((10#$(basename $c .pt | sed 's/ckpt_//')))|$PY evaluate.py vs $c $c --trades-a on --trades-b off --games 1000 --workers 10"
  done
  # descriptive: the AZ pick against the earlier final AZ model (dropped from select_boot.sh, 2026-12-17)
  echo "vs_old_az|$PY evaluate.py vs $AZ runs/az_long2_s1/ckpt_000400000000.pt --trades-a on --trades-b on --games 2000 --workers 10"
  # exploratory: AZ's neighbouring checkpoints
  for s in $NB; do
    echo "ex_logs_az_$s|$PY evaluate.py vs $(ck $AZRUN $s) $(ck $AZRUN $s) --games 1200 --events $L/explain/az_$s.fcev --workers 12 && $PY metrics.py $L/explain/az_$s.*.fcev --name az_$s"
  done
}

single() {  # name|command; one process each: PPO and DQN section 4, AZ, then the rest
  for x in ppo dqn; do
    X=$([ $x = ppo ] && echo $PPO || echo $DQN)
    echo "logs_$x|$PY evaluate.py vs $X $X --games 10000 --events $L/$x.fcev && $PY metrics.py $L/$x.*.fcev --name $x"
    echo "b2_$x|$PY evaluate.py vs $X $X --trades-a on --trades-b off --games 10000"
    echo "b3_$x|$PY evaluate.py vs $X $X --seats 1v3 --trades-a off --trades-b on --games 10000"
    echo "rollouts_$x|$PY counterfactual.py $X --trades 1000 --rollouts 40"
    echo "rollouts_free_$x|$PY counterfactual.py $X --trades 1000 --rollouts 40 --offers-after free"
    echo "probe_$x|$PY probe.py $X --states 1000"
    echo "random_$x|$PY evaluate.py vs $X random --seats 1v3 --games 2400"
  done
  echo "b2_control|$PY evaluate.py vs random random --trades-a on --trades-b off --games 10000"
  echo "b3_control|$PY evaluate.py vs random random --seats 1v3 --trades-a off --trades-b on --games 10000"
  echo "crossplay_ppo_dqn|$PY evaluate.py vs $PPO $DQN --games 2400 --events $L/x_ppo_dqn.fcev && $PY metrics.py $L/x_ppo_dqn.*.fcev --name x_ppo_dqn"
  for x in ppo dqn; do
    echo "robber_$x|$PY robber.py $([ $x = ppo ] && echo $PPO || echo $DQN) --games 10000"
  done
  # AZ (after PPO and DQN's section-4 jobs: a few hours in which the AZ pick can still change)
  echo "pilot_az|$PY results/final/counterfactual_pilot.py $AZ $AZ 48 32"
  echo "probe_az|$PY probe.py $AZ --states 1000"
  k="\$($PY -c \"import json; r = [x for x in map(json.loads, open('results/final/counterfactual_pilot.jsonl')) if x['agent'] == '$AZ'][-1]; print(min(200, max(1, round(r['k_opt']))))\")"
  echo "rollouts_az|$(after pilot_az) k=$k; $PY counterfactual.py $AZ --trades \$((40000 / k)) --rollouts \$k"
  echo "rollouts_free_az|$(after pilot_az) k=$k; $PY counterfactual.py $AZ --trades \$((40000 / k)) --rollouts \$k --offers-after free"
  for x in ppo_big_s1:7000000000 dqn_long_s1:20000000000; do  # b2-training: 0, 1e8, 2e8, then every 5e8
    for s in 0 100000000 200000000 $(seq 500000000 500000000 ${x#*:}); do
      echo "b2t_${x%%:*}_$s|$PY evaluate.py vs $(ck ${x%%:*} $s) $(ck ${x%%:*} $s) --trades-a on --trades-b off --games 4000"
    done
  done
  # exploratory (Ch. 5): run_explain.sh and run_robust.sh, each command once; the ones on logs wait for them
  { PY=$PY DRY=1 bash results/final/run_explain.sh; PY=$PY DRY=1 bash results/final/run_robust.sh; } |
    awk -F'|' '!seen[$2]++' | while IFS='|' read -r name cmd; do
      case "$cmd" in
        *x_ppo_dqn.A02*) echo "ex_$name|$(after crossplay_ppo_dqn) $cmd" ;;
        *ppo.A02*) echo "ex_$name|$(after logs_ppo) $cmd" ;;
        *dqn.A02*) echo "ex_$name|$(after logs_dqn) $cmd" ;;
        *) echo "ex_$name|$cmd" ;;
      esac
    done
  for s in $NB; do
    echo "ex_te_az_$s|$PY explain.py tradeeffect $(ck $AZRUN $s) --n-trades 300 --rollouts 40"
  done
  echo "ex_h4logs_az|$(after logs_az) $PY explain.py h4logs $L/az.*.fcev --name az"
  echo "ex_logfit_az|$(after logs_az) $PY explain.py logfit $L/az.*.fcev --name az"
}

ordered_split() { split | grep -v '^[^|]*az'; split | grep '^[^|]*az'; }  # PPO and DQN first, then AZ
if [ -n "$DRY" ]; then ordered_split; single; exit 0; fi
for c in $AZ $PPO $DQN; do [ -e $c ] || { echo "missing $c"; exit 1; }; done
mkdir -p $R $L/explain
{ echo "== $(date '+%F %T') run_rerun.sh start, AZ $AZ (neighbours:$NB), MULTI $MULTI, JOBS $JOBS"
  echo "host $(hostname), $(uname -sm), $(getconf _NPROCESSORS_ONLN) cores"
  $PY -c "import platform, torch, numpy, fastcatan; print('python', platform.python_version(), '| torch', torch.__version__,
'| numpy', numpy.__version__, '| fastcatan', fastcatan.__version__, '| cuda', torch.cuda.is_available(),
torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
  echo "commit $(git rev-parse HEAD), $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') changed tracked files"
  FC=${FC:-$HOME/Desktop/msc/fastcatan}  # fastCatan 2.2.4 is a source build (DEVIATIONS 16)
  [ -d $FC/.git ] && echo "fastcatan source $FC at $(git -C $FC rev-parse HEAD), $(git -C $FC status --porcelain --untracked-files=no | wc -l | tr -d ' ') changed tracked files"
} | tee -a $R/env.txt
git rev-parse HEAD > $R/commit.txt; git diff HEAD > $R/code.diff  # the code that produced the results

if [ -z "$SKIP_TESTS" ]; then
  echo "$(date '+%F %T') pytest -q test_core.py"
  if ! $PY -m pytest -q test_core.py > $R/pytest.log 2>&1; then
    echo "$(tail -1 $R/pytest.log); rerunning the failed tests alone"
    $PY -m pytest -q test_core.py --lf >> $R/pytest.log 2>&1 || { tail -5 $R/pytest.log; echo "tests FAILED (see $R/pytest.log)"; exit 1; }
  fi
  tail -1 $R/pytest.log
fi

run() {  # the jobs on stdin ("name|command" lines), $1 at once; skips finished ones
  tr '\n' '\0' | xargs -0 -n 1 -P "$1" bash -c '
    name=${1%%|*}; cmd=${1#*|}
    if [ -e "$R/$name.done" ]; then echo "skip  $name (done)"; exit 0; fi
    rm -f "$R/$name.failed"
    echo "$(date "+%F %T") start $name"
    if bash -c "$cmd" > "$R/$name.log" 2>&1; then touch "$R/$name.done"; echo "$(date "+%F %T") done  $name: $(tail -1 "$R/$name.log")"
    else touch "$R/$name.failed"; echo "$(date "+%F %T") FAILED $name (see $R/$name.log)"; fi' _
}
single | run "$JOBS" &
ordered_split | run "$MULTI"
wait
n=$( (split; single) | cut -d'|' -f1 | while read -r j; do [ -e $R/$j.done ] || echo $j; done | wc -l | tr -d ' ')
if [ "$n" = 0 ]; then
  echo "$(date '+%F %T') verdicts"
  $PY metrics.py --verdicts ppo=$PPO dqn=$DQN az=$AZ > $R/verdicts.log 2>&1 && touch $R/verdicts.done
  tail -3 $R/verdicts.log
fi
echo "$(date '+%F %T') all done, $n jobs not finished$([ "$n" = 0 ] || echo ': rerun the script')"
