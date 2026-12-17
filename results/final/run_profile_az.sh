#!/bin/bash
# Strategy profile (explain.py profile) of the final AZ model, trades on and off, for the economies figure of Ch. 5
# (user, 2026-12-17, after the rerun; DEVIATIONS 18). Exploratory: rows only to results/explain.jsonl, no verdict
# changes; AZ is not analyzed (DEVIATIONS 17). The same calls as profile_ppo_* and profile_dqn_* in run_explain.sh
# (2,000 games, boards SEED + batch), searched with the run's settings (64 simulations, TOP_K 8).
#
#   nohup bash results/final/run_profile_az.sh >> results/final/runlogs_ws/console.log 2>&1 &
#
# The job runner of run_rerun.sh: per job results/final/runlogs_ws/<job>.log, <job>.done once it succeeded
# (<job>.failed if not); a rerun skips finished jobs. env.txt gets the machine, versions and commit of this run.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python3}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AZ=runs/az_boot_s1/ckpt_001200000000.pt
R=results/final/runlogs_ws
export R
[ -e $AZ ] || { echo "missing $AZ"; exit 1; }
mkdir -p $R
{ echo "== $(date '+%F %T') run_profile_az.sh start, AZ $AZ"
  $PY -c "import platform, torch, numpy, fastcatan; print('python', platform.python_version(), '| torch', torch.__version__,
'| numpy', numpy.__version__, '| fastcatan', fastcatan.__version__, '| cuda', torch.cuda.is_available(),
torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
  echo "commit $(git rev-parse HEAD), $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') changed tracked files"
} | tee -a $R/env.txt

run() {  # the jobs on stdin ("name|command" lines), $1 at once; skips finished ones (as in run_rerun.sh)
  tr '\n' '\0' | xargs -0 -n 1 -P "$1" bash -c '
    name=${1%%|*}; cmd=${1#*|}
    if [ -e "$R/$name.done" ]; then echo "skip  $name (done)"; exit 0; fi
    rm -f "$R/$name.failed"
    echo "$(date "+%F %T") start $name"
    if bash -c "$cmd" > "$R/$name.log" 2>&1; then touch "$R/$name.done"; echo "$(date "+%F %T") done  $name: $(tail -1 "$R/$name.log")"
    else touch "$R/$name.failed"; echo "$(date "+%F %T") FAILED $name (see $R/$name.log)"; fi' _
}
{ echo "ex_profile_az_on|$PY explain.py profile $AZ --games 2000 --trades on"
  echo "ex_profile_az_off|$PY explain.py profile $AZ --games 2000 --trades off"
} | run 2
echo "$(date '+%F %T') run_profile_az.sh all done"
