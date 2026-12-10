#!/bin/bash
# Publishes the weights to the Hugging Face model repo (README, "Weights"): for every run in runs/, its kept
# checkpoints, config.json, metrics.jsonl and code*.diff (no league pool, resume.pt or recorded games), one commit
# per run, the final models' runs first. This folder's README.md is the model card.
# Re-run to resume an interrupted upload or to add a run: unchanged files are skipped.
# Needs the `hf` CLI (huggingface_hub >= 1.0), logged in with write access (`hf auth login`).
#
#   bash results/hf/upload.sh                    # every run except those still training (EXCLUDE)
#   EXCLUDE= bash results/hf/upload.sh az_big_s1 # only the named runs, e.g. once az_big_s1 has finished
cd "$(dirname "$0")/../.." || exit 1
HF=${HF:-hf}
REPO=${REPO:-s1nbo/fastcatan-agents}
RUNS=${RUNS:-runs}
EXCLUDE=${EXCLUDE-az_big_s1}  # runs still training

$HF repos create $REPO --type model --public --exist-ok > /dev/null || exit 1
$HF upload $REPO results/hf/README.md README.md --commit-message "Model card" || exit 1
if [ $# -gt 0 ]; then names="$*"; else
  names="ppo_big_s1 dqn_long_s1 az_long2_s1 $(ls $RUNS | grep -vxE 'ppo_big_s1|dqn_long_s1|az_long2_s1')"
fi
for r in $names; do
  [ -d $RUNS/$r ] && ls $RUNS/$r/ckpt_*.pt > /dev/null 2>&1 || continue
  case " $EXCLUDE " in *" $r "*) echo "skip $r (EXCLUDE)"; continue ;; esac
  n=$(ls $RUNS/$r/ckpt_*.pt | wc -l | tr -d ' ')
  echo "$(date '+%F %T') $r: $n checkpoints"
  $HF upload $REPO $RUNS/$r $r --include "ckpt_*.pt" --include "config.json" --include "metrics.jsonl" \
    --include "code*.diff" --commit-message "$r: $n checkpoints, config, training log" || { echo "FAILED $r"; exit 1; }
done
echo "$(date '+%F %T') done: https://huggingface.co/$REPO"
