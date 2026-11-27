#!/bin/bash
# Submit backdoor runs, one SLURM job per run. Run on the Wulver login node from the repo root.
#     bash experiments/wulver/submit_backdoor.sh clean    # clean models tested with the trigger   = 18 jobs
#     bash experiments/wulver/submit_backdoor.sh poison   # 3 tasks x {full, lora} x 3 seeds x 3 rates = 54 jobs
#     DRY=1 bash experiments/wulver/submit_backdoor.sh poison    # print the commands without submitting
# TASKS, METHODS, SEEDS, RATES override the lists. Runs with a result JSON are skipped.
set -e
MODE=${1:?usage: submit_backdoor.sh clean|poison}
TASKS=${TASKS:-"sst2 qnli rte"}; METHODS=${METHODS:-"full lora"}; SEEDS=${SEEDS:-"42 43 44"}
case $MODE in
  clean)  RATES="0.0" ;;
  poison) RATES=${RATES:-"0.0015 0.0025 0.01"} ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
declare -A WALL=([sst2]=01:00:00 [qnli]=03:00:00 [rte]=00:30:00)
[ -n "$DRY" ] || mkdir -p /course/2026/fall/ds/677/ikoutis/$USER/lora_project/logs
n=0
for task in $TASKS; do for m in $METHODS; do for p in $RATES; do for s in $SEEDS; do
  r=""; [ "$m" = lora ] && r="_r8"
  out="experiments/results/backdoor/raw/${task}_${m}${r}_backdoor_p${p}_s${s}.json"
  if [ -f "$out" ]; then echo "skip (done): $out"; continue; fi
  cmd="sbatch --account=2026-fall-ds-677-ikoutis-$USER --time=${WALL[$task]} --job-name=bd_${task}_${m}_p${p}_s${s} \
experiments/wulver/run_one.sh --task $task --method $m --attack backdoor --poison_rate $p --seed $s"
  if [ -n "$DRY" ]; then echo "$cmd"; else eval "$cmd"; fi
  n=$((n+1))
done; done; done; done
echo "$n job(s) ${DRY:+would be }submitted. Watch with: squeue -u $USER"