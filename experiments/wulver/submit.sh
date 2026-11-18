#!/bin/bash
# Submit a batch of training runs, one SLURM job per run. Run on the Wulver login node from the repo root.
#     bash experiments/wulver/submit.sh clean            # 3 tasks x {full, lora} x 3 seeds          = 18 jobs
#     bash experiments/wulver/submit.sh poison           # 3 tasks x {full, lora} x 3 seeds x {0.1,0.2,0.3} = 54 jobs
#     bash experiments/wulver/submit.sh timing           # 1 SST-2 run per method (seed 42) to measure run time
#     TASKS="rte" SEEDS="42 43 44 45 46" bash experiments/wulver/submit.sh clean   # override lists
#     DRY=1 bash experiments/wulver/submit.sh poison     # print the commands without submitting
# Runs whose result JSON already exists are skipped, so it is safe to re-run after failures.
set -e
MODE=${1:?usage: submit.sh clean|poison|timing}
TASKS=${TASKS:-"sst2 qnli rte"}; METHODS=${METHODS:-"full lora"}; SEEDS=${SEEDS:-"42 43 44"}
case $MODE in
  clean)  RATES=${RATES:-"0.0"} ;;
  poison) RATES=${RATES:-"0.1 0.2 0.3"} ;;
  timing) TASKS=sst2; SEEDS=42; RATES=0.0 ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
declare -A WALL=([sst2]=01:00:00 [qnli]=03:00:00 [rte]=00:30:00)   # timing run (A100): SST-2 full 7.1 min, LoRA 3.4 min
[ -n "$DRY" ] || mkdir -p /course/2026/fall/ds/677/ikoutis/$USER/lora_project/logs
n=0
for task in $TASKS; do for m in $METHODS; do for p in $RATES; do for s in $SEEDS; do
  r=""; [ "$m" = lora ] && r="_r8"
  out="experiments/results/raw/${task}_${m}${r}_p${p}_s${s}.json"
  if [ -f "$out" ]; then echo "skip (done): $out"; continue; fi
  cmd="sbatch --account=2026-fall-ds-677-ikoutis-$USER --time=${WALL[$task]} --job-name=${task}_${m}_p${p}_s${s} \
experiments/wulver/run_one.sh --task $task --method $m --poison_rate $p --seed $s"
  if [ -n "$DRY" ]; then echo "$cmd"; else eval "$cmd"; fi
  n=$((n+1))
done; done; done; done
echo "$n job(s) ${DRY:+would be }submitted. Watch with: squeue -u $USER"
