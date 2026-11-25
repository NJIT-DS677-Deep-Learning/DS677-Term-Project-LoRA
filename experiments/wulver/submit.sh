#!/bin/bash
# Submit a batch of training runs, one SLURM job per run. Run on the Wulver login node from the repo root.
#     bash experiments/wulver/submit.sh clean            # 3 tasks x {full, lora} x 3 seeds          = 18 jobs
#     bash experiments/wulver/submit.sh poison           # 3 tasks x {full, lora} x 3 seeds x {0.1,0.2,0.3} = 54 jobs
#     bash experiments/wulver/submit.sh timing           # 1 SST-2 run per method (seed 42) to measure run time
#     TASKS="rte" SEEDS="42 43 44 45 46" bash experiments/wulver/submit.sh clean   # override lists
#     DRY=1 bash experiments/wulver/submit.sh poison     # print the commands without submitting
#     RANK_SWEEP=1 bash experiments/wulver/submit.sh     # rank/init sweep; existing modes stay unchanged otherwise
#     DRY=1 RANK_SWEEP=1 bash experiments/wulver/submit.sh
# Runs whose result JSON already exists are skipped, so it is safe to re-run after failures.
set -e

wall_time() {
  case "$1" in
    sst2) printf '%s' 01:00:00 ;;
    qnli) printf '%s' 03:00:00 ;;
    rte)  printf '%s' 00:30:00 ;;
    *) echo "unknown task: $1" >&2; return 1 ;;
  esac
}

if [ "${RANK_SWEEP:-0}" = "1" ]; then
  TASKS=${TASKS:-"sst2 qnli rte"}; SEEDS=${SEEDS:-"42 43 44"}
  RANKS=${RANKS:-"1 2 4 8 16 64"}; INITS=${INITS:-"default gaussian"}
  [ -n "$DRY" ] || mkdir -p /course/2026/fall/ds/677/ikoutis/$USER/lora_project/logs
  n=0
  for task in $TASKS; do for rank in $RANKS; do for init in $INITS; do for s in $SEEDS; do
    init_suffix=""; [ "$init" = default ] || init_suffix="_init${init}"
    out="experiments/results/raw/${task}_lora_r${rank}${init_suffix}_p0.0_s${s}.json"
    if [ -f "$out" ]; then echo "skip (done): $out"; continue; fi
    job="${task}_lora_r${rank}_${init}_s${s}"
    wall=$(wall_time "$task")
    if [ -n "$DRY" ]; then
      echo "sbatch --account=2026-fall-ds-677-ikoutis-$USER --time=$wall --job-name=$job experiments/wulver/run_one.sh --task $task --method lora --poison_rate 0.0 --seed $s --lora_r $rank --lora_alpha 8 --lora_init $init"
    else
      sbatch --account="2026-fall-ds-677-ikoutis-$USER" --time="$wall" --job-name="$job" \
        experiments/wulver/run_one.sh --task "$task" --method lora --poison_rate 0.0 \
        --seed "$s" --lora_r "$rank" --lora_alpha 8 --lora_init "$init"
    fi
    n=$((n+1))
  done; done; done; done
  echo "$n rank-sweep job(s) ${DRY:+would be }submitted. Watch with: squeue -u $USER"
  exit 0
fi

MODE=${1:?usage: submit.sh clean|poison|timing}
TASKS=${TASKS:-"sst2 qnli rte"}; METHODS=${METHODS:-"full lora"}; SEEDS=${SEEDS:-"42 43 44"}
case $MODE in
  clean)  RATES=${RATES:-"0.0"} ;;
  poison) RATES=${RATES:-"0.1 0.2 0.3"} ;;
  timing) TASKS=sst2; SEEDS=42; RATES=0.0 ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
[ -n "$DRY" ] || mkdir -p /course/2026/fall/ds/677/ikoutis/$USER/lora_project/logs
n=0
for task in $TASKS; do for m in $METHODS; do for p in $RATES; do for s in $SEEDS; do
  r=""; [ "$m" = lora ] && r="_r8"
  out="experiments/results/raw/${task}_${m}${r}_p${p}_s${s}.json"
  if [ -f "$out" ]; then echo "skip (done): $out"; continue; fi
  wall=$(wall_time "$task")
  cmd="sbatch --account=2026-fall-ds-677-ikoutis-$USER --time=$wall --job-name=${task}_${m}_p${p}_s${s} \
experiments/wulver/run_one.sh --task $task --method $m --poison_rate $p --seed $s"
  if [ -n "$DRY" ]; then echo "$cmd"; else eval "$cmd"; fi
  n=$((n+1))
done; done; done; done
echo "$n job(s) ${DRY:+would be }submitted. Watch with: squeue -u $USER"
