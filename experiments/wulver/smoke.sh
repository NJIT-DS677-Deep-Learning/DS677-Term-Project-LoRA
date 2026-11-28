#!/bin/bash -l
# Quick end-to-end check (~5 min): LoRA and full FT on a small slice of RTE and SST-2.
#     sbatch --account=2026-fall-ds-677-ikoutis-$USER experiments/wulver/smoke.sh
#SBATCH --job-name=smoke
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/course/2026/fall/ds/677/ikoutis/%u/lora_project/logs/%x_%j.out
set -e
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}" && pwd
source experiments/wulver/env.sh
verify_gpu
for m in lora full; do
  python -u -m src.train --task rte  --method $m --epochs 1 --max_train_samples 512 --max_eval_samples 128 --tag smoke
  python -u -m src.train --task sst2 --method $m --epochs 1 --max_train_samples 512 --poison_rate 0.2 --tag smoke
done
ls -l experiments/results/raw/*smoke*.json
