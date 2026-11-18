#!/bin/bash -l
# TF-IDF + logistic regression baseline: 3 tasks x 3 seeds x 4 poison rates, CPU only.
#     sbatch --account=2026-fall-ds-677-ikoutis-$USER experiments/wulver/tfidf.sh
#SBATCH --job-name=tfidf
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/course/2026/fall/ds/677/ikoutis/%u/lora_project/logs/%x_%j.out
set -e
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}" && pwd
source experiments/wulver/env.sh
for task in sst2 qnli rte; do
  for p in 0.0 0.1 0.2 0.3; do
    for seed in 42 43 44; do
      python -u -m src.baselines.tfidf_lr --task $task --seed $seed --poison_rate $p
    done
  done
done
