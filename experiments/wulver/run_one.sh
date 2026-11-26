#!/bin/bash -l
# One training run on one GPU slice. Do not call directly; use submit.sh (it adds --account, --time, --job-name).
# Any arguments are passed to src/train.py, e.g.  sbatch ... run_one.sh --task sst2 --method lora --seed 42
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/course/2026/fall/ds/677/ikoutis/%u/lora_project/logs/%x_%j.out
set -e
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}" && pwd
source experiments/wulver/env.sh
verify_gpu
python -u -m src.train "$@"
