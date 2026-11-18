#!/bin/bash -l
# One-time data + model download. Run on the Wulver LOGIN node (needs internet), from the repo root:
#     bash experiments/wulver/download_data.sh
# Saves to /course/2026/fall/ds/677/ikoutis/$USER/lora_project (outside the git repo).
set -e
COURSE_DIR=/course/2026/fall/ds/677/ikoutis/$USER
export PROJECT_ROOT=$COURSE_DIR/lora_project
export HF_HOME=$COURSE_DIR/.hf_cache        # keep the Hugging Face cache out of the small home quota

module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $COURSE_DIR/envs/ds677

python src/data/download_data.py --root "$PROJECT_ROOT"
du -sh "$PROJECT_ROOT"/data/* "$PROJECT_ROOT"/models/*
