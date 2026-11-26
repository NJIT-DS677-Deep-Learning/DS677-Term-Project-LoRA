#!/bin/bash -l
# One-time data + model download. Run on the Wulver LOGIN node (needs internet), from the repo root:
#     bash experiments/wulver/download_data.sh
# Saves to /course/2026/fall/ds/677/ikoutis/$USER/lora_project (outside the git repo).
set -e
cd "$(git rev-parse --show-toplevel)"
source experiments/wulver/env.sh

python src/data/download_data.py --root "$PROJECT_ROOT"
du -sh "$PROJECT_ROOT"/data/* "$PROJECT_ROOT"/models/*
