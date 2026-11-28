#!/bin/bash -l
# Create the project's Conda environment on the Wulver login node.
set -euo pipefail

: "${USER:?Run this script as your Wulver user}"
COURSE_DIR=/course/2026/fall/ds/677/ikoutis/$USER
ENV_PREFIX=$COURSE_DIR/envs/ds677
REPO_ROOT=$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)
cd "$REPO_ROOT"

if [ -e "$ENV_PREFIX" ]; then
  echo "Environment path already exists: $ENV_PREFIX" >&2
  echo "Refusing to overwrite it; inspect it or choose another COURSE_DIR." >&2
  exit 1
fi

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
mkdir -p "$COURSE_DIR/envs"
conda create --yes --prefix "$ENV_PREFIX" python=3.11.16 pip
conda activate "$ENV_PREFIX"

python -c 'import sys; assert sys.version_info[:3] == (3, 11, 16), f"Expected Python 3.11.16, got {sys.version.split()[0]}"'
python -m pip install -r "$REPO_ROOT/requirements.txt"
python -m pip check

echo "Environment ready at $ENV_PREFIX"
echo "Resolved package versions saved to $COURSE_DIR/envs/ds677-requirements.lock.txt"
