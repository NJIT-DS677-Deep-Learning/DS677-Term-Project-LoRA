# Sourced by every job script: loads modules + the course conda env and points the code at the shared data.
COURSE_DIR=/course/2026/fall/ds/677/ikoutis/$USER
export COURSE_DIR PROJECT_ROOT=$COURSE_DIR/lora_project HF_HOME=$COURSE_DIR/.hf_cache
module load CUDA Miniforge3 2>/dev/null || module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$COURSE_DIR/envs/ds677"
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  commit $(git rev-parse --short HEAD)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
