# Sourced by every job script: loads modules + the course conda env and points the code at the shared data.
COURSE_DIR=/course/2026/fall/ds/677/ikoutis/$USER
export COURSE_DIR PROJECT_ROOT=$COURSE_DIR/lora_project HF_HOME=$COURSE_DIR/.hf_cache
module load CUDA/12.8.0 Miniforge3 2>/dev/null || module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
ENV_PREFIX=$COURSE_DIR/envs/ds677
conda activate "$ENV_PREFIX"
if [ "${CONDA_PREFIX:-}" != "$ENV_PREFIX" ]; then
  echo "Expected Conda environment $ENV_PREFIX, got ${CONDA_PREFIX:-none}" >&2
  exit 1
fi
python -c 'import sys; assert sys.version_info[:3] == (3, 11, 16), f"Expected Python 3.11.16, got {sys.version.split()[0]}"'

verify_gpu() {
  python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside this GPU job")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("The allocated GPU does not support the project's bfloat16 training")
print(f"CUDA ready: {torch.cuda.get_device_name(0)} (PyTorch CUDA {torch.version.cuda})")
PY
}

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  commit $(git rev-parse --short HEAD)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
