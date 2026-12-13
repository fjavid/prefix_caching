#!/bin/bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}" ]] || {
  echo 'Run inference only in an allocated Slurm GPU job.' >&2; exit 1;
}
SCRIPT_DIR="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)}}"
export MODEL_TAG="${MODEL_TAG:-Llama-3.1-8B-Instruct}"
source "$SCRIPT_DIR/pipeline_config.sh"
load_modules
activate_venv
set_offline_env
cd "$PROJECT_ROOT"
: "${SLURM_ARRAY_TASK_ID:?The locality worker requires a Slurm array task ID.}"
: "${LOCALITY_CONDITIONS:?Set LOCALITY_CONDITIONS.}"
# Model path and all study factors come from the frozen matrix.
python -m inference_benchmark.locality_matrix run \
  --conditions "$LOCALITY_CONDITIONS" --index "$SLURM_ARRAY_TASK_ID"
