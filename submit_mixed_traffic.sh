#!/bin/bash
# Worker resources are supplied by run_mixed_traffic.sh (or diagnostic sbatch).
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Run inference only in an allocated Slurm job.' >&2; exit 1; }
SCRIPT_DIR="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)}}"
source "$SCRIPT_DIR/pipeline_config.sh"
load_modules
activate_venv
set_offline_env
cd "$PROJECT_ROOT"
if [[ "${MIXED_DIAGNOSTIC:-0}" == 1 ]]; then
  : "${MIXED_MANIFEST:?Set MIXED_MANIFEST for the pressure diagnostic.}"
  : "${MIXED_DIAGNOSTIC_OUTPUT:?Set a fresh MIXED_DIAGNOSTIC_OUTPUT directory.}"
  python -m inference_benchmark.diagnose_mixed_pressure --manifest "$MIXED_MANIFEST" \
    --model-name "$MODEL_PATH" --output-dir "$MIXED_DIAGNOSTIC_OUTPUT"
else
  : "${SLURM_ARRAY_TASK_ID:?The matrix worker requires a Slurm array task ID.}"
  : "${MIXED_CONDITIONS:?Set MIXED_CONDITIONS.}"
  python -m inference_benchmark.mixed_traffic_matrix run \
    --conditions "$MIXED_CONDITIONS" --index "$SLURM_ARRAY_TASK_ID"
fi
