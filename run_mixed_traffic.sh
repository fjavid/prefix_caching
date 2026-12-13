#!/bin/bash
# Submit an already frozen matrix. Preparation is a separate CPU/login-node step.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "$SCRIPT_DIR/pipeline_config.sh"
: "${MIXED_CONDITIONS:?Set MIXED_CONDITIONS to the frozen conditions.json.}"
test -f "$VENV_DIR/bin/activate" || { echo "Python environment missing: $VENV_DIR" >&2; exit 1; }
test -d "$MODEL_PATH" || { echo "Staged model missing: $MODEL_PATH" >&2; exit 1; }
load_modules
activate_venv
MIXED_CONDITIONS="$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$MIXED_CONDITIONS")"
condition_count="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["conditions"]))' "$MIXED_CONDITIONS")"
MIXED_MAX_PARALLEL="${MIXED_MAX_PARALLEL:-$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("max_parallel", 8))' "$MIXED_CONDITIONS")}"
[[ "$MIXED_MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'MIXED_MAX_PARALLEL must be positive.' >&2; exit 1; }
(( condition_count > 0 ))
# One full condition per GPU. Limit concurrent tasks, never split a trace.
[[ "$SBATCH_GRES" =~ ^gpu(:[A-Za-z0-9_-]+)?:1$ ]] || { echo 'Request exactly one GPU per condition.' >&2; exit 1; }
MIXED_RUN_DIR="$(dirname -- "$MIXED_CONDITIONS")"
mkdir -p "$MIXED_RUN_DIR/logs"
python -c 'import json,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({"max_parallel":int(sys.argv[2])}) + "\n")' "$MIXED_RUN_DIR/launch.json" "$MIXED_MAX_PARALLEL"
export PIPELINE_DIR="$SCRIPT_DIR" PROJECT_ROOT VENV_DIR SCRATCH_ROOT MODEL_TAG MODEL_PATH MIXED_CONDITIONS
sbatch --parsable --account="$SLURM_ACCOUNT" --job-name=mixed-traffic \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --mem="$SBATCH_MEM" --time="$SBATCH_TIME" \
  --gres="$SBATCH_GRES" --array="0-$((condition_count - 1))%${MIXED_MAX_PARALLEL}" \
  --output="$MIXED_RUN_DIR/logs/%A_%a.out" --error="$MIXED_RUN_DIR/logs/%A_%a.err" \
  --export=ALL "$SCRIPT_DIR/submit_mixed_traffic.sh"
