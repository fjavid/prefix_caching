#!/bin/bash
# Submit a frozen full (192) or pilot (16) matrix; never prepare inputs here.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
export MODEL_TAG="${MODEL_TAG:-Llama-3.1-8B-Instruct}"
export SBATCH_TIME="${SBATCH_TIME:-00:30:00}"
source "$SCRIPT_DIR/pipeline_config.sh"
: "${LOCALITY_CONDITIONS:?Set LOCALITY_CONDITIONS to the frozen conditions.json.}"
test -f "$VENV_DIR/bin/activate" || { echo "Python environment missing: $VENV_DIR" >&2; exit 1; }
load_modules
activate_venv
LOCALITY_CONDITIONS="$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$LOCALITY_CONDITIONS")"
condition_count="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["conditions"]))' "$LOCALITY_CONDITIONS")"
LOCALITY_MAX_PARALLEL="${LOCALITY_MAX_PARALLEL:-$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_parallel"])' "$LOCALITY_CONDITIONS")}"
[[ "$LOCALITY_MAX_PARALLEL" =~ ^[1-8]$ ]] || { echo 'LOCALITY_MAX_PARALLEL must be 1 through 8.' >&2; exit 1; }
(( condition_count == 192 || condition_count == 16 ))
[[ "$SBATCH_GRES" =~ ^gpu(:[A-Za-z0-9_-]+)?:1$ ]] || { echo 'Request exactly one GPU per condition.' >&2; exit 1; }
LOCALITY_RUN_DIR="$(dirname -- "$LOCALITY_CONDITIONS")"
mkdir -p "$LOCALITY_RUN_DIR/logs"
python -c 'import json,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({"max_parallel":int(sys.argv[2])}) + "\n")' "$LOCALITY_RUN_DIR/launch.json" "$LOCALITY_MAX_PARALLEL"
export PIPELINE_DIR="$SCRIPT_DIR" PROJECT_ROOT VENV_DIR SCRATCH_ROOT MODEL_TAG LOCALITY_CONDITIONS
sbatch --parsable --account="$SLURM_ACCOUNT" --job-name=locality \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --mem="$SBATCH_MEM" --time="$SBATCH_TIME" \
  --gres="$SBATCH_GRES" --array="0-$((condition_count - 1))%${LOCALITY_MAX_PARALLEL}" \
  --output="$LOCALITY_RUN_DIR/logs/%A_%a.out" --error="$LOCALITY_RUN_DIR/logs/%A_%a.err" \
  --export=ALL "$SCRIPT_DIR/submit_locality.sh"
