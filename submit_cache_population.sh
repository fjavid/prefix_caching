#!/bin/bash
#SBATCH --account=def-mmehride
#SBATCH --job-name=cache_population
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
# Submit through BENCHMARK_PROTOCOL=populate_then_query bash run_pipeline.sh.
# The launcher sets model/GPU resources and puts stdout/stderr on scratch.
# This uses existing layout files; it never regenerates mutations or layouts.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'ERROR: This is a Slurm worker. Use BENCHMARK_PROTOCOL=populate_then_query bash run_pipeline.sh from the login node.' >&2
  exit 1
fi
SCRIPT_DIR="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)}}"
source "$SCRIPT_DIR/pipeline_config.sh"
load_modules
activate_venv
set_offline_env
cd "$PROJECT_ROOT"

: "${POPULATION_DIR:=$BENCH_DIR/population/$TAG}"
: "${POPULATION_SELECTION_FILE:=$POPULATION_DIR/selection.json}"
echo "Population run: cluster=${SLURM_CLUSTER_NAME:-unknown} host=${HOSTNAME:-unknown} job=$SLURM_JOB_ID"
echo "  environment=$VENV_DIR model=$MODEL_PATH"
echo "  budgets=$POPULATION_KV_BUDGETS sources=${POPULATION_MAX_RECORDS:-uncapped}"
echo "  batch_all=$POPULATION_BATCH_ALL"
echo "  inputs=$LAYOUT_DIR results=$POPULATION_DIR"

strategies=()
inputs=()
for strategy in $STRATEGIES; do
  strategies+=("$strategy")
  path="$(layout_jsonl_path "$strategy")"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing layout input: $path" >&2
    exit 1
  fi
  inputs+=("$path")
done

# First budget establishes the common admitted set. Later runs only verify it.
# Automatic sizing is a separate single-budget experiment.
previous=0
for budget in $POPULATION_KV_BUDGETS; do
  if [[ "$budget" == auto && "$POPULATION_KV_BUDGETS" == auto ]]; then
    continue
  fi
  if [[ ! "$budget" =~ ^[0-9]+$ ]] || (( budget <= previous )); then
    echo 'ERROR: POPULATION_KV_BUDGETS must be increasing integer bytes, or just auto.' >&2
    exit 1
  fi
  previous="$budget"
done
for mode in $CACHE_MODES; do
  if [[ "$mode" != on && "$mode" != off ]]; then
    echo "ERROR: invalid cache mode: $mode" >&2
    exit 1
  fi
done

mkdir -p "$POPULATION_DIR"
batch_args=()
case "$POPULATION_BATCH_ALL" in
  0) ;;
  1) batch_args=(--batch-all) ;;
  *) echo 'ERROR: POPULATION_BATCH_ALL must be 0 or 1.' >&2; exit 1 ;;
esac
results=()
require_selection=()
for budget in $POPULATION_KV_BUDGETS; do
  kv_args=()
  if [[ "$budget" != auto ]]; then kv_args=(--kv-cache-memory-bytes "$budget"); fi
  limit_args=()
  if [[ -n "$POPULATION_MAX_RECORDS" ]]; then limit_args=(--max-records "$POPULATION_MAX_RECORDS"); fi
  for mode in $CACHE_MODES; do
    run_name="${TAG}_{layout}_bytes_${budget}_cache_${mode}"
    python -m inference_benchmark.benchmark_cache_population \
      --model-name "$MODEL_PATH" --max-model-len "$MAX_MODEL_LEN" \
      --max-new-tokens "$POPULATION_MAX_NEW_TOKENS" \
      --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
      ${kv_args[@]+"${kv_args[@]}"} ${limit_args[@]+"${limit_args[@]}"} \
      ${batch_args[@]+"${batch_args[@]}"} \
      ${require_selection[@]+"${require_selection[@]}"} \
      --cache-mode "$mode" --order-seed "${ORDER_SEED:-0}" \
      --layouts "${strategies[@]}" --mutation-jsonls "${inputs[@]}" \
      --selection-file "$POPULATION_SELECTION_FILE" \
      --output-dir "$POPULATION_DIR" --run-name-template "$run_name"
    require_selection=(--require-selection)
    for strategy in "${strategies[@]}"; do
      results+=("$POPULATION_DIR/${TAG}_${strategy}_bytes_${budget}_cache_${mode}.population.jsonl")
    done
  done
done
if [[ "${SKIP_ANALYSIS:-0}" -eq 0 ]]; then
  python -m analysis.analyze_cache_population "${results[@]}" --output "$POPULATION_DIR/analysis.json"
fi
