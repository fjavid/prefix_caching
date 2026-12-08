#!/bin/bash
# Master orchestrator: submits the full prefix-caching pipeline as one
# afterok-chained SLURM job sequence per mutation type.
#
# Defaults (from pipeline_config.sh):
#   WORKLOAD          = rag
#   SEMANTIC_CLASS    = meaning_preserving
#   GENERATION_CLASS  = algorithmic
#   MUTATION_TYPE     = chunk_reorder      # single-mutation mode
#   STRATEGIES        = "original stable_first"
#   CACHE_MODES       = "off on"
#
# Multi-mutation mode: set MUTATION_TYPES to a space-separated list. Each
# mutation type gets its own independent SLURM chain (build_mutation ->
# apply_layouts -> benchmark -> analyze). Chains run in parallel from the
# scheduler's perspective; the per-mutation outputs never overwrite each
# other because all derived paths embed the TAG = ${WORKLOAD}_${MUTATION_TYPE}.
#
# All knobs are overridable by exporting env vars before invocation.
# Stages can be individually skipped via SKIP_MUTATION / SKIP_LAYOUTS /
# SKIP_BENCHMARK / SKIP_ANALYSIS (set to 1 to skip).
#
# Prerequisite (run once on the LOGIN NODE before any sbatch job):
#   bash prep_login.sh        # builds .venv, downloads models, runs prepare_data.sh
#   # or, to refresh just the data:
#   bash prepare_data.sh
#
# Examples:
#   ./run_pipeline.sh                                                  # full pipeline, single mutation
#   MUTATION_TYPE=typo ./run_pipeline.sh                               # different single mutation
#   MUTATION_TYPES="chunk_reorder typo formatting" ./run_pipeline.sh   # three parallel chains
#   SKIP_MUTATION=1 ./run_pipeline.sh                                  # reuse existing mutation jsonl
#   SKIP_MUTATION=1 SKIP_LAYOUTS=1 ./run_pipeline.sh                   # only benchmark + analyze
#   STRATEGIES="original stable_first" ./run_pipeline.sh               # subset of strategies
#
# Final-study command (after prep_login.sh + prepare_data.sh have been run on
# the login node with MAX_SAMPLES=1000 in the data prep step):
#   MUTATION_TYPES="chunk_reorder typo formatting synonym_substitution" \
#     ./run_pipeline.sh
# This submits 4 independent SLURM chains (one per mutation type), each with
# a build_mutation -> apply_layouts -> benchmark -> analyze sequence. The
# headline metric is ttft_gain_seconds (set in submit_analysis.sh).
#
# After submission, monitor with:  squeue -u $USER
# Each stage's logs land in $SLURM_LOG_DIR under the model's scratch directory.
# BENCHMARK_PROTOCOL=populate_then_query selects the two-phase benchmark and
# its analysis in one Slurm job. Population defaults are a four-source/2-GiB
# pilot; set STRATEGIES=original for a single-layout pilot.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# Pinned so child sbatch scripts can locate pipeline_config.sh regardless of submit CWD
# or SLURM script-spooling.
export PIPELINE_DIR="$SCRIPT_DIR"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/pipeline_config.sh"

SKIP_MUTATION="${SKIP_MUTATION:-0}"
SKIP_LAYOUTS="${SKIP_LAYOUTS:-0}"
SKIP_BENCHMARK="${SKIP_BENCHMARK:-0}"
SKIP_ANALYSIS="${SKIP_ANALYSIS:-0}"

case "$BENCHMARK_PROTOCOL" in
  pairwise|populate_then_query) ;;
  *) echo "ERROR: invalid BENCHMARK_PROTOCOL='$BENCHMARK_PROTOCOL'." >&2; exit 1 ;;
esac
if [[ "$BENCHMARK_PROTOCOL" == populate_then_query && "$SKIP_BENCHMARK" -eq 1 && "$SKIP_ANALYSIS" -eq 0 ]]; then
  echo 'ERROR: Population analysis runs with its benchmark. For analysis only, use analysis.analyze_cache_population.' >&2
  exit 1
fi
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
  echo "ERROR: environment missing at $VENV_DIR. Run bash prep_login.sh on the login node, or export VENV_DIR." >&2
  exit 1
fi
# Slurm opens log files before executing the job; create the directory here.
mkdir -p "$SLURM_LOG_DIR"

# Resolve the mutation list. MUTATION_TYPES (plural) takes precedence when set;
# otherwise fall back to the scalar MUTATION_TYPE for backward compatibility.
MUTATION_LIST="${MUTATION_TYPES:-$MUTATION_TYPE}"

echo "Pipeline configuration:"
echo "  PROJECT_ROOT      = $PROJECT_ROOT"
echo "  SCRATCH_ROOT      = $SCRATCH_ROOT"
echo "  VENV_DIR          = $VENV_DIR"
echo "  SLURM_LOG_DIR     = $SLURM_LOG_DIR"
echo "  BENCHMARK_PROTOCOL = $BENCHMARK_PROTOCOL"
echo "  MODEL_TAG         = $MODEL_TAG"
echo "  MODEL_PATH        = $MODEL_PATH"
echo "  artifact root     = $MODEL_SCRATCH_ROOT"
echo "  MAX_MODEL_LEN     = $MAX_MODEL_LEN"
echo "  benchmark sbatch  = --mem=$SBATCH_MEM --time=$SBATCH_TIME --gres=$SBATCH_GRES"
echo "  WORKLOAD          = $WORKLOAD"
echo "  SEMANTIC_CLASS    = $SEMANTIC_CLASS"
echo "  GENERATION_CLASS  = $GENERATION_CLASS"
echo "  MUTATION_LIST     = $MUTATION_LIST"
echo "  STRATEGIES        = $STRATEGIES"
echo "  CACHE_MODES       = $CACHE_MODES"
echo "  RUN_ID            = $RUN_ID"
echo "  ORDER_SEED        = $ORDER_SEED"
echo "  GPU_MEMORY_UTILIZATION = $GPU_MEMORY_UTILIZATION"
echo "  KV_CACHE_MEMORY_BYTES  = $KV_CACHE_MEMORY_BYTES"
echo "  SKIP_MUTATION=$SKIP_MUTATION  SKIP_LAYOUTS=$SKIP_LAYOUTS"
echo "  SKIP_BENCHMARK=$SKIP_BENCHMARK  SKIP_ANALYSIS=$SKIP_ANALYSIS"
echo ""

# Build a --export=ALL,KEY=VAL,... string that pins all our pipeline knobs into the child job env.
# Captures the CURRENT shell value of MUTATION_TYPE, so call this AFTER setting MUTATION_TYPE per iteration.
build_export_arg() {
  # MODEL_TAG must be pinned: child jobs re-source pipeline_config.sh, and
  # without it they would fall back to the default tag and write their
  # artifacts into the wrong model's namespace.
  local vars=(PIPELINE_DIR PROJECT_ROOT VENV_DIR SCRATCH_ROOT MODEL_TAG MODEL_PATH
              WORKLOAD SEMANTIC_CLASS GENERATION_CLASS MUTATION_TYPE
              STRATEGIES CACHE_MODES USE_ASYNC_TTFT VLLM_LOGGING_LEVEL
              RESET_CACHE_BETWEEN_CASES MAX_CASES RUN_ID ORDER_SEED
              GPU_MEMORY_UTILIZATION KV_CACHE_MEMORY_BYTES BENCHMARK_PROTOCOL
              POPULATION_KV_BUDGETS POPULATION_MAX_RECORDS POPULATION_MAX_NEW_TOKENS POPULATION_BATCH_ALL
              POPULATION_SELECTION_FILE POPULATION_DIR SKIP_ANALYSIS)
  local pairs=()
  for v in "${vars[@]}"; do
    # Only export if defined (so unset vars stay unset rather than become "").
    if [[ -n "${!v+x}" ]]; then
      pairs+=("$v=${!v}")
    fi
  done
  local IFS=,
  echo "ALL,${pairs[*]}"
}

submit_with_dep() {
  # Submits an sbatch script with optional dependency, prints jobid only.
  # Usage: submit_with_dep <dep_arg_or_empty> <export_arg> <script_path> [extra sbatch args...]
  #
  # The trailing extra args are sbatch COMMAND-LINE options, used to carry
  # per-model resource requests from the registry. #SBATCH directives inside a
  # submit script are static comments that cannot read MODEL_TAG, and
  # command-line options take precedence over them, so this is the only way to
  # scale resources with the selected model.
  local dep="$1"; shift
  local export_arg="$1"; shift
  local script="$1"; shift
  local extra=("$@")
  local jid
  # `"${extra[@]}"` on an EMPTY array is an unbound-variable error under `set -u`
  # in bash < 4.4 (macOS ships 3.2). Three of the four stages pass no extra args,
  # so the ${a[@]+...} guard is required, not cosmetic.
  if [[ -n "$dep" ]]; then
    jid=$(sbatch --parsable "$dep" ${extra[@]+"${extra[@]}"} \
            --account="$SLURM_ACCOUNT" --chdir="$PROJECT_ROOT" \
            --output="$SLURM_LOG_DIR/%x-%j.out" --error="$SLURM_LOG_DIR/%x-%j.err" \
            --export="$export_arg" "$script" | cut -d';' -f1)
  else
    jid=$(sbatch --parsable ${extra[@]+"${extra[@]}"} \
            --account="$SLURM_ACCOUNT" --chdir="$PROJECT_ROOT" \
            --output="$SLURM_LOG_DIR/%x-%j.out" --error="$SLURM_LOG_DIR/%x-%j.err" \
            --export="$export_arg" "$script" | cut -d';' -f1)
  fi
  echo "$jid"
}

# Resource overrides for the GPU benchmark stage only. The other three stages
# are CPU-only and their static directives are model-independent.
benchmark_sbatch_args() {
  printf '%s\n' "--mem=$SBATCH_MEM" "--time=$SBATCH_TIME" "--gres=$SBATCH_GRES"
}

submit_chain() {
  # Submits the build_mutation -> apply_layouts -> benchmark -> analyze
  # chain for the currently-configured MUTATION_TYPE. Each chain is
  # independent across mutation types because every output path embeds
  # ${TAG}.
  local export_arg="$1"
  local dep=""

  if [[ "$SKIP_MUTATION" -eq 0 ]]; then
    local jid
    jid=$(submit_with_dep "$dep" "$export_arg" "$SCRIPT_DIR/submit_build_mutation.sh")
    echo "  build_mutation:   $jid"
    dep="--dependency=afterok:$jid"
  fi

  if [[ "$SKIP_LAYOUTS" -eq 0 ]]; then
    local jid
    jid=$(submit_with_dep "$dep" "$export_arg" "$SCRIPT_DIR/submit_apply_layouts.sh")
    echo "  apply_layouts:    $jid"
    dep="--dependency=afterok:$jid"
  fi

  if [[ "$SKIP_BENCHMARK" -eq 0 ]]; then
    local jid
    local bench_args=()
    local bench_script="$SCRIPT_DIR/submit_interface_benchmark.sh"
    if [[ "$BENCHMARK_PROTOCOL" == populate_then_query ]]; then
      bench_script="$SCRIPT_DIR/submit_cache_population.sh"
    fi
    while IFS= read -r arg; do bench_args+=("$arg"); done < <(benchmark_sbatch_args)
    jid=$(submit_with_dep "$dep" "$export_arg" \
            "$bench_script" "${bench_args[@]}")
    echo "  benchmark:        $jid  (${bench_args[*]})"
    dep="--dependency=afterok:$jid"
  fi

  if [[ "$SKIP_ANALYSIS" -eq 0 && "$BENCHMARK_PROTOCOL" == pairwise ]]; then
    local jid
    jid=$(submit_with_dep "$dep" "$export_arg" "$SCRIPT_DIR/submit_analysis.sh")
    echo "  analysis:         $jid"
  fi
}

# One independent chain per mutation type. Derived paths (TAG, MUTATION_DIR,
# etc.) are recomputed from pipeline_config.sh for each iteration so the
# export args carry the per-mutation values into the child jobs.
for mut in $MUTATION_LIST; do
  export MUTATION_TYPE="$mut"
  # Recompute derived paths for the new MUTATION_TYPE.
  source "$SCRIPT_DIR/pipeline_config.sh"
  export_arg="$(build_export_arg)"
  echo "=== Submitting chain for MUTATION_TYPE=$mut (TAG=$TAG) ==="
  submit_chain "$export_arg"
done

echo ""
echo "All jobs submitted. Monitor with: squeue -u \$USER"
echo "Per-mutation outputs land in:"
for mut in $MUTATION_LIST; do
  tag="${WORKLOAD}_${mut}"
  echo "  [$mut]"
  echo "    mutations  : $MUTATION_ROOT/$WORKLOAD/$SEMANTIC_CLASS/$GENERATION_CLASS/$mut/"
  echo "    layouts    : $LAYOUT_DIR/${tag}_<strategy>.jsonl"
  if [[ "$BENCHMARK_PROTOCOL" == populate_then_query ]]; then
    echo "    population : ${POPULATION_DIR:-$BENCH_DIR/population/$tag}/ (traces, summaries, selection, analysis.json)"
  else
    echo "    benchmarks : $BENCH_DIR/${tag}_<strategy>_cache_<mode>.jsonl"
    echo "    analysis   : $ANALYSIS_DIR/${tag}.{flat,merged}.csv  and  plots_${tag}/"
  fi
done
echo "Slurm stdout/stderr: $SLURM_LOG_DIR/"
