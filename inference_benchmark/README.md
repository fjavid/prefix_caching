# inference_benchmark

This subdirectory contains the benchmark harness for step 3 of the project:
running inference with and without prefix caching on prompt pairs built from
the `prompt_mutation/` pipeline.

## Files

- `backend_base.py` — common backend interface and generation result schema
- `vllm_backend.py` — first working backend using offline vLLM
- `sglang_backend.py` — scaffold for a future SGLang backend
- `benchmark_config.py` — experiment configuration dataclasses
- `metrics_utils.py` — request-level metrics helpers
- `quality_metrics.py` — reference-based QA exact match, token F1, and empty-output checks
- `case_builder.py` — converts mutation JSONL records into benchmark cases:
  exact reuse, partial reuse, and unrelated controls
- `inference_runner.py` — executes benchmark cases through a backend
- `benchmark_prefix_cache.py` — top-level CLI to run the benchmark
- `cache_population.py` — complete-trial capacity admission and two-phase execution
- `benchmark_cache_population.py` — separate populate-then-query CLI and selection manifest

## Populate-then-query protocol

`python -m inference_benchmark.benchmark_cache_population --help` exposes the
new protocol. Each mutation record supplies one base and one followup. By
default all admitted bases run first, then all followups; cache-on resets occur
before each layout, after warmup. The isolated-pair CLI remains unchanged.

`--batch-all` (Slurm: `POPULATION_BATCH_ALL=1`) covers the entire selected
corpus in independent cache-fitting batches. Within each batch, all bases
precede all followups, with a cache reset before each batch. The first/smallest
budget fixes batch membership and boundaries across every layout and cache
mode; larger budgets verify them. One engine serves all batches/layouts at the
same budget and cache mode. `--max-records` caps the total source count.
Requests carry `batch_index` plus a global `event_index`. Summaries include
per-batch membership, bounds, evidence and timings; top-level admission is
the largest batch's bound. A source that cannot fit by itself aborts the run.

Pass all compared layouts and `--selection-file`. The first invocation admits a
common source set using the real allocated KV pool and a conservative bound on
both phases plus maximum generation. Start with the smallest budget. Subsequent
invocations reuse that manifest (`--require-selection` prevents accidental new
selection), verify capacity and keep tokenized inputs fixed. `--max-records`
caps sources only when creating a selection; it is not the pairwise `--max-cases`.

Results use `*.population.jsonl` and `*.population.summary.json`. Each request
records phase, event index, source ID, prompt-token hash, TTFT/wall time, token
counts, observed cached tokens, guaranteed prompt-prefix hits and QA. Summaries
record admission, actual capacity, requested memory settings, reset/retention
checks, trace/selection hashes and provenance. Missing capacity/hit telemetry
or an unexplained miss aborts the affected trial without a complete summary.
There are no warmed-unrelated negative controls in this protocol.

This requires streaming vLLM V1 on one GPU with dense full attention; the worker
capacity RPC must be validated on the actual installed GPU runtime. See
`RUNBOOK.md` for the Alliance pilot and 2/4/8-GiB sweep. The user-reported
single-batch Narval pilot passed; the batched path still needs its GPU check. Analyze with
`analysis.analyze_cache_population`, not the pairwise analyzer.

From the Narval login node, use `BENCHMARK_PROTOCOL=populate_then_query bash
run_pipeline.sh` after preparation. It submits `submit_cache_population.sh` as a
Slurm job after any requested mutation/layout stages. Results and stdout/stderr
are under the model's scratch directory. The worker requires a Slurm allocation
and activates the shared environment selected by `VENV_DIR`.

## Expected workflow

1. Generate mutated prompts with `prompt_mutation/build_mutation_dataset.py`
2. Apply one or more layout strategies to each mutation JSONL via
   `prompt_organization/apply_layouts.py`; this writes per-layout JSONLs
   like `rag_chunk_reorder_original.jsonl`, `rag_chunk_reorder_stable_first.jsonl`.
3. Invoke `benchmark_prefix_cache.py` ONCE per cache mode, passing it ALL the
   layout JSONLs at the same time. The script starts a single vLLM engine
   and sweeps every layout back-to-back on it, writing one output JSONL
   per layout. Doing this per layout (instead of per-engine) eliminates a
   ~0.5 ms per-case variance previously caused by spinning up a fresh engine
   between layouts.
4. Compare follow-up request wall-clock time and TTFT across:
   - exact reuse
   - partial reuse
   - unrelated control

## Example

On the cluster, go through `run_pipeline.sh` — it resolves the model registry and
passes `--max-model-len` plus the per-model SLURM resources. See `RUNBOOK.md`.

The direct form, for local debugging. Cache OFF, one engine sweeping `original`
and `stable_first`:

```bash
# Both must be set; neither has a default in this shell.
export PROJECT_ROOT=$HOME/work/prefix_caching
export MODEL_TAG=Llama-3.1-8B-Instruct

python -m inference_benchmark.benchmark_prefix_cache \
  --backend-name vllm \
  --model-name "$PROJECT_ROOT/models/$MODEL_TAG" \
  --max-model-len 2048 \
  --disable-prefix-caching \
  --layouts        original                                   stable_first \
  --mutation-jsonls outputs/prompt_organization/rag_chunk_reorder_original.jsonl \
                    outputs/prompt_organization/rag_chunk_reorder_stable_first.jsonl \
  --output-dir outputs/benchmark_results \
  --run-name-template 'rag_chunk_reorder_{layout}_cache_off'
```

Cache ON: identical command with `--enable-prefix-caching` and
`_cache_on` in the template. Each run produces one JSONL per layout.

`--max-model-len` is not optional for a model that declares a large context
window: Llama-3.1 declares 131072, and without the cap vLLM sizes the KV cache
for the full window and fails allocation on a 40 GB device. `pipeline_config.sh`
carries the right value per model as `MAX_MODEL_LEN`.

## Notes

- `--gpu-memory-utilization` (default `0.85`) sets the overall executor memory
  fraction used to infer KV capacity. `--kv-cache-memory-bytes` sets an explicit
  per-GPU KV pool instead and takes precedence; use `2147483648` for 2 GiB.
  Omit the byte limit for automatic sizing. Weights/runtime need additional
  memory. Both fields are recorded in the backend summary. The Alliance
  equivalents are `GPU_MEMORY_UTILIZATION` and `KV_CACHE_MEMORY_BYTES`.
- Two key timing fields per request:
  - `ttft_seconds` — time-to-first-token (prefill-dominated; this is the
    metric prefix caching most directly affects).
  - `wall_clock_seconds` — end-to-end request time (prefill + decode). This
    is what we previously called `latency_seconds`. Renamed to avoid the
    common conflation of "latency" with TTFT in serving literature.
- The vLLM backend supports two modes:
  - `--use-async-ttft` (default): `AsyncLLMEngine` with streaming; measures
    both `ttft_seconds` and `wall_clock_seconds`.
  - `--no-async-ttft`: blocking offline `LLM.generate` path; `ttft_seconds`
    is `None`, `wall_clock_seconds` is still recorded.
- The runner does `warmup_iters` warmup requests ONCE per engine (default 2)
  and checks the prefix-cache reset before every measured `(base, followup)`
  pair when caching is enabled. A failed or unsupported reset stops the run
  before that pair; the backend is stopped on exit. Cache-off runs need no
  reset. `--no-reset-cache-between-cases` explicitly disables isolation.
- Each result records `cache_reset_succeeded`: `true` after a successful reset,
  or `null` when caching or reset is disabled. For older vLLM APIs that return
  no value, normal completion counts as success; an explicit `False` or an
  exception counts as failure. This field reports the API outcome, not measured
  cache-hit telemetry.
- `--max-cases` caps the total number of pairs per layout and cache mode.
  Capped runs sample deterministically within each available relation and
  interleave the relations. With enough records, `--max-cases 50` selects
  17 exact, 17 partial, and 16 unrelated cases. Identical input record IDs/order
  select identical cases across layouts and cache modes. A cap too small to
  include every available relation is rejected. For capped sharded runs, each
  relation is sharded before sampling. Uncapped runs retain their existing case
  order and shard boundaries. The log and `.summary.json` expose relation counts
  as `num_cases_by_relation`.
- `sglang_backend.py` is scaffolded but not implemented yet.

## Answer quality

Each measured pair includes `answer_quality.base` and `answer_quality.followup`:
`reference_available`, `empty_output`, `exact_match`, and `token_f1`. Scoring runs
after generation and is excluded from request TTFT and wall-clock metrics.

QA scoring uses the complete generated answer, SQuAD-style normalization
(lowercase, remove ASCII punctuation and articles, collapse whitespace), and
the best score across reference aliases. A longer sentence containing a correct
short answer can receive partial F1 but not exact match. Both scores are in
`[0, 1]`; they are lexical checks, not a semantic-equivalence judge.

Only RAG cases with per-request `base_reference_answers` or
`followup_reference_answers` are scored. Missing references produce `null`,
not zero. Empty output with an available reference scores zero. Unrelated
followups use their own source record's answers. Meaning-changing followups
currently have no verified new reference and remain unscored. Legacy records
with only the ambiguous `reference_answers` field are also unscored; regenerate
prepared data, mutations, and layouts to obtain complete coverage.

The benchmark summary also records `measurement_wall_clock_seconds` for the
whole measured loop, including cache resets, overlap calculation, and scoring.
This is the timing to use for pilot allocation estimates. Engine startup,
warmup, and output writing are excluded.

## Provenance and repeated runs

Each `.summary.json` includes the dataset configuration and `provenance`,
captured once per engine invocation before measurement. It records hashes of
the input layout JSONLs and current Python/shell/requirements files (including
untracked source), Git revision and dirty status, Python/package versions,
local model/tokenizer metadata hashes and recorded Hugging Face revision when
available, GPU inventory, SLURM/visibility fields, and actual layout order.
Unavailable metadata is `null`; no metadata collection downloads anything or
hashes model weights. A dirty source hash identifies bytes but does not archive
them, so retain the checkout or commit used for a reported run.

`--order-seed N` shuffles measured layout and case order while keeping selected
cases, unrelated pairings, and warmup prompts fixed. Use the same seed for both
cache modes in one repeat. Omitting it preserves existing ordering. Different
seeds vary order but do not guarantee different layout permutations.

On Alliance, `ORDER_SEED` supplies that flag and `RUN_ID` adds a subdirectory to
benchmark/analysis outputs. Reuse the same input layouts across repeats and
alternate `CACHE_MODES="off on"` / `"on off"`. `RUNBOOK.md` contains the repeat
submission loop. Analyze repeats separately; the current CIs resample cases,
not independent runs.

## CPU regression checks

```bash
.venv/bin/python -B -m unittest discover -s tests -v
```

These targeted checks cover case selection, reset handling, QA reference
assignment and scoring, both new layouts, pilot diagnostics, and a four-layout,
two-cache-mode sweep through analysis with a simulated backend. They do not
start vLLM or establish GPU timing.
