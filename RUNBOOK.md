# Runbook

Operational procedure for running this pipeline on Alliance Canada clusters.

For what each stage does, see `README.md` and the per-module READMEs. This file
covers order of operations, node placement, and per-model settings.

Alliance Canada remains an execution target. Google Cloud with one A100 is an
option for runs that fit, but the VM is currently unavailable and the portable
launcher is deferred. The commands below use Alliance's existing SLURM path.
The 8B mixed-traffic pilot passed on Narval; full-run results remain pending.

## Execution model

The pipeline is designed for a SLURM cluster with the following constraint:
**login nodes have network access; compute nodes do not.** Everything requiring
a download — Python wheels, model weights, Hugging Face datasets — must happen
on a login node in advance. `set_offline_env` in `pipeline_config.sh` sets
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_DATASETS_OFFLINE=1` for
every batch job, so a missing asset fails at job start rather than downloading.

Path layout:

| Root | Variable | Contents |
|---|---|---|
| directory containing `pipeline_config.sh` | `PROJECT_ROOT` | repo, `models/<MODEL_TAG>/`, `hf_cache/`, `wheelhouse/` |
| `$PROJECT_ROOT/.venv` | `VENV_DIR` | cluster environment, created on the login node and activated inside Slurm jobs |
| `$SCRATCH/prefix_caching/<MODEL_TAG>` | `MODEL_SCRATCH_ROOT` | `processed/`, `mutation/`, `prompt_organization/`, `benchmark_results/`, `analysis/`, `logs/` |
| `outputs/` in the repo | — | local mirror; rsync target after a run |

Default account is `def-mmehride` (`SLURM_ACCOUNT` in `pipeline_config.sh`).
The launcher uses that account for every submission. `RUN_ID` adds a directory
under benchmark results, analysis and logs. Slurm logs are directed to
`$MODEL_SCRATCH_ROOT/logs/$RUN_ID/%x-%j.out` and `.err`; the login-node launcher
creates the directory before submitting. An unset `SCRATCH` without an explicit
`SCRATCH_ROOT` is an error, rather than falling back to the checkout.

Agent tooling/instructions and agent review handoffs are local-only and ignored
by Git, as are virtual environments, generated outputs, models/caches, temporary
files and job logs. Research specifications and experiment task plans remain
tracked. None of the ignored runtime assets are installed by `git pull`.

## Mixed traffic and native concurrency study

This separate path replays complete shuffled pools at concurrency 1/4/8/16/32/64,
with cache off/on, `original`/`stable_first_blind`, and **2 GiB of total KV
storage per GPU**. It does not impose active/retained memory quotas. Each array
task owns one full pool and one GPU; `--array=0-95%8` permits eight tasks at once.
Set `MIXED_MAX_PARALLEL=6` to use six; the launcher records the actual limit.
Client concurrency is an outstanding-request cap, not a physical batch size.
The older pairwise and all-fit population commands below remain separate.

**Validation:** the installed vLLM source checks and 2 GiB GPU pressure
diagnostic passed on Narval (job `11897698`). Pilot `11898500` and analysis
`11898694` completed: all 16 original four-cap conditions were valid, with
allocation-driven eviction in every cache-on condition and no preemptions.
The expanded six-cap implementation passes all 79 CPU tests locally and on
Narval, and fresh Claude review found no blockers. GPU smoke `11924410` passed
both C32/C64 cases (240 requests each), including final telemetry validation.
For shell-based CPU fixtures on Narval, remove inherited `BASH_ENV`, exported
`BASH_FUNC_*` functions, and task-specific pipeline environment overrides from
the test subprocess so their module/launcher stubs remain in control.

Current run: array `11924637` under `mixed/sweep_seed0_01`, 96 conditions,
eight simultaneous GPU tasks, two-hour task limit. CPU analysis `11924665`
uses `afterany:11924637`. Existing inputs are frozen; reuse them for this run.
Changes are uncommitted on Narval for the user to push. Committing unchanged
source bytes preserves the frozen source identity; editing them does not.

### Prepare frozen inputs on the login node

Reuse the staged Llama weights and compatible environment. If either is absent,
stage them with `prep_login.sh` before this procedure. Use a separate scratch
root so preparation cannot overwrite the existing population inputs. The old
1,000-row data default is insufficient: scan 30,000 source rows initially.
Filtering can still leave too few usable or synonym-eligible bases; the builder
fails instead of shrinking the study. If that happens, increase the scan and
prepare a fresh pool directory.

```bash
export PROJECT_ROOT="$HOME/work/prefix_caching"  # set this to the actual checkout
cd "$PROJECT_ROOT"
export MODEL_TAG=Llama-3.1-8B-Instruct
export SCRATCH_ROOT="$SCRATCH/prefix_caching_mixed"
export VENV_DIR="$PROJECT_ROOT/.venv"       # or the existing staged environment
export SBATCH_GRES=gpu:1                    # accepted Narval request
export SBATCH_TIME=02:00:00                 # finite per-condition allocation
source pipeline_config.sh
load_modules
activate_venv
export MIXED_ROOT="$SCRATCH_ROOT/$MODEL_TAG/mixed"

SPLIT='train[:30000]' MAX_SAMPLES=30000 bash prepare_data.sh
python -m prompt_mutation.build_mixed_pool \
  --input-jsonl "$PROCESSED_DIR/rag_examples.jsonl" \
  --tokenizer-path "$MODEL_PATH" --output-dir "$MIXED_ROOT/pools_v1" \
  --num-bases 4000 --augmentation-counts 1000 2000 3000 4000 \
  --mutation-seed 0 --order-seeds 0 1 2 --max-model-len 2048 --max-new-tokens 64
export MIXED_MANIFEST="$MIXED_ROOT/pools_v1/manifest.json"
```

Inspect `manifest.json` selection/mutation counts and a stratified sample of
the corresponding `requests.jsonl` query mutations, especially synonyms. There
must be 4,000 bases in every pool, nested additions, and 5k/6k/7k/8k requests.
Frozen requests contain exact chat-templated token IDs for both layouts.
Do not regenerate or edit these files while jobs are queued/running.

Prepare a separate 240-request pilot pool (120 bases and 120 variants). It uses
the same token limits, layouts, and scheduling controls as the full study:

```bash
python -m prompt_mutation.build_mixed_pool \
  --input-jsonl "$PROCESSED_DIR/rag_examples.jsonl" \
  --tokenizer-path "$MODEL_PATH" --output-dir "$MIXED_ROOT/pilot_pool_v1" \
  --num-bases 120 --augmentation-counts 120 --order-seeds 0
python -m inference_benchmark.mixed_traffic_matrix freeze \
  --manifest "$MIXED_ROOT/pilot_pool_v1/manifest.json" --model-name "$MODEL_PATH" \
  --order-seed 0 --pilot --output-dir "$MIXED_ROOT/pilot_01"
```

`freeze` records the exact model/tokenizer metadata, runtime packages, Python
version, and source hashes. Workers reject changes to those inputs before
loading the model. Freeze only after syncing the final code and activating the
same environment used on compute nodes. Local weight contents are not hashed;
keep staged weights immutable. Use a fresh output directory for every attempt.

### Run the pressure diagnostic in Slurm

The diagnostic is deliberately ordered and **never alters the main shuffled
traces**. It warms one prepared base, verifies an exact-repeat hit, streams
distinct bases covering more than twice the reusable KV capacity, and revisits
the anchor. Success requires allocation-driven block removals, lower cached
tokens on revisit, no explicit removals/preemptions, and one initial reset.
Shared boilerplate may still hit; success does not require zero cached tokens.

```bash
export PIPELINE_DIR="$PROJECT_ROOT"
export MIXED_DIAGNOSTIC_OUTPUT="$MIXED_ROOT/diagnostic_01"
mkdir -p "$MIXED_ROOT/logs"
MIXED_DIAGNOSTIC=1 sbatch --account="$SLURM_ACCOUNT" \
  --job-name=mixed-pressure --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --gres="$SBATCH_GRES" --mem="$SBATCH_MEM" --time="$SBATCH_TIME" \
  --output="$MIXED_ROOT/logs/diagnostic-%j.out" \
  --error="$MIXED_ROOT/logs/diagnostic-%j.err" --export=ALL submit_mixed_traffic.sh
```

After the job finishes, inspect `diagnostic.summary.json`, its raw
`requests.diagnostic.jsonl`, `pressure.json`, and `pressure.samples.jsonl`.
Require `status=complete`, a known warm hit, a smaller revisit hit count, and
positive `allocation_evicted_blocks`. A miss by itself is not eviction evidence.
If the installed build fails the source-contract check, review its native hooks
before updating the fingerprints; do not bypass the check to run the sweep.

### Run and analyze the small concurrency pilot

```bash
MIXED_CONDITIONS="$MIXED_ROOT/pilot_01/conditions.json" bash run_mixed_traffic.sh
# After all 24 tasks finish (new six-cap pilot), on the login node:
python -m analysis.analyze_mixed_traffic \
  --conditions "$MIXED_ROOT/pilot_01/conditions.json" \
  --output "$MIXED_ROOT/pilot_01/analysis.json"
```

Require all conditions complete, zero cache-off hit counts, one reset after
warmup, correct block accounting, and final drained telemetry. Inspect
`scheduler.max_running_requests`, scheduled-token/batch distributions,
preemptions, sampled active/reusable bytes, and observed client concurrency.
The analyzer reports requests/s and output tokens/s from complete pool makespan,
TTFT and request-latency p50/p95/p99, generated lengths, cache-hit fractions,
and the throughput/p95-TTFT frontier. TTFT/latency begin at submission and include
engine queueing; offline-pool waiting is separate. Different GPU UUIDs are
allowed; model/memory/driver class and code/runtime/model/tokenizer inputs must
match. An incomplete analysis writes an explicit report and exits nonzero.

Telemetry uses the native vLLM 0.20.0 sync or async scheduler, preserving the
selected `async_scheduling` behavior, with allocation/removal counters and a
0.1-second occupancy sampling interval plus reset/drain samples. The
`0.20.0+computecanada` suffix is accepted, but critical native method AST hashes
must match the reviewed upstream behavior. The observer changes no allocator,
eviction, admission, or scheduling policy. CPU and KV offload are disabled.
The telemetry path is inherited through a temporary environment variable at
engine creation; it does not enter the compilation configuration hash. Samples
stay in memory while requests run and are written once during scheduler
shutdown, after pending native async outputs drain. Both runners stop and join
the engine before reading these artifacts. Mixed runs allow up to 60 seconds
for shutdown; this is outside measured request makespan.

`observer_seconds` records counter/sample CPU time, including boundary samples.
`live_write_seconds` records compact snapshot IO and is included in
`observed_overhead_fraction`. `write_seconds` records final sample
serialization/IO after request timing and is excluded from that fraction.
Wrapper dispatch/clock costs and the final metadata write are excluded, as
stated in `overhead_note`. This is a partial instrumentation-cost measurement,
not an A/B estimate of throughput perturbation. Review it on the actual GPU
pilot before trusting small timing differences. Samples count each physical
block once: active, inactive reusable, unused, or reserved; the native free
queue is not a retained-cache measure.

The runtime report uses `runtime.estimated_covered_sweep_gpu_hours`,
`ideal_elapsed_hours`, `covered_concurrency_caps`, and `projection_scope`.
It projects only measured caps and uses the recorded parallel-job limit.
The historical 16-condition pilot covers 64 conditions / 416,000 requests and
projects 24.23 GPU-hours; it cannot estimate the additional 32/64 conditions.
A complete six-cap pilot covers 96 conditions / 624,000 requests. Estimates
exclude queue waits and are not upper bounds: longer pools,
pressure, preemption, generation lengths, and startup variability may differ.
Use the slowest condition's projected 8,000-request duration plus observed
startup/shutdown and headroom to set the full job time limit. Do not substitute
the older sequential-population timing reference for this pilot.

### Freeze and submit the full sweep after the pilot passes

Set `SBATCH_TIME` from the measured pilot, then:

```bash
python -m inference_benchmark.mixed_traffic_matrix freeze \
  --manifest "$MIXED_MANIFEST" --model-name "$MODEL_PATH" --order-seed 0 \
  --output-dir "$MIXED_ROOT/sweep_seed0_01"
MIXED_CONDITIONS="$MIXED_ROOT/sweep_seed0_01/conditions.json" bash run_mixed_traffic.sh
# After all 96 tasks finish (or while checking partial results):
python -m analysis.analyze_mixed_traffic \
  --conditions "$MIXED_ROOT/sweep_seed0_01/conditions.json" \
  --output "$MIXED_ROOT/sweep_seed0_01/analysis.json"
```

Each `conditions/000` through `conditions/095` contains `summary.json`,
completion-ordered `requests.mixed.jsonl` with submission indices, and pressure
artifacts. Engine startup/warmup/reset are excluded from measured makespan.
`condition_wall_clock_seconds` includes startup through shutdown for budgeting.
Logs are `logs/<array_job_id>_<task_id>.out/.err`. Existing condition directories
are never overwritten. For a failed attempt, freeze into a new run directory.
The condition manifest fixes 96 unique cells; no task shards the cache history.
C16 baseline conditions are queued first without changing request order.

### Inspect live progress and stop only sustained overload

`progress.json` is published every 30 seconds, including when requests stop
completing. `pressure.live.json` is a separate provisional snapshot, published
at most once per 30 seconds. Full pressure samples remain buffered until engine
shutdown. Inspect snapshot timestamps, completed requests, output lengths,
output tokens/s, requests/s, p95 TTFT/latency, and preemption counters. The runner
also reports `progress_write_seconds` separately from scheduler observer costs.

```bash
python -m analysis.check_mixed_progress --conditions "$MIXED_CONDITIONS"
# Only after inspecting an eligible condition INDEX and its output lengths:
python -m analysis.check_mixed_progress --conditions "$MIXED_CONDITIONS" --record-stop INDEX
scancel ARRAY_JOB_ID_INDEX
```

This helper never cancels jobs. A full KV pool or cache eviction alone is not
overload. It flags C32/C64 only after three consecutive 60-second windows of
increasing preemptions, requests/s below 80% of a validated completed matching
C16 full-pool baseline, and no improvement in p95 TTFT or latency; the first
60 seconds are excluded. It separately detects 180 seconds without completions
with preemptions in three full windows (alignment can delay this by up to
60 seconds). Inspect the evidence before recording/cancelling the matching task.
Stopped partial results are excluded from complete-trace comparisons.

Reports list pending, running, failed, deliberately stopped, and completed
conditions separately. Slurm-killed tasks can leave a stale running snapshot;
check `sacct` as well. Use an explicit `--dependency=afterany:ARRAY_JOB_ID` when
submitting final CPU analysis, and unset `SBATCH_GRES` for that CPU job. There
is no monitoring daemon: jobs continue independently when the client closes,
but early stopping requires an operator. Freeze stopping-policy thresholds in
the run's launch metadata before submission.

Analyze each seed separately. The first sweep is preliminary; use the frozen
seed-1 and seed-2 traces in new matrices for independent repeats before drawing
conclusions about small differences. When copying artifacts off-cluster, copy
the pools as well and pass `--manifest /local/pools_v1/manifest.json` to the
analyzer; contents and hashes must remain identical.

## Model selection

**One variable selects the model, and it namespaces everything.**

```bash
MODEL_TAG=Llama-3.1-8B-Instruct bash prep_login.sh
MODEL_TAG=Llama-3.1-8B-Instruct bash prepare_data.sh
MODEL_TAG=Llama-3.1-8B-Instruct ./run_pipeline.sh
```

`MODEL_TAG` must be set on **every** stage. It defaults to
`TinyLlama-1.1B-Chat-v1.0`, and an unknown tag exits with the list of valid ones.

Every `$SCRATCH_ROOT` artifact directory sits under `$SCRATCH_ROOT/$MODEL_TAG/`,
so a second model never overwrites the first model's results. Each model also
gets its own `processed/` example set, because the prompt-token budget is
filtered with that model's tokenizer.

The registry lives in `pipeline_config.sh` and resolves:

| Field | Purpose |
|---|---|
| `MODEL_REPO` | Hugging Face repo id used by `prep_login.sh` |
| `MODEL_PATH` | local weights, `$PROJECT_ROOT/models/$MODEL_TAG` |
| `MAX_MODEL_LEN` | engine context cap passed as `--max-model-len` |
| `MAX_PROMPT_TOKENS` | prompt-token budget enforced by `prepare_data.sh` |
| `N_PARAMS` | parameter count for the `plot_report.py` roofline |
| `GATED` | 1 if the repo needs license acceptance and `HF_TOKEN` |
| `SBATCH_MEM` / `SBATCH_TIME` / `SBATCH_GRES` | benchmark-job resources |

Every field is individually overridable by exporting it. To add a model, add a
case arm to the registry and stage it with `MODEL_TAG=<tag> bash prep_login.sh`.

## Stage 1 — Login node, once per cluster and per model

```bash
cd $HOME/work/prefix_caching
MODEL_TAG=Llama-3.1-8B-Instruct bash prep_login.sh
```

Creates the environment at `VENV_DIR` if absent, uses the Alliance wheelhouse
(`pip install --no-index`), installs
`vllm==0.20.0`, stages the selected model, and pre-caches the datasets and
validation models the compute nodes will need offline. Ends by running
`prepare_data.sh` for the same `MODEL_TAG`.

Having access only to a login node is sufficient: preparation performs downloads
and CPU data setup there; GPU inference is submitted with `run_pipeline.sh` and
executes on an allocated compute node. Do not copy a macOS `.venv` to Narval.
To keep the cluster environment outside the checkout, export, for example,
`VENV_DIR="$HOME/venvs/prefix_caching"` before preparation and submission. Both
scripts use the same path. It must be on a filesystem visible to compute nodes.
The launcher stops before submitting if that environment is missing.

Staging is idempotent: an already-complete weights directory is left alone. A
directory is complete only when it has `config.json`, every weight shard named
in its `*.index.json`, and a tokenizer that loads with `local_files_only=True`.
An incomplete directory is downloaded into again with `hf download --local-dir`,
which reuses completed files and resumes interrupted downloads where supported.
Keep the directory, including its `.cache/huggingface` download metadata. Staging
checks completeness again after downloading and stops before data preparation if
the download fails or the directory remains incomplete. Resolve any reported
Hugging Face access or network error, then re-run the same preparation command.

For a gated repo, accept the license on the model page and export `HF_TOKEN`
first; staging fails before attempting the download if no token is present.

Note `requirements.txt` must not contain `vllm`; the version is pinned inside
`prep_login.sh` because it comes from the cluster wheelhouse. Check what is
available with `avail_wheels "vllm"` before changing the pin.

Staging a second model reuses the environment directory, re-runs package
installation and dataset/model pre-caching, and skips complete model downloads.
For a smaller initial prepared dataset, set `MAX_SAMPLES=100 SPLIT='train[:100]'`
when running `prep_login.sh`; these values also reach its data-preparation step.

## Stage 2 — Login node, once per data configuration

```bash
MODEL_TAG=Llama-3.1-8B-Instruct bash prepare_data.sh
```

Downloads and preprocesses the RAG source data into
`$SCRATCH_ROOT/$MODEL_TAG/processed/rag_examples.jsonl`. Idempotent.

Defaults: `LLukas22/nq-simplified`, `SPLIT=train[:1000]`, `MAX_SAMPLES=1000`,
`MIN_CHUNKS=3`, `MAX_CHUNKS=4`, `MAX_CHUNK_WORDS=200`. `MAX_PROMPT_TOKENS` and
`TOKENIZER_PATH` come from the registry.

Refresh this file before the QA-scored study if it predates reference-answer
support. The source dataset's `answers.text` becomes `reference_answers` in
prepared examples and mutation records. Regenerate mutations and layouts too;
reusing old files cannot recover missing references. The pilot checker requires
complete per-request reference coverage.

The budget is applied to the **untemplated** prompt, but the engine sees the
prompt after the chat template is applied, so the constraint is:

```
max_model_len >= max_prompt_tokens + chat_template_overhead + max_new_tokens
```

At current values that is `1800 + 15 + 64 = 1879` against `2048`, a margin of
169 tokens; 15 is the measured full-template overhead for TinyLlama-1.1B. Do not
raise `MAX_PROMPT_TOKENS` to `MAX_MODEL_LEN - max_new_tokens` — it would overflow.

**The processed file records no provenance.** Only the stdout of this stage says
which tokenizer and budget produced it, so keep the job log if you override
either. Two models cannot collide because of namespacing, but an override within
one namespace leaves an unattributable file.

## Stage 3 — Submit the pipeline

```bash
MODEL_TAG=Llama-3.1-8B-Instruct \
MUTATION_TYPES="chunk_reorder typo formatting synonym_substitution" \
  ./run_pipeline.sh
```

Submits one independent `afterok`-chained SLURM sequence per mutation type:
`build_mutation` → `apply_layouts` → `benchmark` → `analyze`. Derived paths embed
both `MODEL_TAG` and `TAG=${WORKLOAD}_${MUTATION_TYPE}`, so neither parallel
chains nor different models collide.

This is the default `BENCHMARK_PROTOCOL=pairwise`. With
`BENCHMARK_PROTOCOL=populate_then_query`, the last two stages are one Slurm job
running `submit_cache_population.sh`, including population-specific analysis.
`SKIP_ANALYSIS=1` suppresses that analysis; for later re-analysis use
`python -m analysis.analyze_cache_population` on saved population traces.

The benchmark stage receives `--max-model-len $MAX_MODEL_LEN` and per-model
`--mem` / `--time` / `--gres` as sbatch **command-line** options, which override
the static `#SBATCH` directives in `submit_interface_benchmark.sh`. Those
directives are the TinyLlama fallback and cannot read the registry, so
submitting `submit_interface_benchmark.sh` directly for an 8B model
under-requests memory and time. Go through `run_pipeline.sh`.

Knobs, all overridable by export. The scalar defaults are in
`pipeline_config.sh`; `MUTATION_TYPES` (plural) is resolved in `run_pipeline.sh`
and takes precedence over `MUTATION_TYPE` when set.

| Variable | Default |
|---|---|
| `WORKLOAD` | `rag` |
| `SEMANTIC_CLASS` | `meaning_preserving` |
| `GENERATION_CLASS` | `algorithmic` |
| `MUTATION_TYPE` / `MUTATION_TYPES` | `chunk_reorder` |
| `STRATEGIES` | `original stable_first` |
| `CACHE_MODES` | `off on` |
| `MAX_CASES` | unset (all cases) — set for a pilot |
| `RUN_ID` | unset — optional benchmark/analysis result subdirectory |
| `ORDER_SEED` | unset — optional shuffle of measured layout/case order |
| `GPU_MEMORY_UTILIZATION` | `0.85` — overall vLLM memory fraction |
| `KV_CACHE_MEMORY_BYTES` | unset — explicit KV pool bytes per GPU |
| `BENCHMARK_PROTOCOL` | `pairwise` or `populate_then_query` |
| `VENV_DIR` | `$PROJECT_ROOT/.venv` — shared cluster environment |
| `POPULATION_MAX_RECORDS` | `4` — source-record cap, only for population selection creation |
| `POPULATION_KV_BUDGETS` | `2147483648` — one 2-GiB population pilot budget |

`MAX_CASES` limits benchmark pairs per layout and cache mode, with deterministic
sampling across the available relations. It does not limit source records.
With enough records, `MAX_CASES=50` selects 17 exact-reuse, 17 partial-reuse, and
16 unrelated-control cases. A cap smaller than the number of available
relations is rejected. Unset, it keeps the full run's existing case order.

Stage skips: `SKIP_MUTATION`, `SKIP_LAYOUTS`, `SKIP_BENCHMARK`, `SKIP_ANALYSIS`
(set to `1`). To re-benchmark without regenerating prompts:

```bash
MODEL_TAG=Llama-3.1-8B-Instruct SKIP_MUTATION=1 SKIP_LAYOUTS=1 ./run_pipeline.sh
```

`MODEL_TAG` is required here too. Omitted, it resolves to TinyLlama and its
artifact namespace, or fails if those layout files do not exist.

The benchmark stage starts one vLLM engine per cache mode and sweeps all layouts
on it. This is deliberate: constructing a fresh engine per layout introduced
~0.5 ms of per-case variance, which is comparable to the effect being measured.

### GPU and KV-memory controls

Both controls reach the Python benchmark through `run_pipeline.sh` and the
benchmark job. The direct CLI equivalents are `--gpu-memory-utilization` and
`--kv-cache-memory-bytes`.

```bash
export GPU_MEMORY_UTILIZATION=0.85
export KV_CACHE_MEMORY_BYTES=2147483648  # 2 GiB per GPU
```

The explicit byte limit takes precedence over the fraction for KV sizing.
Weights and runtime allocations still need space outside that KV pool.
`GPU_MEMORY_UTILIZATION` must be in `(0, 1]`; an explicit byte limit must be
positive. The CLI accepts an integer number of bytes, not a `2GiB` suffix.
Unset or empty `KV_CACHE_MEMORY_BYTES` restores automatic sizing from the
fraction. Both configured values are saved in each benchmark summary.

For controlled cache-capacity comparisons, vary the byte limit while keeping
the other settings fixed. Sweeping the fraction while the byte limit is set
does not create a different KV-budget condition. Use a distinct `RUN_ID` for
each budget/repeat to preserve the outputs.

Both controls are also available in the separate populate-then-query runner
below. Changing memory settings or disabling pairwise resets alone does not
implement that protocol.

### Populate-then-query pilot and budget sweep

`submit_cache_population.sh` uses staged layout files for **one mutation type**.
It starts a fresh engine for each budget/cache mode, warms up once, then resets
before each cache-on layout. Every selected base completes before any followup
starts; there is no reset between phases. Each source contributes two requests,
without the pairwise exact/partial/unrelated expansion.

The first budget creates a selection manifest common to all requested layouts.
Admission counts unique full prefix blocks from both phases, private rounded
prompt tails plus maximum generation for every request, a duplicate final-block
allowance, and vLLM's reserved null block. Generated suffixes are conservatively
retained even after completion. This bounds the complete trial, including its
active decoder. It can admit fewer records than an empirical maximum.
Later budgets and cache modes must fit **the same selection**; they never enlarge
it. Increasing `POPULATION_MAX_RECORDS` affects only a new selection file.

Capacity comes from the running vLLM V1 worker's allocated KV configuration,
including actual blocks, page bytes and dtype. Prefix matching uses the engine
tokenizer, and those exact token IDs are submitted. Per-request
`num_cached_tokens` is measured separately from the guaranteed prompt-prefix
lower bound. Missing telemetry, failed reset, or fewer hits than that lower
bound stops the trial. The final prompt token/block may be recomputed for logits;
the lower bound accounts for this. Eviction events are not directly measured.

**The single-batch Narval pilot completed.** The user-reported December 8 pilot
admitted four pairs at 2 GiB, reported the actual BF16 pool, passed reset/retention
checks and observed zero cache-off hits. This validates that pilot condition;
the new batched path and the larger layout/budget sweep still need GPU checks.
The supported scope is one GPU, dense full attention, no speculative decoding
or KV transfer. Unsupported pool geometry fails rather than estimating capacity
from the requested byte limit.

On the Narval login node, after pulling the committed code and completing
`prep_login.sh` for the chosen model:

```bash
export MODEL_TAG=Llama-3.1-8B-Instruct
export BENCHMARK_PROTOCOL=populate_then_query
export MUTATION_TYPE=chunk_reorder
export STRATEGIES="original"
export CACHE_MODES="on off"
export RUN_ID=population_pilot_01
export ORDER_SEED=1
export POPULATION_MAX_RECORDS=4
export POPULATION_KV_BUDGETS="2147483648"
export GPU_MEMORY_UTILIZATION=0.85
export SBATCH_MEM=64G
export SBATCH_TIME=01:00:00
export SBATCH_GRES=gpu:1
bash run_pipeline.sh
```

Use the GPU resource spelling available on your cluster. The time request is a
pilot allowance, not a measured runtime estimate. The launcher submits mutation
and layout preparation, then the population benchmark/analysis, all through
Slurm dependencies. It runs no inference on the login node. If current,
model-specific mutation/layout inputs already exist, set `SKIP_MUTATION=1`
and `SKIP_LAYOUTS=1` to submit only the population job. The historical May files
used flat paths; the new model-specific directories must be prepared first.

By default, results go to `$BENCH_DIR/population/$TAG/`, with `selection.json`, per-layout
`*.population.jsonl` / `*.population.summary.json`, and `analysis.json`.
Use a new `RUN_ID` for each new run: existing result files are never overwritten.
No jobs have been submitted by the coding agent.

For this pilot on your account, the default paths are:

```text
/scratch/fjavid/prefix_caching/Llama-3.1-8B-Instruct/benchmark_results/population_pilot_01/population/rag_chunk_reorder/
/scratch/fjavid/prefix_caching/Llama-3.1-8B-Instruct/logs/population_pilot_01/
```

Prefer the launcher over bare `sbatch submit_cache_population.sh`: its command-line
overrides resolve the model resources and scratch log paths. The worker's static
`#SBATCH` defaults cannot expand shell configuration variables.

Before expanding, inspect actual capacity, admitted count, successful reset,
nonzero guaranteed/observed query hits, TTFT, output lengths and QA coverage.
For an exact-prefix diagnostic, run `canonicalize` on formatting/chunk-reorder
inputs whose mutations collapse after canonicalization. `original` retains the
mutation and exercises partial-prefix reuse. Neither diagnostic adds requests
to the main trace. A layout with zero guaranteed hits cannot establish retention
empirically, even when its capacity bound fits.

For a matched sweep, choose a new run label, all desired layouts, a record cap
(empty means uncapped), and increasing byte budgets:

```bash
export RUN_ID=population_sweep_01
export STRATEGIES="original stable_first stable_first_blind canonicalize"
export POPULATION_MAX_RECORDS=50
export POPULATION_KV_BUDGETS="2147483648 4294967296 8589934592"
export SBATCH_TIME=06:00:00
export SKIP_MUTATION=1
export SKIP_LAYOUTS=0  # produce all four layouts from the same mutations
bash run_pipeline.sh
```

The smallest budget sets the common working set across all four layouts. If
another condition cannot fit the saved set, use a smaller cap and a new run
label, then rerun every condition. For additional mutation types, submit
separate chains with `MUTATION_TYPE` changed and `SKIP_MUTATION=0`, or set
`MUTATION_TYPES` to the desired list. For independent repeats, reuse prepared
inputs with `SKIP_MUTATION=1 SKIP_LAYOUTS=1`, vary
`ORDER_SEED` and alternate `CACHE_MODES`; set `POPULATION_SELECTION_FILE` to the
first repeat's manifest to keep source membership identical. Keep all layout
inputs and code fixed. Analyze repeats separately.

`POPULATION_KV_BUDGETS=auto` performs a separate automatic-sizing experiment
using `GPU_MEMORY_UTILIZATION`. This sweep script uses `POPULATION_KV_BUDGETS`,
not the pairwise `KV_CACHE_MEMORY_BYTES` variable. Increasing the fraction with
an explicit byte budget does not increase that KV budget.

The same Python entry point works inside an allocated GPU environment or on
Google Cloud when the VM is available. For re-analysis, set `POPULATION_DIR` in
the current shell to the result directory printed by the job (the script's
internal variables do not propagate back to your login shell):

```bash
python -m inference_benchmark.benchmark_cache_population --help
export POPULATION_DIR=/path/to/the/completed/population/rag_chunk_reorder
python -m analysis.analyze_cache_population \
  "$POPULATION_DIR"/*.population.jsonl --output "$POPULATION_DIR/analysis.json"
```

For direct Python use, create `--selection-file` on the smallest budget and
reuse it with `--require-selection` for later conditions. Pass all compared
layouts every time. The analyzer checks matched traces/configuration and reports
population cost separately from query TTFT p50/p95, paired mean TTFT saving,
observed hit-token fraction, QA scores and missing-reference/empty-output rates.
Meaning-changing followups remain unscored without new references. All-fit
budgets can legitimately have the same hit rate. Mixed traffic/eviction and
TensorRT-LLM remain deferred.

### Full population evaluation in cache-fitting batches

Set `POPULATION_BATCH_ALL=1` (Python CLI: `--batch-all`) to cover all selected
sources instead of stopping at the first fitting group. `POPULATION_MAX_RECORDS`
caps the **total** source count, not each batch. The smallest budget partitions
a fixed random source order into groups that fit every layout. The manifest
stores these groups; later budgets, cache modes and repeats preserve them.
No source is silently dropped when a batch fills. A source that cannot fit by
itself causes an error.

Each cache-on batch resets the cache, populates every base, then runs every
followup. Cache-off batches use the same sequence with prefix caching disabled.
One engine serves all batches and layouts at a given budget/cache mode.
Batch resets, individual admission bounds and source coverage are recorded.
Top-level `admission` is the largest batch's bound, not a sum across batches.
Analysis weights individual requests equally, including a smaller final batch.
It still analyzes one mutation/repeat at a time. Earlier single-batch files
remain readable. There is no cache-pressure/eviction experiment here: all
batches fit, so larger budgets may have identical hit rates.

The full matrix is four layouts (`original`, `stable_first`,
`stable_first_blind`, `canonicalize`), four algorithmic mutations
(`chunk_reorder`, `typo`, `formatting`, `synonym_substitution`), 2/4/8 GiB,
cache on/off, and four repeats. `stable_first` uses the supplied mutation label;
report it as such. Cache reuse and TTFT are the primary measurements. QA scores
remain diagnostics and do not gate this study.

**1. Prepare a separate study directory.** After committing/pushing the code
locally and pulling it on Narval, run on the login node. Weights/environment
are reused; the new scratch root preserves the pilot's inputs and outputs.
Use a new study label if this directory already contains another study.

```bash
cd "$HOME/work/prefix_caching"
git pull --ff-only
export MODEL_TAG=Llama-3.1-8B-Instruct
export MODEL_PATH="$PWD/models/$MODEL_TAG"
export SCRATCH_ROOT="$SCRATCH/prefix_caching/population_full_01"
export WORKLOAD=rag SEMANTIC_CLASS=meaning_preserving GENERATION_CLASS=algorithmic
export BENCHMARK_PROTOCOL=populate_then_query POPULATION_BATCH_ALL=1
export STRATEGIES="original stable_first stable_first_blind canonicalize"
export MUTATION_TYPES="chunk_reorder typo formatting synonym_substitution"
export POPULATION_MAX_RECORDS=1000 POPULATION_MAX_NEW_TOKENS=64
export POPULATION_KV_BUDGETS="2147483648 4294967296 8589934592"
export MAX_MODEL_LEN=2048 MAX_PROMPT_TOKENS=1800
export GPU_MEMORY_UTILIZATION=0.85
export SBATCH_GRES=gpu:1 SBATCH_MEM=64G SBATCH_TIME=12:00:00
unset POPULATION_DIR POPULATION_SELECTION_FILE INPUT_JSONL

MAX_SAMPLES=1000 SPLIT='train[:1000]' bash prepare_data.sh
```

If data preparation succeeds, submit the CPU mutation/layout stages:

```bash
RUN_ID=prepare SKIP_MUTATION=0 SKIP_LAYOUTS=0 \
SKIP_BENCHMARK=1 SKIP_ANALYSIS=1 bash run_pipeline.sh
squeue -u "$USER"
```

Wait for **all preparation jobs** to finish with `COMPLETED` / `0:0`.
Up to 1,000 source records survive preprocessing/mutation generation;
report the actual counts. Do not regenerate inputs while any study jobs run.
In a new login session, restore the exports above without rerunning preparation.

**2. Check the new batch path on the GPU.** Use all four layouts for one
mutation, 32 sources and all three budgets. This starts six engines and
submits at most 1,536 measured requests. The one-hour request is an allowance.

```bash
RUN_ID=batch_smoke ORDER_SEED=1 CACHE_MODES="on off" \
MUTATION_TYPES=chunk_reorder POPULATION_MAX_RECORDS=32 \
SBATCH_TIME=01:00:00 \
SKIP_MUTATION=1 SKIP_LAYOUTS=1 SKIP_BENCHMARK=0 SKIP_ANALYSIS=0 \
bash run_pipeline.sh
```

After completion, inspect
`$SCRATCH_ROOT/$MODEL_TAG/benchmark_results/batch_smoke/population/rag_chunk_reorder/analysis.json`.
Each layout should report 32 sources, more than one batch, complete telemetry,
successful reset/retention checks and zero cache-off hits. Low QA scores do not
block continuation. If the new path fails, investigate before the long jobs.

**3. Run the first full repeat.** After the batch check succeeds:

```bash
RUN_ID=repeat_01 ORDER_SEED=1 CACHE_MODES="off on" \
SKIP_MUTATION=1 SKIP_LAYOUTS=1 SKIP_BENCHMARK=0 SKIP_ANALYSIS=0 \
bash run_pipeline.sh
```

This submits four independent one-GPU jobs, one per mutation; each sweeps all
four layouts and three budgets. Results and logs are under
`$SCRATCH_ROOT/$MODEL_TAG/{benchmark_results,logs}/repeat_01/`.
The first budget creates a separate complete batch manifest for each mutation.

**4. Submit repeats 2–4 after all first-repeat jobs succeed.** This reuses the
same inputs and per-mutation manifests, varies request/layout order, and
alternates cache-mode order. It submits twelve one-GPU jobs; Slurm controls
their concurrency. No input generation runs here.

```bash
bash <<'BASH'
set -euo pipefail
for mutation in $MUTATION_TYPES; do
  first="$SCRATCH_ROOT/$MODEL_TAG/benchmark_results/repeat_01/population/rag_$mutation"
  test -f "$first/analysis.json"
  test -f "$first/selection.json"
done
for repeat in 2 3 4; do
  modes="off on"
  if (( repeat % 2 == 0 )); then modes="on off"; fi
  for mutation in $MUTATION_TYPES; do
    first="$SCRATCH_ROOT/$MODEL_TAG/benchmark_results/repeat_01/population/rag_$mutation"
    RUN_ID="repeat_0$repeat" ORDER_SEED="$repeat" CACHE_MODES="$modes" \
    MUTATION_TYPES="$mutation" POPULATION_SELECTION_FILE="$first/selection.json" \
    SKIP_MUTATION=1 SKIP_LAYOUTS=1 SKIP_BENCHMARK=0 SKIP_ANALYSIS=0 \
    bash run_pipeline.sh
  done
done
BASH
```

Summarize each repeat separately; these repeated measurements are not new
independent source examples. For a failed/partial run, use a new `RUN_ID` and
the same complete selection manifest. Automatic checkpoint/resume is not
implemented, and existing result files are not overwritten.

**Runtime estimate.** The reported four-source pilot used 9.5015 seconds for
16 requests across both cache modes, or 0.594 seconds/request. With 1,000
sources per mutation:

```text
one mutation/repeat: 3 budgets × 2 modes × 4 layouts × 2 requests × 1000
                    = 48,000 requests ≈ 7.9 GPU-hours of request time
entire study:        4 mutations × 4 repeats = 16 GPU jobs
                    = 768,000 requests ≈ 127 GPU-hours of request time
```

Allow roughly **8–12 hours per GPU job** and **130–190 GPU-hours total** as
an initial planning range, not a measured full-study runtime or upper bound.
The 12-hour Slurm limit is provisional. Each job starts six engines, not one
per batch; add startup, tokenization, warmup, reset and analysis time.
`measurement_wall_clock_seconds` includes each trial's reset and scoring;
`engine_startup_seconds` is repeated in layout summaries and must be counted
only once per budget/mode. Replace this estimate using the batch check and
first full repeat. Prompt/output lengths can change the rate substantially.
With four GPUs continuously allocated, the initial range is about 32–48 hours
elapsed for the whole matrix; one GPU takes about 5–8 days. CPU preparation and
Slurm queue waits are additional and cannot be inferred from this pilot.

### Repeated runs on the same prompts

After the pilot has finished creating and validating all mutation/layout files,
reuse those files for independent repeats. `RUN_ID` isolates benchmark and
analysis outputs; prepared examples, mutations, and layouts stay shared under
the model namespace. Do not regenerate those inputs while repeats are queued
or running. Each job starts fresh engines as usual and retains per-case resets.

This example submits four repeats with different execution-order seeds and
alternates which cache mode runs first. Set the measured `SBATCH_TIME` and the
cluster's GPU request before submitting, as for the full study below:

```bash
export MODEL_TAG=Llama-3.1-8B-Instruct
export STRATEGIES="original stable_first stable_first_blind canonicalize"
export MUTATION_TYPES="chunk_reorder typo formatting synonym_substitution"
for repeat in 1 2 3 4; do
  if (( repeat % 2 )); then modes="off on"; else modes="on off"; fi
  RUN_ID="study_repeat_$repeat" ORDER_SEED="$repeat" CACHE_MODES="$modes" \
    MAX_CASES= SKIP_MUTATION=1 SKIP_LAYOUTS=1 ./run_pipeline.sh
done
```

This is four times the inference work of one sweep. Outputs land in
`benchmark_results/study_repeat_1/`, `analysis/study_repeat_1/`, etc. Choose new
labels for a new experiment; reusing a label overwrites that repeat's files.
For re-analysis on the login node, pass the same `MODEL_TAG` and `RUN_ID` to
`analyze_local.sh`.

`ORDER_SEED` changes execution order, not case selection, unrelated-pair
assignment, or warmup prompts. Use the same seed in both cache modes of a
repeat. Layout ordering is randomized, not guaranteed to cover every
permutation. `CACHE_MODES` controls cache-mode order explicitly.

Analyze each repeat separately and compare its summary statistics. Existing
bootstrap CIs describe variation across cases within a repeat; they do not
estimate between-run variation. Do not pool repeat JSONLs as independent cases
in one analysis invocation. The current merger rejects their repeated case IDs.

Each benchmark `.summary.json` now includes `provenance`: source/input hashes,
Git revision/dirty status, available local model/tokenizer revision metadata,
package versions, NVIDIA GPU inventory/allocation, and execution-order seed.
Metadata collection runs outside the timed measurement loop and requires no
network. Missing Git/GPU/revision information is recorded as unknown. Model
weight contents are not hashed; a recorded download revision cannot detect a
later manual weight edit.

## Stage 4 — Monitor

```bash
squeue -u $USER
```

With `run_pipeline.sh`, logs land under
`$SCRATCH/prefix_caching/$MODEL_TAG/logs/$RUN_ID/` as
`<jobname>-<jobid>.out` / `.err`. If `RUN_ID` is unset, they go directly in `logs/`.

## Stage 5 — Retrieve and analyze

The analysis stage runs automatically at the end of each chain. To re-run it
without SLURM — on the login node or locally after rsync:

```bash
rsync -av <cluster>:/scratch/$USER/prefix_caching/<MODEL_TAG>/benchmark_results outputs/
RESULTS_ROOT=outputs/benchmark_results ANALYSIS_DIR=outputs/analysis \
  bash analyze_local.sh
```

Without those two overrides, `analyze_local.sh` reads the `MODEL_TAG`-namespaced
directories, which is what you want on the login node and not what you want
against an rsync'd copy.

Analysis requires only pandas, numpy, and matplotlib. Headline metric is
`ttft_gain_seconds`. `<prefix>.summary.json` is the canonical text report; see
`analysis/README.md` for how to read it.

For the roofline figure, pass the model and device explicitly — the defaults
describe TinyLlama on an A100 and will silently mislabel anything else:

```bash
python -m analysis.plot_report \
  --analysis-dir outputs/analysis --output-dir outputs/analysis/report \
  --n-params 8.0e9 --model-label Llama-3.1-8B-Instruct \
  --gpu-peak-tflops 990 --gpu-label H100
```

`N_PARAMS` is carried in the registry for exactly this purpose.

## Per-model settings reference

`MODEL_TAG` resolves all of these; the table is for checking what a tag implies.

| Setting | TinyLlama-1.1B-Chat-v1.0 | Llama-3.1-8B-Instruct |
|---|---|---|
| `MODEL_REPO` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights on disk | 2.2 GB (fp16) | ~16 GB (bf16), sharded |
| Hugging Face access | ungated | gated; accept license, export `HF_TOKEN` |
| Declared context | 2048 | 131072 |
| `MAX_MODEL_LEN` | 2048 | **2048** — not the declared 131072 |
| `MAX_PROMPT_TOKENS` | 1800 | 1800 |
| `N_PARAMS` | 1.1e9 | 8.0e9 |
| `SBATCH_MEM` | 32G | 64G |
| `SBATCH_TIME` | 02:30:00 | 06:00:00 (**provisional**) |
| `SBATCH_GRES` | `gpu:1` | `gpu:1` — see caveat below |
| `--gpu-memory-utilization` | 0.85 | 0.85 |
| `--max-new-tokens` | 64 | 64 |
| Tokenizer vocab | 32k | 128k |

`MAX_MODEL_LEN` is capped well below Llama-3.1's declared window on purpose:
prompts are budget-limited, so reserving KV cache for 131072 tokens fails
allocation on a 40 GB device.

### GPU size is not enforced by the request

**`SBATCH_GRES=gpu:1` does not guarantee a device with the ≥40 GB the 8B model
needs.** On a heterogeneous GPU pool the job can be allocated a smaller card and
fail at engine startup, after queueing. Use a typed request for the cluster in
use:

```bash
MODEL_TAG=Llama-3.1-8B-Instruct SBATCH_GRES=gpu:a100:1 ./run_pipeline.sh
```

Check what your cluster and partition accept before the full sweep; the pilot is
the place to confirm it.

### `SBATCH_TIME` for 8B is provisional

`06:00:00` is an estimate, not a measurement. It comes from scaling the v5
TinyLlama timings by ~7×, and those timings are unreliable: they predate the
chat-template fix, so `stable_first` generated to the 64-token cap while
`original` emitted EOS immediately, inflating the spread. Replace it with the
pilot's measured per-case cost before the full run.

### Historical note

`max_model_len` was formerly never passed to vLLM. `inference_benchmark/vllm_backend.py`
constructed `AsyncEngineArgs` with only `model`, `enable_prefix_caching`,
`gpu_memory_utilization`, and `trust_remote_code`; the synchronous path was the
same. It is now plumbed through `benchmark_prefix_cache.py` →
`benchmark_config.py` → both engine constructors, and `run_pipeline.sh` supplies
the registry value. Omitting the flag still reproduces the old behavior.

### Sizing `max_model_len`

Required window is `MAX_PROMPT_TOKENS + chat_template_overhead + max_new_tokens`.
For TinyLlama the measured overhead gives `1800 + 15 + 64 = 1879`. The 15-token
overhead is not an 8B measurement; verify actual Llama-3.1 prompt lengths in
the pilot, including layout and mutation changes.

Measured against the v5 runs (all `outputs/benchmark_results/*.jsonl`), the
largest untemplated prompt produced was **1615 tokens**, p99 1295, mean 584. The
longest templated prompt observed across the layout files was 1554 tokens, so
1618 with generation. 2048 covers the workload with 169 tokens of headroom
against the budget bound.

Set `MAX_MODEL_LEN=2048` for **both** models. For TinyLlama this equals its
native window; for Llama-3.1 it is a deliberate cap as described above.

If `MAX_PROMPT_TOKENS` is raised later, raise `MAX_MODEL_LEN` to cover the
template overhead as well, rounded up to a multiple of the 16-token block size.
Setting the budget to `MAX_MODEL_LEN - max_new_tokens` overflows.

### How many cases fit at 8B

**KV cache is not the binding constraint; wall-clock time is.**

KV footprint per token, bf16, from each model's attention configuration
(`2 × layers × kv_heads × head_dim × 2 bytes`):

| Model | Layers | KV heads | Head dim | Per token |
|---|---|---|---|---|
| TinyLlama-1.1B | 22 | 4 | 64 | 22 KiB |
| Llama-3.1-8B | 32 | 8 | 128 | 128 KiB |

On a 40 GB device at `gpu_memory_utilization=0.85` (~34 GB usable), 8B weights
take ~16 GB and runtime overhead ~2 GB, leaving ~16 GB for KV. At 128 KiB/token
that is ~131k tokens, or ~64 concurrent sequences at the full 2048 window and
~220 at the 584-token mean. The benchmark runs one `(base, followup)` pair at a
time and resets the cache between pairs, so it never approaches this.

### Wall-clock budget — measure it, do not estimate it

**There is deliberately no timing table here.** An earlier revision carried one
derived from the v5 TinyLlama runs. It was withdrawn because it was wrong in two
independent ways, and a wrong table that produces an actionable case-count
recommendation is worse than no table:

1. **The source measurements were an artifact.** The v5 runs predate the
   chat-template fix. `original` emitted EOS on the first token in ~97.5% of
   followups while `stable_first` reached the 64-token cap in ~99% of them, so the
   16 ms vs 190 ms per-layout spread reflects that bug, not the workload. With the
   template applied both layouts generate, so the spread narrows and the cheap
   case gets more expensive.
2. **The request count was understated by 2×.** `submit_interface_benchmark.sh`
   loops over both cache modes, and each invocation sweeps both layouts, so one
   job issues `2 cache modes × 2 layouts × 2 requests = 8` requests per case. The
   withdrawn table counted 4.

### 8B pilot and full study

After staging weights and refreshing data on the login node, run a 50-case
pilot for each of the four mutation types. Include the two newly implemented
layouts to test the extended study. Use your cluster's accepted GPU type; the
example requests one A100 per benchmark job:

```bash
export MODEL_TAG=Llama-3.1-8B-Instruct
export STRATEGIES="original stable_first stable_first_blind canonicalize"
export MUTATION_TYPES="chunk_reorder typo formatting synonym_substitution"
export SBATCH_GRES=gpu:a100:1
MAX_CASES=50 SKIP_MUTATION=0 SKIP_LAYOUTS=0 ./run_pipeline.sh
```

Each mutation chain starts two engines sequentially (cache off, then on), with
four layouts per engine: `50 × 4 × 2 × 2 = 800` measured requests per chain,
3,200 across the four pilots. SLURM may schedule these independent chains
concurrently; each job needs only one GPU. For the original two-layout spec,
set `STRATEGIES="original stable_first"` instead: 400 requests per pilot and
16 full-run JSONLs. The extended study produces 32 JSONLs plus their summaries.

Check `num_cases_by_relation` in each benchmark summary: this pilot should have
17 exact, 17 partial, and 16 unrelated cases per layout/cache mode. Cache-enabled
runs stop if a required reset fails or is unsupported; successful measured
records carry `cache_reset_succeeded=true`. Cache-off runs do not require reset.
Older vLLM reset APIs without a return value count normal completion as success.

Once all pilot chains finish, run the CPU-only checker on the login node with
the repo environment active. These commands assume the default scratch root;
use the same custom root as the run if overridden:

```bash
export MODEL_TAG=Llama-3.1-8B-Instruct
ROOT=$SCRATCH/prefix_caching/$MODEL_TAG
.venv/bin/python -m analysis.check_pilot \
  --input-paths "$ROOT"/benchmark_results/rag_{chunk_reorder,typo,formatting,synonym_substitution}_{original,stable_first,stable_first_blind,canonicalize}_cache_{off,on}.jsonl \
  --layouts original stable_first stable_first_blind canonicalize \
  --full-cases 3000 \
  --output-path "$ROOT/analysis/pilot.check.json"
```

For the two-layout study, remove the other two names from both the file list
and `--layouts`. The checker reports missing conditions, references, empty
outputs, reset outcomes, QA EM/F1, and measured request/loop timings. Its default
5% empty-output threshold is an adjustable pilot screen, not an accuracy target.
Exact-reuse mean TTFT gain must be positive and exceed the same layout's control
mean. Unrelated requests share some boilerplate; do not require their gain to
be exactly zero. Inspect full-run confidence intervals before making claims.

`estimated_measurement_seconds_by_mutation` extrapolates the measured loop:

```
per-job measurement time = full cases × sum(seconds per case for each layout/cache mode)
allocation time         = measurement time + both engine startups + warmup + output writing + headroom
```

Unlike summing request latency alone, this includes per-case resets, overlap
calculation, and scoring. Measure startup separately from job logs. Choose
`SBATCH_TIME` from the slowest mutation's estimate and observed overhead, or
submit mutation types separately with individual limits. No measured 8B limit
is available yet.

`SBATCH_TIME=06:00:00` in the registry is a **placeholder chosen to be safely
large**, not a derived value. It exists so a first run is not killed by the
`02:30:00` default; it is not evidence that 3000 cases fit.

Archive the pilot before the full run: benchmark filenames are reused. This
example creates a new directory and stops if it already exists:

```bash
mkdir "$ROOT/pilot_50" && cp -a "$ROOT/benchmark_results" "$ROOT/analysis" "$ROOT/pilot_50/"
```

Set and export the measured `SBATCH_TIME` first, then reuse the pilot's mutation
and layout files with the same model, mutation list, and four strategies:

```bash
MODEL_TAG=Llama-3.1-8B-Instruct \
STRATEGIES="original stable_first stable_first_blind canonicalize" \
MUTATION_TYPES="chunk_reorder typo formatting synonym_substitution" \
MAX_CASES= SKIP_MUTATION=1 SKIP_LAYOUTS=1 ./run_pipeline.sh
```

Unset/empty `MAX_CASES` runs all available pairs. If 1,000 mutation records
survive filtering there are 3,000 pairs per layout/cache mode; synonym filtering
can leave fewer. Record actual counts, coverage, EM/F1, empty-output rate, TTFT
and control CIs in `FINDINGS.md` after collecting the artifacts. The two new
layouts have no measured GPU result yet, and 8B staging/pilot/full-run tasks
remain pending until those steps run on Alliance.

### Downloading a gated model

`prep_login.sh` handles this; the manual form is only for recovery.

```bash
# 1. Accept the license at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
# 2. Then, on a login node:
export HF_TOKEN=<your token>
MODEL_TAG=Llama-3.1-8B-Instruct bash prep_login.sh
```

Staging fails before attempting the download if `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`) is unset. `Qwen2.5-7B-Instruct` is ungated if the
license step is undesirable — it would need a registry arm added.

Manual equivalent:

```bash
export HF_HOME="$PROJECT_ROOT/hf_cache"
export HF_HUB_DISABLE_XET=1
hf download meta-llama/Llama-3.1-8B-Instruct \
  --local-dir "$PROJECT_ROOT/models/Llama-3.1-8B-Instruct"
```

### Models are analyzed separately, not compared

Each model filters its own example set, because the budget is applied with that
model's tokenizer and vocabulary size changes how the same text tokenizes. The
two runs therefore use **different prompt subsets** and are not directly
comparable case-for-case. This is intended: results are namespaced per model and
analyzed independently. Nothing in `analysis/` carries a model dimension.

## Known operational hazards

- `MODEL_TAG` must be set on every stage. It is pinned into the child-job
  environment by `run_pipeline.sh`, but a bare `sbatch submit_*.sh` re-resolves
  the default tag and writes into the wrong namespace.
- `SBATCH_GRES=gpu:1` does not guarantee a ≥40 GB device for the 8B model. See
  [GPU size is not enforced by the request](#gpu-size-is-not-enforced-by-the-request).
- `HF_HUB_OFFLINE=1` on compute nodes: any asset not pre-cached on the login
  node fails at job start.
- vLLM version is pinned to the cluster wheelhouse, not PyPI. `AsyncEngineArgs`
  fields drift across versions; `vllm_backend.py` filters kwargs against the
  installed dataclass rather than assuming a schema.
- `$SCRATCH` is subject to purge policy. Sync results to `outputs/` or off-cluster
  before they expire.
- The benchmark resets the prefix cache between every `(base, followup)` pair so
  the `unrelated_control` baseline is not contaminated by earlier cases.
- The processed example set carries no provenance record; only the
  `prepare_data.sh` stdout identifies the tokenizer and budget used.
- Analysis figure defaults describe TinyLlama on an A100. Pass `--n-params`,
  `--model-label`, `--gpu-peak-tflops`, and `--gpu-label` to `plot_report.py`
  for any other configuration.

## Controlled adjacent-batch locality and total KV budgets

This separate study has **192 conditions**: total KV budgets 2/4/8/16 GiB ×
completed batch sizes/concurrency caps 8/16/32/64 × previous-batch context reuse
20/50/80% × question-first (`original`) or shared-text-first
(`stable_first_blind`) × cache off/on. Each condition contains **1,024 total
requests**, including its first cold batch. A condition owns one GPU; the Slurm
array permits at most eight independent conditions simultaneously. These are
complete batch waves, unlike the earlier continuously refilled mixed-traffic
experiment.

The KV budget excludes model weights and other runtime workspace. It is shared
by active requests and retained reusable prompt/answer blocks; it is not a
reserved prefix-cache allocation. Runs use the staged Llama-3.1-8B-Instruct,
BF16, temperature 0, maximum model length 2,048, at most 64 generated tokens,
native asynchronous scheduling and chunked prefill, and 2,048 maximum batched
tokens. There is no CPU or KV offload. Warmup is disjoint, followed by exactly
one pre-study reset; there are no resets between batches. First-batch requests
can still share fixed headers or other prefixes with one another.

The immutable approved pool is
`/scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/pools_v2/manifest.json`
(SHA256 `9a90b9f65db1d8cae1578b84fce7acabe4b661aa5c285465d1f2ad336e03d1bb`).
**Do not use `pools_v1`**: it was superseded after a synonym edit corrupted a
named title. The approved pool contains 1,024 distinct context families and
five query variants per family: two typos, two internal-whitespace variants and
one anchored synonym edit, each made from the original query. Both layouts use
the same passages. All 6,144 candidate inputs have exactly one BOS token and
six distinct model-input sequences per family.

Selection scanned 27,261 inputs and rejected 26,237 as synonym-ineligible. The
selected subset concentrates on authorship and event dates. Edits are intended
to preserve meaning; preserved model answer quality has not been established.
Do not generalize this sample to all RAG queries. Fixed chat/section headers
remain present: the pool's global prefix is 49 tokens in question-first and 66
in shared-text-first (48/64 complete tokens at block size 16). Analysis reports
this header contribution separately; additional cached prefix is not
necessarily passage text in question-first.

### CPU preparation and freezing

Use the existing approved pool for this run. The commands below select the
correct model explicitly; the general pipeline default is TinyLlama.

```bash
export PROJECT_ROOT=/home/fjavid/work/prefix_caching
cd "$PROJECT_ROOT"
export MODEL_TAG=Llama-3.1-8B-Instruct
export MODEL_PATH="$PROJECT_ROOT/models/$MODEL_TAG"
export SCRATCH_ROOT=/scratch/fjavid/prefix_caching_locality
export VENV_DIR="$PROJECT_ROOT/.venv"
source pipeline_config.sh
load_modules
activate_venv
set_offline_env
export LOCALITY_ROOT="$SCRATCH_ROOT/$MODEL_TAG/locality"
export LOCALITY_MANIFEST="$LOCALITY_ROOT/pools_v2/manifest.json"
```

For a future replacement pool, choose a **new, nonexistent** output directory;
never overwrite an approved pool. This CPU-only command records the selection,
mutations, exact token IDs and all 12 traces:

```bash
python -m prompt_mutation.build_locality_pool \
  --input-jsonl /scratch/fjavid/prefix_caching_mixed/Llama-3.1-8B-Instruct/processed/rag_examples.jsonl \
  --tokenizer-path "$MODEL_PATH" --output-dir "$LOCALITY_ROOT/pools_next" \
  --num-bases 1024 --total-requests 1024 --concurrency-caps 8 16 32 64 \
  --reuse-percents 20 50 80 --order-seeds 0 --mutation-seed 0 \
  --max-model-len 2048 --max-new-tokens 64
```

Each trace retires the oldest families first, randomizes equal-age ties and
batch order, and introduces globally new families in the remaining slots.
Retained families use unused variants; retired families never return.
Cumulative rounding keeps aggregate overlap within half a request of its
fractional target. This is controlled **bounded-age locality**, not uniform
retention sampling. Inspect mutation samples before approving a replacement.

Freeze matrices only after source changes and their reviews are finished:

```bash
python -m inference_benchmark.locality_matrix freeze \
  --manifest "$LOCALITY_MANIFEST" --model-name "$MODEL_PATH" \
  --order-seed 0 --pilot --max-parallel 8 \
  --output-dir "$LOCALITY_ROOT/pilot_seed0_01"
python -m inference_benchmark.locality_matrix freeze \
  --manifest "$LOCALITY_MANIFEST" --model-name "$MODEL_PATH" \
  --order-seed 0 --max-parallel 8 \
  --output-dir "$LOCALITY_ROOT/sweep_seed0_01"
```

The pilot has 16 complete conditions: budgets 2/16 GiB, caps 8/64, 80% reuse,
both layouts, cache off/on. It uses the same 1,024-request traces as the full
study. Matrix freezing validates the pool, records source/runtime/model
identity, and starts no GPU jobs. A changed source file after freezing requires
a fresh matrix directory. Committing unchanged source bytes does not change
the frozen source hashes. Keep the pool and matrices immutable while jobs are
queued or running. Narval changes remain uncommitted for the user to push later.

### GPU pilot and full launch — deferred until the user's run instruction

No locality GPU inference has been validated yet. The following commands are
for the next authorized run, beginning with the pilot:

```bash
export SBATCH_GRES=gpu:1
export SBATCH_TIME=00:30:00
export LOCALITY_MAX_PARALLEL=8
LOCALITY_CONDITIONS="$LOCALITY_ROOT/pilot_seed0_01/conditions.json" bash run_locality.sh
```

Analyze the pilot after its array finishes. Inspect complete raw validation,
actual allocation, first-admission mappings, reset/drain evidence, output
lengths, cache-off zero hits, pressure counters and the figures before the full
launch. Evictions and preemptions are expected pressure measurements; their
presence alone does not invalidate a condition or automatically stop the study. The 30-minute per-condition limit is a starting allocation; use pilot
wall times to revise it if necessary. After the pilot passes validation:

```bash
LOCALITY_CONDITIONS="$LOCALITY_ROOT/sweep_seed0_01/conditions.json" bash run_locality.sh
```

Both launchers use `--nodes=1 --ntasks=1 --gres=gpu:1` per array task, with eight
CPUs and the model's configured host memory. `%8` is the maximum simultaneous
conditions, not eight GPUs per condition. A worker refuses inference outside a
Slurm GPU allocation and verifies frozen source/runtime/model identity before
engine startup. The launcher does not submit an automatic analysis job.

### CPU analysis and scientific figures

Set `LOCALITY_RUN_DIR` to the pilot or full directory. Analysis needs the raw
request JSONL, `summary.json`, `pressure.json` and pressure sample JSONL for each
condition, as well as the unchanged pool manifest and candidate request file.

```bash
export LOCALITY_RUN_DIR="$LOCALITY_ROOT/pilot_seed0_01"  # or sweep_seed0_01
python -m analysis.analyze_locality \
  --conditions "$LOCALITY_RUN_DIR/conditions.json" --manifest "$LOCALITY_MANIFEST" \
  --output "$LOCALITY_RUN_DIR/analysis.json"
python -m analysis.plot_locality \
  --analysis "$LOCALITY_RUN_DIR/analysis.json" \
  --conditions "$LOCALITY_RUN_DIR/conditions.json" --manifest "$LOCALITY_MANIFEST" \
  --output-dir "$LOCALITY_RUN_DIR/plots" --phase both
```

An incomplete analysis is written and exits 1, listing pending, running, failed
and invalid conditions and their unmatched pairs. Plotting such a report keeps
gaps at requested factor levels and exports all condition states. The pilot
uses only its requested facet levels; it is not presented as an incomplete
192-condition sweep.

The default `--phase both` produces separate all-request and post-first-batch
figures. `--phase all` or `--phase post_first` selects one. All-request rates
use the 1,024-request study makespan. Post-first rates use 1,024 minus the batch
size requests, from the second batch's start through final study completion,
including between-batch bookkeeping. Request percentiles are computed from raw
observations; neither rates nor percentiles are averaged across batches.
Whole-condition pressure counters and sampled occupancy are exported separately
because no counter snapshots establish a post-first pressure interval.

Figures show matched off/on TTFT p95, latency p95, requests/s, output tokens/s,
benefit percentages and admission cache breakdown, separately for each layout.
Positive benefit means improvement: `100*(on/off-1)` for throughput and
`100*(1-on/off)` for times. First-admission reuse is split into common-header
full blocks and additional prefix; native-final cache counts remain a separate
diagnostic and can change either way after preemption/readmission. TTFT means
submission to first streamed token; latency means submission to completion,
including engine queueing. These one-seed results are descriptive, without CIs.

`plots/index.html` links PNGs, individual PDFs, a combined PDF, absolute metric
and paired-benefit CSVs, batch timings, whole-condition pressure, all condition
states, exact plotted-data JSON and input/source/software provenance. Tables
include p50/p95/p99, output lengths, achieved reuse and unique context counts.
Synthetic previews are explicitly labeled and are not study results.
