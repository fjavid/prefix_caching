# Task: Controlled KV budgets and populate-then-query experiments

## Source spec

User-approved direction in this conversation: expose both vLLM memory controls;
populate the cache with bases, then issue followups; limit the working set so
the whole trial fits. Base/followup labels describe the workload, not the
engine's lookup rules. CacheBlend and combined layouts are excluded. Agentic
workloads are outside the current scope.

Style contract: MVP. One GPU, sequential requests, existing RAG inputs. No new
cache implementation, model downloads, or dependency changes in local batches.

## Overall goal

Measure actual cache reuse and query latency at explicit KV-memory budgets,
with evidence that the admitted trial fits. Retain the existing isolated-pair
experiment as a separate protocol. Keep configured limits distinct from the
engine's actual allocated blocks/bytes.

## Global constraints and experiment design

- The pairwise and population runners are separate. Disabling pairwise resets
  does not turn that runner into populate-then-query.
- A trial warms up the engine, clears reusable cache state, sends all selected
  bases, then sends all selected followups without a reset between phases.
  Reset again before the next independent trial/layout. Use fresh engines when
  changing cache mode or memory allocation.
- In the new protocol, use one base/followup per selected mutation record.
  Do not concatenate the old exact/partial/unrelated case groups: an unrelated
  source whose base was populated is no longer an uncached negative control.
- Budget for unique prefix blocks from both phases, block rounding, retained
  generated-token blocks, and active decoding workspace in the KV pool. A
  bound based only on the populated bases is insufficient.
- Infer KV bytes per block from the resolved model/KV dtype and engine block
  geometry. Do not assume all models use 128 KiB/token or all engines use
  16-token blocks. Start with the registered dense/GQA models and TP=1.
- Deduplicate blocks by the complete preceding prefix and current block's
  tokens, not by a chunk's text alone. Use engine-visible tokenization.
- For a matched budget comparison, select a common set of source IDs that fits
  the smallest budget across all selected layouts. Keep request order fixed
  across cache modes/budgets within each repeat. Report actual selected counts.
- A separate capacity-sizing report may find the maximum admitted record count
  per budget; do not treat different admitted sets as a paired latency comparison.
- All-fit runs need not get faster at larger budgets: unchanged hit rates are
  an expected result. Eviction/mixed-traffic experiments are a later stage.
- Preserve missing-reference handling. Latency measurements do not require
  verified answers for meaning-changing followups; accuracy claims do.
- Never pool protocols or independent repeats into the existing per-case CIs.
- Alliance is available for user-submitted GPU runs. Google Cloud can use the
  same Python entry points when the VM is available; its portable launcher
  remains deferred. Compute-node assets must be staged in advance on Alliance.

## Batches

### Batch 1: Expose memory controls

Status: implemented; CPU validation complete; actual GPU allocation unverified.

Scope: `BackendConfig`, `BackendBase`, both vLLM construction paths, Python CLI,
`pipeline_config.sh`, pipeline exports, and the benchmark submission script.

Behavior:
- `GPU_MEMORY_UTILIZATION` / `--gpu-memory-utilization`, default 0.85.
- `KV_CACHE_MEMORY_BYTES` / `--kv-cache-memory-bytes`, default unset.
- An explicit byte budget takes precedence over the fraction for KV sizing.
- Both values appear in the benchmark backend summary. An unset byte limit is
  omitted from engine arguments, preserving automatic sizing.

Validation: targeted CPU checks cover CLI/config/engine argument forwarding,
both engine paths, summary persistence, and shell argument/export propagation
using stubs. No allocation or inference result is implied by those checks.

### Batch 2: Capacity admission and observed reuse

Status: implemented and CPU-validated; actual worker capacity/reuse telemetry
requires the Alliance GPU pilot.

Scope: backend results/capacity reporting and a deterministic admission helper.

Implementation:
1. Expose actual cached-token counts from generation results, retaining unknown
   as unknown. Keep theoretical prefix overlap as a separate metric.
2. Read the allocated KV pool/block geometry from the running engine and record
   the resolved KV dtype. Version-specific access must be GPU-validated.
3. Compute a conservative complete-trial KV bound from tokenized base/followup
   prompts plus the maximum allowed generation. Admit a reproducible common
   subset, or reject a configuration that cannot fit even one record.
4. Require capacity and reuse telemetry for a certified all-fit run; do not
   silently substitute requested memory or theoretical hits as measurements.

Validation: known-size synthetic traces with shared prefixes, distinct
contexts, block rounding, and generation headroom. Check that the admitted
bound never exceeds the test pool and selections match across conditions.

### Batch 3: Two-phase runner and analysis

Status: implemented and CPU-validated. Separate CLI, persistent common selection,
request records, matched analysis, and Alliance sweep script are available.

Scope: a populate-then-query runner/CLI, request-level records, scoped analysis,
SLURM wiring, and run instructions. Preserve the pairwise CLI's default behavior.

Implementation:
1. Execute population and query phases with a single reset at the trial
   boundary, after engine warmup. Save each request's phase, event index,
   source ID, timings, token counts, observed reuse, and answer-quality fields.
2. Record population cost separately from query latency. Save protocol, trace
   seed/hash, requested and actual budget, selected IDs, admission bound, and
   evidence supporting the all-fit condition.
3. Analyze cache-on/off queries using matched source IDs and configurations.
   Report hit-token fractions and TTFT p50/p95, plus QA/empty-output coverage.
   Do not label warmed unrelated sources a noise floor.
4. Check observed reuse against the prefixes known to have been populated;
   unexplained misses invalidate the no-eviction claim and require investigation.
   Engine eviction events, when available, provide additional evidence.

Validation: one simulated end-to-end budget sweep; verify all bases precede
queries, no intervening resets, matched traces/IDs, correct phase accounting,
and rejection of incomplete capacity evidence. Confirm pairwise regressions.

### Batch 4: GPU pilot and budget sweep

Status: pending; user runs on Alliance or an available Cloud VM.

Update, December 8: the user reported a successful Narval single-batch pilot
with four pairs, original/chunk_reorder, a 2-GiB BF16 allocation, reset/retention
checks passed, and zero cache-off hits. The larger matrix remains pending.

1. Stage compatible code, weights, and data. Record GPU/runtime versions.
2. Smoke-test one layout and one mutation with an explicit budget, checking
   successful reset, real allocated capacity, nonzero exact-prefix reuse, and
   correct missing-suffix behavior. Test automatic sizing separately.
3. Candidate explicit budgets: 2, 4, 8 GiB, subject to successful engine startup
   and the admission rule. Select a common working set for the matched sweep.
4. Expand to the four existing layouts and mutation types only after the small
   pilot succeeds. Use named repeat directories and alternate cache-mode order.
5. Compare population costs, query latency, actual reused tokens, and QA scores.
   Record actual runtime before scheduling larger repeats.

Runtime sizing (sequential execution):

`requests = budgets × cache_modes × layouts × mutation_types × repeats × 2 × admitted_records`

Add engine initialization, warmup, capacity checks, resets, and output writing.
Sum separately if admitted record counts differ. Startup count is budgets ×
cache_modes × mutation_types × repeats when layouts share an engine.

## TensorRT-LLM extension — deferred by the user, not implemented

Archived estimate only; outside the current implementation. If resumed after
the vLLM protocol is validated: first verify an Alliance/VM-compatible
TensorRT-LLM build, the selected model/GPU/precision, cache on/off controls,
cache reset or equivalent trial isolation, and usable streaming/reuse metrics.
Then add an adapter and backend namespacing/analysis grouping; replay identical
traces with matched model inputs, generation settings, and memory definitions.
Use comparable measurement boundaries; do not compare HTTP client latency to
an in-process engine metric as if they measured the same quantity.

TensorRT-LLM has multiple execution paths; a compiled-engine conversion step
is required only if the selected path requires it. Reset/telemetry and native
runtime compatibility are the main uncertainties. Run a small compatibility
pilot before attempting a full benchmark adapter. No installation is approved
or attempted by this plan.

## Effort estimate

Rough active engineering estimates, not measured GPU durations:
- Remaining vLLM plan/detail, implementation, CPU review: 1–2 working days.
- GPU compatibility and pilot iteration: another 0.5–1 working day with access.
- TensorRT-LLM adapter and matched GPU validation: an additional 3–7 working
  days if a compatible runtime exists; native-build/API problems can extend it.

Alliance queue waits, model staging/downloads, full experiment runtime, and VM
availability are separate. A small initial GPU allocation provides the timings
needed for an evidence-based full-sweep estimate.

## Final acceptance criteria

- Both memory controls reach the engine and are attributable in output metadata.
- Population and query phases execute in the declared order with correct resets.
- The selected complete-trial working set fits the actual KV pool under the
  conservative bound, and observed reuse supports the retention claim.
- Cache-on/off and budget comparisons use matched inputs and trace definitions.
- Pairwise and population protocols have separate outputs and interpretation.
- GPU evidence exists before a budget/configuration is reported as validated.

## Implementation handoff

The capacity and population-runner batches are implemented. The GPU pilot remains
open; no allocation, GPU cache hit, latency result or SLURM submission is claimed.
TensorRT-LLM and CacheBlend are deferred.

Files added:
- `inference_benchmark/cache_population.py`: prefix-aware complete-trial bound,
  common deterministic admission, two-phase trace and measured-hit checks.
- `inference_benchmark/benchmark_cache_population.py`: separate CLI, fixed
  selection manifest, warmup/reset boundaries, source/provenance and results.
- `analysis/analyze_cache_population.py`: matching checks and phase-specific
  latency/reuse/QA reports for one mutation sweep/repeat.
- `submit_cache_population.sh`: user-submitted Alliance sweep over increasing
  explicit byte budgets, or one automatic-sizing condition.
- `tests/test_cache_population.py`: analytical block-count checks, simulated
  two-budget/two-mode/two-layout sweep, missing-evidence failures and shell stubs.

Existing files changed in these batches: `inference_benchmark/backend_base.py`
and `vllm_backend.py` expose measured cached tokens, exact token-ID submission
and worker capacity; `benchmark_prefix_cache.py` enables the population worker
extension only when the new runner requests it; `tests/test_memory_controls.py`
checks both engine constructors and named RPC dispatch; `RUNBOOK.md`, `inference_benchmark/README.md` and
`analysis/README.md` document the protocol and GPU pilot. Pairwise defaults stay
unchanged. No new dependencies or generated-result edits.

Validation commands:
- `.venv/bin/python -B -m unittest discover -s tests`
- `bash -n submit_cache_population.sh submit_interface_benchmark.sh pipeline_config.sh run_pipeline.sh`
- Both population CLI `--help` commands and `git diff --check`.

Validation result: all 43 targeted CPU tests completed successfully; shell
syntax, CLI help and whitespace checks completed successfully. Scoped source
review found and fixed the callable-RPC serialization incompatibility: capacity
is now a named method in a vLLM worker extension, without changing serialization
settings. No remaining source-review blockers were found for these local batches.
GPU acceptance remains open.

CPU checks include the existing pairwise regressions. They use simulated
engines/stubbed shell commands, not real inference. Local vLLM 0.19.1 source
supports the chosen worker RPC/KV config/RequestOutput fields; the installed
Alliance version still needs the pilot, particularly the 0.20.0 wheel pinned in
the preparation script. Unsupported geometry or unavailable telemetry aborts.

Review scope: the files listed above, excluding unrelated agent-system edits,
earlier layout/QA changes, generated outputs, model/cache directories and `.venv`.
Review the block bound including shared ancestors, generated suffixes, duplicate
final blocks and the reserved block; exact submitted token IDs; one cache reset
per trial; fixed source selection across budgets; measured vs guaranteed hits;
and refusal to pool mismatched traces or repeats. Run the validation commands
above. Do not edit, stage, commit or push during independent review.

Git handoff: all implementation edits are uncommitted; nothing was staged or
committed. Pre-existing unrelated working-tree edits were preserved. The next
operational step is the four-source, one-budget Alliance pilot in `RUNBOOK.md`,
then exact-prefix diagnostics and the matched sweep if its evidence is complete.

## Narval deployment update

`run_pipeline.sh` now selects either `pairwise` or `populate_then_query` through
`BENCHMARK_PROTOCOL`. The population worker defaults to a four-source, 2-GiB
pilot. Mutation/layout preparation remains in dependent Slurm jobs, followed by
the population benchmark and its analysis in one GPU job. Both GPU worker
scripts reject direct execution without a Slurm job ID.

`pipeline_config.sh` resolves the checkout location, `VENV_DIR` (default
`$PROJECT_ROOT/.venv`), and scratch result/log directories. `prep_login.sh`
creates a missing cluster environment or reuses the selected existing one;
the parent/child data-preparation and Slurm jobs receive the same environment
path. No workstation environment is copied to Narval. All submissions through
the launcher direct `.out`/`.err` into `$MODEL_SCRATCH_ROOT/logs/$RUN_ID/`, with
directories created before submission. Benchmark provenance also records the
Slurm cluster and node list.

Validation: 45 targeted CPU tests completed successfully, including stubbed
login preparation from a missing environment, subsequent environment reuse,
both pipeline protocols, Slurm dependencies, scratch log paths, and GPU-worker
refusal outside Slurm. Shell syntax and whitespace checks succeeded. No real
package installation, download or Slurm submission was performed here.

Scoped source review: no remaining blockers for this deployment wiring.
Wheel/module availability and the actual GPU capacity RPC remain Narval pilot
checks. The ignore rules exclude agent tooling, review handoffs, environments,
results, model/cache assets, temporary files and job logs. Experiment specs and
task plans remain shared. The 58 previously tracked agent paths were removed
from the index. Hash/symlink checks verified every existing local copy was
unchanged, and no tracked paths now match `.gitignore`. These tracking removals
are staged; `.gitignore` and implementation edits remain unstaged for the user's
commit. Existing Git history was not rewritten. Nothing was committed or pushed.

## Approved extension: full-corpus batches (December 8)

The user approved covering up to 1,000 sources in independent cache-fitting
batches, rather than expanding only the condition matrix on one small subset.
QA cleanup remains deferred; measured prefix reuse and TTFT are the objectives.

Implementation:
- `select_batches` computes prefix-aware costs once, partitions a deterministic
  source order across all layouts, and covers each selected source once.
- `--batch-all` / `POPULATION_BATCH_ALL=1` enables this mode; the single-batch
  pilot remains the default. A manifest fixes batch membership across budgets,
  modes and repeats. An individually oversized source is an error.
- A single engine serves every batch/layout for its budget/mode. Reset before
  each batch, all bases then all followups, and preserve observed-hit checks.
- Each output row has a batch index and global event index. Summaries retain
  per-batch admission/reset evidence and counts; top-level admission is a peak.
- Analysis validates every batch and calculates request-weighted metrics.
  Existing single-trial files remain readable. Independent repeats stay separate.
- RUNBOOK contains isolated scratch paths, 1,000-candidate preparation, a
  32-source/all-budget GPU check, the full first repeat and fixed-manifest repeats.

Validation: CPU simulations cover complete source coverage, unequal batch sizes,
matched boundaries at larger budgets, one engine per condition, resets between
batches, first-request cold state, rejection of leaked cache/failed reset,
per-batch analysis evidence, legacy reports, and Slurm flag/export propagation.
No GPU inference, downloads or Slurm submissions were performed by the agent.
The new batch path's GPU validation is pending the user-run check.

Planning estimate from the user-provided pilot: 9.5015 seconds / 16 requests
= 0.594 seconds/request. The full matrix of 1,000 sources, four layouts, four
mutations, three budgets, two modes, four repeats and two phases is at most
768,000 requests: about 127 GPU-hours of request time. Use 8–12 hours/job
(16 one-GPU jobs) as a provisional planning range, excluding queue/CPU prep.
This is an extrapolation, not a measured full-study duration.

Local validation: 52 CPU tests completed successfully with
`.venv/bin/python -B -m unittest discover -s tests`. Shell syntax, the population
CLI help, five documented shell blocks (syntax only), and `git diff --check`
also succeeded. The tests include the earlier model-staging repair.

Scoped source review covered the batch planner, runner, analysis, Slurm wiring,
tests and run instructions. No blockers. Ready to commit. New GPU behavior is
pending the 32-source Narval check; no full-run timing claim is made.
Nothing was staged, committed or pushed. Earlier uncommitted staging-repair
changes were preserved.

Reviewer handoff: review `inference_benchmark/{cache_population,benchmark_cache_population}.py`,
`analysis/analyze_cache_population.py`, the population flags in
`pipeline_config.sh` / `run_pipeline.sh` / `submit_cache_population.sh`,
`tests/{test_population_batches,test_cache_population,test_run_metadata}.py`,
and the corresponding RUNBOOK/README updates. Verify complete source coverage,
fixed batch boundaries at larger budgets, real reset boundaries, per-batch
capacity checks, request weighting and legacy pilot readability. Run the CPU
test command above. Exclude model assets, caches, generated outputs and agent
tooling. Review only; do not edit, stage, commit or push.
