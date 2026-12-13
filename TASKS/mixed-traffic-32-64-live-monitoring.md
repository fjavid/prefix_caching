# Task: Extend mixed traffic to concurrency 32/64 and monitor overload

Date: 2026-12-09. Style contract: MVP.
Status: both coding batches implemented, validated, and accepted by fresh
Claude review. Synced to Narval; C32/C64 GPU smoke passed. Full sweep array
`11924637` is running with up to eight GPUs; analysis `11924665` follows it.
Full research results remain pending.

## Source spec

The user approved adding concurrency 32/64 to the full sweep, allowing up to
eight independent GPU jobs, inspecting partial results, and stopping sustained
overload rather than stopping merely because KV memory is full. Publication
ideas are saved but deferred in
[the research plan](cache-pressure-batching-study.md#publication-directions-deferred).

## Overall goal

Run one seed-0 sweep on the four existing immutable request pools with
concurrency 1/4/8/16/32/64, cache off/on, and both existing layouts. This is
**96 conditions and 624,000 measured requests before any early stopping**.
Make progress visible and preserve deliberately stopped cases in the report.

## Existing evidence and reusable inputs

- Branch: `study/mixed-traffic-concurrency`; continue here.
- The four full pools and the 240-request pilot pool are already prepared on
  Narval. Do not download, regenerate, or mutate them for this extension.
- Narval root: `/scratch/fjavid/prefix_caching_mixed/Llama-3.1-8B-Instruct/mixed`.
  Full inputs: `pools_v1/manifest.json`; successful pilot: `pilot_02/analysis.json`.
- Diagnostic `11897698`, pilot array `11898500`, and analysis `11898694` passed.
  The pilot covers 16 conditions / 3,840 requests, with genuine concurrency,
  allocation eviction under cache-on, zero cache-off hits, and no preemptions.
- A reviewed telemetry repair buffers full samples and publishes them after
  engine shutdown. Preserve this repair, currently present in the working tree.
  Repeated scheduler writes to shared storage previously consumed about 26%
  of diagnostic makespan; the repaired pilot's measured observer fractions
  were about 0.12–0.23%. Do not reintroduce that measurement distortion.

## Global constraints

- One full condition and one independent 2 GiB KV pool per GPU; no sharding
  one request trace across GPUs. Up to eight simultaneous single-GPU jobs,
  subject to Slurm/account availability.
- Keep Llama-3.1-8B-Instruct, BF16, max context 2,048, max output 64, native
  scheduling, chunked prefill, and 2,048 scheduled tokens per step. Client
  concurrency is a cap, not a guarantee of a fixed physical batch size.
- Preserve the exact frozen requests/order across compared conditions. One
  reset after warmup; no sorting related requests, intermediate resets,
  active/retained quotas, or native scheduling-policy changes.
- Current scope is one seed, one model, one total KV budget, and the existing
  Natural Questions pools. More seeds, models, datasets, budgets, new control
  policies, and publication experiments remain deferred.
- Do not stage, commit, or push unless explicitly instructed. Freeze a new
  condition matrix after all source changes are synced; never alter sources
  while its jobs are pending/running. Existing pilot results remain historical
  evidence and are not relabeled as results from the revised code.

## Batches

### Batch 1: Expanded matrix and eight-job launch

Status: implemented; targeted tests passed; accepted by fresh Claude review.

Scope:

- `inference_benchmark/benchmark_mixed_traffic.py`
- `inference_benchmark/mixed_traffic_matrix.py`
- `run_mixed_traffic.sh`
- `analysis/analyze_mixed_traffic.py`
- Relevant mixed runner/launcher/analysis tests and `RUNBOOK.md`.

Implementation steps:

1. Extend accepted concurrency caps to 1/4/8/16/32/64 and forward the selected
   cap to `max_num_seqs`. Preserve the fixed KV and token-scheduling budgets.
2. Generate 96 unique full conditions, or 24 conditions for the existing small
   pool when pilot mode is explicitly selected. Keep trace membership/order
   independent of the chosen concurrency.
3. Allow an eight-task Slurm throttle by default, with a small override for six
   if needed. Each task still requests exactly one GPU and its own output path.
   Prefer queuing the matching C16 baseline conditions early; condition launch
   order must not change request order within any trace.
4. Remove the analyzer's hard-coded 16-cell pilot / 64-cell full-sweep runtime
   assumptions. Derive projections from the actual covered conditions and
   requested parallel-job limit. Do not extrapolate missing 32/64 measurements
   from the old pilot or silently present a subset estimate as the whole sweep.
5. Update commands/counts and source-provenance handling as needed. Use explicit
   `--dependency` arguments for dependent jobs; the earlier attempted
   `SBATCH_DEPENDENCY` environment setting was ignored by Slurm.

Validation:

- One end-to-end matrix/launcher fixture proves 96 unique conditions,
  `0-95%8`, one GPU per task, complete trace ownership, and all six caps.
- A simulated trace with at least 64 requests checks bounded submission at
  32/64 without losing or duplicating requests. Native memory admission may
  keep fewer than 64 sequences active; do not require physical batches of 64.
- Check runtime arithmetic on a small known fixture and preserve interpretation
  of the existing four-cap pilot through the same manifest-based logic.
- Run the mixed CPU tests, shell syntax checks, and whitespace checks. Use a
  fresh Claude review before starting the next batch.

Acceptance criteria: code can freeze and dispatch the expanded matrix with
the agreed budgets, and its reports do not invent unmeasured runtime evidence.

### Batch 2: Live progress and auditable stopped conditions

Status: implemented alongside the matrix changes in separate file scopes;
full-suite validation passed; accepted by fresh Claude integration review.

Scope:

- `inference_benchmark/mixed_telemetry.py`, `mixed_scheduler.py`, and
  `benchmark_mixed_traffic.py`; configuration/worker integration only as needed.
- `analysis/analyze_mixed_traffic.py` and a small progress-reading helper if
  needed. No dashboard, monitoring service, or automatic admission controller.
- Focused telemetry/progress/analysis tests and runbook instructions.

Implementation steps:

1. Publish compact progress periodically, initially every 30 seconds, with
   condition identity/timestamps, completed requests, measured elapsed time,
   prompt/output/cached-token counts, preemptions, allocation evictions, and
   active/reusable/unused/reserved KV block counts. Exclude warmup and startup.
2. Keep full occupancy samples buffered until shutdown. Prefer node-local live
   state with infrequent publication to the shared output directory; measure
   live-publication cost separately. Do not add shared-storage writes to every
   scheduling step or request. Live snapshots are provisional and must never
   masquerade as the final drained telemetry.
3. Expose fixed-window requests/s, output tokens/s, TTFT and request latency
   alongside pressure counters. Output lengths remain visible so differences
   in generation length are not mistaken for cache improvements.
4. Let the operator/assistant inspect progress and apply the recorded stopping
   rule below. Before cancelling a specific Slurm array task, save a stop
   record identifying that condition, its completed-request count, observed
   windows, baseline, reason, time, and policy thresholds. No always-running
   cancellation daemon is needed for the first sweep.
5. Distinguish pending/running, completed, deliberately stopped, and failed
   conditions in partial reports. Cancelled jobs may lack final telemetry;
   preserve that fact. Keep partial throughput separate from complete-trace
   comparisons. Account for all 96 cells without calling stopped cells complete.
6. Reuse the existing analyzer for completed cases as results arrive. Preserve
   failure/incomplete reporting and provisional frontier labels while cells
   are missing; write final analysis after all array tasks reach terminal states.

Proposed operational stopping rule to freeze before submission:

- A full KV pool, allocation-driven eviction, or prefill on a new cache miss
  is **not** a stopping condition.
- Ignore the first 60 measured seconds for performance-based stopping. Flag
  C32/C64 for review after three consecutive 60-second windows show increasing
  preemptions, requests/s at least 20% below a completed C16 baseline, and no
  improvement in p95 TTFT or p95 request latency. Match pool, layout, cache mode,
  seed, model, source, and budgets; the 240-request pilot is not a matched
  baseline for a full pool. Inspect output-token rates/lengths before cancelling.
- If a matched baseline is not yet complete, defer that comparative decision.
  Independently flag a stall when no request completes for 180 measured seconds
  while preemptions continue increasing. Startup time is never part of this test.
- These are resource-saving stop criteria, not proof about complete-run
  performance. Retain stopped cases as censored overload observations. Record
  thresholds in launch metadata; do not change them opportunistically mid-run.

Validation:

- A meaningful CPU trace covers live progress, a healthy full cache with no
  stop flag, sustained preemption/degradation, a stall, and an explicitly
  stopped condition that remains excluded from complete-run metrics.
- Verify that live publication is rate-limited, final samples/counters remain
  complete after shutdown, and source/trace matching still rejects drift.
- Run the full CPU suite once shared changes are complete; run shell/CLI and
  whitespace checks. Obtain fresh Claude review. Blockers go to a fresh Codex
  repair agent; repeat at most four review/fix rounds before escalation.

Acceptance criteria: partial progress is inspectable with measured low overhead,
healthy occupancy is not classified as overload, and stopped/failed runs are
visible without contaminating complete-run comparisons.

## Final readiness and execution

1. Complete and review both batches on the existing study branch. Reuse the
   staged model/environment and immutable `pools_v1` files.
2. Sync the reviewed source and verify hashes on Narval; freeze a fresh seed-0
   96-condition matrix and stopping-policy metadata in a new run directory.
3. Check launch commands/resources and request up to eight independent GPUs.
   The original pilot's slowest projected 8,000-request condition was about
   1.29 hours, but C32/C64 timings are unknown; retain a finite per-job time
   limit and monitor those cases rather than assuming higher concurrency is faster.
4. Start the full sweep with the agreed monitoring. Inspect the first completed
   lower-concurrency baselines and early C32/C64 progress as operational checks.
   A second complete 24-condition pilot grid is not a prerequisite. If a small
   allocated-GPU smoke check is needed for new telemetry plumbing, keep it short
   and separate from research results.
5. Review completed conditions incrementally; record/cancel only conditions
   satisfying the stopping policy. Use explicit `afterany:<array_id>` for final
   CPU analysis, so failed/stopped cases are still reported.

No further dataset generation, new branch, literature work, or publication
extension is needed to prepare this run. The additional high-concurrency runtime
remains unknown; the old 24.23 GPU-hour estimate covers only the four-cap subset.

## Review history

- Codex implementation completed for both batches; 79 CPU tests pass.
- Fresh Claude integration review round 1: no blockers. Reviewed scheduling,
  source identity, live/final telemetry separation, shutdown API, projection
  arithmetic, and stopped-result exclusion. No repair round was needed.
- Synced all 18 changed/new files to Narval after verifying their previous
  hashes. Backup: `mixed/logs/before-expanded-sync-20261210.json.gz`.
- Narval CPU suite: all 79 tests pass with inherited shell initialization and
  task-specific pipeline overrides removed from the test subprocess. The first
  attempt exposed six test-fixture environment conflicts; no source repair was
  needed. Logs: `mixed/logs/expanded-cpu-tests-isolated.log`.

## Final acceptance criteria

- A frozen 96-cell matrix with all agreed settings and up to eight GPU tasks.
- Visible live progress without the previous shared-filesystem telemetry cost.
- Explicit completed/stopped/failed/pending coverage and trustworthy full-run
  metrics. No fabricated complete results after early cancellation.
- Publication directions remain saved and deferred.

## Execution record: 2026-12-10 UTC

- All 79 CPU tests pass locally and on Narval with the test environment isolated.
- All 70 source hashes in the frozen full matrix match the reviewed checkout.
- Operational smoke `11924410`, indices 12/13: C32/C64, original layout, cache
  on, 240 requests each. Both completed with validated drained telemetry;
  observed client peaks 32/64; allocation evictions 6,394/6,476; preemptions 0/9.
  Measured observer fractions were about 0.20%/0.19%, not an A/B overhead test.
  Runs lasted about 12 seconds. Periodic live publication was subsequently
  verified on full C16 cases past 60 measured seconds, with updated native counters.
- Full run: `mixed/sweep_seed0_01/conditions.json`, array `11924637`,
  `0-95%8`, one A100 per condition, 64 GiB host RAM, two-hour task limit.
  The first eight C16 baseline tasks were observed running.
- CPU analysis job `11924665`: one CPU, 8 GiB host RAM, 15-minute limit,
  explicit `afterany:11924637`. It writes `sweep_seed0_01/analysis.json` and
  reports incomplete/stopped/failed cases without treating them as complete.
- `submission.json` records jobs/provenance; `stopping_policy.json` freezes
  the existing operator-assisted thresholds. There is no cancellation daemon.
- Changes are synced and left uncommitted for the user to push from Narval.
  Do not edit source files while the frozen jobs are pending/running.
