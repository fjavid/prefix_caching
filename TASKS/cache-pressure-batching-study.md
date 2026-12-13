# Research plan: RAG prefix reuse and batching under a fixed KV-memory budget

Date: 2026-12-09.
Status: all three coding batches implemented and accepted by Claude review on
`study/mixed-traffic-concurrency`. Alliance pools and the GPU pressure diagnostic
are validated; the 16-condition pilot and analysis passed. Concurrency 32/64
and live monitoring are implemented and reviewed. The 96-condition seed-0
sweep is running as array `11924637`, capped at eight GPU tasks; final analysis
`11924665` follows all tasks. Full research results remain pending.
Style contract: MVP.

Current execution plan: [Expanded sweep and live monitoring](mixed-traffic-32-64-live-monitoring.md).
It defines the two extension coding batches and supersedes the four-cap launch
settings in the completed implementation records below.

## Agreed direction and reduced first scope

The user agrees to start with native cache-on/off and concurrency comparisons
on the four fixed pools. This is the previously deferred eviction/mixed-traffic
study, extended to concurrent requests. Uniformly shuffle each pool; do not add
requests or introduce a second traffic pattern in the first experiment.

The two first-stage goals are (1) generate the mixed request pools and (2)
measure the joint effects of concurrency and prefix caching on throughput,
latency, and TTFT on Alliance Canada. Related questions may naturally overlap
in flight or be separated by enough other requests for eviction. Do not sort,
cluster, or deliberately bring related requests together. Shared-prefix hits
must be measured; simultaneous submission alone does not guarantee a hit.

The first deliverable includes pool construction, concurrent replay at a fixed
2 GiB KV budget, evidence of eviction, and throughput/TTFT/latency comparisons.
Keep two deployable layouts and concurrency caps **1, 4, 8, 16, 32, and 64**.
The original 1/4/8/16 pilot has passed. The immediate deliverable is one expanded
seed-0 sweep, inspecting partial results and recording deliberately stopped
overload conditions. Further seeds and broader publication experiments are
deferred; the first sweep remains preliminary.

Explicit active/retained memory partitions, burst ordering, and a separate
arrival-rate sweep are deferred extensions. A native concurrency sweep does
not implement the requested literal 0.5/1.0/1.5 GiB retention quotas.

## Implementation impact and branch recommendation

The checkout started on `main`, with only this untracked research plan.
Implementation now uses `study/mixed-traffic-concurrency`, branched from that
revision without requiring a preliminary commit. The changes are a moderate addition,
with new protocol behavior and some shared backend edits; the existing
pairwise/population results should remain reproducible on their recorded code.

The implementation adds nine Python/shell files, makes focused edits to five
existing source files, and adds six test modules plus runbook/task documentation.
Separate telemetry, diagnostic, and matrix modules account for the increase
over the original five-new-file estimate. Memory partitioning remains deferred.

| Area | Existing code to reuse | Required change |
|---|---|---|
| Mixed pools | `prompt_mutation/data_loader.py`, `RAGExample`, typo/synonym mutators | Add `prompt_mutation/build_mixed_pool.py` for fixed bases, eligible mixed variants, nested pools, stable IDs, and trace manifests. Add a query-only formatting mutation in `prompt_mutation/prompt_generator.py`. |
| Concurrent replay | `VLLMBackend._run_one_request`, streaming timing, tokenizer, cache reset/capacity | Add `inference_benchmark/benchmark_mixed_traffic.py` with a bounded number of concurrent requests on one event loop. Extend `vllm_backend.py` for concurrent access, scheduler controls, orderly shutdown, and available pressure telemetry. |
| Configuration | `BackendConfig`, `make_backend` | Forward explicit sequence/token-scheduling controls through `benchmark_config.py` and `benchmark_prefix_cache.py` if the new runner uses the shared factory. Preserve existing defaults. |
| Analysis | Percentiles, output-token counts, provenance helpers | Add `analysis/analyze_mixed_traffic.py` for matched condition comparisons, throughput from measured makespan, latency/TTFT distributions, and hits/eviction evidence. Keep the old all-fit analyzer unchanged. |
| Alliance execution | `pipeline_config.sh`, existing staged model/environment, Slurm conventions | Add a small `run_mixed_traffic.sh` launcher and `submit_mixed_traffic.sh` array worker. Prepare immutable inputs once, enumerate conditions, give each task a unique output path, and aggregate complete results afterward. |
| Provenance/tests/docs | `run_metadata.py`, simulated backends, existing test suite | Include new source/trace hashes and array task IDs as needed; test nesting, query-only mutation, actual overlap, resets, matching and rate calculations; document the new path in `RUNBOOK.md`. |

The present `cache_population.run_trial` calls synchronous generation inside a
request loop and asserts that every previously seen prefix is still retained.
Its analyzer also requires all requests to fit and to follow base/query phases.
Both assumptions conflict with mixed traffic and eviction; use a separate
protocol rather than removing the old study's checks. Reuse the low-level
async stream, not the one-request `run_until_complete` wrapper.

No new inference engine, distributed model implementation, custom allocator,
retrieval pipeline, or model training is needed. The main unknown for the
3–4-working-day estimate remains obtaining reliable eviction evidence from the
installed vLLM build. A branch isolates development; raw results must still
record source hashes/revisions and live under a separate study output root.

## Parallel execution on Alliance Canada

Use a Slurm job array of independent **single-GPU experiment conditions**.
Each task runs the full selected pool on one model replica with its own fixed
2 GiB KV pool. For the approved 96-condition first sweep, the intended array
is `--array=0-95%8` with `--gres=gpu:1` per task: at most eight conditions can run
simultaneously when resources and account limits permit. This is supported by
the [Alliance job-array documentation](https://docs.alliancecan.ca/wiki/Job_arrays).

- Freeze pool membership, mutations, layout inputs, and shuffled trace order
  before launching. Cache modes and concurrency caps receive the same trace
  for a given pool/seed. Read shared prepared inputs; write separate results.
- Parallelize across conditions or repeat seeds. Do not split one condition's
  request stream across replicas: that would split its cache history and
  change the experiment. Each task retains the one-GPU capacity model already
  supported by the backend's capacity telemetry.
- Use the same GPU model/memory class, model/runtime settings, and code on all
  workers, preferably the previously used Narval A100 configuration. Preserve
  device UUID, job/node identity, and allocation as provenance without requiring
  different workers to have the same UUID. New analysis must compare relevant
  hardware properties instead of literal GPU inventory strings.
- Let vLLM perform continuous batching on each worker. Client concurrency is
  the number of outstanding requests, not a guarantee of a particular physical
  GPU batch. Preserve the native scheduler and record actual active counts.
- Stage downloads on the login node; inference and GPU validation execute in
  allocated Slurm jobs. Array submission does not guarantee simultaneous starts.
- Eight continuously available GPUs can ideally reduce elapsed time to total
  GPU-hours divided by eight, plus startup imbalance and queue delays. The
  32/64 cases have not been measured, so the old pilot estimate does not yet
  predict the whole expanded sweep.

## Source and goal

The user requests a study of randomly interleaved original and mutated RAG
requests, prefix-cache retention, and concurrent inference under a fixed memory
budget. Measure throughput, time to first token (TTFT), and end-to-end latency.
The proposed workload has 4,000 base prompts and four augmentation levels:
1,000, 2,000, 3,000, or 4,000 additional mutated prompts. Include query typos,
query formatting, and synonym substitutions. Exclude passage reordering,
meaning-changing mutations, scientific prompts, and LLM-generated mutations.

Research question: under what combinations of prefix layout, concurrency,
and repeated-question frequency does retaining previous KV computation improve
the throughput/latency frontier at a fixed GPU KV-memory capacity?

## Baseline before this implementation

- `TASKS/cache-population.md:45` explicitly places eviction/mixed-traffic
  experiments in a later stage. `RUNBOOK.md:380` repeats that deferral.
- `inference_benchmark/inference_runner.py` implements isolated sequential pairs.
- `inference_benchmark/cache_population.py:make_trace` shuffles source order but
  still puts every base before every mutation. `select_batches` makes groups
  that fit the smallest memory budget; `run_trial` resets before each group.
- Before this implementation, the repository had no GPU-tested randomly mixed,
  capacity-exceeding concurrent-request experiment. The completed pilot is
  recorded at the end of this plan.
- The December 9 read-only Narval inspection verified first-repeat jobs
  11807796–11807799, commit `4351635cba32a5c1271fb5fe81c422605133b353`.
  All 96 result files and 167,280 requests passed the existing population
  analysis. These are evidence for the all-fit protocol only.
- That run used Llama-3.1-8B-Instruct, A100-SXM4-40GB, BF16 KV,
  `vllm==0.20.0+computecanada`, and 16-token blocks. Its three non-synonym
  mutation datasets had 1,000 records; synonyms had 485 because 515 questions
  contained none of the generator's 86 dictionary keys.

## Literature assessment

The broad combination of prefix caching and batching is established. This is
worth testing as a controlled workload and memory-policy study, but a finding
that prefix caching helps is not by itself a novel contribution. A useful
contribution would identify a reproducible crossover, explain it with block
occupancy and reuse distance, or derive a policy that improves on native dynamic
allocation. This targeted literature check does not establish publication novelty.

Sources read on December 9:

1. [SGLang / RadixAttention](https://arxiv.org/html/2312.07104), especially
   RadixAttention, cache-aware scheduling, and section 6.3. Cached tokens and
   active requests share a pool. It studies cache reuse with continuous
   batching and reports that sharing can increase batch size, rather than
   necessarily competing with it.
2. [BatchLLM](https://arxiv.org/html/2412.03594), especially sections 2–3.
   Studies shared-prefix batched inference, premature LRU eviction, request
   ordering, and memory-centric token batching. Its main setting is offline
   throughput; queue-inclusive RAG latency under controlled mutations and
   memory pressure is a more specific question for this project.
3. [Hydragen](https://arxiv.org/abs/2402.05099). Optimizes attention over shared
   prefixes across concurrently decoded sequences. It establishes that prefix
   sharing and batching can be complementary; implementing its kernels is out
   of scope.
4. [vLLM prefix-cache design](https://docs.vllm.ai/en/v0.20.0/design/v1/prefix_caching/)
   and [engine arguments](https://docs.vllm.ai/en/v0.20.0/configuration/engine_args/).
   `kv_cache_memory_bytes` limits the whole KV pool; `max_num_seqs` limits
   concurrent sequences and `max_num_batched_tokens` limits tokens per scheduler
   iteration. The last two are not memory partitions.
5. vLLM v0.20.0 source:
   [cache configuration](https://github.com/vllm-project/vllm/blob/v0.20.0/vllm/config/cache.py),
   [scheduler configuration](https://github.com/vllm-project/vllm/blob/v0.20.0/vllm/config/scheduler.py),
   and [block pool](https://github.com/vllm-project/vllm/blob/v0.20.0/vllm/v1/core/block_pool.py).
   Unreferenced cached blocks remain in the free queue and can be evicted when
   allocating active requests. No independent retained-prefix byte quota was
   found in these configuration surfaces. The installed Alliance build must
   still be checked before an engine patch is designed.

## Publication directions, deferred

The user approved saving these ideas but deferred their execution. They are
not acceptance criteria for the immediate 96-condition seed-0 sweep.

- Map when RAG prefix reuse helps or hurts as active concurrency competes for
  KV capacity. Explain the result with exact token reuse, active versus reusable
  blocks, allocation eviction, and preemption; semantic similarity alone is
  not a prefix-cache hit.
- Investigate whether those measurements support a practical rule for choosing
  concurrency, rather than only reporting a configuration sweep.
- Validate any broader claim with additional memory budgets, another model and
  RAG dataset, and independent seeds with uncertainty estimates. Seeds 1/2 are
  already frozen but are not part of the immediate submission.
- Consider explicit active/retained memory partitions and additional workload
  patterns only through a later scoped plan. Do not add them to this extension.

Closest additional work checked on 2026-12-09:

1. [CacheBlend](https://arxiv.org/abs/2405.16444): RAG context-cache reuse,
   including non-prefix chunks and selective recomputation.
2. [CONCUR](https://arxiv.org/abs/2601.22705): cache-aware concurrency control
   for agentic batch inference and avoidance of cache thrashing.
3. [Residency Is Not Enough](https://arxiv.org/abs/2612.11419), a recent
   preprint: prompt-rewrite losses versus eviction losses on agent traces.

Publication is possible as a careful empirical/workshop study, but the current
single-model, single-budget sweep alone is likely too incremental. This short
survey does not establish novelty or guarantee acceptance.

## Memory definition and comparison

Use **2 GiB = 2,147,483,648 bytes of total GPU KV storage**, excluding model
weights, activations, CUDA graphs, and other runtime allocations. Record total
GPU allocation separately. This does not make an 8B model fit in 2 GiB VRAM.

### Native baseline, first

Keep that total fixed for both cache modes. Send concurrent requests and sweep
the concurrency cap at 1, 4, 8, 16, 32, and 64 after implementing the extension.
The completed pilot covers 1/4/8/16. Pin token scheduling/chunked-prefill
settings across cache modes. Record actual active sequences, tokens, and
preemptions, rather than treating client concurrency as actual GPU batch size.

Cache-off still needs KV for active generation. Cache-on uses the same pool
and can reclaim inactive cached blocks. A cache hit can also let active
requests share physical blocks. Do not assume allocating more reusable cache
must reduce the useful batch size or that its effect is linear.

### Explicit partition experiment, deferred extension

The user's literal 0.5/1.0/1.5 GiB retention allocations require an engine-side
policy, not merely a concurrency setting. Draft policy:

- Classify each physical block once: referenced by an active request, inactive
  and reusable, reserved, or unused. Shared active prefixes count once under
  active storage; never double-count them as an additional retained copy.
- Let `T` be usable KV bytes after reserved blocks. Enforce an active admission
  allowance `A` and an inactive retention cap `R`, with `A + R <= T`.
- Evict inactive blocks in LRU order when `R` would be exceeded. Never evict
  live KV tensors. Reserve headroom for generation before admitting work.
- Test cache-off with all usable KV available for active requests, then cache-on
  with retention caps near 0.5, 1.0, and 1.5 GiB, plus the largest safe retention
  cap while allowing at least one complete request. Round to engine blocks.
- **A 100% retained-cache / zero-active allocation cannot generate tokens.**
  Define the serial endpoint as concurrency one plus enough active space for
  its longest prompt and generation; the remaining capacity can retain cache.
- Include native cache-on dynamic allocation as a baseline. A hard partition
  can waste capacity and be worse than the existing allocator.
- Keep the prototype patch versioned in this repo and apply it only in an
  explicitly selected cluster environment during implementation. Do not edit
  the existing environment as part of planning. No CUDA kernel work is planned.

A retention cap alone, without active admission enforcement, is a different
experiment: it limits reuse history but does not reserve memory away from
batching. Label these mechanisms accurately if only the simpler cap is built.

## Workload construction

1. Prepare exactly 4,000 valid Natural Questions examples from
   `LLukas22/nq-simplified`; scan enough source rows to survive token filtering.
   Freeze tokenizer, source IDs, context passages, and instruction text. Retain
   references as metadata. Dataset downloads/preparation stay on a login node.
2. Create at most one assigned variant per base for the main mixture, balanced
   approximately equally across the three mutation types. Select synonym
   assignments from eligible questions, then assign the other mutation types.
   Report eligibility and counts; do not silently shrink every pool or claim
   synonym coverage is representative of every question.
3. Add a **query-formatting** mutation. The existing `formatting` mutator changes
   the output instruction, which does not represent the user's proposed query
   variation. Restrict the new operation to harmless whitespace/line formatting
   in the query; keep passages, numbers, and instructions unchanged.
4. Make additions nested and reproducible: the 1,000-variant set is contained in
   the 2,000-, 3,000-, and 4,000-variant sets. Use the same 4,000 bases in all.
5. Retain intended meaning-preserving labels, reject no-op changes, and manually
   inspect a small stratified sample, especially context-dependent synonyms.
   Do not infer semantic equivalence solely from a dictionary lookup or claim
   unchanged answer quality without checking outputs.

| Base prompts | Added variants | Total requests | Augmented share of requests | Bases with a variant |
|---:|---:|---:|---:|---:|
| 4,000 | 1,000 | 5,000 | 20.0% | 25% |
| 4,000 | 2,000 | 6,000 | 33.3% | 50% |
| 4,000 | 3,000 | 7,000 | 42.9% | 75% |
| 4,000 | 4,000 | 8,000 | 50.0% | 100% |

These are augmentation ratios, not observed cache-hit rates. Under random
ordering, a variant may arrive before its base and may itself warm a prefix.
Do not impose a base-before-variant constraint on the random-stream experiment.

## Layout, ordering, and locality

- Compare `original` with the deployable `stable_first_blind` layout: common
  instructions/context before the changing question. Apply each to both bases
  and variants after generation. Do not supply mutation labels to the policy.
- Exclude mutation-informed `stable_first` from the main policy comparison.
  Keep `canonicalize` as a later ablation; mandatory query normalization would
  erase part of the requested formatting manipulation.
- Randomly interleave the full pool, with **no cache resets between requests or
  small groups**. Reset once per independent condition after disjoint warmup.
- Fix the request multiset and order seed across compared policies. Use one
  seed for the first full sweep; three total for replicated findings. Record
  actual scheduling/completion order as concurrency
  changes; do not force those orders to match artificially.
- Measure distance between requests sharing a prefix in requests, intervening
  tokens, and time. With thousands of almost unique contexts and two visits per
  family, a uniform shuffle may leave virtually no long-prefix reuse at 2 GiB.
  That is a legitimate result, but not evidence that reuse never helps RAG.
- Defer a locality sensitivity check. The earlier suggestion meant reordering
  the **same request multiset** so related questions arrive close together,
  without adding requests or changing mutation ratios. Ratios describe how
  often related requests occur; their separation determines whether a prefix
  survives until reuse. This extra comparison is outside the first scope.
- Retrieval is held fixed within a question family. This tests the stated
  shared-context serving scenario, not a live retriever's response to typos.

## Measurement and correctness

Use saturated bounded-concurrency replay for the first experiment. It measures
completed requests/s, output tokens/s, submission-to-first-token TTFT,
submission-to-completion latency, and actual concurrency. A request enters the
engine when a client slot is available. Report total pool makespan separately;
do not label waiting in an offline input pool as online response latency.

Use streaming output timestamps. Record submission, first token, completion,
source/variant identity, prompt/output tokens, and cache hits. Include engine
queueing after submission in TTFT and request latency. A separate fixed-arrival
replay, including waiting from scheduled arrival, is deferred; this first
experiment does not establish latency under an arbitrary external arrival rate.
Keep model, precision, chat template, context cap, generation settings, hardware
class, and scheduler settings fixed. Reuse the existing maximum of 64 generated
tokens and natural stopping. Report output-token counts and tokens/s alongside
requests/s so differences in generated length are visible.

Required memory evidence: allocated pool size; unique active bytes; inactive
reusable bytes; unused/reserved blocks; eviction events; preemptions; and actual
batch/token counts. A generic utilization metric is insufficient: vLLM's free
queue can include inactive cached blocks, so reported active usage can be low
while retained prefixes occupy the rest of the pool. KV removal events alone
also do not prove memory pressure: separate resets, quota eviction, duplicate
cleanup, and allocation-driven eviction where the installed hooks allow it.

Correctness checks must cover genuine concurrency; no intermediate resets;
known hits before eviction and misses after it; zero cache-off hits; complete
source coverage; unique physical-block accounting; and quota enforcement if
the partition experiment is built. The old all-fit retention lower bound must
not reject legitimate misses in the new eviction workload. Add a new analyzer.

Report throughput and TTFT/latency p50/p95/p99 per condition and variation across
independent runs. Normalize for request/token counts because the four pools
have different sizes. Do not pool repeated requests as independent runs.
Show the throughput-versus-p95-TTFT frontier, not only the fastest condition.

## Implementation batches and estimates

The estimates and three batches below record the completed initial four-cap
implementation. Alliance preparation, the pressure diagnostic, and the original
16-condition pilot have also passed. The two remaining extension batches are in
[Expanded sweep and live monitoring](mixed-traffic-32-64-live-monitoring.md).

There are **three coding batches**, followed by an experiment/analysis stage.
Implement and review each coding batch before proceeding to the next. The
source specification is the agreed research design above and the user's two
goals: mixed pools and the joint concurrency/cache comparison. No further
research-design decision blocks starting the pool builder. GPU telemetry and
runtime must be validated by the pilot before the full sweep.

Validation commands below are planned commands for files to be implemented;
they have not been run against nonexistent new modules. Use the repository
virtual environment for local CPU tests and the staged Alliance environment
inside Slurm for GPU checks.

### Batch 1: Frozen prompt pools and mixed traces

Status: implemented and accepted by Claude review round 1 (no blockers).
Validation: six new mixed-pool tests and 12 existing quality/layout tests passed;
CLI help and whitespace checks passed. Full dataset preparation remains on Alliance.
Estimate: 0.5 day, reusing the current data preparation code.

Scope: RAG preparation, query mutations, and a new trace builder. Reuse existing
schemas where they fit; do not route traces through pairwise control expansion.

Tasks:

1. Add `prompt_mutation/build_mixed_pool.py`, reusing prepared RAG examples.
   Select 4,000 valid bases, assign reproducible source IDs, and check token
   limits for both planned layouts after the chat template.
2. Add query-only formatting to `prompt_mutation/prompt_generator.py`; retain
   the old output-formatting mutation for the existing study. Assign one
   eligible variant per base using the three selected mutation types, with
   balanced, nested additions and explicit eligibility/count reporting.
3. Write immutable pool/trace manifests with seeds, source/variant identities,
   mutation counts, input hashes, and uniformly shuffled request order. Use
   identical pool membership/order across cache modes and concurrency caps.
4. Add `tests/test_mixed_pool.py` with a small end-to-end fixture and checks
   for nested membership, no-op rejection, deterministic ordering, preserved
   passages/instructions, and formatting changes surviving both layouts.

Validation: `.venv/bin/python -m unittest discover -s tests -p 'test_mixed_pool.py'`.
Use a small local fixture for CPU validation; generate and inspect the full
frozen dataset during Alliance preparation. No model download or GPU job is
part of this coding batch.

Acceptance: exactly 4,000 valid bases, four nested pools with documented mutation
counts, unchanged passages/instructions, deterministic mixed ordering, and a
small end-to-end test plus tests for nesting/no-op rejection/query-only changes.
Review focus: a missing synonym match must not silently reduce pool size, and
request ordering must not put all bases before variants.

### Batch 2: Concurrent native-vLLM replay

Status: implemented and accepted by Claude review round 1 (no blockers).
Validation: five new concurrent-runner tests passed; the full CPU suite passed
63 tests. Runner CLI help and whitespace checks passed.
Estimate: 1–1.5 days.

Scope: a separate mixed-traffic runner; shared asynchronous event loop; native
KV/concurrency/token-scheduling controls; streaming timestamps; stable
startup/shutdown. Reuse `_run_one_request` where appropriate, without calling
the synchronous `_generate_async` wrapper sequentially.

Tasks:

1. Add `inference_benchmark/benchmark_mixed_traffic.py` to load a frozen trace,
   warm up on disjoint prompts, reset once, and refill a bounded number of
   outstanding requests in trace order until the complete pool finishes.
2. Extend the vLLM backend and configuration only as needed to expose concurrent
   streaming, explicit scheduler settings, capacity/hit evidence, and orderly
   shutdown. Use caps 1, 4, 8, and 16 with cache on/off and the same 2 GiB pool.
3. Save request identity, submission/first-token/completion times, token counts,
   hits, actual run makespan, and condition/source provenance. Keep failed or
   incomplete conditions distinguishable from complete runs.
4. Add `tests/test_mixed_traffic.py` using a simulated async engine to verify
   overlapping requests without exceeding the cap, complete coverage, one
   initial reset, no in-stream reset, and correct timing/makespan accounting.

Validation: `.venv/bin/python -m unittest discover -s tests -p 'test_mixed_traffic.py'`.
Run the existing memory-control, isolation, and population tests affected by
shared backend/configuration edits. No hard memory partition is implemented.

Acceptance: a simulated run proves requests overlap, preserves every request,
resets once per condition, and includes engine queueing after submission in
TTFT and latency. Report the offline pool makespan separately.
Investigate the observed post-result `Event loop is closed` teardown issue as
part of managing the concurrent engine lifecycle.
Review focus: throughput uses completed requests divided by total measured
makespan, never the sum of overlapping request latencies. Engine queueing
after submission is included; waiting in the offline pool is reported separately.

### Batch 3: Eviction evidence, analysis, and Alliance launch path

Status: implemented and accepted by Claude integration review round 1 (no blockers).
Validation: full CPU suite passed 72 tests; shell syntax, CLI help, whitespace,
and all eight upstream vLLM method-fingerprint checks passed. Alliance build
compatibility and actual GPU measurements remain pilot validation tasks.
Estimate: 1–1.5 days, including CPU validation and GPU pilot inspection but
excluding GPU queue/run waiting.

Scope: eviction/live-block telemetry supported by the installed build, a mixed
trace analyzer, and Slurm launch instructions. Validate hooks first on a small
workload whose reusable working set deliberately exceeds the KV pool.

Tasks:

1. Add the installed build's available pressure telemetry and a diagnostic
   trace that exhibits a known hit followed by allocation-driven eviction and
   a later miss. Keep this diagnostic separate from the four main pools.
   Missing evidence must remain explicit; do not equate a miss with eviction.
2. Add `analysis/analyze_mixed_traffic.py` for matched request coverage,
   configuration/input checks, throughput, TTFT/latency distributions, output
   lengths, hit fractions, and pressure evidence. Match hardware class while
   allowing different GPU UUIDs across Slurm tasks.
3. Add `run_mixed_traffic.sh` and `submit_mixed_traffic.sh` for an explicit
   64-condition manifest and single-GPU tasks, initially capped at four
   concurrent tasks. Use unique output paths and prepare inputs only once.
4. Add `tests/test_mixed_analysis.py` and
   `tests/test_mixed_traffic_launcher.py`. Check rate/percentile calculations,
   matched inputs, incomplete-condition rejection, and the one-to-one mapping
   of array task IDs to all conditions using a fake `sbatch` command.
5. Update `RUNBOOK.md` and provenance capture as needed. Validate the GPU pilot
   on Alliance before the full sweep, report telemetry overhead, and replace
   the old sequential runtime reference with measured condition estimates.

Validation: run both new analysis/launcher test modules with
`.venv/bin/python -m unittest discover -s tests -p 'test_mixed_*.py'`, check shell
syntax with `bash -n run_mixed_traffic.sh submit_mixed_traffic.sh`, and run the
existing CPU regression suite once shared changes are complete. GPU validation
uses the small diagnostic trace and a concurrency/cache/layout pilot in Slurm;
inspect raw requests, capacity, resets, hits, eviction evidence, and completion.

Acceptance: measured hits and evictions agree with a controlled trace; no hidden
offload; all conditions receive matched requests; a concurrency sweep identifies
useful operating points. Record telemetry overhead. Do not infer retained-cache
occupancy from allocated bytes or active-usage percentage alone.
Review focus: no quota enforcement or deliberate clustering enters the native
study, and parallel tasks never split one condition's cache history.

### Execution stage: Full experiment and interpretation

Status: defined; follows accepted code and a successful GPU pilot.
Analysis/setup estimate: 0.5 day,
with GPU runtime estimated separately below.

Freeze the chosen native matrix and run one complete sweep. Use the four
requested pools and two deployable layouts with uniformly shuffled traffic.
Run seed 0 first. Additional independent seeds are deferred publication work;
the first full sweep is an initial result, not evidence of run-to-run stability.
Keep all per-run reports, package/source hashes, traces, and scheduler settings.

Deliverables: measured memory allocation/retention and eviction, performance
frontiers, mutation breakdowns, and conditions in which native caching helps
or hurts as concurrency and the augmented share change. Comparing hard memory
partitions against native management belongs to the deferred extension.

Final acceptance:

- Four frozen pools have exactly 5,000 / 6,000 / 7,000 / 8,000 requests and the
  same 4,000 bases; only the three agreed query mutations are included.
- Every native matrix cell preserves its full trace and 2 GiB budget, with no
  intermediate cache resets, deliberate clustering, or separate cache quota.
- Reports distinguish actual client concurrency, scheduler activity, cache
  hits, and evidence of eviction; they include throughput and latency/TTFT.
- All 96 first-sweep conditions are accounted for. Complete, deliberately
  stopped, failed, running, and pending cases are distinguished. Partial or
  stopped cases never enter the complete-run performance comparison, and a
  sweep with stopped/missing cases is not described as fully completed.
- The first sweep is labelled preliminary until independent seeds establish
  repeatability. Source/input hashes and the old study's behavior are preserved.

Deferred extension: explicit active/retained memory quotas are outside these
coding batches and this execution stage. Their tentative 3–5-day estimate and
design sketch above are background only; pursuing them requires a later scoped
plan based on the native study's findings.

## Compute budget and execution gates

- Prioritize the new pressure/concurrency pilot before spending GPU time on
  additional repeats of the older all-fit study. Keep its verified first repeat
  as a control; further all-fit repeats answer a different question. This is a
  recommendation, not a cancellation or submission of any jobs.
- Reduced native study: approximately **3–4 working days**, covering code,
  validation, and first-result analysis, excluding GPU queue/run waiting.
  Roughly 2–3 days are implementation and 1 day is validation/analysis.
  Reusing the existing backend and analysis keeps this smaller than the earlier
  plan; correct eviction telemetry on the installed build remains the main
  implementation uncertainty. Literal partitions add 3–5 days if later pursued.
- Initial GPU pilot: provision roughly **1–2 A100 GPU-hours** for a small
  deliberately over-capacity trace and the chosen concurrency/layout controls.
  Replace the estimate with measurement before the full sweep.
- First full sweep: 4 pools × 2 layouts × 2 cache modes × 6 concurrency caps
  × 1 seed = **96 conditions**. The pool sizes sum to 26,000, so this is
  **624,000 requests** if no condition is stopped. This includes both cache modes at every concurrency;
  do not compare only serial cache-on against batched cache-off.
- The completed pilot projects **24.23 GPU-hours for the original 64-condition
  subset**, not for all 96 conditions. The new 32/64 conditions add unmeasured
  work and may thrash; update the estimate from their actual progress. Do not
  divide the old estimate by eight and call it the expanded sweep's duration.
- Three total six-cap seeds would mean **1,872,000 requests** before stopping.
  These repeats are deferred. Replication approximately triples the measured
  cost of one seed; it does not require repeating implementation work.
- Use up to eight independent single-GPU tasks. Queue delays and task imbalance
  are additional; an eight-job cap does not guarantee eight allocated GPUs.

## Fixed decisions and pilot gate

1. The user agrees to the native comparison on all four fixed pools. Keep the
   literal partition as a deferred, separately identifiable implementation stage.
2. Budget definition: 2 GiB means KV storage rather than whole-device memory.
   Use current model/generation settings and six native concurrency caps.
3. Begin with uniform shuffling only. No burst ordering or extra arrival-rate
   sweep is needed for the first deliverable.
4. The original pressure diagnostic and pilot have passed. Validate the small
   extension, source matching, and live monitoring before submission. Inspect
   the first 32/64 full conditions as results arrive; another complete pilot
   matrix is not required. Memory saturation alone is not a stopping reason.

## Recommended next prompt

Use MVP and execute the two batches in
`TASKS/mixed-traffic-32-64-live-monitoring.md` on the current study branch.
Use Codex implementation and fresh Claude review for each batch, with fresh
Codex fixes for blockers and at most four review/fix rounds before escalation.
Then sync final reviewed code, reuse the prepared pools, and freeze a fresh
96-condition seed-0 matrix with live monitoring and the recorded stopping rule.
Keep publication extensions deferred.

## Implementation validation and review record

| Coding slice | Executor | Independent reviewer | Outcome |
|---|---|---|---|
| Frozen mixed pools | Codex sub-agent | Fresh Claude review, round 1 | No blockers |
| Concurrent native replay | Fresh Codex sub-agent | Fresh Claude review, round 1 | No blockers |
| Telemetry, analysis, and Alliance launch integration | Fresh Codex sub-agent | Fresh Claude integration review, round 1 | No blockers |
| GPU telemetry finalization repair | Fresh Codex sub-agent | Fresh Claude review, round 1 | No blockers |
| Six-cap sweep and live monitoring | Codex sub-agents | Fresh Claude integration review, round 1 | No blockers |

The requested limit was four review/fix rounds before escalation. Every review
accepted its slice on the first round; no escalation was needed. A cross-Python
fingerprint issue was corrected before the initial telemetry review. The first
GPU diagnostic later exposed a live telemetry snapshot race and costly shared
filesystem writes. The reviewed repair buffers samples and publishes them once
at scheduler shutdown; both runners join the engine before reading telemetry.

Initial implementation validation: 72 CPU tests passed, including 20 mixed-study tests;
both shell scripts passed syntax checks; all new CLI help checks passed; the
eight critical-method fingerprints matched upstream vLLM 0.20.0 source under
the repository virtual environment; whitespace checks passed. No actual GPU
behavior or performance is inferred from these CPU tests.

Alliance validation on 2026-12-09:

- Prepared 30,000 Natural Questions candidates and froze the nested
  5,000/6,000/7,000/8,000-request pools with 4,000 bases and three order seeds.
  Membership, balanced mutation counts, and mutation spot checks passed.
- All eight installed native-method fingerprints matched. Four additional
  shutdown-method fingerprints matched the reviewed upstream sources.
- Diagnostic `11897698` (`diagnostic_02`) passed with 73 requests, 1,255
  allocation evictions, zero other removals/preemptions, and cached tokens
  dropping from 480 on the warm repeat to 64 on revisit. Measured observer
  CPU work was 0.33% of the 29.76-second request makespan; final sample writes
  took 0.097 seconds outside it. This is not an A/B overhead measurement.
- Pilot `11898500` and analysis `11898694` completed successfully: 16/16 valid
  conditions and 3,840 measured requests in `pilot_02`. All requested client
  concurrency levels 1/4/8/16 were reached; cache-off hits and all preemptions
  were zero. Cache-on conditions recorded allocation eviction. Measured
  observer fractions were approximately 0.12–0.23% of request makespan.
  An earlier array (`11897876`, `pilot_01`) was canceled after its environment
  dependency setting was ignored; its partial outputs are excluded. The fresh
  array uses an explicit successful-diagnostic dependency.
- Study root: `/scratch/fjavid/prefix_caching_mixed/Llama-3.1-8B-Instruct/mixed`.
  The extension passes 79 CPU tests locally and on Narval (isolated test
  environment); fresh Claude integration review found no blockers. All 70
  frozen source-file hashes match the reviewed local checkout.
- GPU smoke array `11924410`: both 240-request cache-on original-layout cases
  at C32/C64 passed final analysis, reached their client caps, and drained KV.
  C32/C64 recorded 6,394/6,476 allocation evictions and 0/9 preemptions. This
  short operational check does not establish full-pool performance.
- Full seed-0 array `11924637` is submitted under `sweep_seed0_01`: 96 conditions,
  624,000 planned requests, eight simultaneous single-GPU tasks, two hours per
  condition. Analysis `11924665` is CPU-only with `afterany:11924637`. Source
  changes remain uncommitted on Narval and locally; the user can commit/push
  from Narval. Keep source contents unchanged while frozen jobs are active.
