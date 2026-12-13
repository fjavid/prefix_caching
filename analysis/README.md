
# analysis

This module implements step 5 analysis.

## Goal

Analyze benchmark results to identify:
- where prefix caching breaks
- which mutation types preserve reuse
- which prompt-organization baselines recover performance
- how benefit depends on first divergence and shared-prefix ratio

## Files

- `analyze_prefix_cache.py` — load multiple benchmark JSONLs (all strategies and cache modes),
  flatten to one DataFrame, merge cache-on/off into per-case gain/speedup, and emit a
  summary with bootstrap CIs, an `unrelated_control` baseline, and QA scores.
- `check_pilot.py` — CPU-only checks of 8B pilot artifacts and runtime estimates
  before allocating the full sweep; see `RUNBOOK.md` for the command.
- `plot_prefix_cache_results.py` — plots:
  - `*_by_relation_and_layout.png` — grouped bar: mean gain per relation x layout
  - `*_box_partial_reuse_by_layout.png` — distribution box per layout
  - `*_vs_first_divergence_partial_reuse.png` — scatter vs divergence point
  - `wall_clock_on_vs_off_by_layout.png` — sanity diagonal
  - `*_by_mutation_type_partial_reuse.png` — mean gain per mutation_type
  - `cross_category/` subdirectory:
    - `*_vs_shared_prefix_partial_reuse.png` — **headline scaling plot**: gain vs
      `token_shared_prefix_ratio` with horizontal reference lines for the
      `exact_reuse` ceiling and the `unrelated_control` noise floor. The cache
      benefit saturates near the ceiling once shared prefix is ~1.0.
    - `*_heatmap_mutation_x_layout.png` — diverging heatmap, mean gain
    - `speedup_minus_1_heatmap_mutation_x_layout.png` — median speedup minus 1
    - `*_violin_partial_reuse_by_layout.png` — distribution shape per layout
    - `*_vs_severity_partial_reuse.png` — severity vs gain with per-strategy regression
    - `*_recovery_vs_original.png` — paired median delta vs the `original` baseline
    - `*_facet_by_workload.png` / `*_facet_by_semantic_class.png` — facets when >1 level
- `plot_report.py` — writeup figures, including the roofline validation that
  compares the measured per-token prefill cost against `2 * n_params / peak`.
  **Its defaults describe TinyLlama-1.1B on an A100 and will mislabel anything
  else.** Pass the run's actual configuration:

  ```bash
  python -m analysis.plot_report \
    --analysis-dir outputs/analysis --output-dir outputs/analysis/report \
    --n-params 8.0e9 --model-label Llama-3.1-8B-Instruct \
    --gpu-peak-tflops 990 --gpu-label H100
  ```

  `N_PARAMS` is carried per model in the `pipeline_config.sh` registry.
  `--model-label` and `--gpu-label` affect captions only, and are always rendered
  **together with the value they claim to describe** — `Llama-3.1-8B-Instruct
  (8.0e+09 params)` — so a label that disagrees with `--n-params` is visible in
  the figure rather than hidden. Omitting them shows the bare value.

  The roofline comparison is a per-**model-token** cost. When a result set has no
  engine token counts (`followup_prompt_model_tokens` absent or all-null), the
  prompt-length series falls back to whitespace-word counts; the theoretical line
  and the achieved-peak figure are then **withheld**, and every axis, legend,
  title, and stdout line says "word" instead of "token". Comparing a per-word
  slope against a per-token peak overstates efficiency by the word-to-token ratio
  (measured 1.42–2.62).
- `test_analysis.ipynb` — notebook scaffold for interactive analysis.

## Where to run

The analysis stage uses only `pandas`, `numpy`, and `matplotlib`. No GPU, no
LLM, no internet. Three valid runtimes:

1. SLURM (`submit_analysis.sh`) — fires automatically at the end of `run_pipeline.sh`.
2. Login node — `bash analyze_local.sh` after activating `.venv`.
3. MacBook — rsync the JSONLs first, then `bash analyze_local.sh` with
   `RESULTS_ROOT=outputs/benchmark_results` (or wherever you copied to). Use this
   loop for iterating on plots without re-running benchmarks.

## Mixed-traffic cache-on/off figures

`plot_mixed_traffic.py` reads one completed mixed-traffic analysis, its frozen
condition matrix, and the unchanged pool manifest. It checks full condition
coverage, matched cache-on/off identities, one request-order seed, and manifest
hashes. It trusts the upstream analyzer's raw-request validation; plotting does
not reload the model or rerun inference.

For the completed seed-0 study, the verified local copies are under
`output/mixed_traffic_seed0/data/`:

```bash
.venv/bin/python -m analysis.plot_mixed_traffic \
  --analysis output/mixed_traffic_seed0/data/analysis.json \
  --conditions output/mixed_traffic_seed0/data/conditions.json \
  --manifest output/mixed_traffic_seed0/data/pool_manifest.json \
  --output-dir output/mixed_traffic_seed0/plots
```

On Narval, after activating the existing environment, use the same command with
`--analysis "$MIXED_RUN_DIR/analysis.json"`,
`--conditions "$MIXED_RUN_DIR/conditions.json"`,
`--manifest "$MIXED_ROOT/pools_v1/manifest.json"`, and
`--output-dir "$MIXED_RUN_DIR/plots"`.

The output contains 12 figures as PNG and individual PDF files, a combined
`all_figures.pdf`, and `index.html` with definitions and links. Absolute curves
show both cache modes for each pool and layout. The two heatmap figures show
throughput improvement and median or 95th-percentile TTFT/latency reductions.
CSV tables contain 96 absolute conditions and 48 matched on/off comparisons;
`plot_manifest.json` records input and plotting-code hashes, settings and
software versions. Generated figures and input copies remain ignored by Git.

Read the figures as follows:

- Concurrency is the maximum requests in progress, including server queueing,
  rather than a fixed physical batch size. Throughput is completed requests/s.
- TTFT is time from submission until the first output token; latency is time
  until the answer finishes. The median covers half of requests; the 95th
  percentile covers 95%. These times exclude waiting before submission.
- Question-first places the question before retrieved passages; shared-text-first
  places instructions and passages before the question. Layouts stay separate
  because changing prompt order may also change generated answers.
- The 5,000/6,000/7,000/8,000-request pools contain 4,000 bases plus
  1,000/2,000/3,000/4,000 variants: 20%/33.3%/42.9%/50% of all requests.
  This is similar-question variant share, not exact-prefix cache-hit rate.
- Positive heatmap values mean improvement: `100*(on/off-1)` for throughput,
  `100*(1-on/off)` for waiting times. Absolute values are also exported.
- Evictions replace retained cached blocks. Cache-off eviction counts are zero
  because reusable prefixes are not retained. Preemptions pause active work
  under cache pressure and require recomputation. Both are per 1,000 requests.

The figures describe one model, memory budget and request-order seed. Pool size
and variant share change together. Do not interpret these plots as confidence
intervals or as isolating repetition share independently of pool size.

## Direct python invocation

Cluster artifacts are namespaced by `MODEL_TAG`, so the paths below include it.
Reading `$SCRATCH/prefix_caching/benchmark_results/...` without the tag would
either find nothing or find a pre-namespacing result set produced by a different
model.

```bash
# MODEL_TAG must be set: unset, $ROOT collapses to the legacy pre-namespacing
# path warned about above, which may hold another model's results.
MODEL_TAG=Llama-3.1-8B-Instruct
ROOT=$SCRATCH/prefix_caching/$MODEL_TAG

python -m analysis.analyze_prefix_cache \
  --input-paths \
    $ROOT/benchmark_results/rag_chunk_reorder_original_cache_{off,on}.jsonl \
    $ROOT/benchmark_results/rag_chunk_reorder_stable_first_cache_{off,on}.jsonl \
  --output-dir $ROOT/analysis \
  --prefix rag_chunk_reorder \
  --metric ttft_gain_seconds

python -m analysis.plot_prefix_cache_results \
  --merged-csv $ROOT/analysis/rag_chunk_reorder.merged.csv \
  --output-dir $ROOT/analysis/plots_rag_chunk_reorder \
  --metric ttft_gain_seconds
```

The metric flag accepts `ttft_gain_seconds` (**default**), `ttft_speedup_ratio`,
`wall_clock_gain_seconds`, or `wall_clock_speedup_ratio`. `ttft_*` is the
prefill-dominated time-to-first-token and is the metric most directly
affected by prefix caching; `wall_clock_*` is the end-to-end request time
(prefill + decode) and is noisier because decode time fluctuates run-to-run.
Use TTFT for headline results and wall-clock only when you specifically
want the end-to-end view. TTFT requires the async vLLM backend
(see `inference_benchmark/`).

## Reading the summary JSON

`<prefix>.summary.json` is the canonical text report. Top-level keys:

- `metric` — which column was summarized.
- `noise_floor` — bootstrap mean / median / 95% CI of the metric on
  `unrelated_control` cases. This historical key names a control baseline:
  unrelated questions can still share template and section prefixes, especially
  after layout changes. Its gain is not necessarily pure measurement noise.
  Compare against the control for the same layout and inspect token overlap.
- `by_layout_strategy[strategy][relation]` — per-cell bootstrap CI.
- `partial_reuse_by_mutation_type[mutation]` — gain restricted to partial_reuse.
- `mutation_type_x_layout_strategy` — full cross-tab (this is the table that
  drives the heatmap).
- `recovery_vs_original[mutation][strategy]` — bootstrap CI of the per-case
  delta `gain[strategy] - gain[original]`. Positive means the layout strategy
  recovers performance over the naive baseline; CI lo > 0 is the strong
  significance bar.
- `partial_reuse_by_prefix_bin` — gain bucketed by shared prefix ratio.
- `mutation_collapsed_rate_by_layout` — fraction of partial-reuse cases made
  identical by layout normalization. Their source relation remains partial reuse
  for matched comparisons across layouts.
- `answer_quality` — rows grouped by workload, semantic class, mutation type,
  layout, relation, cache mode, and request phase (`base` / `followup`). Each row
  includes `num_requests`, `num_scored`, `reference_coverage`,
  `empty_output_rate`, `exact_match`, and `token_f1`. Scores are fractions in
  `[0, 1]`; missing references are excluded from accuracy denominators. An
  entirely unscored group has `null` accuracy. Empty-output rate includes all
  requests, regardless of reference availability.

Quality is recomputed from saved text and per-request references when loading
JSONLs, so existing runs with those references can be scored without inference.
Older runs carrying only `reference_answers` have no unambiguous per-request
ground truth and remain unscored. See `inference_benchmark/README.md` for the
normalization and meaning-changing-reference limits. Flat CSVs contain the
per-request scores; merged CSVs retain separate `_on` / `_off` score columns.

`check_pilot` requires all requested layout/cache conditions, matching case IDs,
all three relations, recorded chat-template/TTFT/context settings, and successful
cache-on resets. It checks complete QA reference coverage and a configurable
empty-output threshold (default 5%), and screens for positive exact-reuse mean
TTFT gain exceeding the same layout's control mean. Exit code 1 means a check
failed. Passing is a pilot screen, not an accuracy threshold or a significance
claim; inspect the reported QA scores and full-run confidence intervals.

## Population experiments

`python -m analysis.analyze_cache_population INPUTS... --output report.json`
reads complete `*.population.jsonl` files and their adjacent summaries from one
mutation sweep/repeat. It requires a shared selection manifest, matching token
traces/settings/provenance, the same budget grid across layouts, cache-on/off
partners with equal allocated pools, and successful capacity/reuse checks.

The report separates population cost from query TTFT mean/p50/p95, paired mean
TTFT savings, hit-token fractions, and QA coverage/scores/empty outputs. It does
not create a pairwise unrelated-control noise floor or pool independent repeats.
With `--batch-all` in the runner, each source appears in one independent batch.
Analysis verifies the reset, capacity, membership and event sequence of every
batch, then pools requests within this one condition/repeat with equal request
weights. It reports `num_batches`, `batch_sizes` and `num_source_records`.
`admission` is the largest batch bound, not the total corpus memory footprint.
Single-trial pilot files remain supported. Batch boundaries and traces must
match across budgets and cache modes; independent repeats stay separate.

Use the Alliance procedure in `RUNBOOK.md`. The user-reported single-batch
Narval pilot passed; GPU checks for batching and the full matrix are pending.

## Controlled locality and KV-budget analysis

`analyze_locality.py` validates the new controlled-locality raw artifacts against
one frozen matrix and immutable pool. This is separate from the shuffled
mixed-traffic experiment: every condition runs 1,024 requests in completed batch
waves, with previous-batch context reuse and oldest-family retirement. The full
matrix has 192 conditions (2/4/8/16 GiB × caps 8/16/32/64 × reuse 20/50/80% × two
layouts × cache off/on); the 16-condition pilot covers budget/cap extremes and
80% reuse. A KV budget is total shared active plus reusable KV storage,
including answer blocks, and excludes model weights/workspace.

Use the environment and approved `pools_v2` path in `RUNBOOK.md`:

```bash
LOCALITY_ROOT=/scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality
LOCALITY_RUN_DIR="$LOCALITY_ROOT/pilot_seed0_01"  # or sweep_seed0_01
python -m analysis.analyze_locality \
  --conditions "$LOCALITY_RUN_DIR/conditions.json" \
  --manifest "$LOCALITY_ROOT/pools_v2/manifest.json" \
  --output "$LOCALITY_RUN_DIR/analysis.json"
python -m analysis.plot_locality \
  --analysis "$LOCALITY_RUN_DIR/analysis.json" \
  --conditions "$LOCALITY_RUN_DIR/conditions.json" \
  --manifest "$LOCALITY_ROOT/pools_v2/manifest.json" \
  --output-dir "$LOCALITY_RUN_DIR/plots" --phase both
```

Analysis independently checks frozen pool/trace hashes, source/runtime/model
and tokenizer identity, allocated KV budget, hardware class, request coverage,
submission order, batch barriers, timestamp bounds, request lengths and cache
counts. Native pressure metadata/samples must agree with the summary and all
first-admission IDs must map one-to-one to frozen request IDs. Cache-off hits
must be zero. Every on/off comparison matches budget, cap, reuse, layout and
seed; no factors or repeats are pooled.

The report contains one entry per valid condition with two `phases`:

- `all`: all 1,024 requests, from study start through study completion.
- `post_first`: the remaining `1024 - concurrency` requests, from the second
  batch's start through study completion, including between-batch bookkeeping.

Both phases report TTFT and latency p50/p95/p99, requests/s, output tokens/s,
prompt/output lengths, admission/header/additional-prefix/final cache counts,
achieved overlap and unique context counts. TTFT measures submission to first
streamed token; latency measures submission to completion. Percentiles pool
raw request observations, and rates divide phase totals by the phase makespan.
The initially cold batch can share headers/prefixes internally. Warmup/startup
are excluded, with exactly one reset before the study and none between waves.
`pressure_whole_condition` explicitly retains the whole-run counter scope; no
post-first eviction/preemption count is inferred without boundary snapshots.
Occupancy peaks are sampled, not exact event maxima. Batch timings are retained.

First successful scheduler-admission cached tokens are the reuse measurement.
The global common header is rounded down to full blocks and separated from
additional-prefix hits. Additional prefix is not necessarily passage text in
question-first. Native-final counts are a separate diagnostic: preemption and
readmission may change them in either direction, so their difference from
admission is not given a causal interpretation.

An incomplete report exits 1 and lists pending/running/failed/invalid condition
states and every incomplete pair. It can still be plotted: unavailable requested
conditions remain gaps, and benefits require both valid modes. Pilot facets use
only pilot factor levels; full facets use three reuse rows and four budget
columns, with concurrency on each x-axis. Separate figures show each layout
and phase, with cache off/on curves for TTFT p95, latency p95, requests/s and
output tokens/s, matched benefits, and cache-count breakdown. Positive benefit
is better: `100*(on/off-1)` for throughput, `100*(1-on/off)` for time; negatives
remain visible when cache on hurts. Default `--phase both` exports 24 figures;
`--phase all` or `--phase post_first` exports 12. No confidence intervals are
claimed from the single order seed.

Outputs are PNGs, individual PDFs, `all_figures.pdf`, `index.html`,
`condition_metrics.csv`, `paired_benefits.csv`, `condition_states.csv`,
`pressure_whole_condition.csv`, `batches.csv`, `plotted_data.json` and
`plot_manifest.json`. Tables always retain both phases even when a single phase
is plotted. The plotted-data JSON contains exact values and facet levels;
provenance records input/source hashes and plotting package versions. The
plotter verifies report/matrix/manifest identity but relies on the analyzer's
raw validation, so rerun analysis after any raw-artifact change.

The approved pool's anchored synonym eligibility selected 1,024 families from
27,261 scanned inputs (26,237 ineligible), concentrating on authorship/event-date
questions. Five variants per family are built from the original query; contexts
and passages remain fixed in both layouts. Meaning preservation is intended,
and model answer quality is not established. Report this sample limitation and
the bounded-age retention policy with results. Fixed headers remain in the
input; this study does not bypass server templating.

CPU validation uses `python -m unittest discover -s tests -p test_locality_analysis.py -v`.
Its full-grid synthetic data deliberately vary every factor, include final cache
counts above and below admission, and use different cold/post-first timings.
`--synthetic` prominently marks preview figures; those previews are not GPU
results. The real GPU pilot remains a required next-run validation.
