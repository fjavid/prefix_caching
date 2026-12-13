# Task: Controlled adjacent-batch locality and KV-budget study

## Source spec and authorization
User-approved conversation: implement directly in /home/fjavid/work/prefix_caching on Narval; user will push later. MVP execute/review. Do not stage, commit, push, or launch the full sweep. Preserve the completed mixed-traffic experiment and frozen outputs. Use Codex implementation, fresh Claude review, fresh Codex repairs for blockers (up to four review/fix rounds, as previously requested).

## Overall goal
192 conditions = 4 total KV budgets (2/4/8/16 GiB) x 4 concurrency/batch sizes (8/16/32/64) x 3 adjacent-batch context-reuse targets (20/50/80%) x 2 layouts (original and stable_first_blind) x cache off/on. Each condition submits exactly 1024 measured-study requests in total, including the initial cold batch. Keep the first batch separately identifiable and provide both total and post-first-batch metrics. No new GPU inference for the full study until the user's next run instruction.

## Protocol decisions
- Source pool: 1024 distinct prepared Natural Questions bases, each with 5 distinct query-only variants (2 typos, 2 internal-whitespace variants, 1 synonym substitution), all created from the original query. Select enough eligible bases; record rejection/eligibility counts. Contexts/instructions/answers metadata unchanged; no passage reordering or meaning-changing operations.
- Six unique versions per family. All model-input token sequences must differ within a family in both layouts. Exactly one beginning-of-text marker; do not change the already frozen legacy pools. Keep chat/instruction templates fixed and report common-header reuse separately; no network-serving application is needed.
- First batch contains new bases. Each following batch keeps the requested fraction of previous-batch context families and uses the next unused variant for each retained family; other slots introduce globally new families. A retired family never returns in that trace. Source IDs are shuffled once. Rotate out oldest families first, randomize equal-age ties, and shuffle each batch. This bounded-age protocol allows the five-variant limit without exhausting families. It is controlled locality, not uniform retention sampling.
- Integer quotas follow cumulative rounding, so total previous-batch overlap differs from the fractional target by at most half a request. Record actual per-batch and achieved fractions. One family per batch; no identical request reused in a trace; no silent extra variants or replays. All 12 cap/reuse traces contain exactly 1024 requests, and 1024 source families suffice.
- Render BOTH bases and variants in both layouts. Freeze identical request IDs/order/batch boundaries across memory budgets, cache modes, and layouts for each cap/reuse/seed.
- Complete each batch before submitting the next; native vLLM scheduling within each batch. No resets between batches. Existing disjoint engine warmup then exactly one pre-study reset. Startup/warmup excluded from request timing. Cache-off has the same KV budget, caps and trace.
- Llama-3.1-8B-Instruct, BF16, max context 2048, max generation 64, temperature 0, native chunked prefill, max_num_batched_tokens 2048. No offload. One GPU per condition; up to eight independent Slurm tasks.
- First successful scheduler-admission cache hits must be captured separately from vLLM's final reported count: preemption before first output can otherwise count a request's own partial work. Keep both fields. Split first-admission hits into common-prefix full blocks versus additional-prefix blocks. Do not label all additional prefix as passage tokens in question-first.
- Metrics: requests/s, output tokens/s, TTFT and latency p50/p95/p99, output length, cache hits split by header/additional prefix, first-admission vs final cache counts, KV occupancy, evictions, preemptions, per-batch makespan. Show matched cache on/off for each budget/cap/reuse/layout. Only one seed in initial sweep; descriptive results without confidence intervals.

## Batches
### 1. Frozen family pool and controlled batch traces
Status: complete; four tests and fresh Claude repair review passed. Real approved pool: /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/pools_v2/manifest.json.
Scope: new prompt_mutation/build_locality_pool.py and tests/test_locality_pool.py. Reuse pure helpers from current builders; do not change the legacy build_mixed_pool contract. Include public load/validate helpers for downstream code.
Acceptance: 6144 candidate requests, all 12 production traces valid with exact total length and bounded reuse quotas, no duplicates/variant exhaustion, same passages, correct layouts, one BOS, frozen hashes and tokenizer identity. Tests include all production-size synthetic traces and real staged-tokenizer pool preparation (CPU only).

### 2. Budgeted batch runner, admission telemetry and Slurm matrix
Status: complete; 19 focused/legacy tests and 10 installed-vLLM source fingerprints passed. Fresh Claude review approved with no blockers. Pilot matrix contains 16 budget/cap extremes at 80% reuse; full matrix contains 192 conditions.
Scope: new inference_benchmark/benchmark_locality.py, inference_benchmark/locality_matrix.py, run_locality.sh, submit_locality.sh; narrow optional additions to existing telemetry/scheduler only if needed; focused tests.
Acceptance: 192 unique conditions, budget-aware identity and capacity validation, batch barriers with persistent cache, exactly 1024 requests, complete per-request data, first-admission hits resistant to preemption overwrite, matched source/trace/runtime identities, correct launch resources. Validate with fake async engine and installed vLLM native contracts. Full GPU sweep deferred; no claim of GPU validation without actually running it.

### 3. Analysis, plots and run handoff
Status: complete. Six focused tests and the full 97-test CPU suite passed. Fresh Claude analysis and narrow repair reviews approved with no blockers. Synthetic full/pilot data validated and rendered; pilot title spacing repaired and inspected. Real pilot/full matrices are frozen and CPU-validated. GPU execution remains deferred.
Scope: new analysis/analyze_locality.py, analysis/plot_locality.py, tests, RUNBOOK/analysis README sections.
Acceptance: independent full raw validation, correct on/off pairing across all factors, cold-batch separation, accurately labeled cache breakdown and pressure metrics, scientific PNG/PDF figures + tables + provenance, synthetic end-to-end outputs visually inspected. Complete CPU suite and fresh Claude review(s), keep all changes uncommitted, prepare real pool and exact commands for immediate pilot/full run.

## Review history
- Pool structural review (fresh Claude): no blockers; three original tests and full real trace validation passed.
- Parent manual sample found broad legacy synonym replacement corrupting a TV title (Days of Our Lives -> Days of Our Resides). Fresh Codex repair restricted the new study to one anchored question predicate. Legacy mutation code unchanged; pools_v1 is superseded and must not be used for inference.
- Fresh Claude repair review: no blockers; four tests, real pool validation, all 1024 synonym mappings and 30 manually inspected pairs passed. Approved pools_v2 manifest SHA256: 9a90b9f65db1d8cae1578b84fce7acabe4b661aa5c285465d1f2ad336e03d1bb.
- Selection limitation: 27261 inputs scanned, 26237 synonym-ineligible; the 1024 selected questions are concentrated in authorship and event dates. Reports must disclose this eligible subset and not generalize it to all RAG queries.

- Runner review (fresh Claude): no blockers after direct installed-vLLM source verification, 19 focused/legacy tests and all 10 native fingerprints. Admission snapshot timing, random internal-ID mapping, preemption stability, batch barriers, single reset, budget checks and all 192 dispatches approved. No GPU validation claimed.

- Parent integration check: Narval exposes native vLLM version 0.20.0 but distribution version 0.20.0+computecanada. Analysis now compares compatible base versions while preserving exact frozen package provenance; the real pair is exercised by fixtures.
- Full CPU regression suite: 97 tests passed in 107.629 seconds; log at tmp/locality_validation/cpu-tests.log. No GPU inference. Full-grid TTFT, benefit and cache PNGs visually checked; common Y scales, negative benefits and labels are readable. Pilot header overlap queued for repair.

- Analysis review (fresh Claude): no blockers; six tests passed in 93.9 seconds. Independently verified raw identity checks, numerical phase definitions, exact-factor pairing, benefit directions, admission cache decomposition, partial-state gaps, pressure scope and documented commands. Fresh Codex is repairing only the known pilot header overlap before a narrow repair review.

- Pilot layout repair (fresh Codex, then fresh Claude review): approved. Only one-row figure height and subtitle position changed; 24 full-grid PNGs and 12 data exports stayed byte-identical. All pilot title/subtitle/legend/panel gaps were positive at 72 and 160 dpi. Refreshed previews match the final plot source hash.

## Final acceptance
All three batches complete with focused tests, broad regression checks and independent review. Frozen real inputs prepared and trace validity verified on Narval. User receives exact paths, commands, test/review outcome and explicit remaining GPU smoke requirement before full sweep.


## Completed run handoff
- Branch: study/mixed-traffic-concurrency; all changes remain uncommitted and unstaged on Narval. Prior unrelated changes preserved.
- Approved pool: /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/pools_v2/manifest.json.
- Pilot matrix (16 conditions, 16384 requests): /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/pilot_seed0_01/conditions.json.
- Full matrix (192 conditions, 196608 requests): /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/sweep_seed0_01/conditions.json.
- Both matrices contain identical final hashes for 83 source files, cap simultaneous tasks at eight, and pass the real-pool analyzer preflight with all conditions pending and none invalid. No locality GPU jobs were submitted.
- Validation evidence: tmp/locality_validation/cpu-tests.log (97 passing tests), tmp/locality_validation/readiness.json (frozen matrix paths/hashes), tmp/locality_reviews/ (independent Claude reports), tmp/locality_plot_repair_checks.json (rendering checks).
- Source edits after freezing require a new matrix directory. Committing/pushing unchanged source bytes does not invalidate these matrices. The source pool is intentionally biased toward synonym-eligible authorship/event-date questions; report this limitation.

The matrices above are already prepared: skip the RUNBOOK freeze commands for this handoff. The next GPU step, when instructed, is:

```bash
cd /home/fjavid/work/prefix_caching
MODEL_TAG=Llama-3.1-8B-Instruct \
LOCALITY_CONDITIONS=/scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/pilot_seed0_01/conditions.json \
bash run_locality.sh
```

Validate the pilot using the RUNBOOK analysis commands, then launch the full matrix by replacing pilot_seed0_01 with sweep_seed0_01. Eviction/preemption is expected pressure evidence, not by itself a reason to reject or stop a valid condition. Real GPU startup, telemetry publication and timing still need this pilot; CPU readiness is complete.


## Pilot submission: 12045423
- User authorized the pilot on 2026-12-10 (Pacific time); submitted at 2026-12-11T06:40:09Z. The earlier no-jobs statement above is the pre-submission snapshot.
- Slurm array 12045423: 16 conditions, 1024 requests each, up to eight simultaneous A100 GPUs, one GPU per condition; 64 GiB host memory and 30-minute limit per task.
- Initial queue check: eight tasks running and eight waiting for the array concurrency limit. Runtime results have not yet been validated.
- Submission record: /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/pilot_seed0_01/submission.json.
- No full-sweep job submitted. Frozen source files were not edited.
- Pilot progress checked at 2026-12-11T06:46:39.125962+00:00: all eight 2 GiB conditions completed with Slurm exit code 0 and passed raw-result analysis; eight 16 GiB conditions remain pending in this snapshot. No failed or invalid conditions. Live validated analysis and timestamped queue snapshot are saved as analysis.live.json and last_checked.json in the pilot run directory.
- All 16 pilot conditions completed and passed final raw-result validation at 2026-12-11T07:10:22.639206+00:00. All Slurm tasks exited 0; 16,384 measured requests total. Final analysis: /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/pilot_seed0_01/analysis.json. No failed or invalid conditions; full sweep not submitted.


## Full-sweep submission: 12046932
- User authorized the 192-condition full sweep after all 16 pilot conditions passed validation. Submitted at 2026-12-11T07:12:13.297132+00:00.
- 196,608 measured requests total: 1,024 per condition. Budgets 2/4/8/16 GiB, concurrency 8/16/32/64, prior-batch reuse 20/50/80%, both layouts, cache off/on.
- Array 0-191%8; one A100 GPU per task, up to eight simultaneous GPUs; 64 GiB host memory and 30-minute wall limit per task.
- Frozen pool, all 192 trace identities, source/model/runtime provenance and unused output directories passed preflight. Source files were not edited.
- Run directory: /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/sweep_seed0_01. Submission, preflight, and timestamped queue status are recorded there. Validate with analysis.analyze_locality and plot with analysis.plot_locality after completion.
- All 192 full-sweep conditions completed and passed final raw-result validation at 2026-12-11T08:48:27.712769+00:00. Slurm job 12046932: all 192 tasks COMPLETED with exit code 0; 196,608 measured requests. Final analyzer returned exit 0 with 192 complete and no invalid, failed, or missing conditions. Analysis: /scratch/fjavid/prefix_caching_locality/Llama-3.1-8B-Instruct/locality/sweep_seed0_01/analysis.json. Task elapsed times ranged from 1:09 to 3:25 including startup. Plots/interpretation remain the next step.


## Full-sweep analysis completed
- Generated all 24 complete-grid PNG/PDF figures for complete-run and post-first-batch phases, with matched on/off CSVs and provenance in sweep_seed0_01/plots.
- Independently recalculated all 576 reported throughput, TTFT-p95 and latency-p95 benefit values. No incorrect pairs or classifications found.
- With shared text first, 8 GiB total KV budget and batch size 64, throughput gains increase 23.9% -> 52.0% -> 103.9% at 20/50/80% previous-batch context overlap. At 80% overlap, p95 TTFT falls 74.8% and p95 answer latency falls 33.3%.
- At batch size 64 / 80% overlap / shared first, throughput gains at 2/4/8/16 GiB are 20.6/80.4/103.9/103.2%. All cache-on conditions record allocation-driven eviction; fewer evictions at 16 GiB do not improve throughput over 8 GiB in this case.
- All 48 question-first cache-on cases record zero first-admission cached tokens beyond the 48-token common header.
- Detailed findings and limitations saved as sweep_seed0_01/analysis_notes.md. Focused figures, full data exports and review gallery also saved locally under output/locality_full_seed0.
- Primary findings include the initial cold batch. One order seed and a synonym-eligible Natural Questions subset; independent order-seed repeats near the 4-8 GiB transition are the next suggested validation. No new GPU runs submitted.
