"""Replay one frozen mixed RAG pool with bounded native-vLLM concurrency.

Run only inside an allocated GPU environment with locally staged model assets.
The pool is never split across replicas, reordered, or reset during measurement.
TTFT/latency start at engine submission; offline-pool waiting is reported separately.
"""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

from prompt_mutation.build_mixed_pool import (
    LAYOUTS, PROTOCOL, content_hash, file_hash, tokenizer_metadata,
)
from .benchmark_config import BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig
from .benchmark_prefix_cache import make_backend
from .run_metadata import capture_run_metadata
from .mixed_telemetry import read_pressure


KV_BUDGET_BYTES = 2 * 1024**3
CONCURRENCY_CAPS = (1, 4, 8, 16, 32, 64)
WARMUP_PROMPTS = (
    'Warmup calibration only. Reply with the word ready.',
    'Warmup calibration only. Reply with the word finished.',
)
PROGRESS_INTERVAL_SECONDS = 30.0
PROGRESS_WINDOW_SECONDS = 60.0


def progress_rates(events, duration):
    def p95(key):
        values = sorted(event['result'][key] for event in events)
        if not values:
            return None
        position = (len(values) - 1) * 0.95
        lower = math.floor(position)
        upper = math.ceil(position)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)
    return {'completed_requests': len(events),
            'requests_per_second': len(events) / duration if duration else 0,
            'output_tokens_per_second': sum(e['result']['output_tokens'] for e in events) / duration if duration else 0,
            'ttft_p95_seconds': p95('ttft_seconds'),
            'latency_p95_seconds': p95('wall_clock_seconds')}


class LiveProgress:
    """In-memory completion state; only the timer writes compact partial output."""

    def __init__(self, path, condition, manifest_sha256, total_requests, started_at):
        self.path = Path(path)
        self.condition = condition
        self.manifest_sha256 = manifest_sha256
        self.total_requests = total_requests
        self.started_at = started_at
        self.events = []
        self.windows = []
        self.pressure = None
        self.window_preemptions = 0
        self.last_completed_preemptions = 0
        self.write_seconds = 0.0

    def record(self, event):
        self.events.append(event)
        self.last_completed_preemptions = self.preemptions()

    def preemptions(self):
        return self.pressure['counters']['preemptions'] if self.pressure else 0

    def publish(self, now, status='running'):
        start = time.perf_counter()
        pressure_path = self.path.parent / 'pressure.live.json'
        if pressure_path.exists():
            self.pressure = json.loads(pressure_path.read_text())
        elapsed = now - self.started_at
        last = self.events[-1]['timing']['completed_at'] if self.events else None
        while (len(self.windows) + 1) * PROGRESS_WINDOW_SECONDS <= elapsed:
            lower = len(self.windows) * PROGRESS_WINDOW_SECONDS
            upper = lower + PROGRESS_WINDOW_SECONDS
            events = [e for e in self.events
                      if lower <= e['timing']['completed_at'] - self.started_at < upper]
            self.windows.append({'started_elapsed_seconds': lower, 'end_elapsed_seconds': upper,
                                 **progress_rates(events, PROGRESS_WINDOW_SECONDS),
                                 'preemptions_delta': self.preemptions() - self.window_preemptions,
                                 'pressure_updated_at': self.pressure['updated_at'] if self.pressure else None})
            self.window_preemptions = self.preemptions()
        rolling = [e for e in self.events if e['timing']['completed_at'] > now - PROGRESS_WINDOW_SECONDS]
        data = {'schema_version': 1, 'partial': True, 'status': status,
                'condition': self.condition, 'manifest_sha256': self.manifest_sha256,
                'clock': 'time.perf_counter', 'started_at': self.started_at,
                'updated_at': now, 'last_completed_at': last,
                'last_completed_elapsed_seconds': last - self.started_at if last is not None else None,
                'elapsed_seconds': elapsed, 'completed_requests': len(self.events),
                'total_requests': self.total_requests,
                'prompt_tokens': sum(e['prompt_tokens'] for e in self.events),
                'output_tokens': sum(e['result']['output_tokens'] for e in self.events),
                'cached_prompt_tokens': sum(e['result']['num_cached_tokens'] for e in self.events),
                'rolling_window_seconds': PROGRESS_WINDOW_SECONDS,
                'rolling': progress_rates(rolling, min(elapsed, PROGRESS_WINDOW_SECONDS)),
                'windows': self.windows, 'pressure': self.pressure,
                'last_completed_preemptions': self.last_completed_preemptions,
                'preemptions_since_last_completion': self.preemptions() - self.last_completed_preemptions,
                'progress_write_seconds': self.write_seconds,
                'window_note': 'Completion-based windows; preemption counters use the latest native-hook snapshot, '
                               'published at most once per 30 seconds. Inspect pressure_updated_at for freshness.'}
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data) + '\n')
        temporary.replace(self.path)
        self.write_seconds += time.perf_counter() - start

    async def tick(self):
        while True:
            await asyncio.sleep(PROGRESS_INTERVAL_SECONDS)
            self.publish(time.perf_counter())


def load_trace(manifest_path, pool_size, layout, order_seed):
    """Verify frozen files and return rows in the manifest's exact trace order."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest['protocol'] != PROTOCOL or manifest['schema_version'] != 1:
        raise ValueError('Expected a frozen mixed-traffic manifest.')
    if layout not in manifest['layouts'] or layout not in LAYOUTS:
        raise ValueError(f'Layout is not in the frozen pool: {layout}')
    requests_path = manifest_path.parent / manifest['requests_file']
    if file_hash(requests_path) != manifest['requests_sha256']:
        raise ValueError('Frozen requests file hash differs from the manifest.')
    all_rows = [json.loads(line) for line in requests_path.read_text().splitlines() if line.strip()]
    by_id = {row['request_id']: row for row in all_rows}
    if len(by_id) != len(all_rows) or len(all_rows) != manifest['num_requests']:
        raise ValueError('Duplicate or missing frozen request IDs.')
    pools = [p for p in manifest['pools'] if p['pool_size'] == pool_size]
    if len(pools) != 1:
        raise ValueError(f'Expected exactly one frozen pool of size {pool_size}.')
    pool = pools[0]
    members = pool['request_ids']
    if (len(members) != pool_size or len(set(members)) != pool_size
            or content_hash(sorted(members)) != pool['membership_sha256']):
        raise ValueError('Pool membership/count/hash is inconsistent.')
    traces = [t for t in pool['traces'] if t['order_seed'] == order_seed]
    if len(traces) != 1:
        raise ValueError(f'Order seed {order_seed} is not uniquely present in the pool.')
    trace = traces[0]
    ids = trace['request_ids']
    if (len(ids) != pool_size or set(ids) != set(members)
            or content_hash(ids) != trace['trace_sha256']):
        raise ValueError('Frozen trace membership/order/hash is inconsistent.')
    rows = [by_id[rid] for rid in ids]
    bases = [r for r in rows if r['kind'] == 'base']
    variants = [r for r in rows if r['kind'] == 'variant']
    if (len(bases) != pool['num_bases'] or len(variants) != pool['num_variants']
            or {r['source_id'] for r in bases} != set(manifest['selected_source_ids'])
            or Counter(r['mutation_type'] for r in variants) != pool['mutation_counts']):
        raise ValueError('Frozen source or mutation counts differ from the manifest.')
    for row in rows:
        prompt = row['layouts'][layout]
        tokens = prompt['prompt_token_ids']
        if (not tokens or len(tokens) != prompt['prompt_tokens']
                or content_hash(tokens) != prompt['prompt_token_sha256']
                or len(tokens) + manifest['max_new_tokens'] > manifest['max_model_len']):
            raise ValueError(f'Invalid frozen token payload: {row["request_id"]}')
    return manifest, pool, trace, rows


def check_tokenizer(manifest, backend):
    actual = tokenizer_metadata(backend._tokenizer)
    expected = manifest['tokenizer']
    # Asset paths may differ between preparation and compute nodes. Contents may not.
    for key in ('files_sha256', 'chat_template_sha256', 'add_special_tokens', 'add_generation_prompt'):
        if actual[key] != expected[key]:
            raise ValueError(f'Running tokenizer differs from the frozen tokenizer: {key}')


def check_result(result, tokens, cache_on, max_new_tokens):
    if (result.prompt_tokens != len(tokens) or result.output_tokens is None
            or not 0 < result.output_tokens <= max_new_tokens):
        raise ValueError('Engine prompt/output token counts do not match the frozen request.')
    hits = result.num_cached_tokens
    if hits is None or not 0 <= hits < len(tokens) or (not cache_on and hits != 0):
        raise ValueError('Missing or inconsistent observed cache-hit token count.')
    timing = result.raw
    submitted, first, completed = (timing.get(key) for key in
                                    ('submitted_at', 'first_token_at', 'completed_at'))
    if (any(t is None or not math.isfinite(t) for t in (submitted, first, completed))
            or not submitted <= first <= completed
            or result.ttft_seconds is None or result.ttft_seconds < 0
            or not math.isclose(result.ttft_seconds, first - submitted, abs_tol=1e-8)
            or not math.isclose(result.wall_clock_seconds, completed - submitted, abs_tol=1e-8)):
        raise ValueError('Missing or inconsistent streaming timestamps.')


async def replay_trace(backend, rows, layout, concurrency, output_stream, progress_context=None):
    """Run at most ``concurrency`` coroutines, refilling slots in trace order."""
    indexed = iter(enumerate(rows))
    results = []
    in_flight = 0
    peak_in_flight = 0
    started_at = time.perf_counter()
    progress = LiveProgress(*progress_context, len(rows), started_at) if progress_context else None
    if progress:
        progress.publish(started_at)

    async def worker():
        nonlocal in_flight, peak_in_flight
        for event_index, row in indexed:
            prompt = row['layouts'][layout]
            tokens = prompt['prompt_token_ids']
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                result = await backend.generate_token_ids_async(tokens, row['request_id'])
            finally:
                in_flight -= 1
            check_result(result, tokens, backend.enable_prefix_caching, backend.max_new_tokens)
            timing = {key: result.raw[key] for key in
                      ('submitted_at', 'first_token_at', 'completed_at')}
            measured = {
                'protocol': PROTOCOL, 'event_index': event_index,
                **{key: row[key] for key in ('request_id', 'source_id', 'kind', 'mutation_type',
                                             'reference_answers')},
                'layout': layout, 'prompt_token_sha256': prompt['prompt_token_sha256'],
                'prompt_tokens': len(tokens), 'timing': timing,
                'offline_pool_wait_seconds': timing['submitted_at'] - started_at,
                'result': result.to_dict(),
            }
            # Save complete requests as they finish. Event indices retain the
            # submission order even when later requests finish first.
            output_stream.write(json.dumps(measured, sort_keys=True) + '\n')
            results.append(measured)
            if progress:
                progress.record(measured)

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(rows)))]
    ticker = asyncio.create_task(progress.tick()) if progress else None
    workers = asyncio.gather(*tasks)
    try:
        if ticker:
            done, _ = await asyncio.wait((workers, ticker), return_when=asyncio.FIRST_COMPLETED)
            if ticker in done:
                await ticker
        await workers
    finally:
        if ticker:
            ticker.cancel()
            await asyncio.gather(ticker, return_exceptions=True)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(workers, return_exceptions=True)
    completed_at = time.perf_counter()
    output_stream.flush()
    if progress:
        progress.publish(completed_at, status='replay_complete')
    return results, {
        'started_at': started_at, 'completed_at': completed_at,
        'makespan_seconds': completed_at - started_at,
        'peak_client_in_flight': peak_in_flight,
        'progress_write_seconds': progress.write_seconds if progress else 0,
    }


def run_mixed_condition(manifest_path, pool_size, layout, order_seed, concurrency,
                        backend_config, output_dir):
    """Write one condition, marked complete only after every request succeeds."""
    if concurrency not in CONCURRENCY_CAPS:
        raise ValueError(f'Concurrency must be one of {CONCURRENCY_CAPS}.')
    if (backend_config.backend_name != 'vllm' or not backend_config.use_async_ttft
            or backend_config.kv_cache_memory_bytes != KV_BUDGET_BYTES
            or backend_config.max_num_seqs != concurrency
            or backend_config.max_num_batched_tokens is None
            or backend_config.enable_chunked_prefill is None
            or backend_config.async_scheduling is None
            or backend_config.dtype is None or backend_config.kv_cache_dtype is None
            or backend_config.warmup_iters != len(WARMUP_PROMPTS)
            or backend_config.reset_cache_between_cases):
        raise ValueError('Mixed runs require async vLLM, 2 GiB KV, and explicit scheduler controls.')
    if not Path(backend_config.model_name).is_dir():
        raise ValueError('Use a locally staged model directory; mixed runs do not download models.')
    manifest, pool, trace, rows = load_trace(manifest_path, pool_size, layout, order_seed)
    if (backend_config.max_model_len != manifest['max_model_len']
            or backend_config.max_new_tokens != manifest['max_new_tokens']):
        raise ValueError('Model/generation limits differ from the frozen pool.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    backend_config = replace(backend_config,
                             mixed_telemetry_path=str((output_dir / 'pressure.json').resolve()))
    summary_path = output_dir / 'summary.json'
    results_path = output_dir / 'requests.mixed.jsonl'
    metadata_config = BenchmarkConfig(
        backend_config, DatasetConfig(layout_tasks=[LayoutTask(layout, str(manifest_path))],
                                       order_seed=order_seed),
        OutputConfig(output_dir=str(output_dir)),
    )
    condition = {'pool_size': pool_size, 'layout': layout, 'order_seed': order_seed,
                 'concurrency': concurrency,
                 'cache_mode': 'on' if backend_config.enable_prefix_caching else 'off'}
    summary = {
        'schema_version': 1, 'protocol': PROTOCOL, 'status': 'running',
        'condition': condition, 'backend': asdict(backend_config),
        'manifest_path': str(Path(manifest_path).resolve()),
        'manifest_sha256': file_hash(manifest_path),
        'requests_sha256': manifest['requests_sha256'],
        'membership_sha256': pool['membership_sha256'], 'trace_sha256': trace['trace_sha256'],
        'request_ids': trace['request_ids'],
        'num_bases': pool['num_bases'], 'num_variants': pool['num_variants'],
        'mutation_counts': pool['mutation_counts'],
        'tokenizer': manifest['tokenizer'],
        'provenance': capture_run_metadata(metadata_config),
        'timing_definition': 'submission through streamed first token/completion, including engine queueing',
        'clock': 'time.perf_counter', 'results_file': results_path.name,
        'offload': {'cpu_offload_gb': 0, 'kv_offloading_size': None, 'kv_transfer': False},
        'evidence': {
            'cache_reset_succeeded': None, 'cache_off_zero_hits': None,
            'eviction_events': None, 'preemptions': None,
            'active_bytes': None, 'inactive_reusable_bytes': None,
            'scheduler_activity': None,
            'pressure_telemetry_note': 'Not yet measured; prefix misses alone do not establish eviction.',
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    backend = make_backend(backend_config, population_telemetry=True)
    condition_started_at = time.perf_counter()
    try:
        try:
            backend.start()
            summary['engine_startup_seconds'] = time.perf_counter() - condition_started_at
            check_tokenizer(manifest, backend)
            capacity = backend.cache_capacity()
            if (capacity['max_model_len'] != backend_config.max_model_len
                    or not (0 <= KV_BUDGET_BYTES - capacity['allocated_bytes'] < capacity['bytes_per_block'])):
                raise ValueError('Allocated KV pool does not match the requested 2 GiB budget after block rounding.')
            summary['capacity'] = capacity
            frozen_hashes = {row['layouts'][layout]['prompt_token_sha256'] for row in rows}
            warmup_hashes = []
            for i, text in enumerate(WARMUP_PROMPTS):
                tokens = backend.prompt_token_ids(text)
                token_hash = content_hash(tokens)
                if token_hash in frozen_hashes:
                    raise ValueError('Warmup must be disjoint from the measured trace.')
                backend.generate_token_ids(tokens, request_id=f'warmup::{i}')
                warmup_hashes.append(token_hash)
            summary['warmup_token_sha256'] = warmup_hashes
            if not backend.reset_prefix_cache():
                raise RuntimeError('Prefix-cache reset failed before the mixed condition.')
            summary['evidence']['cache_reset_succeeded'] = True
            with results_path.open('x') as stream:
                measured, timing = backend.run_async(replay_trace(
                    backend, rows, layout, concurrency, stream,
                    (output_dir / 'progress.json', condition, summary['manifest_sha256'])))
            if (len(measured) != pool_size
                    or [r['request_id'] for r in sorted(measured, key=lambda r: r['event_index'])]
                    != trace['request_ids']):
                raise ValueError('Measured requests do not cover the complete frozen trace.')
            summary.update(timing, num_requests=len(measured))
        finally:
            shutdown_started_at = time.perf_counter()
            try:
                backend.stop()
            except Exception as error:
                summary['status'] = 'failed'
                summary['shutdown_error'] = f'{type(error).__name__}: {error}'
                raise
            finally:
                summary['engine_shutdown_seconds'] = time.perf_counter() - shutdown_started_at
                summary['condition_wall_clock_seconds'] = time.perf_counter() - condition_started_at
        pressure = read_pressure(backend_config.mixed_telemetry_path, capacity,
                                 timing['started_at'], timing['completed_at'])
        if pressure['flushed_at'] < max(r['timing']['submitted_at'] for r in measured):
            raise ValueError('Final telemetry predates the last measured request.')
        summary['pressure'] = pressure
        summary['evidence'].update(
            eviction_events=pressure['counters']['allocation_evicted_blocks'],
            preemptions=pressure['counters']['preemptions'],
            active_bytes=[s['bytes']['active'] for s in pressure['samples']],
            inactive_reusable_bytes=[s['bytes']['inactive_reusable'] for s in pressure['samples']],
            scheduler_activity=pressure['scheduler'],
            pressure_telemetry_note='Unique physical blocks sampled; exact allocation eviction counters. '
                                    'See pressure.overhead_note and the separate controlled diagnostic.',
        )
        summary['evidence']['cache_off_zero_hits'] = (
            True if not backend_config.enable_prefix_caching else None)
        summary['results_sha256'] = file_hash(results_path)
        summary['status'] = 'complete'
    except Exception as error:
        # Engine/model failures are expected external failures; preserve their
        # partial output and fail the job instead of presenting complete results.
        summary['status'] = 'failed'
        summary['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    return summary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--pool-size', type=int, required=True)
    parser.add_argument('--layout', choices=LAYOUTS, required=True)
    parser.add_argument('--order-seed', type=int, default=0)
    parser.add_argument('--concurrency', type=int, choices=CONCURRENCY_CAPS, required=True)
    parser.add_argument('--cache-mode', choices=('on', 'off'), required=True)
    parser.add_argument('--model-name', required=True, help='Local staged model directory.')
    parser.add_argument('--output-dir', required=True, help='Fresh per-condition output directory.')
    parser.add_argument('--max-model-len', type=int, default=2048)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--max-num-batched-tokens', type=int, default=2048)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    parser.add_argument('--dtype', default='bfloat16')
    parser.add_argument('--async-scheduling', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    config = BackendConfig(
        model_name=args.model_name, enable_prefix_caching=args.cache_mode == 'on',
        max_model_len=args.max_model_len, max_new_tokens=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization, kv_cache_memory_bytes=KV_BUDGET_BYTES,
        max_num_seqs=args.concurrency, max_num_batched_tokens=args.max_num_batched_tokens,
        enable_chunked_prefill=True, async_scheduling=args.async_scheduling,
        dtype=args.dtype, kv_cache_dtype='auto', reset_cache_between_cases=False,
    )
    print(run_mixed_condition(args.manifest, args.pool_size, args.layout, args.order_seed,
                              args.concurrency, config, args.output_dir))


if __name__ == '__main__':
    main()
