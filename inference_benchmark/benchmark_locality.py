"""Replay controlled locality in complete native async batches with persistent KV."""

import argparse
import asyncio
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import time

from prompt_mutation.build_locality_pool import (
    CONCURRENCY_CAPS, LAYOUTS, PROTOCOL, REUSE_PERCENTS,
    content_hash, file_hash, load_trace, tokenizer_metadata,
)
from .benchmark_config import BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig
from .benchmark_mixed_traffic import LiveProgress, WARMUP_PROMPTS, check_result
from .benchmark_prefix_cache import make_backend
from .mixed_telemetry import read_pressure, validate_locality_native_contract
from .run_metadata import capture_run_metadata


KV_BUDGETS_GIB = (2, 4, 8, 16)


def check_tokenizer(manifest, tokenizer):
    actual = tokenizer_metadata(tokenizer)
    for key in ('files_sha256', 'chat_template_sha256', 'add_special_tokens',
                'add_generation_prompt', 'bos_token_id'):
        if actual[key] != manifest['tokenizer'][key]:
            raise ValueError(f'Running tokenizer differs from the frozen tokenizer: {key}')


def warmup_token_ids(tokenizer, text):
    formatted = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True)
    tokens = list(tokenizer.encode(formatted, add_special_tokens=False))
    if tokens[0] != tokenizer.bos_token_id or tokens.count(tokenizer.bos_token_id) != 1:
        raise ValueError('Warmup must contain exactly one leading BOS token.')
    return tokens


def admission_by_request(pressure, request_ids):
    """vLLM adds an eight-hex suffix internally; require an exact bijection."""
    expected = set(request_ids)
    mapped = {}
    for internal_id, hits in pressure['first_admission_cached_tokens'].items():
        external_id = internal_id
        if external_id not in expected and re.search(r'-[0-9a-f]{8}$', internal_id):
            external_id = internal_id[:-9]
        if external_id not in expected or external_id in mapped:
            raise ValueError('First-admission internal IDs do not map one-to-one to the frozen trace.')
        mapped[external_id] = (internal_id, hits)
    if set(mapped) != expected:
        raise ValueError('First-admission telemetry does not cover the complete frozen trace.')
    return mapped


def attach_admission_cache(measured, pressure, request_ids, common_prefix_tokens, block_size, cache_on):
    mapped = admission_by_request(pressure, request_ids)
    common_full_blocks = common_prefix_tokens // block_size * block_size
    for row in measured:
        internal_id, hits = mapped[row['request_id']]
        if (not isinstance(hits, int) or not 0 <= hits < row['prompt_tokens']
                or hits % block_size or (not cache_on and hits != 0)):
            raise ValueError('Invalid first-admission cache count for a frozen request.')
        row['cache'] = {
            'internal_request_id': internal_id, 'admission_cached_tokens': hits,
            'common_header_cached_tokens': min(hits, common_full_blocks),
            'additional_prefix_cached_tokens': max(0, hits - common_full_blocks),
            'final_cached_tokens': row['result']['num_cached_tokens'],
        }


async def replay_batches(backend, rows, trace, layout, output_stream, progress_context=None):
    """Submit each frozen batch in order, awaiting every completion before the next."""
    measured, batches = [], []
    in_flight = peak_in_flight = 0
    started_at = time.perf_counter()
    progress = LiveProgress(*progress_context, len(rows), started_at) if progress_context else None
    if progress:
        progress.publish(started_at)

    async def request(event_index, batch_index, batch_started_at):
        nonlocal in_flight, peak_in_flight
        row = rows[event_index]
        prompt = row['layouts'][layout]
        tokens = prompt['prompt_token_ids']
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            result = await backend.generate_token_ids_async(tokens, row['request_id'])
        finally:
            in_flight -= 1
        check_result(result, tokens, backend.enable_prefix_caching, backend.max_new_tokens)
        if result.raw['request_id'] != row['request_id']:
            raise ValueError('Engine returned a different external request ID.')
        timing = {key: result.raw[key] for key in ('submitted_at', 'first_token_at', 'completed_at')}
        event = {
            'protocol': PROTOCOL, 'event_index': event_index, 'batch_index': batch_index,
            'is_first_batch': batch_index == 0,
            **{key: row[key] for key in ('request_id', 'source_id', 'context_sha256', 'kind',
                                         'version_index', 'mutation_type', 'reference_answers')},
            'layout': layout, 'prompt_token_sha256': prompt['prompt_token_sha256'],
            'prompt_tokens': len(tokens), 'timing': timing,
            'offline_trace_wait_seconds': timing['submitted_at'] - started_at,
            'batch_submission_wait_seconds': timing['submitted_at'] - batch_started_at,
            'result': result.to_dict(),
        }
        output_stream.write(json.dumps(event, sort_keys=True) + '\n')
        measured.append(event)
        if progress:
            progress.record(event)
        return event

    async def workload():
        for frozen in trace['batches']:
            batch_started_at = time.perf_counter()
            tasks = [asyncio.create_task(request(i, frozen['batch_index'], batch_started_at))
                     for i in range(frozen['start_index'], frozen['end_index'])]
            try:
                events = await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            batch_completed_at = time.perf_counter()
            batches.append({
                **frozen, 'is_first_batch': frozen['batch_index'] == 0,
                'started_at': batch_started_at, 'completed_at': batch_completed_at,
                'makespan_seconds': batch_completed_at - batch_started_at,
                'first_submitted_at': min(e['timing']['submitted_at'] for e in events),
                'last_completed_at': max(e['timing']['completed_at'] for e in events),
            })

    worker = asyncio.create_task(workload())
    ticker = asyncio.create_task(progress.tick()) if progress else None
    try:
        if ticker:
            done, _ = await asyncio.wait((worker, ticker), return_when=asyncio.FIRST_COMPLETED)
            if ticker in done:
                await ticker
        await worker
    finally:
        for task in (worker, ticker):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(t for t in (worker, ticker) if t is not None), return_exceptions=True)
    completed_at = time.perf_counter()
    output_stream.flush()
    if progress:
        progress.publish(completed_at, status='replay_complete')
    return measured, {
        'started_at': started_at, 'completed_at': completed_at,
        'makespan_seconds': completed_at - started_at, 'batches': batches,
        'peak_client_in_flight': peak_in_flight,
        'progress_write_seconds': progress.write_seconds if progress else 0,
    }


def run_locality_condition(manifest_path, layout, order_seed, concurrency, reuse_percent,
                           backend_config, output_dir):
    budget = backend_config.kv_cache_memory_bytes
    if (concurrency not in CONCURRENCY_CAPS or reuse_percent not in REUSE_PERCENTS
            or budget not in [gib * 1024**3 for gib in KV_BUDGETS_GIB]
            or layout not in LAYOUTS):
        raise ValueError('Condition is outside the controlled-locality study factors.')
    if (backend_config.backend_name != 'vllm' or not backend_config.use_async_ttft
            or backend_config.max_num_seqs != concurrency
            or backend_config.max_num_batched_tokens != 2048
            or backend_config.enable_chunked_prefill is not True
            or backend_config.async_scheduling is not True
            or backend_config.dtype != 'bfloat16' or backend_config.kv_cache_dtype != 'auto'
            or backend_config.max_model_len != 2048 or backend_config.max_new_tokens != 64
            or backend_config.temperature != 0 or not backend_config.apply_chat_template
            or backend_config.warmup_iters != len(WARMUP_PROMPTS)
            or backend_config.reset_cache_between_cases):
        raise ValueError('Locality runs require the frozen BF16 native async scheduler controls.')
    if not Path(backend_config.model_name).is_dir():
        raise ValueError('Use a locally staged model directory.')
    manifest, trace, rows = load_trace(manifest_path, concurrency, reuse_percent, order_seed)
    if (manifest['total_requests'] != 1024
            or backend_config.max_model_len != manifest['max_model_len']
            or backend_config.max_new_tokens != manifest['max_new_tokens']):
        raise ValueError('Model/generation limits differ from the frozen pool.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    backend_config = replace(backend_config, mixed_telemetry_path=str((output_dir / 'pressure.json').resolve()))
    results_path, summary_path = output_dir / 'requests.locality.jsonl', output_dir / 'summary.json'
    condition = {'kv_budget_gib': budget // 1024**3, 'kv_budget_bytes': budget,
                 'layout': layout, 'order_seed': order_seed, 'concurrency': concurrency,
                 'reuse_percent': reuse_percent,
                 'cache_mode': 'on' if backend_config.enable_prefix_caching else 'off'}
    metadata_config = BenchmarkConfig(backend_config,
        DatasetConfig(layout_tasks=[LayoutTask(layout, str(manifest_path))], order_seed=order_seed),
        OutputConfig(output_dir=str(output_dir)))
    summary = {
        'schema_version': 1, 'protocol': PROTOCOL, 'status': 'running',
        'condition': condition, 'backend': asdict(backend_config),
        'manifest_path': str(Path(manifest_path).resolve()), 'manifest_sha256': file_hash(manifest_path),
        'requests_sha256': manifest['requests_sha256'], 'trace': trace,
        'trace_sha256': trace['trace_sha256'], 'membership_sha256': trace['membership_sha256'],
        'request_ids': trace['request_ids'], 'tokenizer': manifest['tokenizer'],
        'common_prefix_tokens': manifest['common_prefix_tokens'][layout],
        'provenance': capture_run_metadata(metadata_config),
        'clock': 'time.perf_counter', 'results_file': results_path.name,
        'timing_definition': 'submission through streamed first token/completion, including engine queueing; '
                             'whole-study and per-batch makespans include client dispatch and completion bookkeeping',
        'cache_definition': 'First successful scheduler admission before step work; common header is the '
                            'global common prefix rounded down to full blocks. Additional prefix is not '
                            'necessarily passage tokens. Final native counts may include own recomputation.',
        'progress_cache_note': 'Live progress.cached_prompt_tokens sums final native counts, not first-admission hits.',
        'offload': {'cpu_offload_gb': 0, 'kv_offloading_size': None, 'kv_transfer': False},
        'evidence': {'cache_reset_succeeded': None, 'cache_off_zero_hits': None},
    }
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    backend = make_backend(backend_config, population_telemetry=True)
    condition_started_at = time.perf_counter()
    try:
        try:
            summary['admission_native_contract'] = validate_locality_native_contract()
            backend.start()
            summary['engine_startup_seconds'] = time.perf_counter() - condition_started_at
            check_tokenizer(manifest, backend._tokenizer)
            capacity = backend.cache_capacity()
            if (capacity['max_model_len'] != backend_config.max_model_len
                    or not 0 <= budget - capacity['allocated_bytes'] < capacity['bytes_per_block']):
                raise ValueError('Allocated KV pool differs from requested budget beyond block rounding.')
            summary['capacity'] = capacity
            frozen_hashes = {row['layouts'][layout]['prompt_token_sha256'] for row in rows}
            warmup_hashes = []
            for i, text in enumerate(WARMUP_PROMPTS):
                tokens = warmup_token_ids(backend._tokenizer, text)
                token_hash = content_hash(tokens)
                if token_hash in frozen_hashes:
                    raise ValueError('Warmup must be disjoint from the measured trace.')
                backend.generate_token_ids(tokens, request_id=f'warmup::{i}')
                warmup_hashes.append(token_hash)
            summary['warmup_token_sha256'] = warmup_hashes
            if not backend.reset_prefix_cache():
                raise RuntimeError('Prefix-cache reset failed before the locality study.')
            summary['evidence']['cache_reset_succeeded'] = True
            with results_path.open('x') as stream:
                measured, timing = backend.run_async(replay_batches(
                    backend, rows, trace, layout, stream,
                    (output_dir / 'progress.json', condition, summary['manifest_sha256'])))
            measured.sort(key=lambda r: r['event_index'])
            if [r['request_id'] for r in measured] != trace['request_ids']:
                raise ValueError('Measured requests do not cover the complete frozen trace.')
            summary.update(timing, num_requests=len(measured))
        finally:
            shutdown_started_at = time.perf_counter()
            backend.stop()
            summary['engine_shutdown_seconds'] = time.perf_counter() - shutdown_started_at
            summary['condition_wall_clock_seconds'] = time.perf_counter() - condition_started_at
        pressure = read_pressure(backend_config.mixed_telemetry_path, capacity,
                                 timing['started_at'], timing['completed_at'])
        attach_admission_cache(measured, pressure, trace['request_ids'],
                               manifest['common_prefix_tokens'][layout], capacity['block_size_tokens'],
                               backend_config.enable_prefix_caching)
        summary['pressure'] = pressure
        summary['common_header_full_block_tokens'] = (
            manifest['common_prefix_tokens'][layout] // capacity['block_size_tokens'] * capacity['block_size_tokens'])
        summary['cache_totals'] = {key: sum(row['cache'][key] for row in measured) for key in
            ('admission_cached_tokens', 'common_header_cached_tokens',
             'additional_prefix_cached_tokens', 'final_cached_tokens')}
        summary['evidence'].update(
            cache_off_zero_hits=True if not backend_config.enable_prefix_caching else None,
            eviction_events=pressure['counters']['allocation_evicted_blocks'],
            preemptions=pressure['counters']['preemptions'],
        )
        temporary = results_path.with_suffix('.tmp')
        temporary.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in measured))
        temporary.replace(results_path)
        summary['results_sha256'] = file_hash(results_path)
        summary['status'] = 'complete'
    except Exception as error:
        # External model/engine failures must leave a failed summary and partial rows.
        summary['status'] = 'failed'
        summary['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    return summary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--layout', choices=LAYOUTS, required=True)
    parser.add_argument('--order-seed', type=int, default=0)
    parser.add_argument('--concurrency', choices=CONCURRENCY_CAPS, type=int, required=True)
    parser.add_argument('--reuse-percent', choices=REUSE_PERCENTS, type=int, required=True)
    parser.add_argument('--kv-budget-gib', choices=KV_BUDGETS_GIB, type=int, required=True)
    parser.add_argument('--cache-mode', choices=('off', 'on'), required=True)
    parser.add_argument('--model-name', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    config = BackendConfig(model_name=args.model_name, enable_prefix_caching=args.cache_mode == 'on',
        max_model_len=2048, max_new_tokens=64, kv_cache_memory_bytes=args.kv_budget_gib * 1024**3,
        max_num_seqs=args.concurrency, max_num_batched_tokens=2048, enable_chunked_prefill=True,
        async_scheduling=True, dtype='bfloat16', kv_cache_dtype='auto', reset_cache_between_cases=False)
    print(run_locality_condition(args.manifest, args.layout, args.order_seed, args.concurrency,
                                 args.reuse_percent, config, args.output_dir))


if __name__ == '__main__':
    main()
