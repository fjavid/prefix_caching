"""Allocated-GPU control: warm a prefix, overflow native KV storage, revisit it.

This deliberately ordered control is separate from the uniformly shuffled study.
It never adds requests to or changes ordering in the four main pools.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from prompt_mutation.build_mixed_pool import content_hash, file_hash
from .benchmark_config import BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig
from .benchmark_mixed_traffic import KV_BUDGET_BYTES, WARMUP_PROMPTS, check_result, check_tokenizer, load_trace
from .benchmark_prefix_cache import make_backend
from .mixed_telemetry import read_pressure
from .run_metadata import capture_run_metadata


def prefix_keys(tokens, block_size):
    previous = ''
    keys = []
    # vLLM always recomputes the last prompt token to get logits.
    for offset in range(0, len(tokens) - block_size, block_size):
        previous = content_hash([previous, tokens[offset:offset + block_size]])
        keys.append(previous)
    return keys


def run_diagnostic(manifest_path, model_name, output_dir):
    if not Path(model_name).is_dir():
        raise ValueError('Use a locally staged model directory for the diagnostic.')
    manifest = json.loads(Path(manifest_path).read_text())
    pool = manifest['pools'][-1]
    seed = pool['traces'][0]['order_seed']
    _, _, _, rows = load_trace(manifest_path, pool['pool_size'], 'stable_first_blind', seed)
    bases = sorted((r for r in rows if r['kind'] == 'base'), key=lambda r: r['request_id'])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    config = BackendConfig(
        model_name=str(Path(model_name).resolve()), enable_prefix_caching=True,
        max_model_len=manifest['max_model_len'], max_new_tokens=manifest['max_new_tokens'],
        kv_cache_memory_bytes=KV_BUDGET_BYTES, max_num_seqs=1, max_num_batched_tokens=2048,
        enable_chunked_prefill=True, async_scheduling=True, dtype='bfloat16', kv_cache_dtype='auto',
        reset_cache_between_cases=False,
        mixed_telemetry_path=str((output_dir / 'pressure.json').resolve()),
    )
    metadata_config = BenchmarkConfig(config, DatasetConfig([LayoutTask('diagnostic', str(manifest_path))]),
                                      OutputConfig(str(output_dir)))
    summary = {'schema_version': 1, 'protocol': 'mixed_pressure_diagnostic', 'status': 'running',
               'backend': asdict(config), 'manifest_sha256': file_hash(manifest_path),
               'provenance': capture_run_metadata(metadata_config)}
    backend = make_backend(config, population_telemetry=True)
    try:
        try:
            backend.start()
            check_tokenizer(manifest, backend)
            capacity = backend.cache_capacity()
            if not 0 <= KV_BUDGET_BYTES - capacity['allocated_bytes'] < capacity['bytes_per_block']:
                raise ValueError('Diagnostic KV allocation differs from 2 GiB.')
            summary['capacity'] = capacity
            frozen_hashes = {r['layouts']['stable_first_blind']['prompt_token_sha256'] for r in rows}
            for i, prompt in enumerate(WARMUP_PROMPTS):
                tokens = backend.prompt_token_ids(prompt)
                if content_hash(tokens) in frozen_hashes:
                    raise ValueError('Diagnostic warmup must be disjoint from prepared prompts.')
                backend.generate_token_ids(tokens, f'diagnostic-warmup::{i}')
            if not backend.reset_prefix_cache():
                raise RuntimeError('Diagnostic reset failed.')
            started_at = time.perf_counter()
            anchor = bases[0]
            anchor_tokens = anchor['layouts']['stable_first_blind']['prompt_token_ids']
            block_size = capacity['block_size_tokens']
            anchor_keys = prefix_keys(anchor_tokens, block_size)
            if len(anchor_keys) < 2:
                raise ValueError('Diagnostic anchor needs at least two reusable full blocks.')
            observed = []
            with (output_dir / 'requests.diagnostic.jsonl').open('x') as stream:
                def request(row, phase):
                    tokens = row['layouts']['stable_first_blind']['prompt_token_ids']
                    result = backend.generate_token_ids(tokens, f'{phase}::{len(observed)}')
                    check_result(result, tokens, True, config.max_new_tokens)
                    record = {'phase': phase, 'request_id': row['request_id'],
                              'prompt_token_sha256': content_hash(tokens), 'result': result.to_dict()}
                    observed.append(record)
                    stream.write(json.dumps(record) + '\n')
                    stream.flush()
                    return result

                cold = request(anchor, 'cold')
                warm = request(anchor, 'warm_repeat')
                if warm.num_cached_tokens < len(anchor_keys) * block_size:
                    raise ValueError('Exact repeat did not demonstrate the expected warm-prefix hit.')
                unique = set()
                overflow_target = 2 * (capacity['num_gpu_blocks'] - capacity['reserved_blocks'])
                for filler in bases[1:]:
                    tokens = filler['layouts']['stable_first_blind']['prompt_token_ids']
                    keys = prefix_keys(tokens, block_size)
                    # A filler must not refresh the anchor's last reusable block.
                    if anchor_keys[-1] in keys:
                        continue
                    request(filler, 'overflow')
                    unique.update(keys)
                    if len(unique) > overflow_target:
                        break
                if len(unique) <= overflow_target:
                    raise ValueError('Prepared bases do not provide >2x-capacity distinct reusable blocks.')
                revisit = request(anchor, 'revisit')
            completed_at = time.perf_counter()
        finally:
            try:
                backend.stop()
            except Exception as error:
                summary.update(status='failed', shutdown_error=f'{type(error).__name__}: {error}')
                raise
        pressure = read_pressure(config.mixed_telemetry_path, capacity, started_at, completed_at)
        counters = pressure['counters']
        if (counters['allocation_evicted_blocks'] <= 0 or counters['other_removed_blocks'] != 0
                or counters['preemptions'] != 0 or revisit.num_cached_tokens >= warm.num_cached_tokens):
            raise ValueError('Control did not establish an allocation eviction followed by lost prefix reuse.')
        summary.update(status='complete', pressure=pressure, num_requests=len(observed),
                       makespan_seconds=completed_at - started_at,
                       cold_cached_tokens=cold.num_cached_tokens,
                       warm_cached_tokens=warm.num_cached_tokens,
                       revisit_cached_tokens=revisit.num_cached_tokens,
                       distinct_overflow_prefix_blocks=len(unique),
                       interpretation='Known warm hit, >2x-capacity distinct prefix working set, '
                                      'allocation-driven removals, then loss of the warm prefix; '
                                      'common boilerplate may still hit on revisit.')
    except Exception as error:
        summary.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        (output_dir / 'diagnostic.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return output_dir / 'diagnostic.summary.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--model-name', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    print(run_diagnostic(args.manifest, args.model_name, args.output_dir))


if __name__ == '__main__':
    main()
