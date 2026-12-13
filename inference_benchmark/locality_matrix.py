"""Freeze the 192 locality conditions, or dispatch one whole frozen condition."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from prompt_mutation.build_locality_pool import (
    CONCURRENCY_CAPS, LAYOUTS, REUSE_PERCENTS, file_hash, get_trace, load_pool,
)
from .benchmark_config import BackendConfig, BenchmarkConfig, DatasetConfig, OutputConfig
from .benchmark_locality import KV_BUDGETS_GIB, run_locality_condition
from .mixed_traffic_matrix import matching_provenance
from .run_metadata import capture_run_metadata


def freeze_matrix(manifest_path, output_dir, model_name, order_seed=0, pilot=False, max_parallel=8):
    if not 1 <= max_parallel <= 8:
        raise ValueError('Use one to eight parallel GPU conditions.')
    manifest_path = Path(manifest_path).resolve()
    # Decode and validate the candidate pool once, not once per condition.
    manifest, _ = load_pool(manifest_path)
    if (manifest['num_bases'] != 1024 or manifest['num_requests'] != 6144
            or manifest['total_requests'] != 1024 or manifest['max_model_len'] != 2048
            or manifest['max_new_tokens'] != 64):
        raise ValueError('Both matrices require the full 1,024-family / 6,144-candidate pool.')
    if not Path(model_name).is_dir():
        raise ValueError('A locally staged model directory is required.')
    budgets = (2, 16) if pilot else KV_BUDGETS_GIB
    caps = (8, 64) if pilot else CONCURRENCY_CAPS
    reuses = (80,) if pilot else REUSE_PERCENTS
    traces = {(cap, reuse): get_trace(manifest, cap, reuse, order_seed)
              for cap in caps for reuse in reuses}
    config = BackendConfig(model_name=str(Path(model_name).resolve()),
        max_model_len=2048, max_new_tokens=64, max_num_batched_tokens=2048,
        enable_chunked_prefill=True, async_scheduling=True, dtype='bfloat16',
        kv_cache_dtype='auto', reset_cache_between_cases=False)
    conditions = []
    for gib in budgets:
        for cap in caps:
            for reuse in reuses:
                trace = traces[cap, reuse]
                for layout in LAYOUTS:
                    for cache_mode in ('off', 'on'):
                        index = len(conditions)
                        conditions.append({
                            'index': index, 'output_subdir': f'conditions/{index:03d}',
                            'kv_budget_gib': gib, 'kv_budget_bytes': gib * 1024**3,
                            'concurrency': cap, 'reuse_percent': reuse, 'layout': layout,
                            'cache_mode': cache_mode, 'order_seed': order_seed,
                            'total_requests': 1024, 'num_batches': trace['num_batches'],
                            'trace_sha256': trace['trace_sha256'],
                            'membership_sha256': trace['membership_sha256'],
                        })
    matrix = {
        'schema_version': 1, 'protocol': 'controlled_locality_matrix',
        'study': 'pilot' if pilot else 'full', 'manifest_path': str(manifest_path),
        'manifest_sha256': file_hash(manifest_path), 'requests_sha256': manifest['requests_sha256'],
        'backend': asdict(config), 'conditions': conditions, 'max_parallel': max_parallel,
        'provenance': capture_run_metadata(BenchmarkConfig(config, DatasetConfig(), OutputConfig())),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / 'conditions.json'
    path.write_text(json.dumps(matrix, indent=2) + '\n')
    return path


def run_index(conditions_path, index):
    path = Path(conditions_path).resolve()
    matrix = json.loads(path.read_text())
    condition = matrix['conditions'][index]
    if condition['index'] != index or index < 0:
        raise ValueError('Array index does not match the frozen condition matrix.')
    if file_hash(matrix['manifest_path']) != matrix['manifest_sha256']:
        raise ValueError('Frozen pool manifest changed after matrix preparation.')
    config = BackendConfig(**dict(matrix['backend'],
        kv_cache_memory_bytes=condition['kv_budget_bytes'], max_num_seqs=condition['concurrency'],
        enable_prefix_caching=condition['cache_mode'] == 'on'))
    current = capture_run_metadata(BenchmarkConfig(config, DatasetConfig(), OutputConfig()))
    if matching_provenance(current) != matching_provenance(matrix['provenance']):
        raise ValueError('Source, model/tokenizer metadata, or runtime changed after matrix preparation.')
    return run_locality_condition(matrix['manifest_path'], condition['layout'], condition['order_seed'],
        condition['concurrency'], condition['reuse_percent'], config, path.parent / condition['output_subdir'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze')
    freeze.add_argument('--manifest', required=True)
    freeze.add_argument('--output-dir', required=True)
    freeze.add_argument('--model-name', required=True)
    freeze.add_argument('--order-seed', type=int, default=0)
    freeze.add_argument('--pilot', action='store_true', help='16 conditions spanning budget/cap extremes at 80%% reuse.')
    freeze.add_argument('--max-parallel', type=int, default=8)
    run = commands.add_parser('run')
    run.add_argument('--conditions', required=True)
    run.add_argument('--index', type=int, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        print(freeze_matrix(args.manifest, args.output_dir, args.model_name,
                            args.order_seed, args.pilot, args.max_parallel))
    else:
        print(run_index(args.conditions, args.index))


if __name__ == '__main__':
    main()
