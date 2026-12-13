"""Freeze a Slurm condition matrix, or run exactly one frozen array index."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from prompt_mutation.build_mixed_pool import LAYOUTS, file_hash
from .benchmark_config import BackendConfig, BenchmarkConfig, DatasetConfig, OutputConfig
from .benchmark_mixed_traffic import CONCURRENCY_CAPS, KV_BUDGET_BYTES, load_trace, run_mixed_condition
from .run_metadata import capture_run_metadata


def freeze_matrix(manifest_path, output_dir, model_name, order_seed=0, pilot=False, max_parallel=8):
    if max_parallel < 1:
        raise ValueError('max_parallel must be positive.')
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    sizes = [p['pool_size'] for p in manifest['pools']]
    if not pilot and (manifest['num_bases'] != 4000 or sizes != [5000, 6000, 7000, 8000]):
        raise ValueError('The full study requires 4,000 bases and pools of 5k/6k/7k/8k.')
    if not Path(model_name).is_dir():
        raise ValueError('A locally staged model directory is required.')
    # Validate every chosen frozen input once, before submitting jobs.
    traces = {}
    for size in sizes:
        for layout in LAYOUTS:
            _, pool, trace, _ = load_trace(manifest_path, size, layout, order_seed)
            traces[size] = (pool, trace)
    config = BackendConfig(
        model_name=str(Path(model_name).resolve()), max_model_len=manifest['max_model_len'],
        max_new_tokens=manifest['max_new_tokens'], kv_cache_memory_bytes=KV_BUDGET_BYTES,
        max_num_batched_tokens=2048, enable_chunked_prefill=True, async_scheduling=True,
        dtype='bfloat16', kv_cache_dtype='auto', reset_cache_between_cases=False,
    )
    conditions = []
    for size in sizes:
        for layout in LAYOUTS:
            for cache_mode in ('off', 'on'):
                for concurrency in CONCURRENCY_CAPS:
                    index = len(conditions)
                    pool, trace = traces[size]
                    conditions.append({
                        'index': index, 'output_subdir': f'conditions/{index:03d}',
                        'pool_size': size, 'layout': layout, 'cache_mode': cache_mode,
                        'concurrency': concurrency, 'order_seed': order_seed,
                        'membership_sha256': pool['membership_sha256'],
                        'trace_sha256': trace['trace_sha256'],
                    })
    # Schedule matched C16 baselines first; frozen request order is unchanged.
    conditions.sort(key=lambda condition: condition['concurrency'] != 16)
    for index, condition in enumerate(conditions):
        condition.update(index=index, output_subdir=f'conditions/{index:03d}')
    matrix = {
        'schema_version': 1, 'protocol': 'mixed_traffic_matrix',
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


def matching_provenance(provenance):
    """Exclude paths, timestamps, allocation IDs and device UUIDs from identity."""
    return {
        **{key: provenance[key] for key in ('source_sha256', 'python_version', 'package_versions')},
        **{key: {name: provenance[key][name] for name in ('recorded_hf_revision', 'metadata_sha256')}
           for key in ('model', 'tokenizer')},
    }


def run_index(conditions_path, index):
    path = Path(conditions_path).resolve()
    matrix = json.loads(path.read_text())
    condition = matrix['conditions'][index]
    if condition['index'] != index or index < 0:
        raise ValueError('Array index does not match the frozen condition manifest.')
    if file_hash(matrix['manifest_path']) != matrix['manifest_sha256']:
        raise ValueError('Frozen pool manifest changed after condition preparation.')
    config = BackendConfig(**dict(matrix['backend'],
                                 max_num_seqs=condition['concurrency'],
                                 enable_prefix_caching=condition['cache_mode'] == 'on'))
    current = capture_run_metadata(BenchmarkConfig(config, DatasetConfig(), OutputConfig()))
    if matching_provenance(current) != matching_provenance(matrix['provenance']):
        raise ValueError('Source, model/tokenizer metadata, or runtime changed after matrix preparation.')
    return run_mixed_condition(
        matrix['manifest_path'], condition['pool_size'], condition['layout'],
        condition['order_seed'], condition['concurrency'], config,
        path.parent / condition['output_subdir'],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze')
    freeze.add_argument('--manifest', required=True)
    freeze.add_argument('--output-dir', required=True)
    freeze.add_argument('--model-name', required=True)
    freeze.add_argument('--order-seed', type=int, default=0)
    freeze.add_argument('--pilot', action='store_true', help='Permit a smaller separately prepared pool.')
    freeze.add_argument('--max-parallel', type=int, default=8)
    run = commands.add_parser('run')
    run.add_argument('--conditions', required=True)
    run.add_argument('--index', required=True, type=int)
    args = parser.parse_args()
    if args.command == 'freeze':
        print(freeze_matrix(args.manifest, args.output_dir, args.model_name, args.order_seed, args.pilot,
                            args.max_parallel))
    else:
        print(run_index(args.conditions, args.index))


if __name__ == '__main__':
    main()
