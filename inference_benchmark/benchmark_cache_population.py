"""Separate CLI for admitted populate-then-query trials; no pairwise controls."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

from .benchmark_config import BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig
from .benchmark_prefix_cache import make_backend
from .cache_population import (PROTOCOL, combine_evidence, content_hash, make_trace,
                               prepare_layout, run_trial, select_batches)
from .case_builder import load_mutation_records
from .run_metadata import capture_run_metadata


def run_population(config, selection_file, max_records=None, require_selection=False,
                   batch_all=False):
    tasks = config.dataset.layout_tasks
    if not tasks or len({t.layout_name for t in tasks}) != len(tasks):
        raise ValueError('Supply distinct layout names and their mutation files.')
    if '{layout}' not in config.output.run_name_template:
        raise ValueError('Run name template must contain {layout}.')
    if config.backend.backend_name != 'vllm' or not config.backend.use_async_ttft:
        raise ValueError('Population experiments require vLLM V1 streaming TTFT.')
    if config.backend.max_new_tokens <= 0 or (max_records is not None and max_records <= 0):
        raise ValueError('Token and source count limits must be positive.')
    # Read inputs and check destinations before paying for engine startup.
    inputs = {task.layout_name: load_mutation_records(task.mutation_jsonl_path) for task in tasks}
    selection_path = Path(selection_file)
    saved = json.loads(selection_path.read_text()) if selection_path.exists() else None
    if require_selection and saved is None:
        raise ValueError('Selection file is required but does not exist.')
    batching = 'all_fit_batches' if batch_all else 'single'
    if saved is not None and saved.get('batching', 'single') != batching:
        raise ValueError('Selection batching mode differs; use a new selection file.')
    out_dir = Path(config.output.output_dir)
    paths = {t.layout_name: out_dir / (config.output.run_name_template.format(layout=t.layout_name)
                                     + '.population.jsonl') for t in tasks}
    for path in paths.values():
        if path.exists() or path.with_suffix('.summary.json').exists():
            raise ValueError(f'Output already exists; use a new run name/directory: {path}')
    provenance = capture_run_metadata(config)
    task_order = list(tasks)
    random.Random(config.dataset.order_seed or 0).shuffle(task_order)
    provenance['layout_execution_order'] = [t.layout_name for t in task_order]
    backend = make_backend(config.backend, population_telemetry=True)
    startup = time.perf_counter()
    backend.start()
    startup_seconds = time.perf_counter() - startup
    try:
        capacity = backend.cache_capacity()
        layouts = {name: prepare_layout(records, backend) for name, records in inputs.items()}
        identity = {
            'protocol': PROTOCOL,
            'model_name': config.backend.model_name,
            'max_new_tokens': config.backend.max_new_tokens,
            'block_size_tokens': capacity['block_size_tokens'],
            'corpus_sha256': content_hash(layouts),
        }
        if saved is not None and saved['identity'] != identity:
            raise ValueError('Selection manifest does not match the model, tokenized inputs, '
                             'generation limit or block size.')
        saved_batches = (saved.get('batches', [saved['selected_source_ids']])
                         if saved is not None else None)
        batches, bounds = select_batches(
            layouts, capacity, config.backend.max_new_tokens, max_records,
            saved_batches, batch_all=batch_all,
        )
        selected_ids = [sid for batch in batches for sid in batch]
        if saved is not None and selected_ids != saved['selected_source_ids']:
            raise ValueError('Selection batch membership differs from selected source IDs.')
        if saved is None:
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            saved = {'identity': identity, 'selected_source_ids': selected_ids,
                     'batching': batching, 'batches': batches,
                     'selection_seed': 0, 'initial_capacity': capacity,
                     'initial_admission': bounds,
                     'selection_rule': 'Fixed random order; common batches fitting every layout. '
                                       'Single mode stops after the first batch; not maximum packing.'}
            with selection_path.open('x') as stream:
                json.dump(saved, stream, indent=2)
        # Warmup is outside trial timing. Every cache-on layout resets after it.
        first_layout = layouts[tasks[0].layout_name]
        for i in range(config.backend.warmup_iters):
            rec = first_layout[selected_ids[i % len(selected_ids)]]
            backend.generate_token_ids(rec['population'], request_id=f'warmup::{i}')
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for task in task_order:
            rows, batch_reports, trace_hashes = [], [], []
            for batch_index, ids in enumerate(batches):
                trace = make_trace(layouts[task.layout_name], ids,
                                   (config.dataset.order_seed or 0) + batch_index)
                trace_hash = content_hash([(phase, rec['source_id'], rec[phase]) for phase, rec in trace])
                start = time.perf_counter()
                batch_rows, evidence = run_trial(backend, trace, capacity['block_size_tokens'])
                duration = time.perf_counter() - start
                for row in batch_rows:
                    row['batch_index'] = batch_index
                    row['event_index'] += len(rows)
                rows.extend(batch_rows)
                batch_reports.append({
                    'batch_index': batch_index, 'selected_source_ids': ids,
                    'num_source_records': len(ids), 'num_requests': len(batch_rows),
                    'trace_sha256': trace_hash, 'admission': bounds[batch_index][task.layout_name],
                    'evidence': evidence, 'measurement_wall_clock_seconds': duration,
                })
                trace_hashes.append(trace_hash)
                print(f'[population] {task.layout_name}: batch {batch_index + 1}/{len(batches)}; '
                      f'{len(ids)} sources', flush=True)
            peak = max((b['admission'] for b in batch_reports), key=lambda b: b['required_blocks'])
            path = paths[task.layout_name]
            summary = {
                'protocol': PROTOCOL, 'status': 'complete', 'layout_name': task.layout_name,
                'backend': asdict(config.backend), 'dataset': asdict(config.dataset),
                'provenance': provenance, 'trace_sha256': content_hash(trace_hashes),
                'selection_sha256': content_hash(saved), 'selected_source_ids': selected_ids,
                'num_source_records': len(selected_ids), 'num_requests': len(rows),
                'batching': batching, 'num_batches': len(batches), 'batches': batch_reports,
                'capacity': capacity, 'admission': peak, 'admission_scope': 'largest_batch',
                'evidence': combine_evidence([b['evidence'] for b in batch_reports]),
                'measurement_wall_clock_seconds': sum(
                    b['measurement_wall_clock_seconds'] for b in batch_reports),
                'engine_startup_seconds': startup_seconds,
                'phase_request_wall_clock_seconds': {
                    phase: sum(r['result']['wall_clock_seconds'] for r in rows if r['phase'] == phase)
                    for phase in ('population', 'query')
                },
                'output_path': str(path),
            }
            with path.open('x') as stream:
                for row in rows:
                    stream.write(json.dumps(row) + '\n')
            with path.with_suffix('.summary.json').open('x') as stream:
                json.dump(summary, stream, indent=2)
            written.append(path)
            print(f'[population] {task.layout_name}: {len(selected_ids)} sources in {len(batches)} batches; '
                  f'peak {peak["required_blocks"]}/{peak["available_blocks"]} blocks -> {path}')
        return written
    finally:
        backend.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-name', required=True)
    p.add_argument('--max-model-len', type=int, required=True)
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    p.add_argument('--kv-cache-memory-bytes', type=int,
                   help='Integer bytes per GPU; omitted means automatic sizing.')
    p.add_argument('--cache-mode', choices=['on', 'off'], required=True)
    p.add_argument('--layouts', nargs='+', required=True)
    p.add_argument('--mutation-jsonls', nargs='+', required=True)
    p.add_argument('--selection-file', required=True,
                   help='Create on the smallest budget first; reuse for every comparison.')
    p.add_argument('--require-selection', action='store_true')
    p.add_argument('--max-records', type=int, help='Cap source records when creating the selection.')
    p.add_argument('--batch-all', action='store_true',
                   help='Cover every selected source in independent cache-fitting batches.')
    p.add_argument('--order-seed', type=int, default=0)
    p.add_argument('--warmup-iters', type=int, default=2)
    p.add_argument('--no-chat-template', action='store_true')
    p.add_argument('--tokenizer-path')
    p.add_argument('--trust-remote-code', action='store_true')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--run-name-template', required=True, help='Must contain {layout}.')
    args = p.parse_args()
    if len(args.layouts) != len(args.mutation_jsonls):
        p.error('--layouts and --mutation-jsonls must have the same length.')
    if not 0 < args.gpu_memory_utilization <= 1:
        p.error('--gpu-memory-utilization must be in (0, 1].')
    if args.kv_cache_memory_bytes is not None and args.kv_cache_memory_bytes <= 0:
        p.error('--kv-cache-memory-bytes must be positive.')
    if args.warmup_iters < 0:
        p.error('--warmup-iters must be nonnegative.')
    config = BenchmarkConfig(
        backend=BackendConfig(
            model_name=args.model_name, enable_prefix_caching=args.cache_mode == 'on',
            max_model_len=args.max_model_len, max_new_tokens=args.max_new_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            apply_chat_template=not args.no_chat_template, tokenizer_path=args.tokenizer_path,
            trust_remote_code=args.trust_remote_code, warmup_iters=args.warmup_iters,
            reset_cache_between_cases=False,
        ),
        dataset=DatasetConfig(layout_tasks=[LayoutTask(name, path) for name, path
                                            in zip(args.layouts, args.mutation_jsonls)],
                              order_seed=args.order_seed),
        output=OutputConfig(output_dir=args.output_dir, run_name_template=args.run_name_template),
    )
    run_population(config, args.selection_file, args.max_records, args.require_selection, args.batch_all)


if __name__ == '__main__':
    main()
