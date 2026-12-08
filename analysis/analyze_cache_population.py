"""Analyze one matched population budget sweep/repeat, separately from pairs."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from inference_benchmark.cache_population import PROTOCOL, combine_evidence


def percentile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def phase_metrics(rows):
    ttft = [r['result']['ttft_seconds'] for r in rows]
    if any(v is None or not math.isfinite(v) or v <= 0 for v in ttft):
        raise ValueError('Missing or invalid streaming TTFT.')
    quality = [r['answer_quality'] for r in rows]
    scored = [q for q in quality if q['reference_available']]
    return {
        'requests': len(rows), 'ttft_mean_seconds': mean(ttft),
        'ttft_p50_seconds': percentile(ttft, 0.5),
        'ttft_p95_seconds': percentile(ttft, 0.95),
        'request_wall_clock_seconds': sum(r['result']['wall_clock_seconds'] for r in rows),
        'hit_token_fraction': sum(r['result']['num_cached_tokens'] for r in rows)
                              / sum(r['result']['prompt_tokens'] for r in rows),
        'requests_with_hits': sum(r['result']['num_cached_tokens'] > 0 for r in rows),
        'reference_count': len(scored), 'reference_coverage': len(scored) / len(rows),
        'empty_output_rate': mean(q['empty_output'] for q in quality),
        'exact_match': mean(q['exact_match'] for q in scored) if scored else None,
        'token_f1': mean(q['token_f1'] for q in scored) if scored else None,
    }


def check_capacity_evidence(evidence, admission, capacity, on):
    if (not evidence['reuse_telemetry_complete']
            or (on and (evidence['cache_reset_succeeded'] is not True
                        or evidence['retention_checks_passed'] is not True))
            or (not on and evidence['cache_off_zero_hits'] is not True)):
        raise ValueError('Missing capacity/retention evidence.')
    available = capacity['num_gpu_blocks'] - capacity['reserved_blocks']
    if (admission['available_blocks'] != available
            or not 0 < admission['required_blocks'] <= available
            or admission['required_bytes'] != admission['required_blocks'] * capacity['bytes_per_block']):
        raise ValueError('Trial does not fit the recorded allocated KV pool.')


def read_run(path):
    path = Path(path)
    summary = json.loads(path.with_suffix('.summary.json').read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if summary['protocol'] != PROTOCOL or summary['status'] != 'complete':
        raise ValueError('Only complete population trials can be analyzed.')
    n = summary['num_source_records']
    ids = summary['selected_source_ids']
    if (len(rows) != 2 * n or summary['num_requests'] != len(rows) or n == 0
            or len(ids) != n or len(set(ids)) != n):
        raise ValueError('Incomplete population/query phases or duplicate sources.')
    on, capacity = summary['backend']['enable_prefix_caching'], summary['capacity']
    check_capacity_evidence(summary['evidence'], summary['admission'], capacity, on)
    # Old single-trial pilot files remain readable.
    batches = summary.get('batches', [summary])
    if not batches or len(batches) != summary.get('num_batches', 1):
        raise ValueError('Incomplete batch list.')
    if [sid for b in batches for sid in b['selected_source_ids']] != ids:
        raise ValueError('Batch membership differs from the declared selection.')
    offset = 0
    for batch_index, batch in enumerate(batches):
        count = batch['num_source_records']
        batch_ids = batch['selected_source_ids']
        batch_rows = rows[offset:offset + 2 * count]
        if (count <= 0 or count != len(batch_ids) or batch['num_requests'] != 2 * count
                or len(batch_rows) != 2 * count or batch.get('batch_index', 0) != batch_index):
            raise ValueError('Incomplete population/query batch.')
        check_capacity_evidence(batch['evidence'], batch['admission'], capacity, on)
        for i, row in enumerate(batch_rows):
            phase = 'population' if i < count else 'query'
            if (row['protocol'] != PROTOCOL or row['event_index'] != offset + i
                    or row.get('batch_index', 0) != batch_index or row['phase'] != phase):
                raise ValueError('Invalid event ordering or mixed batches/protocols.')
            result = row['result']
            cached, expected = result['num_cached_tokens'], row['guaranteed_cached_tokens']
            if cached is None or not 0 <= expected <= cached < result['prompt_tokens']:
                raise ValueError('Missing or inconsistent observed cache reuse.')
            if (not on or i == 0) and cached != 0:
                raise ValueError('Cache-off or first batch request has cache hits.')
        for phase_rows in (batch_rows[:count], batch_rows[count:]):
            if (len(set(r['source_id'] for r in phase_rows)) != count
                    or set(r['source_id'] for r in phase_rows) != set(batch_ids)):
                raise ValueError('Source IDs do not match the declared batch selection.')
        offset += len(batch_rows)
    if offset != len(rows):
        raise ValueError('Requests are missing from batch summaries.')
    if 'batches' in summary:
        peak = max((b['admission'] for b in batches), key=lambda b: b['required_blocks'])
        evidence = combine_evidence([b['evidence'] for b in batches])
        if peak != summary['admission'] or evidence != summary['evidence']:
            raise ValueError('Aggregate capacity/evidence differs from batch summaries.')
    return summary, rows


def analyze_population(paths):
    groups = {}
    selection = None
    common_config = None
    common_provenance = None
    common_geometry = None
    layout_traces = {}
    for path in paths:
        summary, rows = read_run(path)
        backend = summary['backend']
        budget = (backend['kv_cache_memory_bytes'], backend['gpu_memory_utilization'])
        comparison_config = {k: v for k, v in backend.items() if k not in
                             ('enable_prefix_caching', 'kv_cache_memory_bytes', 'gpu_memory_utilization')}
        provenance = summary['provenance']
        # Refuse different revisions/inputs/runtime/devices or repeats.
        comparison_provenance = {k: provenance.get(k) for k in
                                ('run_id', 'source_sha256', 'input_sha256', 'model', 'tokenizer',
                                 'package_versions', 'python_version', 'gpu_inventory_csv',
                                 'order_seed', 'layout_execution_order')}
        geometry = {k: summary['capacity'][k] for k in
                    ('block_size_tokens', 'bytes_per_block', 'kv_dtype', 'num_layers', 'max_model_len')}
        if selection is None:
            selection = summary['selection_sha256']
            common_config, common_provenance = comparison_config, comparison_provenance
            common_geometry = geometry
        if (selection != summary['selection_sha256'] or common_config != comparison_config
                or common_provenance != comparison_provenance or common_geometry != geometry):
            raise ValueError('Inputs, selection, generation settings, provenance or repeat differ.')
        layout = summary['layout_name']
        signature = [(r.get('batch_index', 0), r['phase'], r['source_id'],
                      r['prompt_token_sha256'], r['reference_answers']) for r in rows]
        trace = (summary['trace_sha256'], signature)
        if layout in layout_traces and layout_traces[layout] != trace:
            raise ValueError('Unmatched traces across cache modes or budgets.')
        layout_traces[layout] = trace
        key = (layout, *budget)
        cell = groups.setdefault(key, {})
        mode = 'on' if backend['enable_prefix_caching'] else 'off'
        if mode in cell:
            raise ValueError('Duplicate condition: analyze independent repeats separately.')
        cell[mode] = (summary, rows)
    if not groups:
        raise ValueError('No population results supplied.')
    reports = []
    budget_sets = {}
    for (layout, byte_budget, fraction), cell in groups.items():
        if set(cell) != {'on', 'off'}:
            raise ValueError(f'Missing cache-on/off partner for {layout}/{byte_budget}/{fraction}.')
        budget_sets.setdefault(layout, set()).add((byte_budget, fraction))
        if cell['on'][0]['capacity'] != cell['off'][0]['capacity']:
            raise ValueError('Cache-on/off conditions have different allocated KV pools.')
        metrics = {mode: {phase: phase_metrics([r for r in rows if r['phase'] == phase])
                          for phase in ('population', 'query')}
                   for mode, (_, rows) in cell.items()}
        queries = {mode: [r['result']['ttft_seconds'] for r in rows if r['phase'] == 'query']
                   for mode, (_, rows) in cell.items()}
        reports.append({
            'layout': layout, 'kv_cache_memory_bytes': byte_budget,
            'gpu_memory_utilization': fraction, 'capacity': cell['on'][0]['capacity'],
            'num_source_records': cell['on'][0]['num_source_records'],
            'num_batches': cell['on'][0].get('num_batches', 1),
            'batch_sizes': [b['num_source_records'] for b in
                            cell['on'][0].get('batches', [cell['on'][0]])],
            'admission_scope': 'largest_batch',
            'admission': cell['on'][0]['admission'], 'cache_on': metrics['on'], 'cache_off': metrics['off'],
            'evidence': {mode: summary['evidence'] for mode, (summary, _) in cell.items()},
            'measurement_wall_clock_seconds': {
                mode: summary['measurement_wall_clock_seconds'] for mode, (summary, _) in cell.items()},
            'paired_query_ttft_saving_mean_seconds': mean(off - on for on, off
                                                        in zip(queries['on'], queries['off'])),
            'query_mean_ttft_speedup': mean(queries['off']) / mean(queries['on']),
        })
    if any(budgets != next(iter(budget_sets.values())) for budgets in budget_sets.values()):
        raise ValueError('Layouts do not contain the same budget grid.')
    return {'protocol': PROTOCOL, 'selection_sha256': selection,
            'note': 'One matched sweep/repeat. Each batch populates its bases then runs its queries. '
                    'Metrics weight requests equally across batches; admission is the largest batch. '
                    'No pooled repeat confidence intervals; all-fit budgets may have equal hit rates.',
            'conditions': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', help='Explicit *.population.jsonl files from one repeat.')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = analyze_population(args.inputs)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(f'Saved {len(report["conditions"])} matched conditions to {args.output}')


if __name__ == '__main__':
    main()
