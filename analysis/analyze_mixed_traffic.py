"""Analyze complete matched mixed-traffic conditions; never pool repeat seeds."""

import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

from inference_benchmark.benchmark_mixed_traffic import check_result
from inference_benchmark.mixed_traffic_matrix import matching_provenance
from prompt_mutation.build_mixed_pool import content_hash, file_hash


def percentiles(values):
    values = sorted(values)
    result = {}
    for p in (50, 95, 99):
        position = (len(values) - 1) * p / 100
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        result[f'p{p}'] = values[lower] + (values[upper] - values[lower]) * (position - lower)
    return result


def hardware_class(provenance):
    rows = list(csv.reader((provenance.get('gpu_inventory_csv') or '').splitlines()))
    if not rows:
        raise ValueError('GPU hardware identity is missing.')
    rows = [[cell.strip() for cell in row] for row in rows]
    allocation = provenance['allocation']
    visible = allocation.get('SLURM_JOB_GPUS') or allocation.get('CUDA_VISIBLE_DEVICES')
    if visible:
        selected = [r for r in rows if r[0] in visible.split(',') or r[2] in visible.split(',')]
        if selected:
            rows = selected
    classes = {(r[1], r[3], r[4]) for r in rows}
    if len(classes) != 1:
        raise ValueError('Cannot identify one allocated GPU model/memory/driver class.')
    return list(classes.pop())


def summarize_condition(summary, rows, frozen, expected_ids):
    condition = summary['condition']
    ordered = sorted(rows, key=lambda row: row['event_index'])
    if ([r['event_index'] for r in ordered] != list(range(len(expected_ids)))
            or [r['request_id'] for r in ordered] != expected_ids
            or len(rows) != summary['num_requests']):
        raise ValueError('Incomplete or duplicate request coverage.')
    if (summary['status'] != 'complete' or summary['evidence']['cache_reset_succeeded'] is not True
            or not summary['pressure']['complete'] or summary['pressure']['reset_count'] != 1):
        raise ValueError('Condition has incomplete reset/pressure evidence.')
    start, end = summary['started_at'], summary['completed_at']
    makespan = end - start
    if makespan <= 0 or not math.isclose(makespan, summary['makespan_seconds'], abs_tol=1e-8):
        raise ValueError('Invalid measured makespan.')
    events, ttft, latency, hits, outputs = [], [], [], [], []
    for row in ordered:
        source = frozen[row['request_id']]
        for key in ('source_id', 'kind', 'mutation_type', 'reference_answers'):
            if row[key] != source[key]:
                raise ValueError(f'Frozen request metadata differs: {key}')
        prompt = source['layouts'][condition['layout']]
        if (row['layout'] != condition['layout'] or row['prompt_token_sha256'] != prompt['prompt_token_sha256']
                or row['prompt_tokens'] != prompt['prompt_tokens']):
            raise ValueError('Measured prompt differs from the frozen layout.')
        result = SimpleNamespace(**row['result'])
        check_result(result, prompt['prompt_token_ids'], condition['cache_mode'] == 'on',
                     summary['backend']['max_new_tokens'])
        timing = row['timing']
        if (any(timing[key] != result.raw[key] for key in timing)
                or not start <= timing['submitted_at'] <= timing['completed_at'] <= end
                or not math.isclose(row['offline_pool_wait_seconds'], timing['submitted_at'] - start,
                                    abs_tol=1e-8)):
            raise ValueError('Request timestamps fall outside the measured condition.')
        events.extend([(timing['submitted_at'], 1), (timing['completed_at'], -1)])
        ttft.append(result.ttft_seconds)
        latency.append(result.wall_clock_seconds)
        hits.append(result.num_cached_tokens)
        outputs.append(result.output_tokens)
    if [r['timing']['submitted_at'] for r in ordered] != sorted(r['timing']['submitted_at'] for r in ordered):
        raise ValueError('Request submission order differs from the frozen trace.')
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    if peak > condition['concurrency']:
        raise ValueError('Observed client concurrency exceeds the frozen cap.')
    prompt_tokens = sum(r['prompt_tokens'] for r in rows)
    pressure = summary['pressure']
    capacity = summary['capacity']
    for sample in pressure['samples']:
        if (sum(sample['blocks'].values()) != capacity['num_gpu_blocks']
                or any(sample['bytes'][key] != value * capacity['bytes_per_block']
                       for key, value in sample['blocks'].items())):
            raise ValueError('Physical memory evidence is inconsistent.')
    if pressure['samples'][-1]['blocks']['active'] != 0:
        raise ValueError('Final telemetry is not drained.')
    return {
        **condition, 'num_requests': len(rows), 'makespan_seconds': makespan,
        'engine_startup_seconds': summary['engine_startup_seconds'],
        'condition_wall_clock_seconds': summary['condition_wall_clock_seconds'],
        'requests_per_second': len(rows) / makespan,
        'output_tokens_per_second': sum(outputs) / makespan,
        'prompt_tokens': prompt_tokens, 'output_tokens': sum(outputs),
        'output_tokens_per_request': percentiles(outputs),
        'ttft_seconds': percentiles(ttft), 'latency_seconds': percentiles(latency),
        'cached_tokens': sum(hits), 'cached_token_fraction': sum(hits) / prompt_tokens,
        'requests_with_hits_fraction': sum(h > 0 for h in hits) / len(hits),
        'peak_client_in_flight': peak,
        'pressure_counters': pressure['counters'], 'scheduler': pressure['scheduler'],
        'peak_sampled_active_bytes': max(s['bytes']['active'] for s in pressure['samples']),
        'peak_sampled_inactive_reusable_bytes': max(s['bytes']['inactive_reusable'] for s in pressure['samples']),
        'telemetry_overhead_fraction': pressure['observed_overhead_fraction'],
        'telemetry_overhead_note': pressure['overhead_note'],
        'allocation_driven_eviction_observed': pressure['counters']['allocation_evicted_blocks'] > 0,
    }


def analyze_matrix(conditions_path, manifest_path=None):
    path = Path(conditions_path)
    matrix = json.loads(path.read_text())
    manifest_path = Path(manifest_path or matrix['manifest_path'])
    if file_hash(manifest_path) != matrix['manifest_sha256']:
        raise ValueError('Analysis pool manifest differs from frozen conditions.')
    manifest = json.loads(manifest_path.read_text())
    requests_path = manifest_path.parent / manifest['requests_file']
    if file_hash(requests_path) != matrix['requests_sha256']:
        raise ValueError('Frozen request file changed.')
    frozen_rows = [json.loads(line) for line in requests_path.read_text().splitlines()]
    frozen = {row['request_id']: row for row in frozen_rows}
    if len(frozen) != len(frozen_rows):
        raise ValueError('Duplicate frozen request IDs.')
    pools = {p['pool_size']: p for p in manifest['pools']}
    reports, missing, invalid = [], [], []
    pending, running, stopped, failed = [], [], [], []
    hardware = None
    for condition in matrix['conditions']:
        summary_path = path.parent / condition['output_subdir'] / 'summary.json'
        try:
            stop_path = summary_path.parent / 'stop.json'
            if stop_path.is_file():
                stop = json.loads(stop_path.read_text())
                if (stop['condition'] != condition or stop['status'] != 'stopped'
                        or any(stop[key] != matrix[key] for key in ('manifest_sha256', 'requests_sha256'))):
                    raise ValueError('Stop record differs from the frozen condition identity or input hashes.')
                stopped.append(stop)
                continue
            if not summary_path.is_file():
                missing.append(condition)
                state = running if (summary_path.parent / 'progress.json').exists() else pending
                state.append(condition)
                continue
            summary = json.loads(summary_path.read_text())
            expected = {key: condition[key] for key in
                        ('pool_size', 'layout', 'cache_mode', 'concurrency', 'order_seed')}
            if summary['condition'] != expected:
                raise ValueError('Mismatched condition identity.')
            if summary['status'] != 'complete':
                if summary['status'] == 'running':
                    running.append(condition)
                    missing.append(condition)
                    continue
                failed.append({'condition': condition, 'reason': summary.get('error', summary['status'])})
                raise ValueError('Failed/incomplete condition.')
            for key in ('manifest_sha256', 'requests_sha256'):
                if summary[key] != matrix[key]:
                    raise ValueError(f'Condition differs from frozen input: {key}')
            for key in ('membership_sha256', 'trace_sha256'):
                if summary[key] != condition[key]:
                    raise ValueError(f'Condition differs from frozen input: {key}')
            expected_backend = dict(matrix['backend'], max_num_seqs=condition['concurrency'],
                                    enable_prefix_caching=condition['cache_mode'] == 'on')
            actual_backend = dict(summary['backend'], mixed_telemetry_path=None)
            if actual_backend != expected_backend:
                raise ValueError('Condition backend settings differ from the frozen matrix.')
            if summary['offload'] != {'cpu_offload_gb': 0, 'kv_offloading_size': None, 'kv_transfer': False}:
                raise ValueError('Unexpected offload settings.')
            if (matching_provenance(summary['provenance']) != matching_provenance(matrix['provenance'])
                    or not summary['provenance']['source_sha256']
                    or not summary['provenance']['model']['metadata_sha256']
                    or summary['tokenizer'] != manifest['tokenizer']):
                raise ValueError('Mismatched or missing code/runtime/model/tokenizer identity.')
            actual_hardware = hardware_class(summary['provenance'])
            if hardware is not None and hardware != actual_hardware:
                raise ValueError('GPU hardware classes differ between workers.')
            pool = pools[condition['pool_size']]
            trace = next(t for t in pool['traces'] if t['order_seed'] == condition['order_seed'])
            if (content_hash(trace['request_ids']) != condition['trace_sha256']
                    or content_hash(sorted(trace['request_ids'])) != condition['membership_sha256']
                    or summary['request_ids'] != trace['request_ids']):
                raise ValueError('Trace IDs differ from the frozen trace.')
            results_path = summary_path.parent / summary['results_file']
            if file_hash(results_path) != summary['results_sha256']:
                raise ValueError('Measured request file changed.')
            rows = [json.loads(line) for line in results_path.read_text().splitlines()]
            report = summarize_condition(summary, rows, frozen, trace['request_ids'])
            reports.append(report)
            hardware = actual_hardware
        except (ValueError, KeyError, OSError) as error:
            invalid.append({'condition': condition, 'reason': str(error)})
    # Pareto frontier within each pool/seed; output lengths remain visible.
    for report in reports:
        peers = [r for r in reports if (r['pool_size'], r['order_seed']) ==
                 (report['pool_size'], report['order_seed'])]
        report['on_throughput_p95_ttft_frontier'] = not any(
            r['requests_per_second'] >= report['requests_per_second']
            and r['ttft_seconds']['p95'] <= report['ttft_seconds']['p95']
            and (r['requests_per_second'] > report['requests_per_second']
                 or r['ttft_seconds']['p95'] < report['ttft_seconds']['p95']) for r in peers)
    runtime = None
    max_parallel = matrix.get('max_parallel', 4)
    launch_path = path.parent / 'launch.json'
    if launch_path.is_file():
        max_parallel = json.loads(launch_path.read_text())['max_parallel']
    if len(reports) == len(matrix['conditions']):
        if matrix['study'] == 'full':
            runtime = {'observed_condition_gpu_hours': sum(r['condition_wall_clock_seconds'] for r in reports) / 3600}
        elif len({r['pool_size'] for r in reports}) == 1:
            seconds = sum(26000 / r['requests_per_second'] +
                          4 * (r['condition_wall_clock_seconds'] - r['makespan_seconds']) for r in reports)
            caps = sorted({r['concurrency'] for r in reports})
            runtime = {'estimated_covered_sweep_gpu_hours': seconds / 3600,
                       'ideal_elapsed_hours': seconds / 3600 / max_parallel,
                       'max_parallel': max_parallel, 'covered_concurrency_caps': caps,
                       'projected_conditions': len(reports) * 4,
                       'projected_requests': len(reports) * 26000,
                       'projection_scope': 'full six-cap sweep' if caps == [1, 4, 8, 16, 32, 64]
                                           else 'only the concurrency caps covered by this pilot',
                       'note': 'Rate extrapolation over the covered conditions; not a bound. '
                               'Pool pressure, startup variance, and queue waits can change it.'}
    return {'schema_version': 1, 'status': 'complete' if len(reports) == len(matrix['conditions']) else 'incomplete',
            'study': matrix['study'], 'interpretation': 'One frozen seed; preliminary until independently repeated.',
            'expected_conditions': len(matrix['conditions']), 'complete_conditions': len(reports),
            'hardware_class': hardware, 'missing_conditions': missing, 'invalid_conditions': invalid,
            'pending_conditions': pending, 'running_conditions': running,
            'stopped_conditions': stopped, 'failed_conditions': failed,
            'conditions': reports, 'runtime': runtime,
            'diagnostic_note': 'Main-trace misses alone do not establish eviction; inspect the separate pressure diagnostic.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', required=True)
    parser.add_argument('--manifest', help='Relocated copy of the same frozen pool manifest.')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = analyze_matrix(args.conditions, args.manifest)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(f"{report['status']}: {report['complete_conditions']}/{report['expected_conditions']} conditions")
    if report['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
