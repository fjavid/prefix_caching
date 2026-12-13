"""Validate frozen locality raw artifacts and describe one seed, without CIs."""

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import re

from analysis.analyze_mixed_traffic import hardware_class, percentiles
from inference_benchmark.mixed_traffic_matrix import matching_provenance
from prompt_mutation.build_locality_pool import get_trace, load_pool, file_hash


FACTORS = ('kv_budget_gib', 'concurrency', 'reuse_percent', 'layout', 'order_seed')
IDENTITY = FACTORS + ('kv_budget_bytes', 'cache_mode')
CACHE_FIELDS = ('admission_cached_tokens', 'common_header_cached_tokens',
                'additional_prefix_cached_tokens', 'final_cached_tokens')
PHASES = ('all', 'post_first')
PERFORMANCE = ('requests_per_second', 'output_tokens_per_second', 'ttft_p95_seconds',
               'latency_p95_seconds')


def identity(row, cache=True):
    return tuple(row[key] for key in (IDENTITY if cache else FACTORS))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8)


def validate_matrix(matrix, manifest):
    require(matrix['protocol'] == 'controlled_locality_matrix' and matrix['schema_version'] == 1,
            'Expected the frozen locality matrix.')
    require(matrix['study'] in ('full', 'pilot'), 'Unknown study grid.')
    require((manifest['num_bases'], manifest['num_requests'], manifest['total_requests']) == (1024, 6144, 1024),
            'Expected 1,024 families and 1,024 requests per condition.')
    seeds = {c['order_seed'] for c in matrix['conditions']}
    require(len(seeds) == 1, 'Analyze exactly one order seed at a time.')
    pilot = matrix['study'] == 'pilot'
    expected = set(product((2, 16) if pilot else (2, 4, 8, 16),
                           (8, 64) if pilot else (8, 16, 32, 64),
                           (80,) if pilot else (20, 50, 80),
                           ('original', 'stable_first_blind'), seeds, ('off', 'on')))
    keys = [tuple(c[k] for k in FACTORS + ('cache_mode',)) for c in matrix['conditions']]
    require(len(keys) == len(set(keys)) and set(keys) == expected,
            'Frozen matrix is missing or duplicating requested factor combinations.')
    for index, condition in enumerate(matrix['conditions']):
        trace = get_trace(manifest, condition['concurrency'], condition['reuse_percent'], condition['order_seed'])
        require(condition['index'] == index and condition['output_subdir'] == f'conditions/{index:03d}'
                and condition['kv_budget_bytes'] == condition['kv_budget_gib'] * 1024**3
                and condition['total_requests'] == 1024
                and all(condition[k] == trace[k] for k in ('trace_sha256', 'membership_sha256', 'num_batches')),
                'Frozen condition identity, budget, or trace metadata differs.')
    settings = {'backend_name': 'vllm', 'dtype': 'bfloat16', 'kv_cache_dtype': 'auto',
                'max_model_len': 2048, 'max_new_tokens': 64, 'max_num_batched_tokens': 2048,
                'enable_chunked_prefill': True, 'async_scheduling': True, 'temperature': 0,
                'use_async_ttft': True, 'apply_chat_template': True, 'reset_cache_between_cases': False,
                'warmup_iters': 2}
    require(all(matrix['backend'][k] == v for k, v in settings.items()), 'Frozen runtime controls differ.')
    provenance = matrix['provenance']
    require(provenance['source_sha256'] and provenance['model']['metadata_sha256']
            and provenance['tokenizer']['metadata_sha256'], 'Missing frozen source/model/tokenizer identity.')


def validate_pressure(summary, directory):
    pressure, capacity = summary['pressure'], summary['capacity']
    raw_path = directory / 'pressure.json'
    raw = json.loads(raw_path.read_text())
    require(all(pressure[k] == v for k, v in raw.items()), 'Native pressure file differs from summary.')
    sample_path = directory / raw['samples_file']
    samples = [json.loads(line) for line in sample_path.read_text().splitlines()]
    require(raw['complete'] is True and raw['reset_count'] == 1
            and raw['reset_at'] <= summary['started_at'] <= summary['completed_at'] <= raw['flushed_at']
            and raw['num_gpu_blocks'] == capacity['num_gpu_blocks']
            and len(samples) == raw['sample_count'] and samples and samples[-1] == raw['last_sample'],
            'Incomplete native reset, drain, timing, or sample evidence.')
    previous = raw['reset_at']
    for sample in samples:
        require(previous <= sample['at'] <= raw['flushed_at'], 'Pressure samples are out of timestamp order.')
        previous = sample['at']
        blocks = sample['blocks']
        require(set(blocks) == {'active', 'inactive_reusable', 'unused', 'reserved'}
                and all(isinstance(v, int) and v >= 0 for v in blocks.values())
                and sum(blocks.values()) == capacity['num_gpu_blocks']
                and blocks['reserved'] == capacity['reserved_blocks'], 'Invalid physical block accounting.')
        sample['bytes'] = {k: v * capacity['bytes_per_block'] for k, v in blocks.items()}
    require(samples == pressure['samples'] and samples[-1]['blocks']['active'] == 0,
            'Embedded occupancy samples differ, or final active work is not drained.')
    counters = pressure['counters']
    require(all(isinstance(v, int) and v >= 0 for v in counters.values())
            and counters['scheduler_steps'] > 0 and counters['scheduled_tokens'] > 0
            and sum(pressure['scheduler']['batch_size_histogram'].values()) == counters['scheduler_steps'],
            'Invalid native pressure counters or scheduler histogram.')
    require(summary['evidence']['eviction_events'] == counters['allocation_evicted_blocks']
            and summary['evidence']['preemptions'] == counters['preemptions'], 'Pressure evidence differs.')
    native = summary['admission_native_contract']
    require(native['vllm_version'] == raw['vllm_version']
            and native['vllm_version'].split('+')[0]
                == summary['provenance']['package_versions']['vllm'].split('+')[0] == '0.20.0'
            and raw['native_method_sha256']
            and all(native['native_method_sha256'].get(k) == v for k, v in raw['native_method_sha256'].items())
            and all(native['native_method_sha256'].get(k) for k in
                    ('NewRequestData.from_request', 'InputProcessor.assign_request_id')),
            'Native scheduler/admission identities differ or are missing.')
    overhead = (pressure['observer_seconds'] + pressure['live_write_seconds']) / summary['makespan_seconds']
    require(close(pressure['observed_overhead_fraction'], overhead), 'Observer overhead denominator differs.')
    if summary['condition']['cache_mode'] == 'off':
        require(counters['allocation_evicted_blocks'] == 0
                and all(s['blocks']['inactive_reusable'] == 0 for s in samples),
                'Cache-off retained reusable blocks or recorded cache eviction.')
    return {raw_path.name: file_hash(raw_path), sample_path.name: file_hash(sample_path)}


def phase_metrics(rows, started_at, completed_at):
    duration = completed_at - started_at
    prompts = sum(r['prompt_tokens'] for r in rows)
    outputs = [r['result']['output_tokens'] for r in rows]
    counts = {k: sum(r['cache'][k] for r in rows) for k in CACHE_FIELDS}
    return {'num_requests': len(rows), 'started_at': started_at, 'completed_at': completed_at,
            'makespan_seconds': duration, 'requests_per_second': len(rows) / duration,
            'output_tokens_per_second': sum(outputs) / duration,
            'prompt_tokens': prompts, 'output_tokens': sum(outputs),
            'prompt_tokens_per_request': percentiles([r['prompt_tokens'] for r in rows]),
            'output_tokens_per_request': percentiles(outputs),
            'mean_prompt_tokens': prompts / len(rows), 'mean_output_tokens': sum(outputs) / len(rows),
            'ttft_seconds': percentiles([r['result']['ttft_seconds'] for r in rows]),
            'latency_seconds': percentiles([r['result']['wall_clock_seconds'] for r in rows]),
            **counts, **{k + '_fraction': v / prompts for k, v in counts.items()},
            'requests_with_admission_hits_fraction': sum(r['cache']['admission_cached_tokens'] > 0 for r in rows) / len(rows),
            'unique_contexts': len({r['source_id'] for r in rows}),
            'new_context_requests': sum(r['kind'] == 'base' for r in rows),
            'reused_context_requests': sum(r['kind'] == 'variant' for r in rows)}


def summarize_condition(summary, rows, manifest, frozen, trace, directory):
    condition, capacity = summary['condition'], summary['capacity']
    cap, layout = condition['concurrency'], condition['layout']
    require(summary['protocol'] == 'controlled_locality' and summary['schema_version'] == 1
            and summary['clock'] == 'time.perf_counter' and summary['status'] == 'complete'
            and summary['evidence']['cache_reset_succeeded'] is True,
            'Incomplete locality protocol/reset evidence.')
    require(len(rows) == summary['num_requests'] == 1024
            and [r['event_index'] for r in rows] == list(range(1024))
            and [r['request_id'] for r in rows] == trace['request_ids'], 'Incomplete or duplicate ordered request coverage.')
    block = capacity['block_size_tokens']
    require(block > 0 and capacity['bytes_per_block'] > 0 and capacity['num_gpu_blocks'] > 1
            and capacity['reserved_blocks'] == 1 and capacity['max_model_len'] == 2048
            and capacity['kv_dtype'] == 'torch.bfloat16'
            and capacity['allocated_bytes'] >= capacity['num_gpu_blocks'] * capacity['bytes_per_block']
            and 0 <= condition['kv_budget_bytes'] - capacity['allocated_bytes'] < capacity['bytes_per_block'],
            'Allocated KV capacity differs from the requested budget or BF16 model limits.')
    common = manifest['common_prefix_tokens'][layout]
    header = common // block * block
    require(summary['common_prefix_tokens'] == common and summary['common_header_full_block_tokens'] == header,
            'Common-header boundary differs from frozen tokens.')
    start, end = summary['started_at'], summary['completed_at']
    require(math.isfinite(start) and math.isfinite(end) and end > start
            and close(end - start, summary['makespan_seconds']), 'Invalid condition makespan.')
    require(len(summary['warmup_token_sha256']) == 2
            and not set(summary['warmup_token_sha256']) & {frozen[r]['layouts'][layout]['prompt_token_sha256'] for r in trace['request_ids']},
            'Missing or overlapping warmup inputs.')
    require(len(summary['batches']) == trace['num_batches'], 'Incomplete batch coverage.')
    previous_end, submissions, events = start, [], []
    for measured, expected in zip(summary['batches'], trace['batches']):
        i = expected['batch_index']
        group = rows[expected['start_index']:expected['end_index']]
        bs, be = measured['started_at'], measured['completed_at']
        require(all(measured[k] == v for k, v in expected.items()) and measured['is_first_batch'] == (i == 0)
                and previous_end <= bs < be <= end and close(be - bs, measured['makespan_seconds'])
                and measured['first_submitted_at'] == min(r['timing']['submitted_at'] for r in group)
                and measured['last_completed_at'] == max(r['timing']['completed_at'] for r in group),
                'Batch metadata, barrier, or makespan differs from the frozen trace.')
        previous_end = be
        for row in group:
            source = frozen[row['request_id']]
            prompt = source['layouts'][layout]
            require(all(row[k] == source[k] for k in ('source_id', 'context_sha256', 'kind', 'version_index', 'mutation_type', 'reference_answers'))
                    and row['protocol'] == 'controlled_locality' and row['layout'] == layout
                    and row['batch_index'] == i and row['is_first_batch'] == (i == 0)
                    and row['prompt_tokens'] == prompt['prompt_tokens']
                    and row['prompt_token_sha256'] == prompt['prompt_token_sha256'], 'Frozen request metadata or layout differs.')
            result, timing = row['result'], row['timing']
            submitted, first, completed = (timing[k] for k in ('submitted_at', 'first_token_at', 'completed_at'))
            require(all(math.isfinite(t) for t in (submitted, first, completed))
                    and bs <= submitted <= first <= completed <= be
                    and result['raw']['request_id'] == row['request_id']
                    and result['raw']['clock'] == 'time.perf_counter'
                    and all(result['raw'][k] == v for k, v in timing.items())
                    and close(result['ttft_seconds'], first - submitted)
                    and close(result['wall_clock_seconds'], completed - submitted)
                    and close(row['offline_trace_wait_seconds'], submitted - start)
                    and close(row['batch_submission_wait_seconds'], submitted - bs),
                    'Request streaming timestamps, batch bounds, or elapsed metrics differ.')
            require(result['prompt_tokens'] == prompt['prompt_tokens']
                    and isinstance(result['output_tokens'], int) and 0 < result['output_tokens'] <= 64,
                    'Measured prompt/output length differs from frozen limits.')
            cache = row['cache']
            hits, final = cache['admission_cached_tokens'], cache['final_cached_tokens']
            require(isinstance(hits, int) and 0 <= hits < prompt['prompt_tokens'] and hits % block == 0
                    and isinstance(final, int) and 0 <= final < prompt['prompt_tokens']
                    and final == result['num_cached_tokens']
                    and cache['common_header_cached_tokens'] == min(hits, header)
                    and cache['additional_prefix_cached_tokens'] == max(0, hits - header), 'Admission/header/final cache counts differ.')
            internal = cache['internal_request_id']
            require(internal == row['request_id'] or re.fullmatch(re.escape(row['request_id']) + '-[0-9a-f]{8}', internal),
                    'Native first-admission ID does not match the frozen external ID.')
            if condition['cache_mode'] == 'off':
                require(hits == final == 0 and summary['evidence']['cache_off_zero_hits'] is True, 'Cache-off has nonzero cache hits.')
            submissions.append(submitted)
            events.extend(((submitted, 1), (completed, -1)))
    require(submissions == sorted(submissions), 'Submission order differs from frozen order.')
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    require(peak <= cap and peak <= summary['peak_client_in_flight'] <= cap, 'Client concurrency exceeds cap or observed evidence.')
    admissions = {r['cache']['internal_request_id']: r['cache']['admission_cached_tokens'] for r in rows}
    require(len(admissions) == 1024 and admissions == summary['pressure']['first_admission_cached_tokens'],
            'Native first-admission map does not cover the exact measured requests/counts.')
    require(summary['cache_totals'] == {k: sum(r['cache'][k] for r in rows) for k in CACHE_FIELDS}, 'Cache totals differ from raw requests.')
    raw_hashes = validate_pressure(summary, directory)
    pressure = summary['pressure']
    phases = {'all': phase_metrics(rows, start, end),
              'post_first': phase_metrics(rows[cap:], summary['batches'][1]['started_at'], end)}
    return {**condition, 'num_requests': 1024, 'phases': phases,
            'achieved_reuse_fraction': trace['achieved_reuse_fraction'], 'unique_contexts': trace['new_requests'],
            'retention_rule': trace['retention_rule'], 'common_prefix_tokens': common,
            'common_header_full_block_tokens': header, 'capacity': capacity,
            'batches': [{**b, 'metrics': phase_metrics(rows[b['start_index']:b['end_index']], b['started_at'], b['completed_at'])}
                        for b in summary['batches']],
            'pressure_whole_condition': {'scope': 'whole condition including first batch; no phase counter snapshots',
                'counters': pressure['counters'], 'scheduler': pressure['scheduler'],
                'peak_sampled_active_bytes': max(s['bytes']['active'] for s in pressure['samples']),
                'peak_sampled_inactive_reusable_bytes': max(s['bytes']['inactive_reusable'] for s in pressure['samples']),
                'peak_sampled_used_bytes': max(s['bytes']['active'] + s['bytes']['inactive_reusable'] for s in pressure['samples']),
                'sample_count': pressure['sample_count'], 'sample_interval_seconds': pressure['sample_interval_seconds'],
                'observed_overhead_fraction': pressure['observed_overhead_fraction'], 'overhead_note': pressure['overhead_note']},
            'condition_wall_clock_seconds': summary['condition_wall_clock_seconds'],
            'engine_startup_seconds': summary['engine_startup_seconds'],
            'engine_shutdown_seconds': summary['engine_shutdown_seconds'], 'raw_pressure_sha256': raw_hashes}


def condition_metrics(report):
    rows = []
    for condition in report['conditions']:
        for phase, metrics in condition['phases'].items():
            row = {k: condition[k] for k in IDENTITY}
            row.update(phase=phase, achieved_reuse_fraction=condition['achieved_reuse_fraction'],
                       common_header_full_block_tokens=condition['common_header_full_block_tokens'])
            for key, value in metrics.items():
                if isinstance(value, dict):
                    row.update({key.replace('_seconds', '') + '_' + p + ('_seconds' if key.endswith('_seconds') else ''): v for p, v in value.items()})
                else:
                    row[key] = value
            rows.append(row)
    return rows


def paired_benefits(rows):
    groups = {}
    for row in rows:
        key = identity(row, cache=False) + (row['phase'],)
        groups.setdefault(key, {})[row['cache_mode']] = row
    pairs = []
    for modes in groups.values():
        if set(modes) != {'off', 'on'}:
            continue
        off, on = modes['off'], modes['on']
        pair = {k: off[k] for k in FACTORS + ('phase',)}
        for metric in PERFORMANCE:
            pair[metric + '_off'], pair[metric + '_on'] = off[metric], on[metric]
            ratio = on[metric] / off[metric] if off[metric] else None
            pair[metric + '_benefit_pct'] = (100 * (ratio - 1) * (-1 if metric.endswith('_seconds') else 1)
                                           if ratio is not None else None)
        pairs.append(pair)
    return pairs


def analyze_matrix(conditions_path, manifest_path=None):
    path = Path(conditions_path)
    matrix = json.loads(path.read_text())
    manifest_path = Path(manifest_path or matrix['manifest_path'])
    require(file_hash(manifest_path) == matrix['manifest_sha256'], 'Pool manifest differs from frozen matrix.')
    manifest, frozen = load_pool(manifest_path)
    require(manifest['requests_sha256'] == matrix['requests_sha256'], 'Frozen candidate request hash differs.')
    validate_matrix(matrix, manifest)
    reports, states, raw_inputs = [], [], []
    hardware = native = None
    capacities = {}
    for condition in matrix['conditions']:
        directory = path.parent / condition['output_subdir']
        summary_path = directory / 'summary.json'
        state = {'condition': condition, 'status': 'pending'}
        try:
            if not summary_path.is_file():
                state['status'] = 'running' if (directory / 'progress.json').is_file() else 'pending'
                states.append(state)
                continue
            summary = json.loads(summary_path.read_text())
            require(summary['condition'] == {k: condition[k] for k in IDENTITY}, 'Condition identity differs.')
            for key in ('manifest_sha256', 'requests_sha256'):
                require(summary[key] == matrix[key], f'Frozen input differs: {key}')
            if summary['status'] in ('running', 'failed'):
                state.update(status=summary['status'], reason=summary.get('error'))
                states.append(state)
                continue
            require(summary['status'] == 'complete', 'Unknown condition status.')
            trace = get_trace(manifest, condition['concurrency'], condition['reuse_percent'], condition['order_seed'])
            require(summary['trace'] == trace and summary['request_ids'] == trace['request_ids']
                    and all(summary[k] == condition[k] for k in ('trace_sha256', 'membership_sha256')),
                    'Measured trace/batches differ from frozen trace.')
            expected_backend = dict(matrix['backend'], kv_cache_memory_bytes=condition['kv_budget_bytes'],
                                    max_num_seqs=condition['concurrency'], enable_prefix_caching=condition['cache_mode'] == 'on')
            require(dict(summary['backend'], mixed_telemetry_path=None) == expected_backend,
                    'Measured backend differs from frozen settings.')
            require(summary['offload'] == {'cpu_offload_gb': 0, 'kv_offloading_size': None, 'kv_transfer': False}, 'Unexpected offload settings.')
            require(matching_provenance(summary['provenance']) == matching_provenance(matrix['provenance'])
                    and summary['tokenizer'] == manifest['tokenizer'], 'Source/runtime/model/tokenizer identity differs.')
            actual_hardware = hardware_class(summary['provenance'])
            require(hardware is None or actual_hardware == hardware, 'GPU hardware classes differ.')
            require(native is None or summary['admission_native_contract'] == native, 'Native admission contracts differ.')
            budget = condition['kv_budget_bytes']
            require(budget not in capacities or capacities[budget] == summary['capacity'], 'Allocated capacity differs for matched KV budgets.')
            result_path = directory / summary['results_file']
            require(file_hash(result_path) == summary['results_sha256'], 'Measured request file hash differs.')
            rows = [json.loads(line) for line in result_path.read_text().splitlines()]
            report = summarize_condition(summary, rows, manifest, frozen, trace, directory)
            reports.append(report)
            hardware, native = actual_hardware, summary['admission_native_contract']
            capacities[budget] = summary['capacity']
            raw_inputs.append({'condition_index': condition['index'], 'summary_sha256': file_hash(summary_path),
                               'results_sha256': summary['results_sha256'], **report['raw_pressure_sha256']})
            state['status'] = 'complete'
        except (ValueError, KeyError, TypeError, OSError) as error:
            state.update(status='invalid', reason=str(error))
        states.append(state)
    paired_states = {}
    for state in states:
        c = state['condition']
        paired_states.setdefault(identity(c, cache=False), {k: c[k] for k in FACTORS})[c['cache_mode']] = state['status']
    incomplete_pairs = [p for p in paired_states.values() if p['off'] != 'complete' or p['on'] != 'complete']
    report = {'schema_version': 1, 'protocol': 'controlled_locality_analysis',
              'status': 'complete' if len(reports) == len(matrix['conditions']) else 'incomplete',
              'study': matrix['study'], 'expected_conditions': len(matrix['conditions']), 'complete_conditions': len(reports),
              'state_counts': dict(Counter(s['status'] for s in states)), 'condition_states': states,
              'incomplete_pairs': incomplete_pairs, 'conditions': reports, 'hardware_class': hardware,
              'input_sha256': {'conditions': file_hash(path), 'manifest': file_hash(manifest_path), 'requests': matrix['requests_sha256']},
              'raw_inputs': raw_inputs, 'analysis_source_sha256': file_hash(__file__),
              'selection': manifest['selection'], 'common_prefix_tokens': manifest['common_prefix_tokens'],
              'interpretation': 'One seed; descriptive results without confidence intervals. Controlled bounded-age adjacent-batch locality, not uniform retention or shuffled mixed traffic.',
              'phase_definition': {'all': 'All 1,024 requests, including cold first batch, from study start through final completion.',
                                   'post_first': 'Remaining 1,024 minus concurrency requests, from second batch start through study completion; includes between-batch bookkeeping.'},
              'cache_note': 'First-admission hits measure reuse. Global common header is rounded down to full blocks; additional prefix is not necessarily passage tokens. Native-final counts are diagnostic and may change either way after preemption/readmission. The initially cold batch can share prefixes internally.',
              'pressure_note': 'Occupancy is sampled; counters cover the whole condition including first batch, with no post-first counter attribution.'}
    report['paired_benefits'] = paired_benefits(condition_metrics(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', required=True)
    parser.add_argument('--manifest', help='Relocated unchanged pool manifest, beside requests.jsonl.')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = analyze_matrix(args.conditions, args.manifest)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(f"{report['status']}: {report['complete_conditions']}/{report['expected_conditions']} conditions; {report['state_counts']}")
    if report['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
