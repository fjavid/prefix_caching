"""Inspect a mixed matrix and optionally record an eligible stop before manual scancel."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from analysis.analyze_mixed_traffic import analyze_matrix
from inference_benchmark.mixed_traffic_matrix import matching_provenance


POLICY = {'warmup_seconds': 60, 'window_seconds': 60, 'consecutive_windows': 3,
          'throughput_ratio': 0.8, 'stall_seconds': 180}
IDENTITY_KEYS = ('pool_size', 'layout', 'cache_mode', 'concurrency', 'order_seed')


def overload_evidence(progress, baseline=None):
    """Full occupancy/eviction alone is deliberately absent from this decision."""
    if progress['condition']['concurrency'] not in (32, 64):
        return None
    windows = progress.get('windows', [])[-3:]
    if len(windows) != 3:
        return None
    if any(abs(w['end_elapsed_seconds'] - w['started_elapsed_seconds'] - 60) > 1e-6
           for w in windows):
        return None
    if any(abs(a['end_elapsed_seconds'] - b['started_elapsed_seconds']) > 1e-6
           for a, b in zip(windows, windows[1:])):
        return None
    if not all((w.get('preemptions_delta') or 0) > 0 for w in windows):
        return None
    last_completed = progress['last_completed_elapsed_seconds'] or 0
    if (progress['elapsed_seconds'] - last_completed >= POLICY['stall_seconds']
            and windows[0]['started_elapsed_seconds'] >= last_completed
            and all(w['requests_per_second'] == 0 for w in windows)):
        return {'reason': 'no_completions_for_180_seconds_with_increasing_preemptions',
                'windows': windows, 'baseline': None}
    if baseline is None or windows[0]['started_elapsed_seconds'] < POLICY['warmup_seconds']:
        return None
    if all(w['requests_per_second'] < POLICY['throughput_ratio'] * baseline['requests_per_second']
           and w.get('ttft_p95_seconds') is not None
           and w.get('latency_p95_seconds') is not None
           and w['ttft_p95_seconds'] >= baseline['ttft_p95_seconds']
           and w['latency_p95_seconds'] >= baseline['latency_p95_seconds']
           for w in windows):
        return {'reason': 'three_windows_of_preemption_and_degradation_against_matched_c16',
                'windows': windows, 'baseline': baseline}
    return None


def check_live_identity(summary, progress, condition, matrix):
    expected = {key: condition[key] for key in IDENTITY_KEYS}
    if summary['condition'] != expected or progress['condition'] != expected:
        raise ValueError('Live condition identity differs from frozen matrix.')
    if progress['manifest_sha256'] != matrix['manifest_sha256']:
        raise ValueError('Live progress manifest differs from frozen matrix.')
    for key in ('manifest_sha256', 'requests_sha256'):
        if summary[key] != matrix[key]:
            raise ValueError(f'Live summary differs from matrix: {key}')
    for key in ('membership_sha256', 'trace_sha256'):
        if summary[key] != condition[key]:
            raise ValueError(f'Live trace differs from matrix: {key}')
    expected_backend = dict(matrix['backend'], max_num_seqs=condition['concurrency'],
                            enable_prefix_caching=condition['cache_mode'] == 'on')
    if dict(summary['backend'], mixed_telemetry_path=None) != expected_backend:
        raise ValueError('Live backend/model/budget differs from frozen matrix.')
    if matching_provenance(summary['provenance']) != matching_provenance(matrix['provenance']):
        raise ValueError('Live source/model/runtime differs from frozen matrix.')


def inspect_matrix(conditions_path, manifest_path=None):
    path = Path(conditions_path)
    matrix = json.loads(path.read_text())
    # Reuse complete-only validation: incomplete/pilot/mismatched results cannot be baselines.
    analysis = analyze_matrix(path, manifest_path)
    complete = {tuple(r[key] for key in IDENTITY_KEYS): r for r in analysis['conditions']}
    rows = []
    for condition in matrix['conditions']:
        directory = path.parent / condition['output_subdir']
        row = {'condition': condition, 'status': 'pending', 'completed_requests': 0,
               'total_requests': condition['pool_size'], 'stop_eligible': False}
        summary_path, progress_path = directory / 'summary.json', directory / 'progress.json'
        stop_path = directory / 'stop.json'
        if stop_path.exists():
            stop = json.loads(stop_path.read_text())
            if (stop['condition'] != condition or stop['manifest_sha256'] != matrix['manifest_sha256']
                    or stop['requests_sha256'] != matrix['requests_sha256']):
                raise ValueError('Stop record differs from frozen condition.')
            row.update(status='stopped', completed_requests=stop['completed_requests'], stop=stop)
        elif tuple(condition[key] for key in IDENTITY_KEYS) in complete:
            row.update(status='complete', completed_requests=condition['pool_size'])
        elif summary_path.exists():
            summary = json.loads(summary_path.read_text())
            row['status'] = 'failed' if summary['status'] in ('complete', 'failed') else 'running'
            if summary.get('error'):
                row['error'] = summary['error']
            if progress_path.exists():
                progress = json.loads(progress_path.read_text())
                check_live_identity(summary, progress, condition, matrix)
                row.update(completed_requests=progress['completed_requests'],
                           elapsed_seconds=progress['elapsed_seconds'], progress=progress)
                baseline_condition = dict(condition, concurrency=16)
                baseline_report = complete.get(tuple(baseline_condition[key] for key in IDENTITY_KEYS))
                baseline = None
                if baseline_report is not None:
                    baseline = {
                        'condition': {key: baseline_condition[key] for key in IDENTITY_KEYS},
                        'manifest_sha256': matrix['manifest_sha256'],
                        'requests_per_second': baseline_report['requests_per_second'],
                        'ttft_p95_seconds': baseline_report['ttft_seconds']['p95'],
                        'latency_p95_seconds': baseline_report['latency_seconds']['p95'],
                        'output_tokens_per_second': baseline_report.get('output_tokens_per_second'),
                        'output_tokens_per_request': baseline_report.get('output_tokens_per_request'),
                    }
                evidence = overload_evidence(progress, baseline) if row['status'] == 'running' else None
                row.update(stop_eligible=evidence is not None, stop_evidence=evidence)
        rows.append(row)
    return {'conditions_path': str(path), 'policy': POLICY, 'conditions': rows}


def record_stop(conditions_path, report, index):
    path = Path(conditions_path)
    matrix = json.loads(path.read_text())
    row = next(r for r in report['conditions'] if r['condition']['index'] == index)
    if not row['stop_eligible'] or row['status'] != 'running':
        raise ValueError('Condition is not eligible for an evidence-backed stop.')
    directory = path.parent / row['condition']['output_subdir']
    summary = json.loads((directory / 'summary.json').read_text())
    progress = json.loads((directory / 'progress.json').read_text())
    check_live_identity(summary, progress, row['condition'], matrix)
    evidence = overload_evidence(progress, row['stop_evidence']['baseline'])
    if summary['status'] != 'running' or evidence is None:
        raise ValueError('Condition is no longer eligible; inspect it again.')
    record = {
        'schema_version': 1, 'protocol': 'mixed_traffic_stop', 'status': 'stopped',
        'condition': row['condition'], 'manifest_sha256': matrix['manifest_sha256'],
        'requests_sha256': matrix['requests_sha256'],
        'completed_requests': progress['completed_requests'],
        'recorded_at': datetime.now(timezone.utc).isoformat(),
        'reason': evidence['reason'], 'policy': POLICY,
        'evidence': evidence,
    }
    target = directory / 'stop.json'
    with target.open('x') as handle:
        handle.write(json.dumps(record, indent=2) + '\n')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', required=True)
    parser.add_argument('--manifest', help='Relocated copy of the same frozen pool manifest.')
    parser.add_argument('--record-stop', type=int, metavar='INDEX')
    args = parser.parse_args()
    report = inspect_matrix(args.conditions, args.manifest)
    print(json.dumps(report, indent=2))
    if args.record_stop is not None:
        target = record_stop(args.conditions, report, args.record_stop)
        print(f'Recorded {target}. No job was cancelled; manually scancel only its matching array task.')


if __name__ == '__main__':
    main()
