"""Check an 8B pilot's artifacts before sizing a full sweep. CPU-only."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

from inference_benchmark.quality_metrics import score_case_outputs


RELATIONS = {'exact_reuse', 'partial_reuse', 'unrelated_control'}


def check_pilot(input_paths, layouts=('original', 'stable_first'),
                model_tag='Llama-3.1-8B-Instruct', max_model_len=2048,
                max_empty_rate=0.05, full_cases=3000):
    """Return measured diagnostics and explicit failures; never submit jobs.

    The empty-output limit is a screening threshold, not a quality claim.
    Unrelated prompts can share boilerplate, so their gain is reported as a
    control measurement rather than required to be numerically zero.
    """
    errors, reports = [], []
    cells = {}
    for filename in input_paths:
        path = Path(filename)
        summary = json.loads(path.with_suffix('.summary.json').read_text())
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            errors.append(f'{path.name}: no measured cases')
            continue
        backend = summary['backend']
        layout = summary['layout_name']
        enabled = backend['enable_prefix_caching']
        mode = 'on' if enabled else 'off'
        mutation = rows[0]['case']['mutation_type']
        key = (mutation, layout, mode)
        if key in cells:
            errors.append(f'{key}: duplicate result files')
            continue
        cells[key] = rows

        if Path(backend['model_name']).name != model_tag:
            errors.append(f'{path.name}: model does not match {model_tag}')
        if backend.get('apply_chat_template') is not True:
            errors.append(f'{path.name}: chat template was not enabled/recorded')
        if backend.get('max_model_len') != max_model_len:
            errors.append(f'{path.name}: unexpected context cap')
        if backend.get('use_async_ttft') is not True:
            errors.append(f'{path.name}: streaming TTFT was not enabled')
        counts = Counter(row['case']['relation'] for row in rows)
        if set(counts) != RELATIONS:
            errors.append(f'{path.name}: all three relations are required, found {dict(counts)}')
        if len({row['case']['case_id'] for row in rows}) != len(rows):
            errors.append(f'{path.name}: duplicate case IDs')
        if summary.get('num_cases') != len(rows) or summary.get('num_cases_by_relation') != dict(counts):
            errors.append(f'{path.name}: summary case counts do not match JSONL')
        if any(row['case']['mutation_type'] != mutation for row in rows):
            errors.append(f'{path.name}: mixed mutation types')
        if any(row['case']['workload'] != 'rag' or
               row['case']['semantic_class'] != 'meaning_preserving' for row in rows):
            errors.append(f'{path.name}: this pilot expects RAG meaning-preserving cases')
        if any(row['case']['metadata'].get('prompt_organization', {}).get('strategy_name') != layout
               for row in rows):
            errors.append(f'{path.name}: layout metadata disagrees with summary')
        if enabled and (backend.get('reset_cache_between_cases') is not True or
                        any(row.get('cache_reset_succeeded') is not True for row in rows)):
            errors.append(f'{path.name}: successful per-case reset is not recorded')

        quality = {'base': [], 'followup': []}
        durations, ttfts = [], []
        for row in rows:
            scored = score_case_outputs(row['case'], row['base_result']['text'],
                                        row['followup_result']['text'])
            for phase in quality:
                quality[phase].append(scored[phase])
                metrics = row[f'{phase}_metrics']
                duration, ttft = metrics['wall_clock_seconds'], metrics['ttft_seconds']
                if metrics.get('cache_enabled') != enabled or metrics.get('model_name') != backend['model_name']:
                    errors.append(f'{path.name}: request configuration disagrees with summary')
                if (duration is None or ttft is None or not math.isfinite(duration)
                        or not math.isfinite(ttft) or not 0 < ttft <= duration):
                    errors.append(f'{path.name}: invalid/missing request timing')
                else:
                    durations.append(duration)
                    ttfts.append(ttft)
        phase_report = {}
        for phase, scores in quality.items():
            empty_rate = mean(score['empty_output'] for score in scores)
            available = [score for score in scores if score['reference_available']]
            if len(available) != len(scores):
                errors.append(f'{path.name}: {phase} references missing; regenerate prepared data and mutations')
            if empty_rate > max_empty_rate:
                errors.append(f'{path.name}: {phase} empty-output rate {empty_rate:.1%} exceeds {max_empty_rate:.1%}')
            phase_report[phase] = {
                'reference_coverage': len(available) / len(scores),
                'empty_output_rate': empty_rate,
                'exact_match': mean(score['exact_match'] for score in available) if available else None,
                'token_f1': mean(score['token_f1'] for score in available) if available else None,
            }
        measurement_seconds = summary.get('measurement_wall_clock_seconds')
        if measurement_seconds is None or not math.isfinite(measurement_seconds) or measurement_seconds <= 0:
            errors.append(f'{path.name}: measured loop duration is missing/invalid')
            measurement_seconds = None
        reports.append({
            'path': str(path), 'mutation_type': mutation, 'layout': layout, 'cache_mode': mode,
            'num_cases': len(rows), 'num_cases_by_relation': dict(counts),
            'answer_quality': phase_report,
            'mean_request_wall_clock_seconds': mean(durations) if durations else None,
            'mean_request_ttft_seconds': mean(ttfts) if ttfts else None,
            'measurement_seconds_per_case': measurement_seconds / len(rows) if measurement_seconds else None,
        })

    gains = []
    mutations = sorted({key[0] for key in cells})
    if not mutations:
        errors.append('No usable benchmark files.')
    for mutation in mutations:
        selected_ids = None
        for layout in layouts:
            paired = {}
            for mode in ('off', 'on'):
                key = (mutation, layout, mode)
                if key not in cells:
                    errors.append(f'{key}: missing layout/cache condition')
                    continue
                paired[mode] = {row['case']['case_id']: row for row in cells[key]}
                ids = set(paired[mode])
                if selected_ids is None:
                    selected_ids = ids
                elif ids != selected_ids:
                    errors.append(f'{key}: case IDs differ across layouts/cache modes')
            if set(paired) != {'off', 'on'} or set(paired['off']) != set(paired['on']):
                continue
            by_relation = {relation: [] for relation in RELATIONS}
            for case_id, off in paired['off'].items():
                on = paired['on'][case_id]
                if off['case'] != on['case']:
                    errors.append(f'{mutation}/{layout}: paired prompt/metadata mismatch for {case_id}')
                a, b = off['followup_metrics']['ttft_seconds'], on['followup_metrics']['ttft_seconds']
                if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
                    relation = off['case']['relation']
                    if relation in by_relation:
                        by_relation[relation].append(a - b)
            means = {relation: mean(values) if values else None
                     for relation, values in by_relation.items()}
            gains.append({'mutation_type': mutation, 'layout': layout, 'mean_ttft_gain_seconds': means})
            exact, control = means['exact_reuse'], means['unrelated_control']
            if exact is None or control is None or exact <= 0 or exact <= control:
                errors.append(f'{mutation}/{layout}: exact-reuse mean gain does not exceed zero and the control mean')
    if any(key[1] not in layouts for key in cells):
        errors.append('Input files include layouts outside --layouts.')

    estimates = {}
    for mutation in mutations:
        timings = [row['measurement_seconds_per_case'] for row in reports if row['mutation_type'] == mutation]
        complete = len(timings) == 2 * len(layouts) and all(value is not None for value in timings)
        estimates[mutation] = full_cases * sum(timings) if complete else None
    return {
        'passed': not errors, 'errors': sorted(set(errors)), 'files': reports,
        'ttft_gains': gains, 'full_cases_per_layout_and_mode': full_cases,
        'estimated_measurement_seconds_by_mutation': estimates,
        'timing_note': 'Estimates exclude engine startup, warmup, file writing, and scheduler overhead. Add allocation headroom.',
        'interpretation': 'Pilot screening only: inspect accuracy and full-run confidence intervals before claiming a result.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-paths', nargs='+', required=True)
    parser.add_argument('--layouts', nargs='+', default=['original', 'stable_first'])
    parser.add_argument('--model-tag', default='Llama-3.1-8B-Instruct')
    parser.add_argument('--max-model-len', type=int, default=2048)
    parser.add_argument('--max-empty-rate', type=float, default=0.05)
    parser.add_argument('--full-cases', type=int, default=3000)
    parser.add_argument('--output-path')
    args = parser.parse_args()
    if not 0 <= args.max_empty_rate <= 1 or args.full_cases <= 0:
        parser.error('--max-empty-rate must be in [0, 1] and --full-cases must be positive')
    report = check_pilot(args.input_paths, args.layouts, args.model_tag,
                         args.max_model_len, args.max_empty_rate, args.full_cases)
    text = json.dumps(report, indent=2)
    if args.output_path:
        path = Path(args.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + '\n')
    print(text)
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
