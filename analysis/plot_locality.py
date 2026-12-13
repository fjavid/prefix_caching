"""Export locality facets, plotted data and provenance from a validated analysis."""

import argparse
import csv
import html
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analysis.analyze_locality import (
    CACHE_FIELDS, FACTORS, IDENTITY, PERFORMANCE, PHASES, condition_metrics, identity,
    paired_benefits, require, validate_matrix,
)
from prompt_mutation.build_locality_pool import file_hash


LAYOUT_NAMES = {'original': 'Question first', 'stable_first_blind': 'Shared text first'}
PHASE_NAMES = {'all': 'All requests, including first batch', 'post_first': 'After first batch'}
LABELS = {'requests_per_second': 'Throughput (requests/s)',
          'output_tokens_per_second': 'Throughput (output tokens/s)',
          'ttft_p95_seconds': 'TTFT, 95th percentile (s)',
          'latency_p95_seconds': 'Latency, 95th percentile (s)'}
COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7')


def load_inputs(analysis_path, conditions_path, manifest_path):
    report = json.loads(Path(analysis_path).read_text())
    matrix = json.loads(Path(conditions_path).read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    require(report['protocol'] == 'controlled_locality_analysis', 'Expected locality analysis.')
    require(report['input_sha256'] == {'conditions': file_hash(conditions_path),
            'manifest': file_hash(manifest_path), 'requests': matrix['requests_sha256']}
            and matrix['manifest_sha256'] == file_hash(manifest_path), 'Plot inputs differ from analyzed frozen inputs.')
    validate_matrix(matrix, manifest)
    expected = {identity(c) for c in matrix['conditions']}
    states = {identity(s['condition']): s['status'] for s in report['condition_states']}
    valid = [identity(c) for c in report['conditions']]
    require(len(states) == len(report['condition_states']) == len(expected)
            and set(states) == expected and len(valid) == len(set(valid))
            and set(valid) == {k for k, v in states.items() if v == 'complete'}
            and report['complete_conditions'] == len(valid) and report['expected_conditions'] == len(expected),
            'Analysis condition/state identities differ from the matrix.')
    require(report['status'] == ('complete' if len(valid) == len(expected) else 'incomplete'), 'Analysis completeness label differs.')
    rows = condition_metrics(report)
    require(paired_benefits(rows) == report['paired_benefits'], 'Reported benefits differ from absolute metrics.')
    return report, matrix, manifest


def facet_levels(matrix):
    return {key: sorted({c[key] for c in matrix['conditions']}) for key in FACTORS}


def panel_series(rows, levels, layout, phase, metric, reuse, budget, cache_mode):
    """Exact-factor selection, with NaNs retaining gaps for incomplete conditions."""
    indexed = {(r['kv_budget_gib'], r['concurrency'], r['reuse_percent'], r['layout'], r['phase'], r.get('cache_mode')): r
               for r in rows}
    return [indexed.get((budget, cap, reuse, layout, phase, cache_mode), {}).get(metric, np.nan)
            for cap in levels['concurrency']]


def facet_figure(rows, levels, layout, phase, series, title, ylabel, subtitle, note, percent=False):
    budgets, reuses, caps = (levels[k] for k in ('kv_budget_gib', 'reuse_percent', 'concurrency'))
    fig, axes = plt.subplots(len(reuses), len(budgets), squeeze=False,
                             figsize=(max(12, 3.7 * len(budgets)), 2.8 * len(reuses) + (3.3 if len(reuses) == 1 else 2.1)),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.20 if len(reuses) == 1 else .16,
                        top=.75 if len(reuses) == 1 else .83, hspace=.52, wspace=.34)
    for row_index, reuse in enumerate(reuses):
        for column, budget in enumerate(budgets):
            ax = axes[row_index, column]
            for metric, cache, label, color, style in series:
                values = panel_series(rows, levels, layout, phase, metric, reuse, budget, cache)
                ax.plot(caps, values, marker='o', markersize=4, color=color, linestyle=style, label=label)
            ax.set_title(f'{budget} GiB total KV · {reuse}% previous-batch reuse', fontsize=9.5)
            ax.set_xscale('log', base=2)
            ax.set_xticks(caps, [str(c) for c in caps])
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.22)
            ax.set_xlabel('Batch size / concurrency cap', fontsize=8)
            if column == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if percent:
                ax.axhline(0, color='#444444', linewidth=.7)
    values = [value for ax in axes.flat for line in ax.lines for value in line.get_ydata()
              if value is not None and np.isfinite(value)]
    low, high = min([0] + values), max([0] + values)
    padding = max((high - low) * .08, 1 if percent else .01)
    axes[0, 0].set_ylim(low - padding if percent else 0, high + padding)
    fig.suptitle(f'{title} · {LAYOUT_NAMES[layout]}\n{PHASE_NAMES[phase]}', fontsize=15, y=.985)
    fig.text(.5, .875 if len(reuses) == 1 else .905, subtitle, ha='center', fontsize=9, color='#44515c')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .835 if len(reuses) == 1 else .87),
               ncol=len(series), frameon=False, fontsize=9)
    fig.text(.5, .025, note, ha='center', va='bottom', fontsize=8, color='#44515c')
    return fig


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def generate_plots(analysis_path, conditions_path, manifest_path, output_dir, phases=PHASES, synthetic=False):
    report, matrix, manifest = load_inputs(analysis_path, conditions_path, manifest_path)
    levels = facet_levels(matrix)
    rows = condition_metrics(report)
    pairs = paired_benefits(rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = Path(matrix['backend']['model_name']).name
    prefix = 'SYNTHETIC VALIDATION — ' if synthetic else ''
    status = f"{report['complete_conditions']}/{report['expected_conditions']} valid conditions"
    subtitle = f"{prefix}{model} · seed {levels['order_seed'][0]} · {matrix['study']} grid · {status} · descriptive, no CIs"
    note = ('Complete batch barriers; persistent KV between batches. Gaps mean unavailable/invalid requested conditions.\n'
            'KV budget is shared by active requests and reusable prefixes, including answer KV. One frozen order; no confidence intervals.')
    figures = []
    with PdfPages(output / 'all_figures.pdf') as combined:
        def save(fig, name, title):
            fig.savefig(output / (name + '.png'), dpi=160, facecolor='white')
            fig.savefig(output / (name + '.pdf'), facecolor='white')
            combined.savefig(fig)
            plt.close(fig)
            figures.append({'name': name, 'title': title})
        for phase in phases:
            require(phase in PHASES, 'Unknown plot phase.')
            for layout in levels['layout']:
                for metric in PERFORMANCE:
                    series = [(metric, 'off', 'Cache off', COLORS[0], '--'),
                              (metric, 'on', 'Cache on', COLORS[1], '-')]
                    fig = facet_figure(rows, levels, layout, phase, series, LABELS[metric], LABELS[metric], subtitle, note)
                    save(fig, f'{phase}_{layout}_{metric}', LABELS[metric])
                benefit_series = [(metric + '_benefit_pct', None, label, color, '-')
                                  for metric, label, color in zip(PERFORMANCE,
                                  ('Requests/s increase', 'Output tokens/s increase', 'TTFT p95 reduction', 'Latency p95 reduction'), COLORS)]
                fig = facet_figure(pairs, levels, layout, phase, benefit_series, 'Matched cache-on benefit', 'Benefit (%)', subtitle,
                                   'Positive means improvement; negative means cache on is worse. Throughput: 100 × (on/off − 1).\n'
                                   'Time: 100 × (1 − on/off). Both modes must be valid at the exact same budget, cap, reuse, layout and seed.', True)
                save(fig, f'{phase}_{layout}_benefit', 'Matched cache-on benefit')
                cache_rows = [{**r, **{k + '_percent': r[k + '_fraction'] * 100 for k in CACHE_FIELDS}} for r in rows]
                series = [('common_header_cached_tokens_percent', 'on', 'Admission: common header', COLORS[0], '-'),
                          ('additional_prefix_cached_tokens_percent', 'on', 'Admission: additional prefix', COLORS[1], '-'),
                          ('final_cached_tokens_percent', 'on', 'Native final (diagnostic)', COLORS[2], ':'),
                          ('admission_cached_tokens_percent', 'off', 'Cache off: admission', '#777777', '--')]
                fig = facet_figure(cache_rows, levels, layout, phase, series, 'Cache reuse and final-count diagnostic',
                                   'Cached / prompt tokens (%)', subtitle,
                                   'Admission header + additional prefix = first-admission reuse; additional prefix is not necessarily passage tokens.\n'
                                   'Native-final counts may change either way after preemption/readmission. The initially cold batch can share prefixes internally.')
                save(fig, f'{phase}_{layout}_cache', 'First-admission cache reuse and native-final diagnostic')
    write_csv(output / 'condition_metrics.csv', rows)
    write_csv(output / 'paired_benefits.csv', pairs)
    write_csv(output / 'condition_states.csv', [{**s['condition'], 'status': s['status'], 'reason': s.get('reason', '')} for s in report['condition_states']])
    pressure_rows, batch_rows = [], []
    for condition in report['conditions']:
        factors = {k: condition[k] for k in IDENTITY}
        pressure = condition['pressure_whole_condition']
        pressure_rows.append({**factors, 'scope': pressure['scope'], **pressure['counters'],
            **{k: v for k, v in pressure.items() if not isinstance(v, dict)},
            **{k: v for k, v in condition['capacity'].items()},
            'evictions_per_1000_requests': pressure['counters']['allocation_evicted_blocks'] * 1000 / condition['num_requests'],
            'preemptions_per_1000_requests': pressure['counters']['preemptions'] * 1000 / condition['num_requests']})
        for batch in condition['batches']:
            batch_rows.append({**factors, **{k: v for k, v in batch.items() if not isinstance(v, (list, dict))},
                               'num_requests': batch['metrics']['num_requests'],
                               'requests_per_second': batch['metrics']['requests_per_second']})
    write_csv(output / 'pressure_whole_condition.csv', pressure_rows)
    write_csv(output / 'batches.csv', batch_rows)
    # JSON is the exact plot input, including phase/factor identity and missing states.
    (output / 'plotted_data.json').write_text(json.dumps({'levels': levels, 'conditions': rows, 'pairs': pairs,
                                                        'states': report['condition_states']}, indent=2) + '\n')
    provenance = {'synthetic': synthetic, 'phases': list(phases), 'factor_levels': levels,
                  'input_files': {str(Path(p).resolve()): file_hash(p) for p in (analysis_path, conditions_path, manifest_path)},
                  'source_sha256': {name: file_hash(Path(__file__).with_name(name)) for name in ('plot_locality.py', 'analyze_locality.py')},
                  'software': {'python': platform.python_version(), 'matplotlib': matplotlib.__version__, 'numpy': np.__version__},
                  'complete_conditions': report['complete_conditions'], 'expected_conditions': report['expected_conditions'],
                  'matched_pairs_per_phase': len(pairs) // 2, 'figures': figures,
                  'selection': manifest['selection'], 'cache_note': report['cache_note'], 'pressure_note': report['pressure_note']}
    (output / 'plot_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    cards = ''.join(f'<h2>{html.escape(f["title"])}</h2><a href="{f["name"]}.pdf">PDF</a>'
                    f'<a href="{f["name"]}.png"><img src="{f["name"]}.png" alt="{html.escape(f["name"])}"></a>' for f in figures)
    notes = [report['interpretation'], report['cache_note'], report['pressure_note'],
             str(manifest['selection']), 'TTFT: submission to first streamed token. Latency: submission to completion. '
             'Both include engine queueing. Percentiles pool request observations; rates use the phase makespan.',
             'All metrics: 1,024 requests. Post-first: 1,024 minus concurrency requests, from second batch start to study completion. '
             'No cache reset between batches. Mutations are intended meaning preserving; answer quality is not established.']
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Locality study figures</title>'
        '<style>body{max-width:1500px;margin:30px auto;font:16px sans-serif;color:#233}img{width:100%}p{line-height:1.5}</style>'
        f'<h1>{html.escape(subtitle)}</h1>' + ''.join(f'<p>{html.escape(n)}</p>' for n in notes)
        + '<p><a href="all_figures.pdf">Combined PDF</a> · <a href="condition_metrics.csv">Absolute metrics</a> · '
        '<a href="paired_benefits.csv">Matched benefits</a> · <a href="condition_states.csv">All condition states</a> · '
        '<a href="pressure_whole_condition.csv">Whole-condition pressure</a> · <a href="batches.csv">Batch timings</a> · '
        '<a href="plotted_data.json">Exact plot data</a> · <a href="plot_manifest.json">Provenance</a></p>' + cards)
    return output / 'index.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--conditions', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('both',) + PHASES, default='both')
    parser.add_argument('--synthetic', action='store_true', help='Prominently label fixture previews; never use as study results.')
    args = parser.parse_args()
    print(generate_plots(args.analysis, args.conditions, args.manifest, args.output_dir,
                         PHASES if args.phase == 'both' else (args.phase,), args.synthetic))


if __name__ == '__main__':
    main()
