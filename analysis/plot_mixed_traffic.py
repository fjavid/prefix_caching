"""Plot complete, matched cache-on/off results from one frozen mixed-traffic sweep.

This consumes the upstream validated analysis report, not the raw request logs.
It verifies grid coverage and frozen pool identity and records all input hashes.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
from itertools import product
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
import numpy as np


KEYS = ('pool_size', 'layout', 'cache_mode', 'concurrency', 'order_seed')
LAYOUT_NAMES = {'original': 'Question first', 'stable_first_blind': 'Shared text first'}
METRICS = (
    ('throughput', 'Request throughput', 'requests / second'),
    ('output_throughput', 'Output throughput', 'output tokens / second'),
    ('ttft_median', 'Time to first output — median', 'seconds'),
    ('ttft_p95', 'Time to first output — 95th percentile', 'seconds'),
    ('latency_median', 'Full-response latency — median', 'seconds'),
    ('latency_p95', 'Full-response latency — 95th percentile', 'seconds'),
    ('mean_output_tokens', 'Mean answer length', 'output tokens / request'),
    ('cached_tokens_pct', 'Reused prompt tokens', '% of prompt tokens'),
    ('evictions_per_1000', 'Cached blocks evicted', 'blocks / 1,000 requests'),
    ('preemptions_per_1000', 'Active requests preempted', 'events / 1,000 requests'),
)
STYLE = {'off': dict(color='#526276', marker='s', linestyle='--', label='Cache off'),
         'on': dict(color='#007C83', marker='o', linestyle='-', label='Cache on')}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(row):
    return tuple(row[key] for key in KEYS)


def load_inputs(analysis_path, conditions_path, manifest_path):
    analysis, matrix, manifest = [json.loads(Path(p).read_text())
                                  for p in (analysis_path, conditions_path, manifest_path)]
    if (analysis['status'] != 'complete' or analysis['study'] != matrix['study']
            or any(analysis[key] for key in ('missing_conditions', 'invalid_conditions',
                                            'pending_conditions', 'running_conditions',
                                            'stopped_conditions', 'failed_conditions'))):
        raise ValueError('Plot only a complete, validated sweep without excluded conditions.')
    if (file_hash(manifest_path) != matrix['manifest_sha256']
            or manifest['requests_sha256'] != matrix['requests_sha256']):
        raise ValueError('Pool manifest does not match the frozen condition matrix.')
    rows = analysis['conditions']
    expected = [identity(c) for c in matrix['conditions']]
    actual = [identity(c) for c in rows]
    if (len(set(expected)) != len(expected) or len(set(actual)) != len(actual)
            or set(actual) != set(expected)
            or analysis['expected_conditions'] != len(expected)
            or analysis['complete_conditions'] != len(expected)):
        raise ValueError('Duplicate, missing, or mismatched condition identities.')
    seeds = {c['order_seed'] for c in rows}
    if len(seeds) != 1:
        raise ValueError('Plot one request-order seed at a time; do not pool repeats.')
    seed = seeds.pop()
    pools = {p['pool_size']: p for p in manifest['pools']}
    layouts = [name for name in LAYOUT_NAMES if name in manifest['layouts']]
    caps = sorted({c['concurrency'] for c in rows})
    grid = set(product(sorted(pools), layouts, ('off', 'on'), caps, (seed,)))
    if set(actual) != grid or set(layouts) != set(manifest['layouts']):
        raise ValueError('The matrix must contain the full pool/layout/cache/concurrency grid.')
    for pool in pools.values():
        if (pool['num_bases'] != manifest['num_bases']
                or pool['pool_size'] != pool['num_bases'] + pool['num_variants']):
            raise ValueError('Pool base/variant counts are inconsistent.')
    for c in matrix['conditions']:
        pool = pools[c['pool_size']]
        trace = next(t for t in pool['traces'] if t['order_seed'] == seed)
        if (c['membership_sha256'] != pool['membership_sha256']
                or c['trace_sha256'] != trace['trace_sha256']):
            raise ValueError('Condition membership or trace differs from the pool manifest.')
    for row in rows:
        if row['num_requests'] != row['pool_size']:
            raise ValueError('A condition does not cover its complete request pool.')
    return analysis, matrix, manifest


def condition_metrics(analysis, manifest):
    pools = {p['pool_size']: p for p in manifest['pools']}
    rows = []
    for source in analysis['conditions']:
        pool = pools[source['pool_size']]
        count = source['num_requests']
        row = {key: source[key] for key in KEYS}
        row.update(num_requests=count, num_bases=pool['num_bases'], num_variants=pool['num_variants'],
                   variant_share_pct=100 * pool['num_variants'] / pool['pool_size'],
                   throughput=source['requests_per_second'],
                   output_throughput=source['output_tokens_per_second'],
                   ttft_median=source['ttft_seconds']['p50'], ttft_p95=source['ttft_seconds']['p95'],
                   latency_median=source['latency_seconds']['p50'], latency_p95=source['latency_seconds']['p95'],
                   mean_output_tokens=source['output_tokens'] / count,
                   cached_tokens_pct=100 * source['cached_token_fraction'],
                   evictions_per_1000=1000 * source['pressure_counters']['allocation_evicted_blocks'] / count,
                   preemptions_per_1000=1000 * source['pressure_counters']['preemptions'] / count)
        if any(not math.isfinite(row[key]) or row[key] < 0 for key, _, _ in METRICS):
            raise ValueError('Plot metrics must be finite and nonnegative.')
        rows.append(row)
    return sorted(rows, key=identity)


def paired_benefits(rows):
    indexed = {identity(row): row for row in rows}
    pairs = []
    for on in rows:
        if on['cache_mode'] != 'on':
            continue
        off = indexed[identity(dict(on, cache_mode='off'))]
        pair = {key: on[key] for key in ('pool_size', 'layout', 'concurrency', 'order_seed',
                                        'num_bases', 'num_variants', 'variant_share_pct')}
        for key, _, _ in METRICS:
            pair[f'{key}_off'] = off[key]
            pair[f'{key}_on'] = on[key]
        for key in ('throughput', 'output_throughput', 'ttft_median', 'ttft_p95',
                    'latency_median', 'latency_p95'):
            if off[key] <= 0:
                raise ValueError('Cache-off comparison denominators must be positive.')
            direction = 1 if key in ('throughput', 'output_throughput') else -1
            pair[f'{key}_benefit_pct'] = direction * 100 * (on[key] / off[key] - 1)
        pairs.append(pair)
    return pairs


def pool_label(pool, rows):
    share = next(r['variant_share_pct'] for r in rows if r['pool_size'] == pool)
    percent = f'{share:.1f}'.rstrip('0').rstrip('.')
    return f'{pool:,} requests\n{percent}% similar-question variants'


def save_figure(fig, output, name, bundle):
    fig.savefig(output / f'{name}.png', dpi=160, facecolor='white')
    fig.savefig(output / f'{name}.pdf', facecolor='white')
    bundle.savefig(fig, facecolor='white')
    plt.close(fig)


def absolute_figure(rows, metric, context):
    key, title, unit = metric
    pools, layouts, caps = context['pools'], context['layouts'], context['caps']
    fig, axes = plt.subplots(len(layouts), len(pools), squeeze=False, sharey=True,
                             figsize=(4.25 * len(pools), 3.3 * len(layouts) + 1.0))
    indexed = {(r['pool_size'], r['layout'], r['cache_mode'], r['concurrency']): r for r in rows}
    ymax = max(r[key] for r in rows)
    for i, layout in enumerate(layouts):
        for j, pool in enumerate(pools):
            ax = axes[i, j]
            for cache in ('off', 'on'):
                ax.plot(caps, [indexed[pool, layout, cache, cap][key] for cap in caps],
                        linewidth=2, markersize=5, **STYLE[cache])
            ax.set_xscale('log', base=2)
            ax.set_xticks(caps, [str(cap) for cap in caps])
            ax.set_xlim(min(caps) / 1.2, max(caps) * 1.2)
            ax.set_ylim(0, ymax * 1.12 if ymax else 1)
            ax.set_title(pool_label(pool, rows), fontsize=10.5, pad=10)
            ax.grid(axis='y', color='#dce2e8', linewidth=0.6)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=9)
            if j == 0:
                ax.set_ylabel(f'{LAYOUT_NAMES[layout]}\n{unit}', fontsize=11)
            if i == len(layouts) - 1:
                ax.set_xlabel('Concurrent requests (cap)', fontsize=10)
    fig.suptitle(f'{title}: cache on versus off', fontsize=19, y=0.985)
    fig.text(0.5, 0.935, context['subtitle'], ha='center', fontsize=10, color='#405064')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.923), ncol=2, frameon=False)
    notes = 'Same requests within each on/off comparison. Pool size and variant share change together. One order; no uncertainty intervals.'
    if key.startswith('ttft') or key.startswith('latency'):
        notes += '\nTimes start at submission and include server queueing; waiting in the offline request pool is excluded.'
    elif key == 'evictions_per_1000':
        notes += '\nCache off retains no reusable prefix blocks, so its eviction counter is zero; zero does not establish absence of memory pressure.'
    elif key == 'preemptions_per_1000':
        notes += '\nPreemption pauses active work when cache space is insufficient, requiring recomputation. Counts are normalized by requests.'
    fig.text(0.5, 0.025, notes, ha='center', va='bottom', fontsize=9, color='#405064')
    fig.subplots_adjust(left=0.07, right=0.99, top=0.81, bottom=0.14, wspace=0.12, hspace=0.55)
    return fig


def benefit_figure(pairs, percentile, context):
    pools, layouts, caps = context['pools'], context['layouts'], context['caps']
    metrics = [('throughput', 'Throughput increase'), (f'ttft_{percentile}', 'First-output delay reduction'),
               (f'latency_{percentile}', 'Full-response latency reduction')]
    fig, axes = plt.subplots(len(layouts), 3, squeeze=False, figsize=(17, 3.7 * len(layouts) + 1.3))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.84, bottom=0.16, wspace=0.35, hspace=0.62)
    indexed = {(r['pool_size'], r['layout'], r['concurrency']): r for r in pairs}
    for j, (metric, title) in enumerate(metrics):
        field = metric + '_benefit_pct'
        limit = max(1, math.ceil(max(abs(r[field]) for r in pairs) / 5) * 5)
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        for i, layout in enumerate(layouts):
            ax = axes[i, j]
            values = np.array([[indexed[pool, layout, cap][field] for cap in caps] for pool in pools])
            im = ax.imshow(values, cmap='RdBu', norm=norm, aspect='auto')
            for row, col in np.ndindex(values.shape):
                value = values[row, col]
                ax.text(col, row, f'{value:+.1f}%', ha='center', va='center', fontsize=10,
                        color='white' if abs(value) / limit > 0.6 else '#182839')
            ax.set_xticks(range(len(caps)), [str(cap) for cap in caps])
            labels = [pool_label(pool, pairs).replace(' requests\n', ' · ').replace(' similar-question variants', '') for pool in pools]
            ax.set_yticks(range(len(pools)), labels, fontsize=9.5)
            ax.tick_params(length=0)
            ax.set_title(f'{LAYOUT_NAMES[layout]}\n{title}', fontsize=12, pad=11)
            ax.set_xlabel('Concurrent requests (cap)', fontsize=10)
        bar = fig.colorbar(im, ax=axes[:, j], orientation='horizontal', fraction=0.045, pad=0.09, aspect=32)
        bar.set_label('Cache-on benefit (%) — positive is better', fontsize=9)
        bar.ax.tick_params(labelsize=9)
    caption = 'median' if percentile == 'median' else '95th-percentile'
    fig.suptitle(f'Cache-on benefit across concurrency and similar-request share — {caption} waiting times', fontsize=18, y=0.985)
    fig.text(0.5, 0.94, context['subtitle'], ha='center', fontsize=10, color='#405064')
    fig.text(0.5, 0.025, 'Rows show total requests · added-variant share. Blue is improvement; red is deterioration. '
             'Scales match between layouts within each column.\n'
             'Throughput: 100 × (on/off − 1). Waiting times: 100 × (1 − on/off). '
             'One request order; pool size and variant share change together.', ha='center', fontsize=9, color='#405064')
    return fig


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_gallery(output, figures, context, inputs):
    cards = []
    for name, title in figures:
        cards.append(f'<section id="{name}"><h2>{html.escape(title)}</h2>'
                     f'<a href="{name}.pdf">Individual PDF</a>'
                     f'<a href="{name}.png"><img src="{name}.png" alt="{html.escape(title)}"></a></section>')
    links = ' · '.join(f'<a href="{quote(os.path.relpath(path, output))}">{html.escape(label)}</a>'
                       for label, path in inputs.items())
    document = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mixed-traffic cache comparisons</title><style>body{font:16px/1.55 system-ui,sans-serif;max-width:1500px;margin:auto;padding:30px;color:#172a3a;background:#f4f7fa}h1,h2{line-height:1.2}section{background:white;padding:20px;margin:25px 0;border:1px solid #dce2e8;border-radius:8px}img{width:100%;height:auto}a{color:#006d77}dt{font-weight:650}dd{margin-bottom:8px}.note{padding:15px;background:#e7f1f4}</style>
<h1>Cache on versus off across concurrency and similar-request share</h1>'''
    document += f'<p>{html.escape(context["subtitle"])}</p><p class="note">Complete matched comparisons; one random request order. '
    document += 'These figures describe this run and do not provide statistical confidence intervals. Pool size and variant share change together.</p>'
    document += '<p><a href="all_figures.pdf">All figures as PDF</a> · <a href="condition_metrics.csv">Absolute metrics CSV</a> · <a href="paired_benefits.csv">Matched benefits CSV</a> · <a href="plot_manifest.json">Plot provenance</a></p>'
    document += '''<dl><dt>Concurrency</dt><dd>Maximum requests allowed in progress, including server queueing; not a fixed physical batch size.</dd>
<dt>Throughput</dt><dd>Requests completed per second. Output throughput counts generated tokens per second; a token is a piece of text.</dd>
<dt>TTFT and latency</dt><dd>TTFT is time until the first output token. Full-response latency is time until the answer finishes. Both start at submission and exclude offline-pool waiting.</dd>
<dt>Median and 95th percentile</dt><dd>Half of requests are below the median; 95% are below the 95th-percentile threshold. These are request-distribution summaries, not uncertainty intervals.</dd>
<dt>Variant share</dt><dd>Added similar-question variants divided by all requests, derived from the frozen pool manifest. This is not an exact-prefix cache-hit rate.</dd>
<dt>Layouts</dt><dd>Question first is the original prompt layout. Shared text first places instructions and retrieved passages before the question. Layouts are shown separately because rearranging text may also change generated answers.</dd>
<dt>Eviction and preemption</dt><dd>Eviction replaces old cached blocks (small cache allocation units). Cache-off eviction counts are zero because it retains no reusable prefixes. Preemption pauses active requests when cache space is insufficient, requiring recomputation. Both counts are shown per 1,000 requests.</dd></dl>'''
    document += '<p>Inputs: ' + links + '. Plotting trusts the upstream analyzer’s raw-result validation; it verifies coverage and frozen pool identity, without rereading raw request logs.</p>'
    document += ''.join(cards) + '</html>'
    (output / 'index.html').write_text(document)


def generate_plots(analysis_path, conditions_path, manifest_path, output_dir):
    analysis, matrix, manifest = load_inputs(analysis_path, conditions_path, manifest_path)
    rows = condition_metrics(analysis, manifest)
    pairs = paired_benefits(rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    context = {'pools': sorted({r['pool_size'] for r in rows}),
               'layouts': [name for name in LAYOUT_NAMES if name in manifest['layouts']],
               'caps': sorted({r['concurrency'] for r in rows}), 'order_seed': rows[0]['order_seed']}
    backend = matrix['backend']
    model = Path(backend['model_name']).name
    context['subtitle'] = (f'{model} · {backend["kv_cache_memory_bytes"] / 1024**3:g} GiB attention-cache budget '
                           f'· {manifest["num_bases"]:,} base questions · request-order seed {context["order_seed"]}')
    figures = []
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42}), PdfPages(output / 'all_figures.pdf') as bundle:
        for percentile in ('p95', 'median'):
            name = f'cache_benefit_{percentile}'
            save_figure(benefit_figure(pairs, percentile, context), output, name, bundle)
            figures.append((name, 'Cache-on benefits — ' + ('95th-percentile' if percentile == 'p95' else 'median') + ' waiting times'))
        for metric in METRICS:
            name = 'absolute_' + metric[0]
            save_figure(absolute_figure(rows, metric, context), output, name, bundle)
            figures.append((name, metric[1] + ' — cache on and off'))
    write_csv(output / 'condition_metrics.csv', rows)
    write_csv(output / 'paired_benefits.csv', pairs)
    inputs = {'Analysis report': Path(analysis_path).resolve(), 'Condition matrix': Path(conditions_path).resolve(),
              'Pool manifest': Path(manifest_path).resolve()}
    provenance = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'context': context,
                  'input_files': {label: {'path': str(path), 'sha256': file_hash(path)} for label, path in inputs.items()},
                  'plotter_sha256': file_hash(__file__), 'backend': backend, 'run_provenance': matrix['provenance'],
                  'hardware_class': analysis['hardware_class'], 'matplotlib_version': matplotlib.__version__,
                  'numpy_version': np.__version__, 'conditions': len(rows), 'matched_pairs': len(pairs),
                  'figures': [name for name, _ in figures],
                  'benefit_definition': 'Throughput:100*(on/off-1); TTFT/latency:100*(1-on/off). Positive means improvement.',
                  'interpretation': 'One frozen request order. Descriptive results, no confidence intervals. Pool size and variant share change together.',
                  'validation_scope': 'Checks upstream report completeness, condition identities, full grid and manifest hashes; trusts prior raw-result validation.'}
    (output / 'plot_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    write_gallery(output, figures, context, inputs)
    return output / 'index.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--conditions', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    print(generate_plots(args.analysis, args.conditions, args.manifest, args.output_dir))


if __name__ == '__main__':
    main()
