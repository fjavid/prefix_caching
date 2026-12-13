"""Independent synthetic full-grid artifacts; no GPU/model inference."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from analysis.analyze_locality import analyze_matrix, condition_metrics, paired_benefits, summarize_condition
from analysis.plot_locality import facet_figure, facet_levels, generate_plots, load_inputs, panel_series
from inference_benchmark.locality_matrix import freeze_matrix
from inference_benchmark.mixed_telemetry import NATIVE_METHOD_SHA256
from prompt_mutation.build_locality_pool import build_trace, file_hash, content_hash, load_pool


LAYOUTS = ('original', 'stable_first_blind')


def write_json(path, value):
    path.write_text(json.dumps(value) + '\n')


def synthetic_pool(root):
    pool = root / 'pool'
    pool.mkdir()
    rows, families = [], []
    prefixes = {'original': [1] + [7] * 16, 'stable_first_blind': [1] + [8] * 32}
    mutations = ('base', 'typo', 'typo', 'query_formatting', 'query_formatting', 'synonym_substitution')
    for i in range(1024):
        source = f'family-{i:04d}'
        ids = [source + f':v{v}' for v in range(6)]
        families.append({'source_id': source, 'base_request_id': ids[0], 'variant_request_ids': ids[1:]})
        for v, rid in enumerate(ids):
            layouts = {}
            for layout in LAYOUTS:
                tokens = prefixes[layout] + [1000 + i, 100 + v] + [9] * 94
                layouts[layout] = {'prompt': 'SYNTHETIC INPUT', 'prompt_token_ids': tokens,
                    'prompt_tokens': len(tokens), 'prompt_token_sha256': content_hash(tokens)}
            rows.append({'request_id': rid, 'source_id': source, 'version_index': v,
                'kind': 'base' if v == 0 else 'variant', 'mutation_type': mutations[v],
                'reference_answers': ['synthetic'], 'context_sha256': content_hash(source), 'layouts': layouts})
    requests = pool / 'requests.jsonl'
    requests.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    manifest = {'schema_version': 1, 'protocol': 'controlled_locality', 'num_bases': 1024,
        'num_requests': 6144, 'total_requests': 1024, 'variants_per_base': 5,
        'layouts': list(LAYOUTS), 'concurrency_caps': [8, 16, 32, 64], 'reuse_percents': [20, 50, 80],
        'order_seeds': [0], 'families': families, 'selected_source_ids': [f['source_id'] for f in families],
        'max_new_tokens': 64, 'max_model_len': 2048,
        'common_prefix_token_ids': prefixes, 'common_prefix_tokens': {k: len(v) for k, v in prefixes.items()},
        'tokenizer': {'add_special_tokens': False, 'bos_token_id': 1, 'files_sha256': {'synthetic': 'synthetic'},
                      'add_generation_prompt': True, 'chat_template_sha256': 'synthetic'},
        'traces': [build_trace(families, c, r) for c in (8, 16, 32, 64) for r in (20, 50, 80)],
        'requests_file': requests.name, 'requests_sha256': file_hash(requests),
        'selection': {'note': 'SYNTHETIC VALIDATION ONLY; not benchmark results', 'selected_families': 1024}}
    path = pool / 'manifest.json'
    write_json(path, manifest)
    return path


def synthetic_provenance():
    return {'source_sha256': {'synthetic.py': 'frozen-synthetic-source'}, 'python_version': '3.12',
            'package_versions': {'vllm': '0.20.0+computecanada', 'torch': 'synthetic'},
            'model': {'recorded_hf_revision': None, 'metadata_sha256': {'config.json': 'synthetic'}},
            'tokenizer': {'recorded_hf_revision': None, 'metadata_sha256': {'tokenizer.json': 'synthetic'}},
            'gpu_inventory_csv': '0, Synthetic GPU, GPU-synthetic, 40000 MiB, synthetic-driver',
            'allocation': {'SLURM_JOB_GPUS': '0'}}


def synthetic_summary(root, condition, matrix, manifest, frozen):
    c = condition
    directory = root / c['output_subdir']
    directory.mkdir(parents=True)
    cap, layout, on = c['concurrency'], c['layout'], c['cache_mode'] == 'on'
    trace = next(t for t in manifest['traces'] if (t['concurrency'], t['reuse_percent']) == (cap, c['reuse_percent']))
    layout_index = int(layout == 'stable_first_blind')
    # Every factor changes known metrics. Cache on can improve TTFT but worsen latency.
    first_delay = .12 + c['kv_budget_gib'] / 200 + cap / 1000 + c['reuse_percent'] / 10000 + .035 * layout_index
    first_delay *= .75 if on else 1
    latency = .55 + c['kv_budget_gib'] / 80 + cap / 250 + c['reuse_percent'] / 1000 + .15 * layout_index
    latency *= 1.1 if on else 1
    rows, batches = [], []
    start, cursor = 1000., 1000.1
    header = manifest['common_prefix_tokens'][layout] // 16 * 16
    for batch in trace['batches']:
        batch_index = batch['batch_index']
        bs = cursor
        for slot, rid in enumerate(batch['request_ids']):
            index = batch['start_index'] + slot
            source = frozen[rid]
            prompt = source['layouts'][layout]
            submitted = bs + .001 * slot
            # Cold batch has a longer tail, so phase metrics cannot be copied.
            cold = 2 if batch_index == 0 else 1
            first = submitted + first_delay * cold + .0001 * (index % 11)
            completed = submitted + latency * cold + .0002 * (index % 13)
            admission = (header + (16 * (1 + layout_index) if source['kind'] == 'variant' else 0)) if on and index else 0
            # Both directions relative to admission are intentional diagnostics.
            final = (16 if index % 2 else 80) if on else 0
            internal = rid + f'-{index:08x}'
            timing = {'submitted_at': submitted, 'first_token_at': first, 'completed_at': completed}
            result = {'text': 'synthetic', 'ttft_seconds': first - submitted,
                'wall_clock_seconds': completed - submitted, 'prompt_tokens': prompt['prompt_tokens'],
                'output_tokens': 5 + index % 7 + layout_index + int(on), 'num_cached_tokens': final,
                'raw': {**timing, 'request_id': rid, 'clock': 'time.perf_counter'}}
            rows.append({'protocol': 'controlled_locality', 'event_index': index, 'batch_index': batch_index,
                'is_first_batch': batch_index == 0, **{k: source[k] for k in
                    ('request_id', 'source_id', 'context_sha256', 'kind', 'version_index', 'mutation_type', 'reference_answers')},
                'layout': layout, 'prompt_tokens': prompt['prompt_tokens'], 'prompt_token_sha256': prompt['prompt_token_sha256'],
                'timing': timing, 'offline_trace_wait_seconds': submitted - start,
                'batch_submission_wait_seconds': submitted - bs, 'result': result,
                'cache': {'internal_request_id': internal, 'admission_cached_tokens': admission,
                          'common_header_cached_tokens': min(admission, header),
                          'additional_prefix_cached_tokens': max(0, admission - header), 'final_cached_tokens': final}})
        group = rows[batch['start_index']:batch['end_index']]
        be = max(r['timing']['completed_at'] for r in group) + .025
        batches.append({**batch, 'is_first_batch': batch_index == 0, 'started_at': bs, 'completed_at': be,
                        'makespan_seconds': be - bs, 'first_submitted_at': bs,
                        'last_completed_at': max(r['timing']['completed_at'] for r in group)})
        cursor = be + .05
    end = batches[-1]['completed_at'] + .01
    block_bytes = 2 * 1024**2
    blocks = c['kv_budget_bytes'] // block_bytes
    capacity = {'allocated_bytes': c['kv_budget_bytes'], 'num_gpu_blocks': blocks, 'bytes_per_block': block_bytes,
                'reserved_blocks': 1, 'block_size_tokens': 16, 'max_model_len': 2048, 'kv_dtype': 'torch.bfloat16',
                'num_layers': 32, 'source': 'worker.model_runner.kv_cache_config'}
    samples = []
    for at, active, reusable in ((start - .1, 0, 0), ((start + end) / 2, cap, 64 if on else 0), (end + .1, 0, 128 if on else 0)):
        samples.append({'at': at, 'blocks': {'active': active, 'inactive_reusable': reusable,
                        'unused': blocks - 1 - active - reusable, 'reserved': 1}, 'running_requests': 0, 'waiting_requests': 0})
    counters = {'scheduler_steps': 1024, 'scheduled_tokens': sum(r['prompt_tokens'] for r in rows),
                'allocation_evicted_blocks': cap if on else 0, 'other_removed_blocks': 0, 'preemptions': cap // 8}
    raw_pressure = {'schema_version': 1, 'complete': True, 'clock': 'time.perf_counter', 'reset_count': 1,
        'reset_at': start - .1, 'flushed_at': end + .2, 'num_gpu_blocks': blocks,
        'vllm_version': '0.20.0', 'native_method_sha256': dict(NATIVE_METHOD_SHA256),
        'samples_file': 'pressure.samples.jsonl', 'sample_count': 3, 'last_sample': samples[-1],
        'counters': counters, 'first_admission_cached_tokens': {r['cache']['internal_request_id']: r['cache']['admission_cached_tokens'] for r in rows},
        'scheduler': {'batch_size_histogram': {str(cap): 1024}, 'max_running_requests': cap, 'max_scheduled_tokens': 2048},
        'observer_seconds': .01, 'live_write_seconds': .002, 'write_seconds': .001,
        'sample_interval_seconds': .1, 'overhead_note': 'Synthetic observer timing.'}
    write_json(directory / 'pressure.json', raw_pressure)
    (directory / 'pressure.samples.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples))
    pressure = deepcopy(raw_pressure)
    pressure['samples'] = [{**s, 'bytes': {k: v * block_bytes for k, v in s['blocks'].items()}} for s in samples]
    pressure['observed_overhead_fraction'] = .012 / (end - start)
    native = {'vllm_version': '0.20.0', 'native_method_sha256': {**NATIVE_METHOD_SHA256,
        'NewRequestData.from_request': 'synthetic-new-request', 'InputProcessor.assign_request_id': 'synthetic-id'}}
    result_path = directory / 'requests.locality.jsonl'
    result_path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    summary = {'schema_version': 1, 'protocol': 'controlled_locality', 'status': 'complete',
        'condition': {k: c[k] for k in ('kv_budget_gib', 'kv_budget_bytes', 'concurrency', 'reuse_percent', 'layout', 'cache_mode', 'order_seed')},
        'backend': dict(matrix['backend'], kv_cache_memory_bytes=c['kv_budget_bytes'], max_num_seqs=cap,
                        enable_prefix_caching=on, mixed_telemetry_path=str(directory / 'pressure.json')),
        'manifest_sha256': matrix['manifest_sha256'], 'requests_sha256': matrix['requests_sha256'],
        'trace': trace, 'trace_sha256': trace['trace_sha256'], 'membership_sha256': trace['membership_sha256'],
        'request_ids': trace['request_ids'], 'tokenizer': manifest['tokenizer'], 'provenance': synthetic_provenance(),
        'clock': 'time.perf_counter', 'offload': {'cpu_offload_gb': 0, 'kv_offloading_size': None, 'kv_transfer': False},
        'capacity': capacity, 'common_prefix_tokens': manifest['common_prefix_tokens'][layout],
        'common_header_full_block_tokens': header, 'warmup_token_sha256': ['warmup-1', 'warmup-2'],
        'started_at': start, 'completed_at': end, 'makespan_seconds': end - start,
        'batches': batches, 'num_requests': 1024, 'peak_client_in_flight': cap,
        'pressure': pressure, 'admission_native_contract': native,
        'cache_totals': {k: sum(r['cache'][k] for r in rows) for k in ('admission_cached_tokens', 'common_header_cached_tokens', 'additional_prefix_cached_tokens', 'final_cached_tokens')},
        'evidence': {'cache_reset_succeeded': True, 'cache_off_zero_hits': not on,
                     'eviction_events': counters['allocation_evicted_blocks'], 'preemptions': counters['preemptions']},
        'engine_startup_seconds': 10., 'engine_shutdown_seconds': .2, 'condition_wall_clock_seconds': end - start + 12,
        'results_file': result_path.name, 'results_sha256': file_hash(result_path)}
    write_json(directory / 'summary.json', summary)


def synthetic_fixture(root, pilot=False):
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = synthetic_pool(root)
    model = root / 'SYNTHETIC-model'
    model.mkdir()
    with patch('inference_benchmark.locality_matrix.capture_run_metadata', return_value=synthetic_provenance()):
        conditions_path = freeze_matrix(manifest_path, root / 'run', model, pilot=pilot)
    matrix = json.loads(conditions_path.read_text())
    manifest, frozen = load_pool(manifest_path)
    for condition in matrix['conditions']:
        synthetic_summary(conditions_path.parent, condition, matrix, manifest, frozen)
    report = analyze_matrix(conditions_path)
    analysis_path = root / 'analysis.json'
    write_json(analysis_path, report)
    return analysis_path, conditions_path, manifest_path


class LocalityAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.paths = synthetic_fixture(cls.root)
        cls.report, cls.matrix, cls.manifest = load_inputs(*cls.paths)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_full_grid_independent_request_metrics_phase_denominators_and_pairs(self):
        self.assertEqual(self.report['status'], 'complete')
        self.assertEqual(self.report['state_counts'], {'complete': 192})
        self.assertEqual(len(self.report['paired_benefits']), 192)
        flat = condition_metrics(self.report)
        for condition in self.report['conditions']:
            frozen = next(c for c in self.matrix['conditions'] if all(c[k] == condition[k] for k in ('kv_budget_gib', 'concurrency', 'reuse_percent', 'layout', 'cache_mode')))
            directory = self.paths[1].parent / frozen['output_subdir']
            summary = json.loads((directory / 'summary.json').read_text())
            rows = [json.loads(line) for line in (directory / 'requests.locality.jsonl').read_text().splitlines()]
            for phase, selected, begin in (('all', rows, 1000.), ('post_first', rows[condition['concurrency']:], summary['batches'][1]['started_at'])):
                metrics = condition['phases'][phase]
                duration = summary['completed_at'] - begin
                self.assertAlmostEqual(metrics['requests_per_second'], len(selected) / duration)
                self.assertAlmostEqual(metrics['output_tokens_per_second'], sum(r['result']['output_tokens'] for r in selected) / duration)
                for field, output_field in (('ttft_seconds', 'ttft_seconds'), ('wall_clock_seconds', 'latency_seconds')):
                    for p in (50, 95, 99):
                        self.assertAlmostEqual(metrics[output_field][f'p{p}'], np.percentile([r['result'][field] for r in selected], p))
                self.assertEqual(metrics['admission_cached_tokens'], sum(r['cache']['admission_cached_tokens'] for r in selected))
            self.assertEqual(condition['phases']['post_first']['num_requests'], 1024 - condition['concurrency'])
        for pair in paired_benefits(list(reversed(flat))):
            self.assertGreater(pair['ttft_p95_seconds_benefit_pct'], 20)
            self.assertLess(pair['latency_p95_seconds_benefit_pct'], -9)
            self.assertAlmostEqual(pair['requests_per_second_benefit_pct'],
                100 * (pair['requests_per_second_on'] / pair['requests_per_second_off'] - 1))

    def test_rejects_realistic_barrier_cache_and_native_pressure_contradictions(self):
        manifest, frozen = load_pool(self.paths[2])
        directory = self.paths[1].parent / 'conditions/001'
        original = json.loads((directory / 'summary.json').read_text())
        rows = [json.loads(line) for line in (directory / 'requests.locality.jsonl').read_text().splitlines()]
        for change, message in ((lambda s, r: s['batches'][1].update(started_at=s['batches'][0]['started_at']), 'barrier'),
                                (lambda s, r: r[8]['cache'].update(admission_cached_tokens=32), 'cache counts'),
                                (lambda s, r: s['pressure']['first_admission_cached_tokens'].pop(r[0]['cache']['internal_request_id']), 'admission map'),
                                (lambda s, r: s['capacity'].update(allocated_bytes=1), 'capacity'),
                                (lambda s, r: r[1]['timing'].update(first_token_at=r[1]['timing']['completed_at'] + 1), 'timestamps')):
            summary, measured = deepcopy(original), deepcopy(rows)
            change(summary, measured)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                summarize_condition(summary, measured, manifest, frozen, summary['trace'], directory)

    def test_partial_report_exposes_invalid_pair_and_pending_running_failed(self):
        paths = [self.paths[1].parent / f'conditions/{i:03d}/summary.json' for i in range(4)]
        originals = [p.read_text() for p in paths]
        try:
            paths[0].unlink()
            paths[1].write_text('{broken json')
            for path, state in zip(paths[2:], ('running', 'failed')):
                summary = json.loads(path.read_text())
                summary.update(status=state, error='synthetic failure' if state == 'failed' else None)
                write_json(path, summary)
            report = analyze_matrix(self.paths[1])
            self.assertEqual(report['status'], 'incomplete')
            self.assertEqual(report['state_counts'], {'pending': 1, 'invalid': 1, 'running': 1, 'failed': 1, 'complete': 188})
            self.assertEqual(len(report['incomplete_pairs']), 2)
            self.assertEqual(len(report['paired_benefits']), 188)
        finally:
            for path, content in zip(paths, originals):
                path.write_text(content)

    def test_plot_panels_keep_all_factor_levels_and_partial_gaps(self):
        rows = condition_metrics(self.report)
        levels = facet_levels(self.matrix)
        for layout in LAYOUTS:
            for reuse in (20, 50, 80):
                for budget in (2, 4, 8, 16):
                    actual = panel_series(list(reversed(rows)), levels, layout, 'post_first', 'ttft_p95_seconds', reuse, budget, 'on')
                    expected = [next(r['ttft_p95_seconds'] for r in rows if
                        (r['layout'], r['phase'], r['reuse_percent'], r['kv_budget_gib'], r['concurrency'], r['cache_mode']) ==
                        (layout, 'post_first', reuse, budget, cap, 'on')) for cap in (8, 16, 32, 64)]
                    self.assertEqual(actual, expected)
        fig = facet_figure(rows, levels, 'original', 'post_first',
                          [('ttft_p95_seconds', 'on', 'On', 'blue', '-')], 'Test', 'Seconds', 'Synthetic', 'Fixture')
        self.assertEqual(len(fig.axes), 12)
        self.assertEqual(len({ax.get_ylim() for ax in fig.axes}), 1)
        self.assertGreater(fig.axes[0].get_ylim()[1], max(max(ax.lines[0].get_ydata()) for ax in fig.axes))
        self.assertEqual(list(fig.axes[5].lines[0].get_ydata()), panel_series(rows, levels, 'original', 'post_first', 'ttft_p95_seconds', 50, 4, 'on'))
        plt.close(fig)
        missing = [r for r in rows if not (r['kv_budget_gib'] == 4 and r['concurrency'] == 16 and r['reuse_percent'] == 50 and r['layout'] == 'original' and r['cache_mode'] == 'on')]
        self.assertTrue(np.isnan(panel_series(missing, levels, 'original', 'all', 'ttft_p95_seconds', 50, 4, 'on')[1]))
        pilot_matrix = deepcopy(self.matrix)
        pilot_matrix['conditions'] = [c for c in pilot_matrix['conditions'] if c['kv_budget_gib'] in (2, 16) and c['concurrency'] in (8, 64) and c['reuse_percent'] == 80]
        self.assertEqual(facet_levels(pilot_matrix)['reuse_percent'], [80])
        self.assertEqual(facet_levels(pilot_matrix)['kv_budget_gib'], [2, 16])

    def test_pilot_reports_only_its_requested_grid(self):
        paths = synthetic_fixture(self.root / 'pilot', pilot=True)
        report, matrix, _ = load_inputs(*paths)
        self.assertEqual(report['state_counts'], {'complete': 16})
        self.assertEqual(len(report['paired_benefits']), 16)
        levels = facet_levels(matrix)
        self.assertEqual(levels['concurrency'], [8, 64])
        self.assertEqual(levels['reuse_percent'], [80])
        fig = facet_figure(condition_metrics(report), levels, 'original', 'all',
                          [('ttft_p95_seconds', 'on', 'On', 'blue', '-')], 'Pilot', 'Seconds', 'Synthetic', 'Fixture')
        self.assertEqual(len(fig.axes), 2)
        plt.close(fig)

    def test_end_to_end_png_pdf_tables_provenance_and_synthetic_labels(self):
        output = self.root / 'plots'
        gallery = generate_plots(*self.paths, output, phases=('post_first',), synthetic=True)
        self.assertEqual(len(list(output.glob('*.png'))), 12)
        self.assertEqual(len(list(output.glob('*.pdf'))), 13)
        self.assertIn('SYNTHETIC VALIDATION', gallery.read_text())
        data = json.loads((output / 'plotted_data.json').read_text())
        self.assertEqual(len(data['conditions']), 384)
        self.assertEqual(len(data['pairs']), 192)
        self.assertEqual(data['conditions'], condition_metrics(self.report))
        provenance = json.loads((output / 'plot_manifest.json').read_text())
        self.assertTrue(provenance['synthetic'])
        self.assertEqual(provenance['factor_levels']['concurrency'], [8, 16, 32, 64])
        self.assertTrue((output / 'all_figures.pdf').read_bytes().startswith(b'%PDF'))


if __name__ == '__main__':
    unittest.main()
