import csv
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from analysis.plot_mixed_traffic import (
    condition_metrics, file_hash, generate_plots, load_inputs, paired_benefits,
)


def fixture(root):
    pools = [{'pool_size': size, 'num_bases': 4, 'num_variants': size - 4,
              'membership_sha256': f'members-{size}',
              'traces': [{'order_seed': 7, 'trace_sha256': f'trace-{size}'}]}
             for size in (5, 8)]
    manifest = {'num_bases': 4, 'requests_sha256': 'requests', 'pools': pools,
                'layouts': ['original', 'stable_first_blind']}
    manifest_path = root / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    conditions, rows = [], []
    for size, layout, cache, cap in product((5, 8), manifest['layouts'], ('off', 'on'), (1, 4)):
        condition = dict(pool_size=size, layout=layout, cache_mode=cache, concurrency=cap, order_seed=7)
        conditions.append(dict(condition, index=len(conditions), output_subdir=f'conditions/{len(conditions):03d}',
                               membership_sha256=f'members-{size}', trace_sha256=f'trace-{size}'))
        on = cache == 'on'
        rate = 12 if on else 10
        first = 0.08 if on else 0.1
        complete = 1.2 if on else 1.0
        rows.append(dict(condition, num_requests=size, requests_per_second=rate * cap,
                         output_tokens_per_second=rate * cap * 10, output_tokens=10 * size,
                         ttft_seconds={'p50': first, 'p95': 2 * first},
                         latency_seconds={'p50': complete, 'p95': 2 * complete},
                         cached_token_fraction=0.25 if on else 0,
                         pressure_counters={'allocation_evicted_blocks': 2 * size if on else 0,
                                            'preemptions': size if cap == 4 else 0}))
    matrix = {'study': 'pilot', 'manifest_sha256': file_hash(manifest_path),
              'requests_sha256': 'requests', 'conditions': conditions,
              'backend': {'model_name': '/models/test-model', 'kv_cache_memory_bytes': 2147483648},
              'provenance': {'source_sha256': {'source.py': 'source'}}}
    report = {'status': 'complete', 'study': 'pilot', 'conditions': list(reversed(rows)),
              'complete_conditions': len(rows), 'expected_conditions': len(rows),
              'hardware_class': ['test GPU'],
              **{key: [] for key in ('missing_conditions', 'invalid_conditions', 'pending_conditions',
                                    'running_conditions', 'stopped_conditions', 'failed_conditions')}}
    analysis_path, conditions_path = root / 'analysis.json', root / 'conditions.json'
    analysis_path.write_text(json.dumps(report))
    conditions_path.write_text(json.dumps(matrix))
    return analysis_path, conditions_path, manifest_path


class MixedPlotTests(unittest.TestCase):
    def test_pairing_signs_and_variant_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = fixture(Path(temporary))
            analysis, _, manifest = load_inputs(*paths)
            rows = condition_metrics(analysis, manifest)
            pairs = paired_benefits(rows)
            self.assertEqual(len(pairs), 8)
            self.assertEqual({r['variant_share_pct'] for r in rows if r['pool_size'] == 5}, {20})
            self.assertEqual({r['variant_share_pct'] for r in rows if r['pool_size'] == 8}, {50})
            for pair in pairs:
                self.assertAlmostEqual(pair['throughput_benefit_pct'], 20)
                self.assertAlmostEqual(pair['ttft_p95_benefit_pct'], 20)
                self.assertAlmostEqual(pair['latency_p95_benefit_pct'], -20)
                self.assertEqual(pair['throughput_off'], 10 * pair['concurrency'])
                self.assertEqual(pair['evictions_per_1000_on'], 2000)
                self.assertEqual(pair['cached_tokens_pct_on'], 25)

    def test_rejects_missing_pair_and_wrong_frozen_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = fixture(Path(temporary))
            original = paths[0].read_text()
            report = json.loads(original)
            report['conditions'].pop()
            paths[0].write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'identities'):
                load_inputs(*paths)
            paths[0].write_text(original)
            paths[2].write_text(paths[2].read_text() + ' ')
            with self.assertRaisesRegex(ValueError, 'manifest'):
                load_inputs(*paths)

    def test_end_to_end_exports_plots_tables_gallery_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = fixture(root)
            output = root / 'plots'
            gallery = generate_plots(*paths, output)
            self.assertEqual(gallery, output / 'index.html')
            self.assertIn('95th percentile', gallery.read_text())
            self.assertEqual(len(list(output.glob('*.png'))), 12)
            self.assertEqual(len(list(output.glob('*.pdf'))), 13)
            self.assertTrue((output / 'all_figures.pdf').read_bytes().startswith(b'%PDF'))
            with (output / 'paired_benefits.csv').open() as stream:
                pairs = list(csv.DictReader(stream))
            self.assertEqual(len(pairs), 8)
            self.assertAlmostEqual(float(pairs[0]['latency_p95_benefit_pct']), -20)
            meta = json.loads((output / 'plot_manifest.json').read_text())
            self.assertEqual(meta['conditions'], 16)
            self.assertEqual(meta['matched_pairs'], 8)
            self.assertEqual(meta['input_files']['Analysis report']['sha256'], file_hash(paths[0]))
            self.assertEqual(meta['context']['order_seed'], 7)


if __name__ == '__main__':
    unittest.main()
