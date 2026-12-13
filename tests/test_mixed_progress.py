import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.check_mixed_progress import inspect_matrix, overload_evidence, record_stop


def progress_fixture():
    return {'condition': {'concurrency': 64}, 'elapsed_seconds': 240,
            'last_completed_elapsed_seconds': 239,
            'windows': [{'started_elapsed_seconds': start, 'end_elapsed_seconds': start + 60,
                         'requests_per_second': 5, 'output_tokens_per_second': 50,
                         'ttft_p95_seconds': 2, 'latency_p95_seconds': 4,
                         'preemptions_delta': 10} for start in (60, 120, 180)]}


BASELINE = {'requests_per_second': 10, 'ttft_p95_seconds': 1, 'latency_p95_seconds': 3}


class MixedProgressTests(unittest.TestCase):
    def test_sustained_degradation_requires_matched_baseline_and_all_windows(self):
        progress = progress_fixture()
        self.assertIsNotNone(overload_evidence(progress, BASELINE))
        self.assertIsNone(overload_evidence(progress))
        progress['windows'][1]['requests_per_second'] = 9
        self.assertIsNone(overload_evidence(progress, BASELINE))
        progress['windows'][1]['requests_per_second'] = 5
        progress['windows'][1]['ttft_p95_seconds'] = .5
        self.assertIsNone(overload_evidence(progress, BASELINE))

    def test_full_healthy_cache_and_warmup_do_not_trigger(self):
        progress = progress_fixture()
        progress['pressure'] = {'occupancy': 1, 'allocation_evicted_blocks': 99999}
        for window in progress['windows']:
            window['preemptions_delta'] = 0
        self.assertIsNone(overload_evidence(progress, BASELINE))
        progress = progress_fixture()
        for window in progress['windows']:
            window['started_elapsed_seconds'] -= 60
            window['end_elapsed_seconds'] -= 60
        self.assertIsNone(overload_evidence(progress, BASELINE))

    def test_stall_requires_increasing_preemptions(self):
        progress = progress_fixture()
        progress['last_completed_elapsed_seconds'] = 60
        for window in progress['windows']:
            window['requests_per_second'] = 0
            window['ttft_p95_seconds'] = None
            window['latency_p95_seconds'] = None
        self.assertIn('no_completions', overload_evidence(progress)['reason'])
        progress['windows'][1]['preemptions_delta'] = 0
        self.assertIsNone(overload_evidence(progress))
        progress['condition']['concurrency'] = 16
        self.assertIsNone(overload_evidence(progress, BASELINE))

    def test_inspection_and_explicit_record_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            condition = {'index': 0, 'output_subdir': 'conditions/000', 'pool_size': 5000,
                         'layout': 'original', 'cache_mode': 'on', 'order_seed': 0,
                         'concurrency': 64, 'membership_sha256': 'members', 'trace_sha256': 'trace'}
            provenance = {'source_sha256': 'source', 'python_version': '3', 'package_versions': {},
                          'model': {'recorded_hf_revision': 'r', 'metadata_sha256': 'm'},
                          'tokenizer': {'recorded_hf_revision': 'r', 'metadata_sha256': 't'}}
            matrix = {'conditions': [condition], 'backend': {'mixed_telemetry_path': None},
                      'manifest_sha256': 'manifest', 'requests_sha256': 'requests',
                      'provenance': provenance}
            path = root / 'conditions.json'
            path.write_text(json.dumps(matrix))
            directory = root / condition['output_subdir']
            directory.mkdir(parents=True)
            identity = {k: condition[k] for k in ('pool_size', 'layout', 'cache_mode', 'concurrency', 'order_seed')}
            summary = dict(matrix, status='running', condition=identity,
                           backend=dict(matrix['backend'], max_num_seqs=64, enable_prefix_caching=True),
                           membership_sha256='members', trace_sha256='trace')
            (directory / 'summary.json').write_text(json.dumps(summary))
            progress = dict(progress_fixture(), condition=identity, manifest_sha256='manifest',
                            completed_requests=100, total_requests=5000)
            (directory / 'progress.json').write_text(json.dumps(progress))
            baseline = dict(identity, concurrency=16, requests_per_second=10,
                            ttft_seconds={'p95': 1}, latency_seconds={'p95': 3})
            with patch('analysis.check_mixed_progress.analyze_matrix', return_value={'conditions': [baseline]}):
                report = inspect_matrix(path)
                self.assertTrue(report['conditions'][0]['stop_eligible'])
                stop_path = record_stop(path, report, 0)
                stop = json.loads(stop_path.read_text())
                self.assertEqual(stop['condition'], condition)
                self.assertEqual(stop['completed_requests'], 100)
                self.assertEqual(inspect_matrix(path)['conditions'][0]['status'], 'stopped')
                with self.assertRaises(ValueError):
                    record_stop(path, inspect_matrix(path), 0)
            stop_path.unlink()
            with patch('analysis.check_mixed_progress.analyze_matrix', return_value={'conditions': []}):
                report = inspect_matrix(path)
                self.assertFalse(report['conditions'][0]['stop_eligible'])
                with self.assertRaises(ValueError):
                    record_stop(path, report, 0)
            summary['backend']['kv_cache_memory_bytes'] = 3
            (directory / 'summary.json').write_text(json.dumps(summary))
            with patch('analysis.check_mixed_progress.analyze_matrix', return_value={'conditions': []}):
                with self.assertRaises(ValueError):
                    inspect_matrix(path)


if __name__ == '__main__':
    unittest.main()
