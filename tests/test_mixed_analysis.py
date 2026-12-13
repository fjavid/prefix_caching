import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.analyze_mixed_traffic import analyze_matrix, percentiles, summarize_condition
from inference_benchmark.benchmark_config import BackendConfig
from inference_benchmark.benchmark_mixed_traffic import run_mixed_condition
from inference_benchmark.mixed_traffic_matrix import freeze_matrix
from prompt_mutation.build_mixed_pool import build_pool
from test_mixed_pool import CharacterTokenizer, examples, write_examples
from test_mixed_traffic import SimulatedAsyncBackend


def provenance(uuid='GPU-A'):
    return {'source_sha256': {'runner.py': 'source'}, 'python_version': '3.12',
            'package_versions': {'vllm': '0.20.0+computecanada'},
            'model': {'recorded_hf_revision': 'revision', 'metadata_sha256': {'config.json': 'model'}},
            'tokenizer': {'recorded_hf_revision': 'revision', 'metadata_sha256': {'tokenizer.json': 'tokens'}},
            'gpu_inventory_csv': f'0, NVIDIA A100, {uuid}, 40960 MiB, 580',
            'allocation': {'CUDA_VISIBLE_DEVICES': '0'}}


class MixedAnalysisTests(unittest.TestCase):
    def make_matrix(self, root):
        write_examples(root / 'examples.jsonl', examples(3))
        manifest = build_pool(root / 'examples.jsonl', root / 'pool', CharacterTokenizer(),
                              num_bases=3, augmentation_counts=[3], order_seeds=[0])
        with patch('inference_benchmark.mixed_traffic_matrix.capture_run_metadata', return_value=provenance()):
            path = freeze_matrix(manifest, root / 'run', root, pilot=True)
        matrix = json.loads(path.read_text())
        for condition in matrix['conditions']:
            config = BackendConfig(**dict(matrix['backend'], max_num_seqs=condition['concurrency'],
                                          enable_prefix_caching=condition['cache_mode'] == 'on'))
            with patch('inference_benchmark.benchmark_mixed_traffic.make_backend',
                       side_effect=lambda config, **kwargs: SimulatedAsyncBackend(config)), \
                 patch('inference_benchmark.benchmark_mixed_traffic.capture_run_metadata',
                       return_value=provenance(f'GPU-{condition["index"]}')):
                run_mixed_condition(manifest, condition['pool_size'], condition['layout'], 0,
                                    condition['concurrency'], config, root / 'run' / condition['output_subdir'])
        return path, manifest

    def test_end_to_end_matching_accepts_distinct_gpu_uuids_and_rejects_incomplete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, manifest = self.make_matrix(root)
            report = analyze_matrix(path)
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(report['runtime']['projected_conditions'], 96)
            self.assertEqual(report['runtime']['projected_requests'], 624000)
            self.assertEqual(report['runtime']['max_parallel'], 8)
            self.assertEqual(report['complete_conditions'], 24)
            self.assertEqual(report['hardware_class'], ['NVIDIA A100', '40960 MiB', '580'])
            self.assertTrue(any(r['on_throughput_p95_ttft_frontier'] for r in report['conditions']))
            condition = report['conditions'][0]
            self.assertEqual(condition['cached_token_fraction'], 0)
            self.assertEqual(condition['output_tokens'], 12)
            summary_path = root / 'run/conditions/000/summary.json'
            original = json.loads(summary_path.read_text())
            for change in ('failed', 'code', 'runtime', 'model', 'hardware', 'trace', 'scheduler'):
                edited = copy.deepcopy(original)
                if change == 'failed':
                    edited['status'] = 'failed'
                elif change == 'code':
                    edited['provenance']['source_sha256']['runner.py'] = 'changed'
                elif change == 'runtime':
                    edited['provenance']['package_versions']['vllm'] = '0.21'
                elif change == 'model':
                    edited['provenance']['model']['metadata_sha256']['config.json'] = 'changed'
                elif change == 'hardware':
                    edited['provenance']['gpu_inventory_csv'] = '0, NVIDIA H100, GPU-0, 81920 MiB, 580'
                elif change == 'trace':
                    edited['trace_sha256'] = 'changed'
                else:
                    edited['backend']['max_num_batched_tokens'] = 4096
                summary_path.write_text(json.dumps(edited))
                changed = analyze_matrix(path)
                self.assertEqual(changed['status'], 'incomplete', change)
                self.assertGreaterEqual(len(changed['invalid_conditions']), 1, change)
            summary_path.unlink()
            incomplete = analyze_matrix(path)
            self.assertEqual(incomplete['complete_conditions'], 23)
            self.assertEqual(len(incomplete['missing_conditions']), 1)
            matrix = json.loads(path.read_text())
            stop = {'status': 'stopped', 'condition': matrix['conditions'][0],
                    'manifest_sha256': matrix['manifest_sha256'], 'requests_sha256': matrix['requests_sha256'],
                    'reason': 'sustained overload', 'evidence': {'windows': []}}
            (summary_path.parent / 'stop.json').write_text(json.dumps(stop))
            stopped = analyze_matrix(path)
            self.assertEqual(len(stopped['stopped_conditions']), 1)
            self.assertEqual(stopped['complete_conditions'], 23)
            self.assertIsNone(stopped['runtime'])
            self.assertEqual(stopped['missing_conditions'], [])
            (summary_path.parent / 'stop.json').unlink()
            # Existing completed four-cap pilots project only their covered subset.
            matrix['conditions'] = [c for c in matrix['conditions'] if c['concurrency'] <= 16]
            matrix.pop('max_parallel')
            path.write_text(json.dumps(matrix))
            summary_path.write_text(json.dumps(original))
            old = analyze_matrix(path)
            self.assertEqual(old['complete_conditions'], 16)
            self.assertEqual(old['runtime']['projected_conditions'], 64)
            self.assertEqual(old['runtime']['projected_requests'], 416000)
            self.assertEqual(old['runtime']['max_parallel'], 4)
            self.assertIn('only', old['runtime']['projection_scope'])

    def test_rates_use_makespan_and_percentiles_use_request_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, manifest_path = self.make_matrix(root)
            directory = root / 'run/conditions/002'
            summary = json.loads((directory / 'summary.json').read_text())
            rows = [json.loads(line) for line in (directory / 'requests.mixed.jsonl').read_text().splitlines()]
            rows.sort(key=lambda row: row['event_index'])
            # Six overlapping requests: 60 request-seconds but a 20-second makespan.
            summary.update(started_at=100, completed_at=120, makespan_seconds=20)
            for i, row in enumerate(rows):
                timing = {'submitted_at': 100 + i, 'first_token_at': 101 + 2 * i, 'completed_at': 110 + i}
                row['timing'] = timing
                row['result']['raw'].update(timing)
                row['offline_pool_wait_seconds'] = i
                row['result']['ttft_seconds'] = 1 + i
                row['result']['wall_clock_seconds'] = 10
            frozen = {r['request_id']: r for r in map(json.loads, (manifest_path.parent / 'requests.jsonl').read_text().splitlines())}
            result = summarize_condition(summary, rows, frozen, summary['request_ids'])
            self.assertEqual(result['requests_per_second'], 0.3)
            self.assertEqual(result['output_tokens_per_second'], 0.6)
            self.assertEqual(result['latency_seconds'], {'p50': 10, 'p95': 10, 'p99': 10})
            self.assertEqual(result['ttft_seconds']['p50'], 3.5)
            self.assertAlmostEqual(result['ttft_seconds']['p95'], 5.75)
            self.assertEqual(result['peak_client_in_flight'], 6)
            with self.assertRaisesRegex(ValueError, 'coverage'):
                summarize_condition(summary, rows[:-1], frozen, summary['request_ids'])
        self.assertEqual(percentiles([7]), {'p50': 7, 'p95': 7, 'p99': 7})


if __name__ == '__main__':
    unittest.main()
