from pathlib import Path
import json
import tempfile
import unittest

from analysis.check_pilot import check_pilot


class PilotCheckTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / 'tmp'
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch, prefix='pilot-check-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.paths = []
        for layout in ('original', 'stable_first'):
            for enabled in (False, True):
                path = self.root / f'{layout}_{enabled}.jsonl'
                rows = []
                for relation in ('exact_reuse', 'partial_reuse', 'unrelated_control'):
                    ttft = 0.01 if enabled and relation != 'unrelated_control' else 0.02
                    metrics = {'ttft_seconds': ttft, 'wall_clock_seconds': 0.03,
                               'cache_enabled': enabled, 'model_name': '/models/Llama-3.1-8B-Instruct'}
                    rows.append({
                        'case': {
                            'case_id': 'qa::' + relation, 'mutation_type': 'typo',
                            'workload': 'rag', 'semantic_class': 'meaning_preserving',
                            'relation': relation, 'base_prompt': 'Question?', 'followup_prompt': 'Question?',
                            'metadata': {
                                'base_reference_answers': ['Paris'], 'followup_reference_answers': ['Paris'],
                                'prompt_organization': {'strategy_name': layout},
                            },
                        },
                        'base_result': {'text': 'Paris'}, 'followup_result': {'text': 'Paris'},
                        'base_metrics': metrics, 'followup_metrics': metrics,
                        'cache_reset_succeeded': True if enabled else None,
                    })
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                summary = {
                    'layout_name': layout, 'num_cases': 3,
                    'num_cases_by_relation': {row['case']['relation']: 1 for row in rows},
                    'measurement_wall_clock_seconds': 0.3,
                    'backend': {
                        'model_name': '/models/Llama-3.1-8B-Instruct', 'enable_prefix_caching': enabled,
                        'apply_chat_template': True, 'max_model_len': 2048, 'use_async_ttft': True,
                        'reset_cache_between_cases': True,
                    },
                }
                path.with_suffix('.summary.json').write_text(json.dumps(summary))
                self.paths.append(str(path))

    def rewrite_rows(self, path, update):
        path = Path(path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        update(rows)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_complete_pilot_and_runtime_estimate(self):
        report = check_pilot(self.paths)
        self.assertTrue(report['passed'], report['errors'])
        # Four layout/mode cells * 0.1 seconds per pair * 3000 pairs.
        self.assertAlmostEqual(report['estimated_measurement_seconds_by_mutation']['typo'], 1200)
        self.assertEqual(report['files'][0]['answer_quality']['followup']['exact_match'], 1.0)

    def test_empty_outputs_and_missing_references_fail(self):
        def alter(rows):
            rows[0]['followup_result']['text'] = ''
            rows[1]['case']['metadata']['followup_reference_answers'] = None
        self.rewrite_rows(self.paths[0], alter)
        report = check_pilot(self.paths)
        self.assertFalse(report['passed'])
        self.assertTrue(any('empty-output rate' in error for error in report['errors']))
        self.assertTrue(any('references missing' in error for error in report['errors']))

    def test_missing_reset_evidence_and_mismatched_cases_fail(self):
        def alter(rows):
            rows[0]['cache_reset_succeeded'] = None
            rows[1]['case']['case_id'] = 'different-case'
        self.rewrite_rows(self.paths[1], alter)
        report = check_pilot(self.paths)
        self.assertFalse(report['passed'])
        self.assertTrue(any('reset is not recorded' in error for error in report['errors']))
        self.assertTrue(any('case IDs differ' in error for error in report['errors']))

    def test_missing_conditions_and_nonpositive_gain_fail(self):
        report = check_pilot(self.paths[:1])
        self.assertFalse(report['passed'])
        self.assertTrue(any('missing layout/cache condition' in error for error in report['errors']))
        self.assertIsNone(report['estimated_measurement_seconds_by_mutation']['typo'])
        for path in self.paths:
            def alter(rows):
                for row in rows:
                    row['followup_metrics']['ttft_seconds'] = 0.02
            self.rewrite_rows(path, alter)
        report = check_pilot(self.paths)
        self.assertFalse(report['passed'])
        self.assertTrue(any('mean gain' in error for error in report['errors']))


if __name__ == '__main__':
    unittest.main()
