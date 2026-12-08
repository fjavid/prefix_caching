from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from analysis.analyze_prefix_cache import load_benchmark_jsonl, merge_cache_on_off, summarize
from inference_benchmark.backend_base import GenerationResult
from inference_benchmark.benchmark_config import (
    BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig,
)
from inference_benchmark.benchmark_prefix_cache import run_benchmark
from inference_benchmark.case_builder import build_cases
from inference_benchmark.quality_metrics import score_answer, score_case_outputs, token_f1
from prompt_mutation.prompt_generator import (
    AlgorithmicMeaningPreservingMutator, RAGExample, ScientificExample,
)
from prompt_organization.apply_layouts import apply_layout, save_records
from prompt_organization.layout_strategies import get_layout_strategy


def rag_example():
    return RAGExample(
        'Use the context.', 'What city is the capital of France?',
        ['Zinc is a metal.', 'Paris is the capital of France.', 'Zinc is a metal.'],
        'Answer briefly.', reference_answers=['Paris'],
    )


def records_with_answers(count=60, mutation='chunk_reorder'):
    mutator = AlgorithmicMeaningPreservingMutator(seed=4)
    rows = []
    for i in range(count):
        record = mutator.mutate_rag(rag_example(), mutation)
        record.prompt_id = f'qa-{i}'
        record.metadata['reference_answers'] = ['Paris']
        rows.append(record)
    return rows


class AnswerQualityTests(unittest.TestCase):
    def test_alias_normalization_and_multiset_f1(self):
        score = score_answer('The PARIS!', ['Lyon', 'Paris'])
        self.assertEqual(score['exact_match'], 1.0)
        self.assertEqual(score['token_f1'], 1.0)
        self.assertAlmostEqual(token_f1('red red blue', 'red blue'), 0.8)
        self.assertEqual(score_answer('The answer is Paris.', ['Paris'])['exact_match'], 0.0)

    def test_empty_and_missing_references_have_distinct_denominators(self):
        self.assertEqual(score_answer('', ['Paris'])['exact_match'], 0.0)
        self.assertEqual(score_answer('', ['A'])['token_f1'], 0.0)
        for refs in [None, [], ['  ']]:
            score = score_answer('Paris', refs)
            self.assertIsNone(score['exact_match'])
            self.assertIsNone(score['token_f1'])
            self.assertFalse(score['reference_available'])

    def test_case_references_are_per_request_and_changed_answers_are_unscored(self):
        records = records_with_answers(10)
        for i, record in enumerate(records):
            record.metadata['reference_answers'] = [f'Answer {i}']
        for case in build_cases(records):
            refs = case.metadata
            scores = score_case_outputs(case.to_dict(), refs['base_reference_answers'][0],
                                        refs['followup_reference_answers'][0])
            self.assertEqual(scores['followup']['exact_match'], 1.0)
        changed = replace(records[0], semantic_class='meaning_changing')
        case = build_cases([changed], include_relations=['partial_reuse'])[0]
        scores = score_case_outputs(case.to_dict(), 'Answer 0', 'Answer 0')
        self.assertEqual(scores['base']['exact_match'], 1.0)
        self.assertIsNone(scores['followup']['exact_match'])

    def test_ambiguous_legacy_reference_is_not_used(self):
        case = {'workload': 'rag', 'metadata': {'reference_answers': ['Paris']}}
        scores = score_case_outputs(case, 'Paris', 'Paris')
        self.assertIsNone(scores['followup']['exact_match'])

    def test_default_dataset_answer_shape(self):
        from prompt_mutation.data_loader import _convert_row_to_rag_example
        example = _convert_row_to_rag_example({
            'question': 'Where was the game?', 'context': 'The game was at Marlins Park.',
            'answers': {'text': ['Marlins Park'], 'answer_start': [16]},
        }, max_chunks=4)
        self.assertEqual(example.reference_answers, ['Marlins Park'])


class LayoutTests(unittest.TestCase):
    def test_blind_layout_ignores_mutation_label_and_preserves_content(self):
        example = rag_example()
        strategy = get_layout_strategy('stable_first_blind')
        outputs = [strategy.organize_rag(example.render(), label)
                   for label in [None, 'typo', 'chunk_reorder', 'formatting']]
        self.assertEqual(len({out.prompt_text for out in outputs}), 1)
        self.assertTrue(outputs[0].prompt_text.endswith(example.user_query))
        self.assertEqual(outputs[0].prompt_text.count('Zinc is a metal.'), 2)
        self.assertFalse(outputs[0].metadata['uses_mutation_type'])

    def test_canonicalization_removes_reorder_and_formatting_but_keeps_cases(self):
        for mutation in ['chunk_reorder', 'formatting']:
            with self.subTest(mutation=mutation):
                original = records_with_answers(mutation=mutation)
                organized = apply_layout(original, 'canonicalize')
                self.assertTrue(all(row.base_prompt == row.mutated_prompt for row in organized))
                cases = build_cases(organized, max_cases=50)
                self.assertEqual(Counter(case.relation for case in cases), {
                    'exact_reuse': 17, 'partial_reuse': 17, 'unrelated_control': 16,
                })
                self.assertEqual([c.case_id for c in cases],
                                 [c.case_id for c in build_cases(original, max_cases=50)])
                self.assertTrue(all(row.metadata['prompt_organization']['mutation_collapsed']
                                    for row in organized))
                text = organized[0].base_prompt
                self.assertEqual(text.count('Zinc is a metal.'), 2)
                self.assertEqual(get_layout_strategy('canonicalize').organize_rag(text).prompt_text, text)

    def test_canonicalization_keeps_typos_and_meaning_changes(self):
        rows = apply_layout(records_with_answers(mutation='typo'), 'canonicalize')
        self.assertTrue(all(row.base_prompt != row.mutated_prompt for row in rows))
        strategy = get_layout_strategy('canonicalize')
        base = rag_example().render()
        changed = base.replace('France', 'Germany')
        self.assertNotEqual(strategy.organize_rag(base).prompt_text,
                            strategy.organize_rag(changed).prompt_text)

    def test_raw_noop_mutation_still_fails(self):
        record = records_with_answers(1)[0]
        record.mutated_prompt = record.base_prompt
        with self.assertRaisesRegex(ValueError, 'base_prompt == mutated_prompt'):
            build_cases(apply_layout([record], 'canonicalize'))

    def test_scientific_field_order_and_values(self):
        example = ScientificExample(
            'Evolve state T.', 'Heat equation', {'beta': 2.0, 'alpha': 0.1},
            {'nt': 100, 'nx': 64}, {'boundary': 'T=1'}, 'Return JSON.',
        )
        record = AlgorithmicMeaningPreservingMutator(seed=3).mutate_scientific(example, 'field_reorder')
        canonical = apply_layout([record], 'canonicalize')[0]
        self.assertEqual(canonical.base_prompt, canonical.mutated_prompt)
        self.assertIn('- alpha: 0.1', canonical.base_prompt)
        self.assertIn('T=1', canonical.base_prompt)
        blind = get_layout_strategy('stable_first_blind')
        self.assertEqual(blind.organize_scientific(example.render(), 'grid_change').prompt_text,
                         blind.organize_scientific(example.render(), 'parameter_change').prompt_text)

    def test_unparseable_rag_content_is_not_silently_dropped(self):
        for name in ['stable_first_blind', 'canonicalize']:
            with self.assertRaises(ValueError):
                get_layout_strategy(name).organize_rag('An arbitrary prompt without sections')


class StudyPipelineTests(unittest.TestCase):
    def test_four_layout_sweep_through_quality_analysis(self):
        scratch = Path(__file__).resolve().parents[1] / 'tmp'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix='study-test-') as temporary:
            root = Path(temporary)
            records = records_with_answers()
            # One source has no reference. It must reduce coverage, not accuracy.
            for record in records[::2]:
                record.metadata.pop('reference_answers')
            tasks = []
            for layout in ['original', 'stable_first', 'stable_first_blind', 'canonicalize']:
                path = save_records(apply_layout(records, layout), str(root / f'{layout}.jsonl'))
                tasks.append(LayoutTask(layout, str(path)))
            frames = []
            for enabled in [False, True]:
                backend = Mock()
                backend.model_name = 'simulated'
                backend.enable_prefix_caching = enabled
                backend.backend_name.return_value = 'simulated'
                backend.reset_prefix_cache.return_value = True
                backend.token_overlap.return_value = {}
                backend.generate.return_value = GenerationResult(
                    text='Paris' if enabled else 'Lyon', ttft_seconds=0.01,
                    wall_clock_seconds=0.02, prompt_tokens=100, output_tokens=1,
                )
                config = BenchmarkConfig(
                    BackendConfig(model_name='simulated', enable_prefix_caching=enabled),
                    DatasetConfig(layout_tasks=tasks, max_cases=50),
                    OutputConfig(str(root / 'results'), f'{{layout}}_{enabled}'),
                )
                with patch('inference_benchmark.benchmark_prefix_cache.make_backend', return_value=backend):
                    paths = run_benchmark(config)
                for path in paths:
                    row = json.loads(path.read_text().splitlines()[0])
                    self.assertIn('answer_quality', row)
                    frames.append(load_benchmark_jsonl(str(path)))
            merged = merge_cache_on_off(pd.concat(frames, ignore_index=True))
            self.assertEqual(len(merged), 200)
            summary = summarize(merged)
            self.assertEqual(summary['mutation_collapsed_rate_by_layout']['canonicalize'], 1.0)
            for cell in summary['answer_quality']:
                self.assertGreater(cell['reference_coverage'], 0.0)
                self.assertLess(cell['reference_coverage'], 1.0)
                self.assertEqual(cell['exact_match'], float(cell['cache_mode'] == 'on'))
                self.assertEqual(cell['empty_output_rate'], 0.0)


if __name__ == '__main__':
    unittest.main()
