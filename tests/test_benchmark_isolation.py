"""CPU-only regression checks for pilot selection and cache isolation."""

import asyncio
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

from prompt_mutation.prompt_generator import PromptRecord
from inference_benchmark.backend_base import BackendBase, GenerationResult
from inference_benchmark.benchmark_config import (
    BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig,
)
from inference_benchmark.benchmark_prefix_cache import run_benchmark
from inference_benchmark.case_builder import build_cases
from inference_benchmark.inference_runner import InferenceRunner
from inference_benchmark.vllm_backend import VLLMBackend


def mutation_records(count=60):
    return [
        PromptRecord(
            prompt_id=f'prompt-{i}', workload='rag',
            semantic_class='meaning_preserving', generation_class='algorithmic',
            mutation_type='typo', mutation_severity=1.0,
            base_prompt=f'Question {i}: original text',
            mutated_prompt=f'Question {i}: origianl text', metadata={},
        )
        for i in range(count)
    ]


def simulated_backend(cache_enabled=True):
    backend = Mock(spec=BackendBase)
    backend.model_name = 'simulated'
    backend.enable_prefix_caching = cache_enabled
    backend.backend_name.return_value = 'simulated'
    backend.reset_prefix_cache.return_value = True
    backend.token_overlap.return_value = {}
    backend.generate.return_value = GenerationResult(
        text='answer', ttft_seconds=0.01, wall_clock_seconds=0.02,
        prompt_tokens=10, output_tokens=1,
    )
    return backend


class CaseSelectionTests(unittest.TestCase):
    def test_fifty_case_pilot_contains_all_relations(self):
        cases = build_cases(mutation_records(1000), max_cases=50)
        self.assertEqual(Counter(case.relation for case in cases), {
            'exact_reuse': 17, 'partial_reuse': 17, 'unrelated_control': 16,
        })
        self.assertEqual(len({case.case_id for case in cases}), 50)
        for case in cases:
            if case.relation == 'exact_reuse':
                self.assertEqual(case.base_prompt, case.followup_prompt)
            else:
                self.assertNotEqual(case.base_prompt, case.followup_prompt)

    def test_selection_matches_across_layouts_and_repeated_calls(self):
        records = mutation_records()
        alternate_layout = [replace(
            record, base_prompt='Reordered ' + record.base_prompt,
            mutated_prompt='Reordered ' + record.mutated_prompt,
        ) for record in records]
        expected = [case.case_id for case in build_cases(records, max_cases=50)]
        for rows in [records, alternate_layout]:
            self.assertEqual(
                [case.case_id for case in build_cases(rows, max_cases=50)], expected,
            )

    def test_uncapped_order_and_shards_are_unchanged(self):
        records = mutation_records()
        cases = build_cases(records)
        self.assertEqual([case.case_id for case in cases[:60]],
                         [f'prompt-{i}::exact' for i in range(60)])
        self.assertEqual([case.case_id for case in cases[60:120]],
                         [f'prompt-{i}::partial' for i in range(60)])
        self.assertTrue(all(case.relation == 'unrelated_control' for case in cases[120:]))
        split = len(cases) // 2
        self.assertEqual(build_cases(records, num_shards=2, shard_index=0), cases[:split])
        self.assertEqual(build_cases(records, num_shards=2, shard_index=1), cases[split:])
        self.assertEqual(
            {case.case_id for case in build_cases(records, max_cases=1000)},
            {case.case_id for case in cases},
        )

    def test_capped_shards_cover_relations_without_duplicate_cases(self):
        records = mutation_records(1000)
        shards = [build_cases(records, max_cases=50, num_shards=2, shard_index=i)
                  for i in range(2)]
        for cases in shards:
            self.assertEqual(Counter(case.relation for case in cases), {
                'exact_reuse': 17, 'partial_reuse': 17, 'unrelated_control': 16,
            })
        self.assertFalse({case.case_id for case in shards[0]} &
                         {case.case_id for case in shards[1]})

    def test_requested_subset_and_too_small_cap(self):
        records = mutation_records()
        cases = build_cases(records, max_cases=10,
                            include_relations=['partial_reuse', 'unrelated_control'])
        self.assertEqual(Counter(case.relation for case in cases), {
            'partial_reuse': 5, 'unrelated_control': 5,
        })
        with self.assertRaisesRegex(ValueError, 'at least 3'):
            build_cases(records, max_cases=2)


class CacheResetTests(unittest.TestCase):
    def test_sync_and_async_reset_preserve_api_result(self):
        for is_async in [False, True]:
            for result, expected in [(True, True), (False, False), (None, True)]:
                with self.subTest(is_async=is_async, result=result):
                    backend = VLLMBackend('unused', True)
                    self.addCleanup(backend.stop)
                    if is_async:
                        async def reset():
                            return result
                        backend._loop = asyncio.new_event_loop()
                    else:
                        reset = Mock(return_value=result)
                    backend._reset_prefix_cache_fn = reset
                    backend._reset_prefix_cache_is_async = is_async
                    self.assertIs(backend.reset_prefix_cache(), expected)

    def test_unsupported_and_exceptional_resets_report_failure(self):
        backend = VLLMBackend('unused', True)
        self.assertIs(backend.reset_prefix_cache(), False)
        backend._reset_prefix_cache_fn = Mock(side_effect=RuntimeError('engine failure'))
        self.assertIs(backend.reset_prefix_cache(), False)

    def test_failure_after_success_stops_before_the_next_pair(self):
        backend = simulated_backend()
        backend.reset_prefix_cache.side_effect = [True, False]
        runner = InferenceRunner(backend, warmup_iters=0)
        cases = build_cases(mutation_records(), max_cases=3)
        result = runner.run_case(cases[0])
        self.assertIs(result.cache_reset_succeeded, True)
        with self.assertRaisesRegex(RuntimeError, 'Prefix-cache reset failed'):
            runner.run_case(cases[1])
        self.assertEqual(backend.generate.call_count, 2)

    def test_cache_off_and_explicit_no_reset_do_not_require_reset(self):
        case = build_cases(mutation_records(), max_cases=3)[0]
        for cache_enabled, reset_enabled in [(False, True), (True, False)]:
            with self.subTest(cache_enabled=cache_enabled, reset_enabled=reset_enabled):
                backend = simulated_backend(cache_enabled)
                backend.reset_prefix_cache.return_value = False
                runner = InferenceRunner(backend, reset_cache_between_cases=reset_enabled)
                result = runner.run_case(case)
                self.assertIsNone(result.cache_reset_succeeded)
                backend.reset_prefix_cache.assert_not_called()
                self.assertEqual(backend.generate.call_count, 2)


class BenchmarkSweepTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / 'tmp'
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='benchmark-test-', dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tasks = []
        for layout in ['original', 'stable_first']:
            path = self.root / f'{layout}.jsonl'
            rows = [replace(
                record, base_prompt=layout + ': ' + record.base_prompt,
                mutated_prompt=layout + ': ' + record.mutated_prompt,
                metadata={'prompt_organization': {'strategy_name': layout}},
            ) for record in mutation_records()]
            path.write_text(''.join(json.dumps(row.to_dict()) + '\n' for row in rows))
            self.tasks.append(LayoutTask(layout, str(path)))

    def config(self, cache_enabled):
        return BenchmarkConfig(
            backend=BackendConfig(model_name='simulated', enable_prefix_caching=cache_enabled),
            dataset=DatasetConfig(layout_tasks=self.tasks, max_cases=50),
            output=OutputConfig(output_dir=str(self.root / 'results'),
                                run_name_template=f'{{layout}}_cache_{cache_enabled}'),
        )

    def test_two_layout_two_cache_mode_sweep(self):
        selected_case_ids = []
        for cache_enabled in [False, True]:
            backend = simulated_backend(cache_enabled)
            config = self.config(cache_enabled)
            config.backend.gpu_memory_utilization = 0.7
            config.backend.kv_cache_memory_bytes = 2 * 1024**3
            with patch('inference_benchmark.benchmark_prefix_cache.make_backend',
                       return_value=backend):
                paths = run_benchmark(config)
            self.assertEqual(len(paths), 2)
            backend.start.assert_called_once()
            backend.stop.assert_called_once()
            self.assertEqual(backend.generate.call_count, 2 + 2 * 50 * 2)
            self.assertEqual(backend.reset_prefix_cache.call_count,
                             100 if cache_enabled else 0)
            for path in paths:
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                selected_case_ids.append([row['case']['case_id'] for row in rows])
                summary = json.loads(path.with_suffix('.summary.json').read_text())
                self.assertEqual(summary['num_cases_by_relation'], {
                    'exact_reuse': 17, 'partial_reuse': 17, 'unrelated_control': 16,
                })
                self.assertEqual(summary['num_cases'], 50)
                self.assertEqual(summary['backend']['gpu_memory_utilization'], 0.7)
                self.assertEqual(summary['backend']['kv_cache_memory_bytes'], 2 * 1024**3)
                self.assertTrue(all(row['cache_reset_succeeded'] is
                                    (True if cache_enabled else None) for row in rows))
        self.assertTrue(all(ids == selected_case_ids[0] for ids in selected_case_ids))

    def test_failed_reset_stops_backend_without_writing_failed_layout(self):
        backend = simulated_backend()
        backend.reset_prefix_cache.return_value = False
        config = self.config(True)
        with patch('inference_benchmark.benchmark_prefix_cache.make_backend',
                   return_value=backend):
            with self.assertRaisesRegex(RuntimeError, 'Prefix-cache reset failed'):
                run_benchmark(config)
        backend.stop.assert_called_once()
        # Only engine warmup happened; no measured pair was generated.
        self.assertEqual(backend.generate.call_count, 2)
        self.assertEqual(list(Path(config.output.output_dir).iterdir()), [])

    def test_repeats_vary_order_without_changing_selected_pairs(self):
        seen = []
        warmups = []
        for index, (seed, enabled) in enumerate([(7, False), (7, True), (8, False)]):
            config = self.config(enabled)
            config.dataset.order_seed = seed
            config.output.output_dir = str(self.root / f'repeat-{index}')
            backend = simulated_backend(enabled)
            with patch('inference_benchmark.benchmark_prefix_cache.make_backend', return_value=backend):
                paths = run_benchmark(config)
            warmups.append([call.args[0] for call in backend.generate.call_args_list[:2]])
            orders = {}
            for path in paths:
                summary = json.loads(path.with_suffix('.summary.json').read_text())
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                orders[summary['layout_name']] = [row['case']['case_id'] for row in rows]
                provenance = summary['provenance']
                self.assertEqual(provenance['order_seed'], seed)
                self.assertEqual(provenance['case_selection_seed'], 0)
                self.assertEqual(len(provenance['input_sha256']), 2)
                self.assertEqual(summary['dataset']['order_seed'], seed)
            self.assertEqual(orders['original'], orders['stable_first'])
            seen.append(orders)
        self.assertEqual(seen[0], seen[1])
        self.assertNotEqual(seen[0]['original'], seen[2]['original'])
        self.assertEqual(set(seen[0]['original']), set(seen[2]['original']))
        self.assertEqual(warmups[0], warmups[1])
        self.assertEqual(warmups[0], warmups[2])


if __name__ == '__main__':
    unittest.main()
