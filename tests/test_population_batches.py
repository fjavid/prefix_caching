"""Batched population execution and analysis, without GPUs or downloads."""

from dataclasses import asdict, replace
import io
import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from analysis.analyze_cache_population import analyze_population, read_run
from inference_benchmark.benchmark_cache_population import run_population
from inference_benchmark.benchmark_config import BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig
from inference_benchmark.cache_population import prepare_layout, select_batches
from tests.test_cache_population import SimulatedEngine, capacity, records


class TimedEngine(SimulatedEngine):
    def generate_token_ids(self, tokens, request_id=None):
        result = super().generate_token_ids(tokens, request_id)
        if request_id.startswith('query::source-'):
            result.ttft_seconds += int(request_id.split('source-')[1]) * 0.001
        return result


class PopulationBatchTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        (root / 'tmp').mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=root / 'tmp', prefix='population-batches-')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        tasks = []
        for name in ('original', 'alternate'):
            data = records(7)
            if name == 'alternate':
                data = [replace(r, base_prompt='header ' + r.base_prompt,
                                mutated_prompt='header ' + r.mutated_prompt) for r in data]
            path = self.directory / f'{name}.jsonl'
            path.write_text(''.join(json.dumps(asdict(r)) + '\n' for r in data))
            tasks.append(LayoutTask(name, str(path)))
        self.tasks = tasks
        self.selection = self.directory / 'selection.json'

    def config(self, blocks=30, on=True, label='run'):
        return BenchmarkConfig(
            BackendConfig(model_name='simulated', enable_prefix_caching=on, max_new_tokens=4,
                          kv_cache_memory_bytes=blocks * 128, warmup_iters=1),
            DatasetConfig(layout_tasks=self.tasks, order_seed=7),
            OutputConfig(str(self.directory), label + '_{layout}'),
        )

    def test_partition_covers_sources_once_and_keeps_saved_boundaries(self):
        backend = SimulatedEngine(self.config().backend)
        layouts = {'original': prepare_layout(records(7), backend)}
        batches, bounds = select_batches(layouts, capacity(30), 4, batch_all=True)
        flattened = [sid for batch in batches for sid in batch]
        self.assertEqual(len(flattened), 7)
        self.assertEqual(set(flattened), set(layouts['original']))
        self.assertGreater(len(batches), 1)
        self.assertTrue(all(b['original']['required_blocks'] <= 29 for b in bounds))
        again, _ = select_batches(layouts, capacity(300), 4,
                                  selected_batches=batches, batch_all=True)
        self.assertEqual(again, batches)
        capped, _ = select_batches(layouts, capacity(30), 4, max_records=5, batch_all=True)
        self.assertEqual(sum(map(len, capped)), 5)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            select_batches(layouts, capacity(300), 4, selected_batches=batches + batches[:1])
        layouts['original']['oversized'] = {'population': [1] * 128, 'query': [1] * 128}
        with self.assertRaisesRegex(ValueError, 'cannot admit'):
            select_batches(layouts, capacity(30), 4, batch_all=True)

    def test_matched_batched_sweep_reuses_engines_and_weights_requests(self):
        engines, paths = [], []

        def make(config, population_telemetry=False):
            backend = TimedEngine(config)
            engines.append(backend)
            return backend

        with patch('inference_benchmark.benchmark_cache_population.make_backend', side_effect=make), \
             patch('inference_benchmark.benchmark_cache_population.capture_run_metadata', return_value={}), \
             redirect_stdout(io.StringIO()):
            for blocks in (30, 300):
                for on in (True, False):
                    paths.extend(run_population(self.config(blocks, on, f'{blocks}_{on}'),
                                                self.selection, batch_all=True))
            with self.assertRaisesRegex(ValueError, 'batching mode'):
                run_population(self.config(label='wrong_mode'), self.selection)
            with self.assertRaisesRegex(ValueError, 'does not fit'):
                run_population(self.config(blocks=5, label='small'), self.selection, batch_all=True)
        manifest = json.loads(self.selection.read_text())
        batches = manifest['batches']
        self.assertEqual(len(manifest['selected_source_ids']), 7)
        self.assertGreater(len(batches), 1)
        self.assertGreater(len(set(map(len, batches))), 1)  # unequal sizes exercise weighting
        for engine in engines[:4]:
            self.assertEqual(engine.events.count('start'), 1)
            self.assertEqual(engine.events.count('stop'), 1)
            self.assertEqual(engine.events.count('reset'),
                             2 * len(batches) if engine.enable_prefix_caching else 0)
        for path in paths:
            summary, rows = read_run(path)
            self.assertEqual(summary['num_batches'], len(batches))
            self.assertEqual([b['selected_source_ids'] for b in summary['batches']], batches)
            self.assertEqual(len(rows), 14)
            for index, ids in enumerate(batches):
                events = [r for r in rows if r['batch_index'] == index]
                self.assertEqual([r['phase'] for r in events],
                                 ['population'] * len(ids) + ['query'] * len(ids))
                self.assertEqual(events[0]['result']['num_cached_tokens'], 0)
        report = analyze_population(paths)
        self.assertEqual(len(report['conditions']), 4)
        for condition in report['conditions']:
            self.assertEqual(condition['num_source_records'], 7)
            self.assertEqual(condition['cache_on']['query']['requests'], 7)
            self.assertAlmostEqual(condition['cache_on']['query']['ttft_mean_seconds'], 0.013)
        # Do not average batch means: the final smaller batch has the same weight per request.
        _, rows = read_run(paths[0])
        batch_means = [mean(r['result']['ttft_seconds'] for r in rows
                            if r['batch_index'] == i and r['phase'] == 'query')
                       for i in range(len(batches))]
        self.assertNotAlmostEqual(mean(batch_means), 0.013)
        # Aggregate flags alone cannot hide an invalid later batch.
        path = paths[0].with_suffix('.summary.json')
        summary = json.loads(path.read_text())
        summary['batches'][1]['evidence']['cache_reset_succeeded'] = False
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'evidence'):
            analyze_population(paths)

    def test_reset_failure_or_leaked_cache_between_batches_stops_trial(self):
        for defect in ('failed', 'leaked'):
            backend = SimulatedEngine(self.config().backend)
            reset = backend.reset_prefix_cache
            calls = []

            def broken_reset():
                calls.append(1)
                return reset() if len(calls) == 1 else defect != 'failed'

            backend.reset_prefix_cache = broken_reset
            with self.subTest(defect=defect), \
                 patch('inference_benchmark.benchmark_cache_population.make_backend', return_value=backend), \
                 patch('inference_benchmark.benchmark_cache_population.capture_run_metadata', return_value={}), \
                 redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                run_population(self.config(label=defect), self.selection, batch_all=True)
            self.assertEqual(backend.events[-1], 'stop')
            self.assertFalse(list(self.directory.glob(f'{defect}_*.population.summary.json')))

    def test_legacy_single_trial_files_are_still_analyzable(self):
        paths = []
        with patch('inference_benchmark.benchmark_cache_population.make_backend',
                   side_effect=lambda cfg, **kw: SimulatedEngine(cfg)), \
             patch('inference_benchmark.benchmark_cache_population.capture_run_metadata', return_value={}), \
             redirect_stdout(io.StringIO()):
            for on in (True, False):
                paths.extend(run_population(self.config(300, on, f'legacy_{on}'),
                                            self.selection, max_records=2))
        for path in paths:
            summary_path = path.with_suffix('.summary.json')
            summary = json.loads(summary_path.read_text())
            for key in ('batches', 'num_batches', 'batching', 'admission_scope'):
                summary.pop(key)
            summary_path.write_text(json.dumps(summary))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                row.pop('batch_index')
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        report = analyze_population(paths)
        self.assertEqual(report['conditions'][0]['num_batches'], 1)


if __name__ == '__main__':
    unittest.main()
