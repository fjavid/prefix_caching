"""CPU simulations; these do not validate a real vLLM allocation or GPU timing."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis.analyze_cache_population import analyze_population
from inference_benchmark.backend_base import GenerationResult
from inference_benchmark.benchmark_cache_population import run_population
from inference_benchmark.benchmark_config import (BackendConfig, BenchmarkConfig, DatasetConfig,
                                                 LayoutTask, OutputConfig)
from inference_benchmark.cache_population import (PrefixBlocks, admission_costs, make_trace,
                                                 prepare_layout, run_trial, select_sources)
from inference_benchmark.vllm_backend import VLLMBackend, read_worker_cache_capacity
from prompt_mutation.prompt_generator import PromptRecord


def capacity(blocks=100):
    return {'num_gpu_blocks': blocks, 'reserved_blocks': 1, 'block_size_tokens': 4,
            'bytes_per_block': 128, 'allocated_bytes': blocks * 128,
            'max_model_len': 256, 'kv_dtype': 'float16', 'num_layers': 2,
            'source': 'simulated'}


class SimulatedEngine:
    def __init__(self, config):
        self.enable_prefix_caching = config.enable_prefix_caching
        self.max_new_tokens = config.max_new_tokens
        self.blocks = config.kv_cache_memory_bytes // 128
        self.cache = set()
        self.events = []

    def start(self):
        self.events.append('start')

    def stop(self):
        self.events.append('stop')

    def cache_capacity(self):
        return capacity(self.blocks)

    def prompt_token_ids(self, prompt):
        return list(prompt.encode())

    def reset_prefix_cache(self):
        self.cache.clear()
        self.events.append('reset')
        return True

    def generate_token_ids(self, tokens, request_id=None):
        self.events.append(request_id)
        hit = 0
        if self.enable_prefix_caching:
            for end in range(4, len(tokens), 4):
                if tuple(tokens[:end]) in self.cache:
                    hit = end
            for end in range(4, len(tokens) + 1, 4):
                self.cache.add(tuple(tokens[:end]))
        return GenerationResult('Paris', 0.01 if hit else 0.02, 0.03, len(tokens), 1,
                                num_cached_tokens=hit)


def records(count=8):
    return [PromptRecord(prompt_id=f'source-{i}', workload='rag',
                         semantic_class='meaning_preserving' if i % 2 == 0 else 'meaning_changing',
                         generation_class='algorithmic', mutation_type='typo', mutation_severity=1,
                         base_prompt=f'shared context {i} ending', mutated_prompt=f'shared context {i} edning',
                         metadata={'reference_answers': ['Paris']}) for i in range(count)]


class AdmissionTests(unittest.TestCase):
    def test_known_block_cost_rounding_and_full_trial_generation(self):
        # B=4: 3 unique prompt blocks (shared first block, distinct second),
        # plus ceil((1+4)/4)+1 = 3 private blocks for EACH request: total 9.
        layouts = {'original': {'a': {'population': list(range(9)),
                                      'query': [0, 1, 2, 3, 10, 11, 12, 13, 14]}}}
        selected, bounds = select_sources(layouts, capacity(10), 4)
        self.assertEqual(selected, ['a'])
        self.assertEqual(bounds['original']['required_blocks'], 9)
        self.assertEqual(bounds['original']['unique_prompt_blocks'], 3)
        with self.assertRaisesRegex(ValueError, 'cannot admit'):
            select_sources(layouts, capacity(9), 4)
        # A bases-only budget would fit, but longer generation invalidates it.
        with self.assertRaisesRegex(ValueError, 'cannot admit'):
            select_sources(layouts, capacity(10), 8)

    def test_prefix_identity_includes_ancestors_and_recompute_last_block(self):
        blocks = PrefixBlocks(4)
        a = blocks.add([1] * 4 + [9] * 4)
        b = blocks.add([2] * 4 + [9] * 4)
        self.assertNotEqual(a[1], b[1])
        self.assertEqual(len(blocks.nodes), 4)
        self.assertEqual(blocks.cached_tokens([1] * 4 + [9] * 4), 4)
        self.assertEqual(blocks.cached_tokens([1] * 4 + [9] * 4 + [0]), 8)

    def test_common_selection_uses_every_layout_and_preserves_larger_budget(self):
        backend = SimulatedEngine(BackendConfig(kv_cache_memory_bytes=100 * 128, max_new_tokens=4))
        original = prepare_layout(records(), backend)
        longer = prepare_layout([replace(r, base_prompt=r.base_prompt * 3,
                                          mutated_prompt=r.mutated_prompt * 3) for r in records()], backend)
        layouts = {'original': original, 'longer': longer}
        selected, bounds = select_sources(layouts, capacity(75), 4)
        self.assertLess(len(selected), 8)
        self.assertTrue(all(b['required_blocks'] <= 74 for b in bounds.values()))
        again, _ = select_sources(layouts, capacity(300), 4, selected_ids=selected)
        self.assertEqual(selected, again)
        with self.assertRaisesRegex(ValueError, 'does not fit'):
            select_sources(layouts, capacity(5), 4, selected_ids=selected)

    def test_context_limit_includes_generation(self):
        with self.assertRaisesRegex(ValueError, 'context limit'):
            admission_costs({'x': {'a': {'population': [1] * 10, 'query': [1] * 20}}}, 4, 4, 23)


class TrialTests(unittest.TestCase):
    def test_two_phases_one_reset_cross_source_hits_and_missing_qa(self):
        backend = SimulatedEngine(BackendConfig(kv_cache_memory_bytes=12800, max_new_tokens=4))
        inputs = prepare_layout(records(2), backend)
        rows, evidence = run_trial(backend, make_trace(inputs, list(inputs), 0), 4)
        self.assertEqual([r['phase'] for r in rows], ['population'] * 2 + ['query'] * 2)
        self.assertEqual(backend.events.count('reset'), 1)
        self.assertGreater(rows[1]['result']['num_cached_tokens'], 0)  # another source, still reusable
        self.assertGreater(rows[2]['guaranteed_cached_tokens'], 0)
        self.assertTrue(evidence['retention_checks_passed'])
        unscored = [r for r in rows if r['phase'] == 'query' and r['semantic_class'] == 'meaning_changing']
        self.assertIsNone(unscored[0]['answer_quality']['exact_match'])

    def test_missing_reuse_failed_reset_and_eviction_fail_closed(self):
        for defect in ('reset', 'unknown', 'evicted', 'off_hits'):
            backend = SimulatedEngine(BackendConfig(kv_cache_memory_bytes=12800, max_new_tokens=4,
                                                    enable_prefix_caching=defect != 'off_hits'))
            inputs = prepare_layout(records(2), backend)
            if defect == 'reset':
                backend.reset_prefix_cache = lambda: False
            else:
                original = backend.generate_token_ids

                def broken(tokens, request_id, defect=defect):
                    result = original(tokens, request_id)
                    result.num_cached_tokens = None if defect == 'unknown' else (1 if defect == 'off_hits' else 0)
                    return result

                backend.generate_token_ids = broken
            with self.subTest(defect=defect), self.assertRaises(RuntimeError):
                run_trial(backend, make_trace(inputs, list(inputs), 0), 4)


class PopulationSweepTests(unittest.TestCase):
    def test_alliance_sweep_script_forwards_budgets_and_common_selection(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root / 'tmp') as directory:
            directory = Path(directory)
            binaries = directory / 'bin'
            binaries.mkdir()
            module = binaries / 'module'
            module.write_text('#!/bin/bash\nexit 0\n')
            module.chmod(0o755)
            activate = directory / 'project/.venv/bin/activate'
            activate.parent.mkdir(parents=True)
            # This shell function records argv only. No GPU, sbatch or Python job runs.
            activate.write_text('python() { printf "%s\\n" "$@" >> "$PYTHON_LOG"; }\n')
            layouts = directory / 'scratch/Llama-3.1-8B-Instruct/prompt_organization'
            layouts.mkdir(parents=True)
            for layout in ('original', 'canonicalize'):
                (layouts / f'rag_typo_{layout}.jsonl').touch()
            log = directory / 'arguments'
            env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'],
                       PIPELINE_DIR=str(root), PROJECT_ROOT=str(directory / 'project'),
                       SCRATCH_ROOT=str(directory / 'scratch'), SCRATCH=str(directory),
                       MODEL_TAG='Llama-3.1-8B-Instruct', RUN_ID='population',
                       STRATEGIES='original canonicalize', WORKLOAD='rag', MUTATION_TYPE='typo',
                       CACHE_MODES='on off', ORDER_SEED='3', PYTHON_LOG=str(log),
                       POPULATION_KV_BUDGETS='2147483648 4294967296',
                       POPULATION_MAX_RECORDS='7', POPULATION_MAX_NEW_TOKENS='32',
                       POPULATION_BATCH_ALL='1',
                       POPULATION_DIR=str(directory / 'results'),
                       POPULATION_SELECTION_FILE=str(directory / 'selection.json'),
                       GPU_MEMORY_UTILIZATION='0.75', SLURM_JOB_ID='12345',
                       SLURM_CLUSTER_NAME='narval', SKIP_ANALYSIS='0')
            subprocess.run(['bash', str(root / 'submit_cache_population.sh')], env=env,
                           check=True, capture_output=True, text=True)
            arguments = log.read_text()
            self.assertEqual(arguments.count('inference_benchmark.benchmark_cache_population\n'), 4)
            self.assertEqual(arguments.count('--kv-cache-memory-bytes\n2147483648\n'), 2)
            self.assertEqual(arguments.count('--kv-cache-memory-bytes\n4294967296\n'), 2)
            self.assertEqual(arguments.count('--max-records\n7\n'), 4)
            self.assertEqual(arguments.count('--batch-all\n'), 4)
            self.assertEqual(arguments.count('--max-new-tokens\n32\n'), 4)
            self.assertEqual(arguments.count('--order-seed\n3\n'), 4)
            self.assertEqual(arguments.count('--gpu-memory-utilization\n0.75\n'), 4)
            self.assertEqual(arguments.count('--require-selection\n'), 3)
            self.assertEqual(arguments.count(str(directory / 'selection.json')), 4)
            self.assertEqual(arguments.count('analysis.analyze_cache_population'), 1)
            log.write_text('')
            env.update(POPULATION_KV_BUDGETS='auto', POPULATION_MAX_RECORDS='', POPULATION_BATCH_ALL='0')
            subprocess.run(['bash', str(root / 'submit_cache_population.sh')], env=env,
                           check=True, capture_output=True, text=True)
            self.assertNotIn('--kv-cache-memory-bytes', log.read_text())
            self.assertNotIn('--max-records', log.read_text())
            self.assertNotIn('--batch-all', log.read_text())

    def test_simulated_sweep_through_analysis_and_unmatched_rejection(self):
        root = Path(__file__).resolve().parents[1]
        (root / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root / 'tmp') as directory:
            directory = Path(directory)
            tasks = []
            for name in ('original', 'alternate'):
                data = records()
                if name == 'alternate':
                    data = [replace(r, base_prompt='header ' + r.base_prompt,
                                    mutated_prompt='header ' + r.mutated_prompt) for r in data]
                path = directory / f'{name}.jsonl'
                path.write_text(''.join(json.dumps(asdict(r)) + '\n' for r in data))
                tasks.append(LayoutTask(name, str(path)))
            engines, paths = [], []

            def make(config, population_telemetry=False):
                self.assertTrue(population_telemetry)
                backend = SimulatedEngine(config)
                engines.append(backend)
                return backend

            selection = directory / 'selection.json'
            with patch('inference_benchmark.benchmark_cache_population.make_backend', side_effect=make), \
                 patch('inference_benchmark.benchmark_cache_population.capture_run_metadata', return_value={}):
                for budget in (75 * 128, 150 * 128):
                    for on in (True, False):
                        config = BenchmarkConfig(
                            BackendConfig(model_name='simulated', enable_prefix_caching=on,
                                          max_new_tokens=4, kv_cache_memory_bytes=budget, warmup_iters=1),
                            DatasetConfig(layout_tasks=tasks, order_seed=7),
                            OutputConfig(str(directory), f'budget{budget}_cache{on}_{{layout}}'),
                        )
                        paths.extend(run_population(config, selection, max_records=5))
                # Larger budgets must verify the saved set, not expand it.
                selected = json.loads(selection.read_text())['selected_source_ids']
                self.assertEqual(len(selected), 5)
                config.backend.kv_cache_memory_bytes = 128 * 5
                config.output.run_name_template = 'too_small_{layout}'
                with self.assertRaisesRegex(ValueError, 'does not fit'):
                    run_population(config, selection)
            for backend in engines[:4]:
                self.assertEqual(backend.events.count('reset'), 2 if backend.enable_prefix_caching else 0)
                self.assertEqual(backend.events[1], 'warmup::0')
                self.assertEqual(backend.events[-1], 'stop')
            report = analyze_population(paths)
            self.assertEqual(len(report['conditions']), 4)
            for cell in report['conditions']:
                self.assertEqual(cell['cache_on']['population']['requests'], 5)
                self.assertGreater(cell['cache_on']['query']['hit_token_fraction'], 0)
                self.assertEqual(cell['cache_off']['query']['hit_token_fraction'], 0)
                self.assertGreater(cell['paired_query_ttft_saving_mean_seconds'], 0)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                analyze_population(paths + paths[:1])
            with self.assertRaisesRegex(ValueError, 'Missing cache-on/off'):
                analyze_population(paths[:1])
            summary_path = paths[0].with_suffix('.summary.json')
            summary = json.loads(summary_path.read_text())
            summary['evidence']['retention_checks_passed'] = False
            summary_path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'evidence'):
                analyze_population(paths)


class VLLMTelemetryTests(unittest.TestCase):
    def test_worker_pool_uses_resolved_geometry_and_rejects_hybrid(self):
        class FullAttentionSpec:
            block_size = 16
            dtype = 'bfloat16'
            page_size_bytes = 16 * 2 * 8 * 128 * 2
            sliding_window = None
            attention_chunk_size = None

        class UniformTypeKVCacheSpecs:
            pass

        spec = FullAttentionSpec()
        group = SimpleNamespace(kv_cache_spec=spec, layer_names=list(range(32)))
        pool = SimpleNamespace(num_blocks=1024, kv_cache_groups=[group],
                               kv_cache_tensors=[SimpleNamespace(size=2 * 1024**3)])
        config = SimpleNamespace(parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
                                 speculative_config=None, kv_transfer_config=None,
                                 model_config=SimpleNamespace(max_model_len=2048))
        worker = SimpleNamespace(vllm_config=config, model_runner=SimpleNamespace(kv_cache_config=pool))
        module = SimpleNamespace(FullAttentionSpec=FullAttentionSpec,
                                  UniformTypeKVCacheSpecs=UniformTypeKVCacheSpecs)
        with patch.dict('sys.modules', {'vllm.v1.kv_cache_interface': module}):
            actual = read_worker_cache_capacity(worker)
            self.assertEqual(actual['bytes_per_block'], 16 * 128 * 1024)
            self.assertEqual(actual['num_gpu_blocks'], 1024)
            self.assertEqual(actual['allocated_bytes'], 2 * 1024**3)
            spec.sliding_window = 1024
            with self.assertRaisesRegex(RuntimeError, 'full-attention'):
                read_worker_cache_capacity(worker)

    def test_generation_propagates_observed_hits_and_unknown(self):
        for count in (16, None):
            output = SimpleNamespace(prompt_token_ids=[1] * 20,
                                     outputs=[SimpleNamespace(text='Paris', token_ids=[2])],
                                     num_cached_tokens=count)

            async def generate(**kwargs):
                yield output

            backend = VLLMBackend('simulated', True)
            backend.async_engine = SimpleNamespace(generate=generate)
            backend.llm = SimpleNamespace(generate=lambda *args: [output])
            import asyncio
            result = asyncio.run(backend._run_one_request({'prompt_token_ids': [1] * 20}, 'test'))
            self.assertEqual(result.num_cached_tokens, count)
            result = backend._generate_offline({'prompt_token_ids': [1] * 20}, 'test')
            self.assertEqual(result.num_cached_tokens, count)


if __name__ == '__main__':
    unittest.main()
