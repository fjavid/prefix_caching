import asyncio
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_benchmark.backend_base import GenerationResult
from inference_benchmark.benchmark_config import BackendConfig
from inference_benchmark.benchmark_locality import (
    admission_by_request, attach_admission_cache, run_locality_condition,
)
from inference_benchmark.mixed_telemetry import PressureObserver
from prompt_mutation.build_locality_pool import build_pool, load_trace
from test_locality_pool import ChatTokenizer, examples, write_examples
from test_mixed_telemetry import NativePoolStub


class BatchedBackend:
    def __init__(self, config, output_dir, fail_request=None):
        self.enable_prefix_caching = config.enable_prefix_caching
        self.max_new_tokens = config.max_new_tokens
        self.config = config
        self._tokenizer = ChatTokenizer()
        self.output_dir = output_dir
        self.fail_request = fail_request
        self.active = self.peak = self.reset_count = 0
        self.calls = []
        self.request_events = []
        self.scheduler = SimpleNamespace(running=[], waiting=[], get_num_unfinished_requests=lambda: self.active)

    def start(self):
        self._loop = asyncio.new_event_loop()
        self.pressure = PressureObserver(NativePoolStub(), self.output_dir / 'pressure.json',
                                         {'vllm_version': 'cpu-fixture', 'native_method_sha256': {}})

    def stop(self):
        if self.pressure.measuring:
            self.pressure.finalize(self.scheduler)
        self._loop.close()
        self.stopped = True

    def cache_capacity(self):
        block_bytes = self.config.kv_cache_memory_bytes // 5
        return {'allocated_bytes': block_bytes * 5, 'bytes_per_block': block_bytes,
                'num_gpu_blocks': 5, 'reserved_blocks': 1, 'block_size_tokens': 16,
                'max_model_len': 2048, 'kv_dtype': 'torch.bfloat16'}

    def generate_token_ids(self, tokens, request_id):
        assert tokens[0] == 1 and tokens.count(1) == 1
        self.calls.append(('warmup', request_id))

    def reset_prefix_cache(self):
        self.reset_count += 1
        self.calls.append(('reset',))
        self.pressure.reset_boundary(self.scheduler)
        return True

    def run_async(self, coroutine):
        return self._loop.run_until_complete(coroutine)

    async def generate_token_ids_async(self, tokens, request_id):
        index = len(self.request_events)
        self.calls.append(('request', request_id))
        submitted = time.perf_counter()
        self.request_events.append({'id': request_id, 'submitted_at': submitted})
        self.active += 1
        self.peak = max(self.peak, self.active)
        internal = request_id + f'-{index:08x}'
        hits = 48 if self.enable_prefix_caching and index else 0
        output = SimpleNamespace(total_num_scheduled_tokens=len(tokens),
            num_scheduled_tokens={internal: len(tokens)}, scheduled_new_reqs=[
                SimpleNamespace(req_id=internal, num_computed_tokens=hits)])
        self.pressure.scheduled(self.scheduler, output)
        try:
            await asyncio.sleep(0.0001 * (1 + index % 3))
            if request_id == self.fail_request:
                raise RuntimeError('simulated engine failure')
            first = time.perf_counter()
            await asyncio.sleep(0)
            # Resumption may contain the request's own prior computation.
            output.scheduled_new_reqs[0].num_computed_tokens = 128
            self.pressure.scheduled(self.scheduler, output)
            completed = time.perf_counter()
            self.request_events[index]['completed_at'] = completed
            return GenerationResult(text='answer', ttft_seconds=first - submitted,
                wall_clock_seconds=completed - submitted, prompt_tokens=len(tokens), output_tokens=2,
                num_cached_tokens=128 if self.enable_prefix_caching else 0,
                raw={'request_id': request_id, 'submitted_at': submitted,
                     'first_token_at': first, 'completed_at': completed, 'clock': 'time.perf_counter'})
        finally:
            self.active -= 1


def config_for(root, cap, cache_on, gib):
    return BackendConfig(model_name=str(root), enable_prefix_caching=cache_on,
        max_model_len=2048, max_new_tokens=64, kv_cache_memory_bytes=gib * 1024**3,
        max_num_seqs=cap, max_num_batched_tokens=2048, enable_chunked_prefill=True,
        async_scheduling=True, dtype='bfloat16', kv_cache_dtype='auto', reset_cache_between_cases=False)


class LocalityRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        write_examples(cls.root / 'input.jsonl', examples(1024))
        cls.manifest = build_pool(cls.root / 'input.jsonl', cls.root / 'pool', ChatTokenizer(),
            concurrency_caps=(8, 64), reuse_percents=(80,))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_fixture(self, config, output, fail_request=None):
        backend = BatchedBackend(config, output, fail_request)
        with patch('inference_benchmark.benchmark_locality.make_backend', return_value=backend), \
             patch('inference_benchmark.benchmark_locality.capture_run_metadata', return_value={'fixture': True}), \
             patch('inference_benchmark.benchmark_locality.validate_locality_native_contract', return_value={}):
            result = run_locality_condition(self.manifest, 'original', 0, config.max_num_seqs,
                                             80, config, output)
        return backend, result

    def test_complete_batches_preserve_order_single_reset_and_admission_counts(self):
        for cap, cache_on, gib in ((8, True, 2), (64, False, 16)):
            output = self.root / f'run_{cap}_{cache_on}'
            config = config_for(self.root, cap, cache_on, gib)
            backend, path = self.run_fixture(config, output)
            summary = json.loads(path.read_text())
            measured = [json.loads(line) for line in (output / 'requests.locality.jsonl').read_text().splitlines()]
            trace = load_trace(self.manifest, cap, 80)[1]
            self.assertEqual(summary['status'], 'complete')
            self.assertEqual(len(measured), 1024)
            self.assertEqual(backend.reset_count, 1)
            self.assertEqual(backend.calls[:3], [('warmup', 'warmup::0'), ('warmup', 'warmup::1'), ('reset',)])
            self.assertEqual(backend.peak, cap)
            self.assertEqual(summary['peak_client_in_flight'], cap)
            self.assertTrue(backend.stopped)
            self.assertEqual([e['id'] for e in backend.request_events], trace['request_ids'])
            self.assertEqual([e['request_id'] for e in measured], trace['request_ids'])
            self.assertEqual(summary['condition']['kv_budget_bytes'], gib * 1024**3)
            self.assertEqual(sum(e['is_first_batch'] for e in measured), cap)
            for i, batch in enumerate(summary['batches']):
                rows = measured[batch['start_index']:batch['end_index']]
                self.assertEqual(batch['request_ids'], [r['request_id'] for r in rows])
                self.assertEqual(batch['makespan_seconds'], batch['completed_at'] - batch['started_at'])
                self.assertTrue(all(r['batch_index'] == i for r in rows))
                self.assertLessEqual(batch['started_at'], min(r['timing']['submitted_at'] for r in rows))
                self.assertGreaterEqual(batch['completed_at'], max(r['timing']['completed_at'] for r in rows))
                if i:
                    self.assertGreaterEqual(batch['started_at'], summary['batches'][i-1]['completed_at'])
                    self.assertGreaterEqual(min(r['timing']['submitted_at'] for r in rows),
                        max(r['timing']['completed_at'] for r in measured[(i-1)*cap:i*cap]))
            for index, row in enumerate(measured):
                cache = row['cache']
                self.assertEqual(cache['admission_cached_tokens'], 48 if cache_on and index else 0)
                self.assertEqual(cache['final_cached_tokens'], 128 if cache_on else 0)
                self.assertEqual(cache['admission_cached_tokens'],
                                 cache['common_header_cached_tokens'] + cache['additional_prefix_cached_tokens'])
                self.assertEqual(cache['internal_request_id'], row['request_id'] + f'-{index:08x}')
            self.assertTrue(summary['evidence']['cache_reset_succeeded'])
            self.assertGreater(summary['pressure']['flushed_at'], summary['completed_at'])
            if not cache_on:
                self.assertTrue(summary['evidence']['cache_off_zero_hits'])
                self.assertEqual(summary['cache_totals']['admission_cached_tokens'], 0)
            self.assertIn('not first-admission', summary['progress_cache_note'])

    def test_failure_cancels_active_batch_and_leaves_failed_summary(self):
        request_id = load_trace(self.manifest, 8, 80)[1]['request_ids'][0]
        output = self.root / 'failed'
        with self.assertRaisesRegex(RuntimeError, 'simulated engine failure'):
            self.run_fixture(config_for(self.root, 8, True, 2), output, request_id)
        self.assertEqual(json.loads((output / 'summary.json').read_text())['status'], 'failed')

    def test_first_admission_survives_preemption_reset_and_randomized_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            observer = PressureObserver(NativePoolStub(), Path(temporary) / 'pressure.json', {})
            scheduler = SimpleNamespace(running=[], waiting=[], get_num_unfinished_requests=lambda: 0)
            observer.reset_boundary(scheduler)
            for hits in (48, 512):
                observer.scheduled(scheduler, SimpleNamespace(total_num_scheduled_tokens=1,
                    num_scheduled_tokens={'family:base-deadbeef': 1}, scheduled_new_reqs=[
                        SimpleNamespace(req_id='family:base-deadbeef', num_computed_tokens=hits)]))
            observer.finalize(scheduler)
            pressure = json.loads(observer.path.read_text())
            self.assertEqual(admission_by_request(pressure, ['family:base']),
                             {'family:base': ('family:base-deadbeef', 48)})
            row = {'request_id': 'family:base', 'prompt_tokens': 1024, 'result': {'num_cached_tokens': 512}}
            attach_admission_cache([row], pressure, ['family:base'], 35, 16, True)
            self.assertEqual(row['cache']['common_header_cached_tokens'], 32)
            self.assertEqual(row['cache']['additional_prefix_cached_tokens'], 16)
            self.assertEqual(row['cache']['final_cached_tokens'], 512)
            with self.assertRaisesRegex(ValueError, 'cover the complete'):
                admission_by_request(pressure, ['family:base', 'missing'])
            pressure['first_admission_cached_tokens']['family:base-1234abcd'] = 0
            with self.assertRaisesRegex(ValueError, 'one-to-one'):
                admission_by_request(pressure, ['family:base'])
            observer.reset_boundary(scheduler)
            self.assertEqual(observer.first_admission_cached_tokens, {})


if __name__ == '__main__':
    unittest.main()
