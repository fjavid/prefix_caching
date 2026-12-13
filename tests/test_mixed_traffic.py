import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inference_benchmark.backend_base import GenerationResult
from inference_benchmark.benchmark_config import BackendConfig
from inference_benchmark.benchmark_mixed_traffic import (
    KV_BUDGET_BYTES, LiveProgress, load_trace, run_mixed_condition,
)
from inference_benchmark.benchmark_prefix_cache import make_backend
from inference_benchmark.vllm_backend import VLLMBackend
from inference_benchmark.mixed_telemetry import PressureObserver
from prompt_mutation.build_mixed_pool import build_pool
from test_mixed_pool import CharacterTokenizer, examples, write_examples


class SimulatedAsyncBackend:
    """A streaming engine fixture with known overlap and lifecycle ordering."""

    def __init__(self, config, fail_request=None):
        self.enable_prefix_caching = config.enable_prefix_caching
        self.max_new_tokens = config.max_new_tokens
        self.max_model_len = config.max_model_len
        self._tokenizer = CharacterTokenizer()
        self._loop = None
        self.calls = []
        self.reset_count = 0
        self.active = 0
        self.peak = 0
        self.stopped = False
        self.fail_request = fail_request
        self.pressure_path = config.mixed_telemetry_path
        self.pool = SimpleNamespace(
            blocks=[SimpleNamespace(is_null=i == 0, ref_cnt=0, block_hash=None) for i in range(1024)],
            num_gpu_blocks=1024, get_new_blocks=lambda n: [], _maybe_evict_cached_block=lambda b: False)
        self.scheduler = SimpleNamespace(running=[], waiting=[], get_num_unfinished_requests=lambda: self.active)

    def start(self):
        self._loop = asyncio.new_event_loop()
        self.pressure = PressureObserver(self.pool, self.pressure_path,
                                         {'vllm_version': 'cpu-fixture', 'native_method_sha256': {}})

    def stop(self):
        if self.pressure.measuring:
            # Model a pending empty async output after the client's final
            # completion. Only engine shutdown publishes the stable artifact.
            self.pressure.scheduled(self.scheduler, SimpleNamespace(
                total_num_scheduled_tokens=0, num_scheduled_tokens={}))
            self.pressure.finalize(self.scheduler)
        self._loop.close()
        self.stopped = True

    def cache_capacity(self):
        return {'allocated_bytes': KV_BUDGET_BYTES, 'bytes_per_block': 2 * 1024**2,
                'num_gpu_blocks': 1024, 'reserved_blocks': 1, 'block_size_tokens': 16,
                'max_model_len': self.max_model_len, 'kv_dtype': 'torch.bfloat16'}

    def prompt_token_ids(self, prompt):
        return self._tokenizer.encode(prompt)

    def generate_token_ids(self, token_ids, request_id):
        self.calls.append(('warmup', request_id, tuple(token_ids)))

    def reset_prefix_cache(self):
        self.reset_count += 1
        self.calls.append(('reset',))
        self.pressure.reset_boundary(self.scheduler)
        return True

    def run_async(self, coroutine):
        return self._loop.run_until_complete(coroutine)

    async def generate_token_ids_async(self, token_ids, request_id):
        self.calls.append(('request', request_id, tuple(token_ids)))
        self.active += 1
        self.peak = max(self.peak, self.active)
        submitted = time.perf_counter()
        try:
            await asyncio.sleep(0.002)
            if self.fail_request == request_id:
                raise RuntimeError('simulated engine request failure')
            first = time.perf_counter()
            await asyncio.sleep(0.002)
            completed = time.perf_counter()
            self.pressure.scheduled(self.scheduler, SimpleNamespace(
                total_num_scheduled_tokens=len(token_ids), num_scheduled_tokens={request_id: len(token_ids)}))
            self.pressure.sample(self.scheduler, force=True)
            return GenerationResult(
                text='answer', ttft_seconds=first - submitted,
                wall_clock_seconds=completed - submitted,
                prompt_tokens=len(token_ids), output_tokens=2,
                # Alternating zero and nonzero hits is legal even after many
                # requests: this protocol does not assume cache retention.
                num_cached_tokens=16 if self.enable_prefix_caching and request_id.endswith(':base') else 0,
                raw={'submitted_at': submitted, 'first_token_at': first,
                     'completed_at': completed, 'clock': 'time.perf_counter'},
            )
        finally:
            self.active -= 1


def config_for(root, concurrency=4, cache_on=True):
    return BackendConfig(model_name=str(root), enable_prefix_caching=cache_on,
                         max_model_len=2048, max_new_tokens=64,
                         kv_cache_memory_bytes=KV_BUDGET_BYTES, max_num_seqs=concurrency,
                         max_num_batched_tokens=2048, enable_chunked_prefill=True,
                         async_scheduling=True, dtype='bfloat16', kv_cache_dtype='auto',
                         reset_cache_between_cases=False)


class MixedRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_examples(self.root / 'input.jsonl', examples(12))
        self.manifest = build_pool(self.root / 'input.jsonl', self.root / 'pools',
                                   CharacterTokenizer(), num_bases=12,
                                   augmentation_counts=[3, 6, 9, 12], order_seeds=[0, 1])

    def test_64_real_in_flight_requests_and_progress_during_no_completions(self):
        write_examples(self.root / 'large.jsonl', examples(48))
        manifest = build_pool(self.root / 'large.jsonl', self.root / 'large_pool',
                              CharacterTokenizer(), num_bases=48,
                              augmentation_counts=[24, 48], order_seeds=[0])
        config = config_for(self.root, 64)
        backend = SimulatedAsyncBackend(config)
        output = self.root / 'concurrency64'
        backend.pressure_path = str(output / 'pressure.json')
        original_generate = backend.generate_token_ids_async
        async def delayed_generate(tokens, request_id):
            await asyncio.sleep(0.03)
            return await original_generate(tokens, request_id)
        backend.generate_token_ids_async = delayed_generate
        publications = []
        original_publish = LiveProgress.publish
        def record_publish(progress, now, status='running'):
            original_publish(progress, now, status)
            publications.append(json.loads(progress.path.read_text()))
        with patch('inference_benchmark.benchmark_mixed_traffic.make_backend', return_value=backend), \
             patch('inference_benchmark.benchmark_mixed_traffic.capture_run_metadata', return_value={}), \
             patch('inference_benchmark.benchmark_mixed_traffic.PROGRESS_INTERVAL_SECONDS', 0.005), \
             patch.object(LiveProgress, 'publish', record_publish):
            path = run_mixed_condition(manifest, 72, 'original', 0, 64, config, output)
        summary = json.loads(path.read_text())
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(summary['peak_client_in_flight'], 64)
        self.assertEqual(backend.peak, 64)
        self.assertGreater(len([p for p in publications if p['completed_requests'] == 0]), 1)
        self.assertEqual(publications[-1]['completed_requests'], 72)
        self.assertEqual(publications[-1]['output_tokens'], 144)
        self.assertTrue(publications[-1]['partial'])

    def test_progress_windows_preserve_preemption_growth_with_no_completions(self):
        progress = LiveProgress(self.root / 'progress.json', {'concurrency': 64}, 'hash', 72, 100)
        live_path = self.root / 'pressure.live.json'
        for elapsed, preemptions in ((0, 0), (60, 4), (120, 9), (180, 15)):
            live_path.write_text(json.dumps({'updated_at': 100 + elapsed,
                                            'counters': {'preemptions': preemptions}}))
            progress.publish(100 + elapsed)
        data = json.loads(progress.path.read_text())
        self.assertEqual([w['preemptions_delta'] for w in data['windows']], [4, 5, 6])
        self.assertEqual(data['preemptions_since_last_completion'], 15)
        self.assertIsNone(data['last_completed_elapsed_seconds'])
        self.assertTrue(all(w['requests_per_second'] == 0 for w in data['windows']))

    def test_end_to_end_overlap_order_reset_and_streaming_clocks(self):
        for concurrency, cache_on in [(1, True), (4, True), (4, False)]:
            config = config_for(self.root, concurrency, cache_on)
            backend = SimulatedAsyncBackend(config)
            output = self.root / f'condition_{concurrency}_{cache_on}'
            backend.pressure_path = str(output / 'pressure.json')
            with patch('inference_benchmark.benchmark_mixed_traffic.make_backend', return_value=backend), \
                 patch('inference_benchmark.benchmark_mixed_traffic.capture_run_metadata', return_value={'fixture': True}):
                result = run_mixed_condition(self.manifest, 24, 'original', 0, concurrency, config, output)
            summary = json.loads(result.read_text())
            measured = [json.loads(line) for line in (output / 'requests.mixed.jsonl').read_text().splitlines()]
            self.assertEqual(summary['status'], 'complete')
            self.assertTrue(backend.stopped)
            self.assertEqual(backend.active, 0)
            self.assertEqual(backend.reset_count, 1)
            self.assertEqual([call[0] for call in backend.calls[:3]], ['warmup', 'warmup', 'reset'])
            self.assertEqual(backend.peak, concurrency)
            self.assertEqual(summary['peak_client_in_flight'], concurrency)
            self.assertEqual(len(measured), 24)
            frozen = load_trace(self.manifest, 24, 'original', 0)[-1]
            self.assertEqual([call[1] for call in backend.calls[3:]], [r['request_id'] for r in frozen])
            self.assertEqual([call[2] for call in backend.calls[3:]],
                             [tuple(r['layouts']['original']['prompt_token_ids']) for r in frozen])
            by_event = sorted(measured, key=lambda row: row['event_index'])
            self.assertEqual([r['request_id'] for r in by_event], summary['request_ids'])
            self.assertEqual(summary['makespan_seconds'], summary['completed_at'] - summary['started_at'])
            for row in measured:
                timing = row['timing']
                self.assertAlmostEqual(row['result']['ttft_seconds'], timing['first_token_at'] - timing['submitted_at'])
                self.assertAlmostEqual(row['result']['wall_clock_seconds'], timing['completed_at'] - timing['submitted_at'])
                self.assertGreaterEqual(row['offline_pool_wait_seconds'], 0)
            # Concurrent request times overlap; summing them is not makespan.
            if concurrency > 1:
                self.assertGreater(sum(r['result']['wall_clock_seconds'] for r in measured),
                                   2 * summary['makespan_seconds'])
            self.assertEqual(summary['evidence']['eviction_events'], 0)
            self.assertEqual(summary['pressure']['counters']['scheduler_steps'], 25)
            self.assertGreater(summary['pressure']['flushed_at'], summary['completed_at'])
            if not cache_on:
                self.assertTrue(summary['evidence']['cache_off_zero_hits'])
                self.assertTrue(all(r['result']['num_cached_tokens'] == 0 for r in measured))

    def test_failure_leaves_failed_summary_and_cancels_other_requests(self):
        rows = load_trace(self.manifest, 24, 'original', 0)[-1]
        config = config_for(self.root)
        backend = SimulatedAsyncBackend(config, fail_request=rows[0]['request_id'])
        output = self.root / 'failed'
        backend.pressure_path = str(output / 'pressure.json')
        with patch('inference_benchmark.benchmark_mixed_traffic.make_backend', return_value=backend), \
             patch('inference_benchmark.benchmark_mixed_traffic.capture_run_metadata', return_value={}):
            with self.assertRaisesRegex(RuntimeError, 'simulated engine'):
                run_mixed_condition(self.manifest, 24, 'original', 0, 4, config, output)
        self.assertTrue(backend.stopped)
        self.assertEqual(backend.active, 0)
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'failed')
        self.assertIn('simulated engine', summary['error'])

    def test_hash_checks_and_tokenizer_mismatch_stop_before_measured_requests(self):
        config = config_for(self.root)
        backend = SimulatedAsyncBackend(config)
        backend.pressure_path = str(self.root / 'mismatch/pressure.json')
        backend._tokenizer.chat_template = 'different template'
        with patch('inference_benchmark.benchmark_mixed_traffic.make_backend', return_value=backend), \
             patch('inference_benchmark.benchmark_mixed_traffic.capture_run_metadata', return_value={}):
            with self.assertRaisesRegex(ValueError, 'Running tokenizer differs'):
                run_mixed_condition(self.manifest, 24, 'original', 0, 4, config, self.root / 'mismatch')
        self.assertEqual(backend.calls, [])
        self.assertTrue(backend.stopped)
        requests_path = self.manifest.parent / 'requests.jsonl'
        requests_path.write_text(requests_path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'file hash differs'):
            load_trace(self.manifest, 24, 'original', 0)


class AsyncBackendTests(unittest.TestCase):
    def test_observer_preserves_scheduler_choice_and_restores_path_environment(self):
        for async_scheduling in (False, True):
            vllm = SimpleNamespace(SamplingParams=Mock(), AsyncEngineArgs=Mock(), AsyncLLMEngine=Mock())
            backend = VLLMBackend('unused', True, async_scheduling=async_scheduling,
                                  mixed_telemetry_path='/new/pressure.json')
            def create(args):
                self.assertEqual(os.environ['PREFIX_STUDY_TELEMETRY_PATH'], '/new/pressure.json')
                return Mock()
            vllm.AsyncLLMEngine.from_engine_args.side_effect = create
            with patch.dict(sys.modules, {'vllm': vllm}), \
                 patch.dict(os.environ, {'PREFIX_STUDY_TELEMETRY_PATH': 'previous'}), \
                 patch('inference_benchmark.mixed_telemetry.validate_native_contract'), \
                 patch('dataclasses.fields', return_value=[SimpleNamespace(name='scheduler_cls')]), \
                 patch.object(backend, '_load_chat_tokenizer'), \
                 patch.object(backend, '_discover_reset_prefix_cache'):
                backend.start()
                self.assertEqual(os.environ['PREFIX_STUDY_TELEMETRY_PATH'], 'previous')
                kwargs = vllm.AsyncEngineArgs.call_args.kwargs
                expected = 'ObservedAsyncScheduler' if async_scheduling else 'ObservedScheduler'
                self.assertEqual(kwargs['scheduler_cls'], 'inference_benchmark.mixed_scheduler.' + expected)
                self.assertNotIn('additional_config', kwargs)
                self.assertEqual(kwargs['cpu_offload_gb'], 0)
                self.assertIsNone(kwargs['kv_offloading_size'])
                engine = backend.async_engine
                backend.stop()
                engine.shutdown.assert_called_once_with(timeout=60)

    def test_scheduler_controls_pass_to_vllm_and_legacy_defaults_stay_unset(self):
        options = {'max_num_seqs': 4, 'max_num_batched_tokens': 2048,
                   'enable_chunked_prefill': True, 'async_scheduling': True,
                   'dtype': 'bfloat16', 'kv_cache_dtype': 'auto'}
        for use_async in (False, True):
            for explicit in (False, True):
                vllm = SimpleNamespace(SamplingParams=Mock(), AsyncEngineArgs=Mock(),
                                       AsyncLLMEngine=Mock(), LLM=Mock())
                config = BackendConfig(model_name='unused', use_async_ttft=use_async,
                                       **(options if explicit else {}))
                backend = make_backend(config)
                with patch.dict(sys.modules, {'vllm': vllm}), \
                     patch.object(backend, '_load_chat_tokenizer'), \
                     patch.object(backend, '_discover_reset_prefix_cache'):
                    try:
                        backend.start()
                        constructor = vllm.AsyncEngineArgs if use_async else vllm.LLM
                        kwargs = constructor.call_args.kwargs
                        for key, value in options.items():
                            if explicit:
                                self.assertEqual(kwargs[key], value)
                            else:
                                self.assertNotIn(key, kwargs)
                    finally:
                        backend.stop()

    def test_real_stream_wrapper_and_shutdown_before_loop_close(self):
        events = []
        backend = VLLMBackend('unused', True)
        backend._loop = asyncio.new_event_loop()
        loop = backend._loop
        backend._started = True
        backend.sampling_params = object()

        class StreamEngine:
            async def generate(self, prompt, sampling_params, request_id):
                self.assert_tokens = prompt['prompt_token_ids']
                await asyncio.sleep(0)
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7], text='a')],
                                      prompt_token_ids=prompt['prompt_token_ids'], num_cached_tokens=0)
                await asyncio.sleep(0)
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7, 8], text='ab')],
                                      prompt_token_ids=prompt['prompt_token_ids'], num_cached_tokens=0)

            def shutdown(self):
                events.append(('shutdown', loop.is_closed()))

        backend.async_engine = StreamEngine()
        result = backend.run_async(backend.generate_token_ids_async([1, 2, 3], 'known-id'))
        self.assertEqual(result.output_tokens, 2)
        self.assertEqual(result.prompt_tokens, 3)
        self.assertEqual(result.raw['request_id'], 'known-id')
        self.assertEqual(result.ttft_seconds, result.raw['first_token_at'] - result.raw['submitted_at'])
        self.assertEqual(result.wall_clock_seconds, result.raw['completed_at'] - result.raw['submitted_at'])
        backend.stop()
        self.assertEqual(events, [('shutdown', False)])
        self.assertTrue(loop.is_closed())


if __name__ == '__main__':
    unittest.main()
