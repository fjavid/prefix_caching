import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inference_benchmark.benchmark_config import BackendConfig
from inference_benchmark.benchmark_prefix_cache import make_backend, parse_args


class MemoryControlTests(unittest.TestCase):
    def test_cli_defaults_and_explicit_memory_settings(self):
        argv = ['benchmark', '--model-name', 'simulated', '--layouts', 'original',
                '--mutation-jsonls', 'unused.jsonl', '--run-name-template', '{layout}']
        with patch.object(sys, 'argv', argv):
            default = parse_args().backend
        self.assertEqual(default.gpu_memory_utilization, 0.85)
        self.assertIsNone(default.kv_cache_memory_bytes)
        with patch.object(sys, 'argv', argv + ['--gpu-memory-utilization', '0.7',
                                               '--kv-cache-memory-bytes', '2147483648']):
            explicit = parse_args().backend
        self.assertEqual(explicit.gpu_memory_utilization, 0.7)
        self.assertEqual(explicit.kv_cache_memory_bytes, 2 * 1024**3)

    def test_both_engine_paths_receive_explicit_budget_or_omit_unset_budget(self):
        for use_async in (False, True):
            for budget in (None, 2 * 1024**3):
                with self.subTest(use_async=use_async, budget=budget):
                    vllm = SimpleNamespace(SamplingParams=Mock(), AsyncEngineArgs=Mock(),
                                           AsyncLLMEngine=Mock(), LLM=Mock())
                    backend = make_backend(BackendConfig(
                        model_name='simulated', use_async_ttft=use_async,
                        gpu_memory_utilization=0.7, kv_cache_memory_bytes=budget,
                    ))
                    with patch.dict(sys.modules, {'vllm': vllm}), \
                         patch.object(backend, '_load_chat_tokenizer'), \
                         patch.object(backend, '_discover_reset_prefix_cache'):
                        try:
                            backend.start()
                            constructor = vllm.AsyncEngineArgs if use_async else vllm.LLM
                            kwargs = constructor.call_args.kwargs
                            self.assertNotIn('worker_extension_cls', kwargs)
                            self.assertEqual(kwargs['gpu_memory_utilization'], 0.7)
                            if budget is None:
                                self.assertNotIn('kv_cache_memory_bytes', kwargs)
                            else:
                                self.assertEqual(kwargs['kv_cache_memory_bytes'], budget)
                        finally:
                            backend.stop()

    def test_population_capacity_uses_named_worker_extension_on_both_engine_paths(self):
        for use_async in (False, True):
            vllm = SimpleNamespace(SamplingParams=Mock(), AsyncEngineArgs=Mock(),
                                   AsyncLLMEngine=Mock(), LLM=Mock())
            backend = make_backend(BackendConfig(model_name='simulated', use_async_ttft=use_async),
                                   population_telemetry=True)
            with patch.dict(sys.modules, {'vllm': vllm}), \
                 patch.object(backend, '_load_chat_tokenizer'), \
                 patch.object(backend, '_discover_reset_prefix_cache'):
                try:
                    backend.start()
                    constructor = vllm.AsyncEngineArgs if use_async else vllm.LLM
                    self.assertEqual(constructor.call_args.kwargs['worker_extension_cls'],
                                     'inference_benchmark.vllm_backend.PopulationWorkerExtension')

                    def capacity(method):
                        self.assertEqual(method, 'population_cache_capacity')
                        return [{'num_gpu_blocks': 123}]

                    async def async_capacity(method):
                        return capacity(method)

                    if use_async:
                        backend.async_engine.collective_rpc = async_capacity
                    else:
                        backend.llm.collective_rpc = capacity
                    self.assertEqual(backend.cache_capacity()['num_gpu_blocks'], 123)
                finally:
                    backend.stop()


if __name__ == '__main__':
    unittest.main()
