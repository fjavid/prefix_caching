import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_benchmark.backend_base import GenerationResult
from inference_benchmark.benchmark_mixed_traffic import KV_BUDGET_BYTES
from inference_benchmark.diagnose_mixed_pressure import prefix_keys, run_diagnostic
from inference_benchmark.mixed_telemetry import PressureObserver
from prompt_mutation.build_mixed_pool import build_pool, file_hash
from test_mixed_pool import CharacterTokenizer, examples, write_examples
from test_mixed_telemetry import NativePoolStub


class DiagnosticBackend:
    def __init__(self, config):
        self._tokenizer = CharacterTokenizer()
        self.pool = NativePoolStub(32)
        self.scheduler = SimpleNamespace(running=[], waiting=[], get_num_unfinished_requests=lambda: 0)
        self.observer = PressureObserver(self.pool, config.mixed_telemetry_path, {'vllm_version': 'stub'})
        self.resets = 0

    def start(self):
        pass

    def stop(self):
        self.observer.finalize(self.scheduler)

    def prompt_token_ids(self, prompt):
        return self._tokenizer.encode(prompt)

    def cache_capacity(self):
        return {'num_gpu_blocks': 32, 'reserved_blocks': 1, 'block_size_tokens': 16,
                'bytes_per_block': KV_BUDGET_BYTES // 32, 'allocated_bytes': KV_BUDGET_BYTES}

    def reset_prefix_cache(self):
        self.resets += 1
        for block in self.pool.blocks:
            block.block_hash = None
        self.pool.cached.clear()
        self.observer.reset_boundary(self.scheduler)
        return True

    def generate_token_ids(self, tokens, request_id):
        start = time.perf_counter()
        keys = prefix_keys(tokens, 16)
        used, hits = [], 0
        missing = False
        for key in keys:
            block = next((b for b in self.pool.blocks if b.block_hash == key), None)
            if block is None:
                missing = True
            if not missing:
                hits += 16
                self.pool.free.remove(block)
                block.ref_cnt += 1
            else:
                block = self.pool.get_new_blocks(1)[0]
            used.append((block, key))
        for block, key in used:
            self.pool.retain(block, key)
        self.observer.scheduled(self.scheduler, SimpleNamespace(
            total_num_scheduled_tokens=len(tokens) - hits, num_scheduled_tokens={request_id: len(tokens) - hits}))
        self.observer.sample(self.scheduler, force=True)
        end = time.perf_counter()
        return GenerationResult(text='answer', ttft_seconds=end - start, wall_clock_seconds=end - start,
                                prompt_tokens=len(tokens), output_tokens=1, num_cached_tokens=hits,
                                raw={'submitted_at': start, 'first_token_at': end, 'completed_at': end})


class MixedDiagnosticTests(unittest.TestCase):
    def test_control_shows_warm_hit_allocation_eviction_revisit_miss_without_changing_pool(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_examples(root / 'examples.jsonl', examples(30))
            manifest = build_pool(root / 'examples.jsonl', root / 'pool', CharacterTokenizer(),
                                  num_bases=30, augmentation_counts=[30], order_seeds=[0])
            before = file_hash(manifest)
            backends = []
            def make(config, **kwargs):
                backend = DiagnosticBackend(config)
                backends.append(backend)
                return backend
            with patch('inference_benchmark.diagnose_mixed_pressure.make_backend', side_effect=make), \
                 patch('inference_benchmark.diagnose_mixed_pressure.capture_run_metadata', return_value={}):
                result = run_diagnostic(manifest, root, root / 'diagnostic')
            summary = json.loads(result.read_text())
            self.assertEqual(summary['status'], 'complete')
            self.assertGreater(summary['warm_cached_tokens'], summary['revisit_cached_tokens'])
            self.assertGreater(summary['pressure']['counters']['allocation_evicted_blocks'], 0)
            self.assertEqual(summary['pressure']['counters']['other_removed_blocks'], 0)
            self.assertEqual(backends[0].resets, 1)
            self.assertEqual(file_hash(manifest), before)
            phases = [json.loads(line)['phase'] for line in
                      (root / 'diagnostic/requests.diagnostic.jsonl').read_text().splitlines()]
            self.assertEqual(phases[:2], ['cold', 'warm_repeat'])
            self.assertEqual(set(phases[2:-1]), {'overflow'})
            self.assertEqual(phases[-1], 'revisit')


if __name__ == '__main__':
    unittest.main()
