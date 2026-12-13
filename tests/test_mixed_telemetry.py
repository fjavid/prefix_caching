import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_benchmark.mixed_telemetry import PressureObserver, block_occupancy, read_pressure, source_fingerprint, validate_native_contract


class NativePoolStub:
    """The v0.20 free-list/hash-removal semantics used by our observational hooks."""

    def __init__(self, count=5):
        self.num_gpu_blocks = count
        self.blocks = [SimpleNamespace(block_id=i, is_null=i == 0, ref_cnt=0, block_hash=None)
                       for i in range(count)]
        self.free = self.blocks[1:]
        self.cached = {}

    def get_new_blocks(self, num_blocks):
        result, self.free = self.free[:num_blocks], self.free[num_blocks:]
        for block in result:
            self._maybe_evict_cached_block(block)
            assert block.ref_cnt == 0
            block.ref_cnt += 1
        return result

    def _maybe_evict_cached_block(self, block):
        if block.block_hash is None or self.cached.pop((block.block_hash, block.block_id), None) is None:
            return False
        block.block_hash = None
        return True

    def retain(self, block, key):
        block.block_hash = key
        self.cached[(key, block.block_id)] = block
        block.ref_cnt = 0
        self.free.append(block)


class MixedTelemetryTests(unittest.TestCase):
    def test_live_full_pool_and_preemptions_are_rate_limited_and_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            pool = NativePoolStub()
            for block in pool.get_new_blocks(4):
                pool.retain(block, str(block.block_id))
            scheduler = SimpleNamespace(running=[], waiting=[], get_num_unfinished_requests=lambda: 0)
            observer = PressureObserver(pool, Path(temporary) / 'pressure.json', {})
            with patch('inference_benchmark.mixed_telemetry.time.perf_counter', return_value=100.0):
                observer.reset_boundary(scheduler)
            first = observer.live_path.read_text()
            self.assertEqual(json.loads(first)['last_sample']['blocks']['unused'], 0)
            self.assertEqual(json.loads(first)['counters']['preemptions'], 0)
            observer.counters['preemptions'] = 5
            with patch('inference_benchmark.mixed_telemetry.time.perf_counter', return_value=129.9):
                observer.publish_live()
            self.assertEqual(observer.live_path.read_text(), first)
            with patch('inference_benchmark.mixed_telemetry.time.perf_counter', return_value=130.0):
                observer.publish_live()
            live = json.loads(observer.live_path.read_text())
            self.assertEqual(live['counters']['preemptions'], 5)
            self.assertTrue(live['partial'])
            self.assertFalse(observer.path.exists())
            self.assertFalse(observer.samples_path.exists())

    def test_exact_allocation_evictions_and_unique_occupancy_exclude_warmup(self):
        with tempfile.TemporaryDirectory() as temporary:
            pool = NativePoolStub()
            scheduler = SimpleNamespace(running=[], waiting=[], get_num_unfinished_requests=lambda: 0)
            path = Path(temporary) / 'pressure.json'
            observer = PressureObserver(pool, path, {'vllm_version': 'stub'})
            block = pool.get_new_blocks(1)[0]
            pool.retain(block, 'warmup')
            observer.counters['preemptions'] = 8
            # The scheduler reset clears native hashes before establishing its boundary.
            pool._maybe_evict_cached_block(block)
            observer.reset_boundary(scheduler)
            started = time.perf_counter()
            allocated = pool.get_new_blocks(4)
            for i, block in enumerate(allocated):
                pool.retain(block, str(i))
            self.assertEqual(block_occupancy(pool),
                             {'active': 0, 'inactive_reusable': 4, 'unused': 0, 'reserved': 1})
            active = pool.get_new_blocks(2)
            active[0].ref_cnt = 2  # Shared prefix is one physical block.
            self.assertEqual(block_occupancy(pool)['active'], 2)
            self.assertEqual(observer.counters['allocation_evicted_blocks'], 2)
            pool._maybe_evict_cached_block(pool.free[0])  # Explicit invalidation, not allocation.
            pool._maybe_evict_cached_block(active[0])  # No hash: no removal.
            self.assertEqual(observer.counters['other_removed_blocks'], 1)
            self.assertEqual(observer.counters['preemptions'], 0)
            for block in active:
                block.ref_cnt = 0
            observer.scheduled(scheduler, SimpleNamespace(total_num_scheduled_tokens=7,
                                                          num_scheduled_tokens={'a': 4, 'b': 3}))
            observer.sample(scheduler, force=True)
            self.assertFalse(path.exists())
            self.assertFalse(observer.samples_path.exists())
            completed = time.perf_counter()
            observer.finalize(scheduler)
            data = read_pressure(path, {'num_gpu_blocks': 5, 'bytes_per_block': 100},
                                 started, completed)
            self.assertEqual(data['counters']['scheduled_tokens'], 7)
            self.assertEqual(data['scheduler']['batch_size_histogram'], {'2': 1})
            self.assertEqual(sum(data['samples'][-1]['bytes'].values()), 500)
            self.assertGreaterEqual(data['observed_overhead_fraction'], 0)
            self.assertEqual(data['observed_overhead_fraction'],
                             (data['observer_seconds'] + data['live_write_seconds']) / (completed - started))
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                read_pressure(path, {'num_gpu_blocks': 5, 'bytes_per_block': 100},
                              started, data['flushed_at'] + 1)
            observer.reset_boundary(scheduler)
            observer.finalize(scheduler)
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                read_pressure(path, {'num_gpu_blocks': 5, 'bytes_per_block': 100}, started, time.perf_counter())

    def test_native_async_scheduler_behavior_survives_observer_mro(self):
        class Scheduler:
            def __init__(self):
                self.kv_cache_manager = SimpleNamespace(block_pool=NativePoolStub())
                self.running, self.waiting = [], []

            def schedule(self):
                self._update_after_schedule()
                return SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={'a': 1})

            def _update_after_schedule(self):
                self.base_called = True

            def reset_prefix_cache(self, *args):
                return True

            def update_from_output(self, *args):
                return {'native': True}

            def get_num_unfinished_requests(self):
                return 0

            def shutdown(self):
                self.native_shutdown_called = True

        class AsyncScheduler(Scheduler):
            def __init__(self):
                super().__init__()
                self.async_initialized = True

            def _update_after_schedule(self):
                super()._update_after_schedule()
                self.async_placeholder_updated = True

        modules = {'vllm.v1.core.sched.scheduler': SimpleNamespace(Scheduler=Scheduler),
                   'vllm.v1.core.sched.async_scheduler': SimpleNamespace(AsyncScheduler=AsyncScheduler)}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules), \
             patch.dict(os.environ, {'PREFIX_STUDY_TELEMETRY_PATH': str(Path(temporary) / 'pressure.json')}), \
             patch('inference_benchmark.mixed_telemetry.validate_native_contract', return_value={}):
            sys.modules.pop('inference_benchmark.mixed_scheduler', None)
            module = importlib.import_module('inference_benchmark.mixed_scheduler')
            scheduler = module.ObservedAsyncScheduler()
            scheduler.reset_prefix_cache()
            scheduler.schedule()
            self.assertTrue(scheduler.async_initialized)
            self.assertTrue(scheduler.async_placeholder_updated)
            self.assertTrue(scheduler.base_called)
            self.assertEqual(scheduler.update_from_output(None, None), {'native': True})
            path = Path(temporary) / 'pressure.json'
            self.assertFalse(path.exists())
            # Native async execution can process a pending output after the
            # client receives its last completion. It must reach the artifact.
            scheduler.schedule()
            scheduler.update_from_output(None, None)
            scheduler.shutdown()
            data = json.loads(path.read_text())
            self.assertTrue(data['complete'])
            self.assertTrue(scheduler.native_shutdown_called)
            self.assertEqual(data['counters']['scheduler_steps'], 2)
            samples = [json.loads(line) for line in path.with_suffix('.samples.jsonl').read_text().splitlines()]
            self.assertEqual(data['sample_count'], len(samples))
            self.assertEqual(data['last_sample'], samples[-1])
            sync = module.ObservedScheduler()
            sync.schedule()
            self.assertFalse(hasattr(sync, 'async_initialized'))
        sys.modules.pop('inference_benchmark.mixed_scheduler', None)

    def test_build_suffix_is_allowed_but_changed_native_code_is_rejected(self):
        source = 'def get_new_blocks(self, count):\n    return count\n'
        pool = SimpleNamespace(get_new_blocks=lambda: None)
        modules = {'vllm': SimpleNamespace(__version__='0.20.0+computecanada'),
                   'vllm.v1.core.block_pool': SimpleNamespace(BlockPool=pool),
                   'vllm.v1.core.sched.scheduler': SimpleNamespace(Scheduler=object),
                   'vllm.v1.core.sched.async_scheduler': SimpleNamespace(AsyncScheduler=object)}
        with patch.dict(sys.modules, modules), \
             patch('inference_benchmark.mixed_telemetry.NATIVE_METHOD_SHA256',
                   {'BlockPool.get_new_blocks': source_fingerprint(source)}), \
             patch('inspect.getsource', return_value=source) as read:
            self.assertEqual(validate_native_contract()['vllm_version'], '0.20.0+computecanada')
            read.return_value = source.replace('return count', 'return count + 1')
            with self.assertRaisesRegex(RuntimeError, 'Unsupported vLLM build'):
                validate_native_contract()


if __name__ == '__main__':
    unittest.main()
