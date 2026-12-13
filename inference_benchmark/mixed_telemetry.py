"""Observational counters for the native vLLM 0.20 scheduler/block pool.

Occupancy is sampled; eviction and scheduling counters include every event.
The free queue contains cached blocks, so it is never used as cache occupancy.
"""

from collections import Counter
import ast
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import time


SAMPLE_INTERVAL_SECONDS = 0.1
LIVE_INTERVAL_SECONDS = 30.0
# Structural upstream v0.20.0 methods. Comments/whitespace may differ in a build;
# behavior changes require reviewing the hooks and updating these fingerprints.
NATIVE_METHOD_SHA256 = {
    'BlockPool.get_new_blocks': '5da3a7252569ecc03b540c8642941afbdf38900f5795a4719205c735724e09b1',
    'BlockPool._maybe_evict_cached_block': 'f4f4683fcc69aee389e4a0a2b26545514a6bd703b4b94328b90f21d9e0fba450',
    'BlockPool.reset_prefix_cache': '00a0913972d5629be04ed2a49e7535ad9a6a7818e647951243ff5e3224e26eca',
    'Scheduler.schedule': 'd94884c530c962436ec616c956a3090fa02e083fb7b9059cccb99101e1ab8567',
    'Scheduler._preempt_request': '626a4fdceffb31a34aba57603595985c4c616b576b8ac7578755f7ff788a8976',
    'Scheduler.reset_prefix_cache': '353af9e5e61c2d7de3a6887eb6508ae72f89ef6d01ff6e7ed3b99dc03398d124',
    'AsyncScheduler._update_after_schedule': '114950a833c607f1c19606f21fc6e8dea67eaa095cc82382add6b268c1965bdf',
    'AsyncScheduler._update_request_with_output': 'b72367f41a2d8b873c5489678c2adf58c5910f1b924b14df2ef8c4cf75d0f1bc',
}


def source_fingerprint(source):
    # Token IDs and f-string tokenization differ across Python releases. Keep
    # AST structure (including block nesting), ignoring 3.12's empty type_params.
    def structural(value):
        if value is Ellipsis:
            return ["Ellipsis"]
        if isinstance(value, ast.AST):
            return [type(value).__name__, [(key, structural(item))
                    for key, item in ast.iter_fields(value) if key != 'type_params' or item]]
        if isinstance(value, list):
            return [structural(item) for item in value]
        return value
    tree = structural(ast.parse(textwrap.dedent(source)))
    return hashlib.sha256(json.dumps(tree).encode()).hexdigest()


def validate_native_contract():
    import vllm
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    if vllm.__version__.split('+')[0] != '0.20.0':
        raise RuntimeError('Mixed telemetry requires reviewed vLLM 0.20.0 contracts; '
                           f'found {vllm.__version__}.')
    classes = {'BlockPool': BlockPool, 'Scheduler': Scheduler, 'AsyncScheduler': AsyncScheduler}
    actual = {}
    for name, expected in NATIVE_METHOD_SHA256.items():
        cls, method = name.split('.')
        actual[name] = source_fingerprint(inspect.getsource(getattr(classes[cls], method)))
        if actual[name] != expected:
            raise RuntimeError(f'Unsupported vLLM build: {name} differs from reviewed 0.20.0 '
                               'source. Review instrumentation before running this study.')
    return {'vllm_version': vllm.__version__, 'native_method_sha256': actual}



def validate_locality_native_contract():
    """Extra native contracts used only by the locality admission measurement."""
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.engine.input_processor import InputProcessor

    compatibility = validate_native_contract()
    methods = {
        'NewRequestData.from_request': (NewRequestData.from_request,
            '4b15d91724c29476197753b513b9fc3ab502211dc8314d53e4032aab1bb5a287'),
        'InputProcessor.assign_request_id': (InputProcessor.assign_request_id,
            'a25f6bfa00c1505405ef3d72520f7d48aa30ed9d6c072210922bd48b9946f479'),
    }
    for name, (method, expected) in methods.items():
        actual = source_fingerprint(inspect.getsource(method))
        if actual != expected:
            raise RuntimeError(f'Unsupported locality admission contract: {name}')
        compatibility['native_method_sha256'][name] = actual
    return compatibility


def block_occupancy(pool):
    counts = dict.fromkeys(('active', 'inactive_reusable', 'unused', 'reserved'), 0)
    for block in pool.blocks:
        if block.is_null:
            key = 'reserved'
        elif block.ref_cnt > 0:
            key = 'active'
        elif block.block_hash is not None:
            key = 'inactive_reusable'
        else:
            key = 'unused'
        counts[key] += 1
    assert sum(counts.values()) == pool.num_gpu_blocks
    return counts


class PressureObserver:
    """State shared by scheduler hooks; leaves native allocation decisions intact."""

    def __init__(self, pool, path, compatibility):
        self.pool = pool
        self.path = Path(path)
        self.samples_path = self.path.with_suffix('.samples.jsonl')
        self.live_path = self.path.with_suffix('.live.json')
        self.compatibility = compatibility
        self.reset_count = 0
        self.allocation_depth = 0
        self.measuring = False
        self.clear()
        original_allocate = pool.get_new_blocks
        original_evict = pool._maybe_evict_cached_block

        def allocate(num_blocks):
            self.allocation_depth += 1
            try:
                return original_allocate(num_blocks)
            finally:
                self.allocation_depth -= 1

        def evict(block):
            removed = original_evict(block)
            start = time.perf_counter()
            if removed and self.measuring:
                key = 'allocation_evicted_blocks' if self.allocation_depth else 'other_removed_blocks'
                self.counters[key] += 1
            self.observer_seconds += time.perf_counter() - start
            return removed

        pool.get_new_blocks = allocate
        pool._maybe_evict_cached_block = evict

    def clear(self):
        self.counters = dict.fromkeys(('allocation_evicted_blocks', 'other_removed_blocks',
                                      'preemptions', 'scheduler_steps', 'scheduled_tokens'), 0)
        self.batch_histogram = Counter()
        self.first_admission_cached_tokens = {}
        self.max_running_requests = 0
        self.max_scheduled_tokens = 0
        self.sample_count = 0
        self.samples = []
        self.last_sample = None
        self.observer_seconds = 0.0
        self.write_seconds = 0.0
        self.live_write_seconds = 0.0
        self.last_live_at = float('-inf')
        self.last_sample_at = float('-inf')
        self.reset_at = None

    def reset_boundary(self, scheduler):
        self.reset_count += 1
        self.clear()
        self.measuring = True
        self.reset_at = time.perf_counter()
        self.sample(scheduler, force=True)

    def scheduled(self, scheduler, output):
        if not self.measuring:
            return
        start = time.perf_counter()
        # NewRequestData snapshots cached progress before native scheduling adds
        # step work. A resumed/preempted request must never replace its first hit.
        for request in getattr(output, 'scheduled_new_reqs', ()):
            self.first_admission_cached_tokens.setdefault(request.req_id, request.num_computed_tokens)
        self.counters['scheduler_steps'] += 1
        self.counters['scheduled_tokens'] += output.total_num_scheduled_tokens
        self.batch_histogram[len(output.num_scheduled_tokens)] += 1
        self.max_running_requests = max(self.max_running_requests, len(scheduler.running))
        self.max_scheduled_tokens = max(self.max_scheduled_tokens, output.total_num_scheduled_tokens)
        self.observer_seconds += time.perf_counter() - start
        self.sample(scheduler)

    def publish_live(self):
        now = time.perf_counter()
        if not self.measuring or now - self.last_live_at < LIVE_INTERVAL_SECONDS:
            return
        start = time.perf_counter()
        data = {'schema_version': 1, 'partial': True, 'clock': 'time.perf_counter',
                'reset_at': self.reset_at, 'reset_count': self.reset_count,
                'updated_at': now, 'num_gpu_blocks': self.pool.num_gpu_blocks,
                'counters': dict(self.counters), 'last_sample': self.last_sample,
                'sample_count': self.sample_count, 'observer_seconds': self.observer_seconds,
                'live_write_seconds': self.live_write_seconds}
        temporary = self.live_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data) + '\n')
        temporary.replace(self.live_path)
        self.live_write_seconds += time.perf_counter() - start
        self.last_live_at = now

    def sample(self, scheduler, force=False):
        now = time.perf_counter()
        if not self.measuring or (not force and now - self.last_sample_at < SAMPLE_INTERVAL_SECONDS):
            return
        start = time.perf_counter()
        self.last_sample = {'at': now, 'blocks': block_occupancy(self.pool),
                            'running_requests': len(scheduler.running),
                            'waiting_requests': len(scheduler.waiting)}
        self.sample_count += 1
        self.samples.append(self.last_sample)
        self.last_sample_at = now
        self.observer_seconds += time.perf_counter() - start
        self.publish_live()

    def finalize(self, scheduler):
        # Async model outputs can remain in flight after the client sees its
        # last token. The native engine drains them before scheduler.shutdown.
        # Keep full samples in memory until then; the infrequent compact live
        # snapshot is separate and is never accepted as final telemetry.
        if not self.measuring:
            return
        self.sample(scheduler, force=True)
        self.measuring = False
        start = time.perf_counter()
        self.samples_path.write_text(''.join(json.dumps(sample) + '\n' for sample in self.samples))
        self.write_seconds = time.perf_counter() - start
        complete = (scheduler.get_num_unfinished_requests() == 0
                    and self.last_sample['blocks']['active'] == 0)
        data = {
            'schema_version': 1, 'complete': complete, **self.compatibility,
            'clock': 'time.perf_counter', 'reset_at': self.reset_at,
            'reset_count': self.reset_count, 'flushed_at': time.perf_counter(),
            'num_gpu_blocks': self.pool.num_gpu_blocks,
            'sample_interval_seconds': SAMPLE_INTERVAL_SECONDS,
            'counters': self.counters, 'last_sample': self.last_sample,
            'first_admission_cached_tokens': self.first_admission_cached_tokens,
            'admission_note': 'Internal request IDs; first successful NewRequestData.num_computed_tokens '
                              'snapshot before step work, never overwritten on resumption.',
            'sample_count': self.sample_count, 'samples_file': self.samples_path.name,
            'scheduler': {'batch_size_histogram': dict(self.batch_histogram),
                          'max_running_requests': self.max_running_requests,
                          'max_scheduled_tokens': self.max_scheduled_tokens},
            'observer_seconds': self.observer_seconds, 'write_seconds': self.write_seconds,
            'live_write_seconds': self.live_write_seconds,
            'overhead_note': 'Measured counter/sample CPU time, including boundary samples. '
                             'Samples are buffered in memory; write_seconds is final sample serialization/IO '
                             'after request timing and is excluded from observed_overhead_fraction. '
                             'Infrequent live snapshot serialization/IO is measured separately in '
                             'live_write_seconds and included in observed_overhead_fraction. '
                             'Excludes wrapper dispatch, clock calls and the final metadata write; '
                             'not a measurement of end-to-end throughput perturbation.',
        }
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data) + '\n')
        temporary.replace(self.path)


def read_pressure(path, capacity, started_at, completed_at):
    data = json.loads(Path(path).read_text())
    data['samples'] = [json.loads(line) for line in
                       (Path(path).parent / data['samples_file']).read_text().splitlines()]
    if (not data['complete'] or data['reset_count'] != 1
            or data['reset_at'] > started_at or data['flushed_at'] < completed_at
            or data['num_gpu_blocks'] != capacity['num_gpu_blocks']
            or not data['samples'] or len(data['samples']) != data['sample_count']
            or data['samples'][-1] != data['last_sample']
            or data['samples'][-1]['blocks']['active'] != 0):
        raise ValueError('Missing, incomplete, or inconsistent measured scheduler telemetry.')
    for sample in data['samples']:
        if sum(sample['blocks'].values()) != capacity['num_gpu_blocks']:
            raise ValueError('Physical KV block accounting is inconsistent.')
        sample['bytes'] = {key: value * capacity['bytes_per_block']
                           for key, value in sample['blocks'].items()}
    data['observed_overhead_fraction'] = (data['observer_seconds'] + data.get('live_write_seconds', 0)) / (completed_at - started_at)
    return data
