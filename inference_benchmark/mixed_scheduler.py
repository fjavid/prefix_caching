"""Native sync/async schedulers with observational pressure hooks only."""

import os

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .mixed_telemetry import PressureObserver, validate_native_contract


class ObservedScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pressure = PressureObserver(
            self.kv_cache_manager.block_pool,
            os.environ['PREFIX_STUDY_TELEMETRY_PATH'],
            validate_native_contract(),
        )

    def schedule(self):
        output = super().schedule()
        self.pressure.scheduled(self, output)
        return output

    def _preempt_request(self, request, timestamp):
        super()._preempt_request(request, timestamp)
        if self.pressure.measuring:
            self.pressure.counters['preemptions'] += 1
            self.pressure.publish_live()

    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        result = super().reset_prefix_cache(reset_running_requests, reset_connector)
        if result:
            self.pressure.reset_boundary(self)
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        # Zero requests is a useful occupancy sample, but async model outputs
        # may still be queued. Publish only when the engine shuts down.
        drained = self.get_num_unfinished_requests() == 0
        self.pressure.sample(self, force=drained)
        return result

    def shutdown(self):
        try:
            self.pressure.finalize(self)
        finally:
            super().shutdown()


class ObservedAsyncScheduler(ObservedScheduler, AsyncScheduler):
    # MRO: observer -> native AsyncScheduler -> native Scheduler. In particular,
    # async placeholders/cache updates remain those of the native AsyncScheduler.
    pass
