from __future__ import annotations

import asyncio
import dataclasses
import inspect
import os
import time
import uuid
from typing import Any, Dict, Optional

from .backend_base import BackendBase, GenerationResult


def read_worker_cache_capacity(worker):
    """Executed on the vLLM V1 worker via collective_rpc, outside timing."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

    config = worker.vllm_config
    pool = worker.model_runner.kv_cache_config
    if (config.parallel_config.world_size != 1
            or config.parallel_config.data_parallel_size != 1
            or config.speculative_config is not None
            or config.kv_transfer_config is not None
            or len(pool.kv_cache_groups) != 1):
        raise RuntimeError('Population admission requires one GPU, one full-attention KV group, '
                           'no speculative decoding or KV transfer.')
    group = pool.kv_cache_groups[0]
    spec = group.kv_cache_spec
    specs = (list(spec.kv_cache_specs.values()) if isinstance(spec, UniformTypeKVCacheSpecs)
             else [spec] * len(group.layer_names))
    if not specs or any(type(s) is not FullAttentionSpec or s.sliding_window is not None
                        or s.attention_chunk_size is not None for s in specs):
        raise RuntimeError('Population admission supports dense full-attention KV caches only.')
    if len({s.block_size for s in specs}) != 1 or len({str(s.dtype) for s in specs}) != 1:
        raise RuntimeError('Population admission requires uniform block size and KV dtype.')
    bytes_per_block = sum(s.page_size_bytes for s in specs)
    allocated_bytes = sum(t.size for t in pool.kv_cache_tensors)
    if pool.num_blocks <= 1 or allocated_bytes < pool.num_blocks * bytes_per_block:
        raise RuntimeError('Invalid or inconsistent allocated KV pool telemetry.')
    return {
        'num_gpu_blocks': pool.num_blocks,
        'block_size_tokens': specs[0].block_size,
        'bytes_per_block': bytes_per_block,
        'allocated_bytes': allocated_bytes,
        'kv_dtype': str(specs[0].dtype),
        'num_layers': len(specs),
        'max_model_len': config.model_config.max_model_len,
        # V1 reserves a null block. Leave it out of the admission capacity.
        'reserved_blocks': 1,
        'source': 'worker.model_runner.kv_cache_config',
    }


class PopulationWorkerExtension:
    """vLLM worker mixin: invoke by name through the default RPC serializer."""

    def population_cache_capacity(self):
        return read_worker_cache_capacity(self)


class VLLMBackend(BackendBase):
    """vLLM backend with two modes:

    - use_async_ttft=True (default): uses AsyncLLMEngine and times the first
      generated token (TTFT) by consuming the streamed RequestOutput iterator.
      End-to-end latency is also measured. Runs on the SAME compute node as the
      SLURM job; no network, no server, no extra process.

    - use_async_ttft=False: falls back to the offline blocking LLM.generate
      API; TTFT is reported as None.

    Prefix caching is controlled by `enable_prefix_caching` and is passed
    through to vLLM as-is.
    """

    def __init__(self, *args, population_telemetry=False, max_num_seqs=None,
                 max_num_batched_tokens=None, enable_chunked_prefill=None,
                 async_scheduling=None, dtype=None, kv_cache_dtype=None,
                 mixed_telemetry_path=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.population_telemetry = population_telemetry
        self.mixed_telemetry_path = mixed_telemetry_path
        self.engine_options = {key: value for key, value in {
            'max_num_seqs': max_num_seqs,
            'max_num_batched_tokens': max_num_batched_tokens,
            'enable_chunked_prefill': enable_chunked_prefill,
            'async_scheduling': async_scheduling,
            'dtype': dtype, 'kv_cache_dtype': kv_cache_dtype,
        }.items() if value is not None}
        self.llm = None
        self.async_engine = None
        self.sampling_params = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Discovered at start() time: a zero-arg callable that flushes the
        # engine's prefix KV cache, or None if no working path was found in
        # this vLLM version. We probe once so we don't waste time per case.
        self._reset_prefix_cache_fn: Optional[Any] = None
        self._reset_prefix_cache_is_async: bool = False

    def start(self) -> None:
        from vllm import SamplingParams
        self.sampling_params = SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if self.use_async_ttft:
            from vllm import AsyncEngineArgs, AsyncLLMEngine
            # AsyncEngineArgs is a dataclass whose fields drift across vLLM versions.
            # Build only the kwargs that actually exist in this installed wheel.
            try:
                field_names = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
            except TypeError:
                field_names = set()
            kwargs: Dict[str, Any] = {
                'model': self.model_name,
                'enable_prefix_caching': self.enable_prefix_caching,
                'gpu_memory_utilization': self.gpu_memory_utilization,
                'trust_remote_code': self.trust_remote_code,
            }
            if self.max_model_len is not None:
                kwargs['max_model_len'] = self.max_model_len
            if self.kv_cache_memory_bytes is not None:
                kwargs['kv_cache_memory_bytes'] = self.kv_cache_memory_bytes
            if self.population_telemetry:
                kwargs['worker_extension_cls'] = __name__ + '.PopulationWorkerExtension'
            kwargs.update(self.engine_options)
            if self.mixed_telemetry_path:
                from .mixed_telemetry import validate_native_contract
                validate_native_contract()  # Fail before model loading on unsupported builds.
                if 'scheduler_cls' not in field_names:
                    raise RuntimeError('vLLM build lacks the scheduler_cls contract.')
                scheduler = ('ObservedAsyncScheduler' if self.engine_options['async_scheduling']
                             else 'ObservedScheduler')
                kwargs['scheduler_cls'] = 'inference_benchmark.mixed_scheduler.' + scheduler
                kwargs['cpu_offload_gb'] = 0
                kwargs['kv_offloading_size'] = None
            # quiet per-request logging
            if 'disable_log_requests' in field_names:
                kwargs['disable_log_requests'] = True   # vLLM < 0.10
            elif 'enable_log_requests' in field_names:
                kwargs['enable_log_requests'] = False   # vLLM >= 0.10 (renamed + inverted)
            engine_args = AsyncEngineArgs(**kwargs)
            if self.mixed_telemetry_path:
                # additional_config participates in vLLM's compilation hash.
                # A unique output path there would recompile every condition.
                previous = os.environ.get('PREFIX_STUDY_TELEMETRY_PATH')
                os.environ['PREFIX_STUDY_TELEMETRY_PATH'] = self.mixed_telemetry_path
                try:
                    self.async_engine = AsyncLLMEngine.from_engine_args(engine_args)
                finally:
                    if previous is None:
                        os.environ.pop('PREFIX_STUDY_TELEMETRY_PATH')
                    else:
                        os.environ['PREFIX_STUDY_TELEMETRY_PATH'] = previous
            else:
                self.async_engine = AsyncLLMEngine.from_engine_args(engine_args)
            self._loop = asyncio.new_event_loop()
        else:
            from vllm import LLM
            llm_kwargs: Dict[str, Any] = {
                'model': self.model_name,
                'enable_prefix_caching': self.enable_prefix_caching,
                'gpu_memory_utilization': self.gpu_memory_utilization,
                'trust_remote_code': self.trust_remote_code,
            }
            if self.max_model_len is not None:
                llm_kwargs['max_model_len'] = self.max_model_len
            if self.kv_cache_memory_bytes is not None:
                llm_kwargs['kv_cache_memory_bytes'] = self.kv_cache_memory_bytes
            if self.population_telemetry:
                llm_kwargs['worker_extension_cls'] = __name__ + '.PopulationWorkerExtension'
            llm_kwargs.update(self.engine_options)
            self.llm = LLM(**llm_kwargs)
        self._load_chat_tokenizer()
        self._discover_reset_prefix_cache()
        self._started = True

    def _discover_reset_prefix_cache(self) -> None:
        """Find the right `reset_prefix_cache` entry point in this vLLM build.

        vLLM has moved this method around between versions:
          - sync LLM:  llm.llm_engine.reset_prefix_cache()
          - sync LLM (older): llm.reset_prefix_cache()
          - AsyncLLMEngine v0:  async_engine.engine.reset_prefix_cache()
          - AsyncLLMEngine v1:  async_engine.reset_prefix_cache()  (coroutine)

        We probe candidate paths in order, keep the first that exists, and
        record whether it is a coroutine so the runtime call site can await
        it correctly. If nothing matches, the field stays None and
        reset_prefix_cache() reports failure and the isolated runner stops.
        """
        import inspect

        candidates = []
        if self.async_engine is not None:
            candidates += [
                ('async_engine.reset_prefix_cache', self.async_engine, 'reset_prefix_cache'),
                ('async_engine.engine.reset_prefix_cache',
                 getattr(self.async_engine, 'engine', None), 'reset_prefix_cache'),
            ]
        if self.llm is not None:
            candidates += [
                ('llm.llm_engine.reset_prefix_cache',
                 getattr(self.llm, 'llm_engine', None), 'reset_prefix_cache'),
                ('llm.reset_prefix_cache', self.llm, 'reset_prefix_cache'),
            ]

        for label, owner, attr in candidates:
            if owner is None:
                continue
            fn = getattr(owner, attr, None)
            if callable(fn):
                self._reset_prefix_cache_fn = fn
                self._reset_prefix_cache_is_async = inspect.iscoroutinefunction(fn)
                print(f"[VLLMBackend] reset_prefix_cache via {label} "
                      f"(async={self._reset_prefix_cache_is_async})")
                return

        print(
            "[VLLMBackend] WARNING: no reset_prefix_cache entry point found in "
            "this vLLM build; cache-enabled runs requiring isolation will stop "
            "before the first measured case."
        )

    def stop(self) -> None:
        # The V1 engine cancels its output handler during shutdown. Its event
        # loop must still be open, including when the engine destructor runs.
        try:
            if self.async_engine is not None:
                shutdown = getattr(self.async_engine, 'shutdown', None)
                if callable(shutdown):
                    # Mixed telemetry is published by scheduler.shutdown after
                    # pending async outputs drain. Allow its final artifact IO
                    # to finish before joining the engine process.
                    result = shutdown(timeout=60) if self.mixed_telemetry_path else shutdown()
                    if inspect.isawaitable(result):
                        self._loop.run_until_complete(result)
                del shutdown
                self._reset_prefix_cache_fn = None
                self.async_engine = None
            if self._loop is not None and not self._loop.is_closed():
                pending = asyncio.all_tasks(self._loop)
                for task in pending:
                    task.cancel()
                if pending:
                    self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
        finally:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.close()
            self._loop = None
            self._reset_prefix_cache_fn = None
            self.async_engine = None
            self.llm = None
            self.sampling_params = None
            self._started = False

    def generate(self, prompt: str, request_id: Optional[str] = None) -> GenerationResult:
        if not self._started or self.sampling_params is None:
            raise RuntimeError('Backend not started. Call start() first.')
        # Wrap here, at the last point before the engine, so the assistant turn
        # marker is always the final content of the prompt no matter what the
        # layout strategy produced.
        prompt = self.format_prompt(prompt)
        if self.use_async_ttft:
            return self._generate_async(prompt, request_id)
        return self._generate_offline(prompt, request_id)

    def cache_capacity(self) -> Dict[str, Any]:
        if self.async_engine is not None:
            return_values = self._loop.run_until_complete(
                self.async_engine.collective_rpc('population_cache_capacity'))
        else:
            return_values = self.llm.collective_rpc('population_cache_capacity')
        if len(return_values) != 1:
            raise RuntimeError('Population admission requires exactly one GPU worker.')
        return return_values[0]

    def prompt_token_ids(self, prompt: str):
        """Use the running engine tokenizer; submit these exact IDs in this protocol."""
        engine = self.async_engine if self.async_engine is not None else self.llm
        tokenizer = engine.get_tokenizer()
        return list(tokenizer.encode(self.format_prompt(prompt)))

    def generate_token_ids(self, token_ids, request_id=None) -> GenerationResult:
        prompt = {'prompt_token_ids': list(token_ids)}
        if self.use_async_ttft:
            return self._generate_async(prompt, request_id)
        return self._generate_offline(prompt, request_id)

    async def generate_token_ids_async(self, token_ids, request_id) -> GenerationResult:
        """Submit frozen IDs concurrently on the backend's shared event loop."""
        if not self._started or not self.use_async_ttft or self.async_engine is None:
            raise RuntimeError('Concurrent generation requires a started async backend.')
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError('Concurrent requests must use the backend event loop.')
        return await self._run_one_request({'prompt_token_ids': list(token_ids)}, request_id)

    def run_async(self, coroutine):
        """Drive one full async workload, rather than one loop run per request."""
        return self._loop.run_until_complete(coroutine)

    def _generate_offline(self, prompt: str, request_id: Optional[str]) -> GenerationResult:
        t0 = time.perf_counter()
        outputs = self.llm.generate([prompt], self.sampling_params)
        wall_clock = time.perf_counter() - t0
        out = outputs[0]
        text = out.outputs[0].text if out.outputs else ''
        prompt_tokens = len(out.prompt_token_ids) if getattr(out, 'prompt_token_ids', None) else None
        output_tokens = (
            len(out.outputs[0].token_ids)
            if out.outputs and getattr(out.outputs[0], 'token_ids', None)
            else None
        )
        return GenerationResult(
            text=text,
            ttft_seconds=None,
            wall_clock_seconds=wall_clock,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            raw={'request_id': request_id, 'mode': 'offline'},
            num_cached_tokens=getattr(out, 'num_cached_tokens', None),
        )

    def _generate_async(self, prompt: str, request_id: Optional[str]) -> GenerationResult:
        rid = request_id or uuid.uuid4().hex
        return self._loop.run_until_complete(self._run_one_request(prompt, rid))

    async def _run_one_request(self, prompt: str, request_id: str) -> GenerationResult:
        t0 = time.perf_counter()
        ttft: Optional[float] = None
        first_token_at = None
        last_output = None
        prev_token_count = 0
        async for request_output in self.async_engine.generate(
            prompt=prompt,
            sampling_params=self.sampling_params,
            request_id=request_id,
        ):
            if ttft is None and request_output.outputs:
                cur_tokens = len(request_output.outputs[0].token_ids or [])
                if cur_tokens > prev_token_count:
                    first_token_at = time.perf_counter()
                    ttft = first_token_at - t0
                prev_token_count = cur_tokens
            last_output = request_output
        completed_at = time.perf_counter()
        wall_clock = completed_at - t0
        timing = {'submitted_at': t0, 'first_token_at': first_token_at,
                  'completed_at': completed_at, 'clock': 'time.perf_counter'}

        if last_output is None or not last_output.outputs:
            return GenerationResult(
                text='', ttft_seconds=ttft, wall_clock_seconds=wall_clock,
                raw={'request_id': request_id, 'mode': 'async', 'empty': True, **timing},
            )
        text = last_output.outputs[0].text
        prompt_tokens = (
            len(last_output.prompt_token_ids)
            if getattr(last_output, 'prompt_token_ids', None) else None
        )
        output_tokens = len(last_output.outputs[0].token_ids or [])
        return GenerationResult(
            text=text,
            ttft_seconds=ttft,
            wall_clock_seconds=wall_clock,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            raw={'request_id': request_id, 'mode': 'async', **timing},
            num_cached_tokens=getattr(last_output, 'num_cached_tokens', None),
        )

    def reset_prefix_cache(self) -> bool:
        if self._reset_prefix_cache_fn is None:
            return False
        try:
            if self._reset_prefix_cache_is_async:
                if self._loop is None:
                    # Should not happen: async reset implies AsyncLLMEngine path.
                    return False
                result = self._loop.run_until_complete(self._reset_prefix_cache_fn())
            else:
                result = self._reset_prefix_cache_fn()
            # Older APIs return None on normal completion. Boolean APIs report
            # whether the reset succeeded; an explicit False must reach the
            # runner instead of being silently converted to success.
            return result is None or bool(result)
        except Exception as e:
            # Surface once, then disable so we don't spam the log every case.
            print(f"[VLLMBackend] reset_prefix_cache failed: {type(e).__name__}: {e}. "
                  "Disabling further reset attempts for this run.")
            self._reset_prefix_cache_fn = None
            return False

    def backend_name(self) -> str:
        return 'vllm'
