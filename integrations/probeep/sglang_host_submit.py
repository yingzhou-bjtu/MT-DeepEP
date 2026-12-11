"""Host-only gather submission diagnosis; never read or synchronize GPU data."""

import functools
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import weakref

ADAPTER_INSTALLED = False


def emit(tag, record):
    os.write(1, (tag + " " + json.dumps(record) + "\n").encode())


class HostSubmitTrace:

    def __init__(self, wall=time.perf_counter_ns, cpu=time.thread_time_ns, allocator_stats=None):
        self.wall, self.cpu = wall, cpu
        self.allocator_stats = allocator_stats
        self.current = None
        self.stage = None

    def gc_event(self, phase, info):
        if self.current is not None:
            self.current["gc"].append(
                dict(phase=phase,
                     generation=info["generation"],
                     wall_ns=self.wall(),
                     stage=self.stage,
                     collected=info.get("collected", 0),
                     uncollectable=info.get("uncollectable", 0)))

    def measure(self, original, name):

        @functools.wraps(original)
        def call(*args, **kwargs):
            if self.current is None:
                return original(*args, **kwargs)
            row = self.current
            previous = self.stage
            self.stage = name
            if name == "ffn" and self.allocator_stats is not None:
                row["allocator_before"] = self.allocator_stats()
            usage = resource.getrusage(resource.RUSAGE_THREAD)
            cpu, start = self.cpu(), self.wall()
            succeeded = False
            try:
                result = original(*args, **kwargs)
                succeeded = True
                return result
            finally:
                end, cpu_end = self.wall(), self.cpu()
                last = resource.getrusage(resource.RUSAGE_THREAD)
                self.stage = previous
                row["stages"].append(
                    dict(name=name,
                         start_ns=start,
                         end_ns=end,
                         wall_ms=(end - start) / 1e6,
                         thread_cpu_ms=(cpu_end - cpu) / 1e6,
                         voluntary_switches=last.ru_nvcsw - usage.ru_nvcsw,
                         involuntary_switches=last.ru_nivcsw - usage.ru_nivcsw,
                         minor_faults=last.ru_minflt - usage.ru_minflt,
                         major_faults=last.ru_majflt - usage.ru_majflt,
                         succeeded=succeeded))
                if name == "ffn" and self.allocator_stats is not None:
                    row["allocator_after"] = self.allocator_stats()

        return call

    def allocation(self, original, name):

        @functools.wraps(original)
        def call(*args, **kwargs):
            if self.current is None or self.stage != "ffn":
                return original(*args, **kwargs)
            start = self.wall()
            result = original(*args, **kwargs)
            end = self.wall()
            caller = sys._getframe(1)
            self.current["allocations"].append(
                dict(name=name,
                     wall_ms=(end - start) / 1e6,
                     shape=list(result.shape),
                     dtype=str(result.dtype),
                     device=str(result.device),
                     bytes=result.numel() * result.element_size(),
                     caller=caller.f_code.co_filename,
                     line=caller.f_lineno))
            return result

        return call

    def memory_call(self, name, original, *args, **kwargs):
        """Bracket an explicit diagnostic call with host allocator counters."""
        if self.current is None or self.allocator_stats is None:
            return original(*args, **kwargs)
        entry = dict(name=name, before=self.allocator_stats())
        self.current["allocator_calls"].append(entry)
        try:
            return self.measure(original, name)(*args, **kwargs)
        finally:
            entry["after"] = self.allocator_stats()


def install_dispatch_children(trace, buffer_class, event_class, dispatcher_module):
    """Only timestamp host call boundaries inside the existing dispatch_b probe."""
    hooks = [(buffer_class, "get_dispatch_layout"), (buffer_class, "dispatch"), (event_class, "current_stream_wait")]
    if callable(getattr(dispatcher_module, "_deepep_precompile_tp_barrier", None)):
        hooks.append((dispatcher_module, "_deepep_precompile_tp_barrier"))
    originals = [getattr(owner, name) for owner, name in hooks]

    def wrap(fn, name):

        @functools.wraps(fn)
        def measured(*args, **kwargs):
            row = trace.current
            if row is None or trace.stage != "dispatch_b":
                return fn(*args, **kwargs)
            start = trace.wall()
            ok = False
            try:
                result = fn(*args, **kwargs)
                ok = True
                return result
            finally:
                end = trace.wall()
                sample = dict(name=name, start_ns=start, end_ns=end, succeeded=ok)
                if name == "dispatch":
                    # Buffer.dispatch(self, x, handle=None, ...); do not inspect tensor values.
                    sample["cached_handle"] = (kwargs.get("handle", args[2] if len(args) > 2 else None) is not None)
                row.setdefault("dispatch_b_children", []).append(sample)

        return measured

    for (owner, name), fn in zip(hooks, originals):
        setattr(owner, name, wrap(fn, name))
    return [name for owner, name in hooks]


def tensor_metadata(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype))


def storage_metadata(tensor):
    storage = tensor.untyped_storage()
    return dict(device=str(tensor.device), ptr=storage.data_ptr(), bytes=storage.nbytes())


class BorrowedInputTrace:
    """Keep weak runtime references so observing lifetime cannot extend it."""

    def __init__(self):
        self.runtimes = {}

    def observe(self, runtime, activations):
        self.runtimes[runtime.diagnostic_layer] = (weakref.ref(runtime), storage_metadata(activations))

    def snapshot(self):
        rows, unique = [], {}
        for layer, (reference, borrowed) in sorted(self.runtimes.items()):
            runtime = reference()
            if runtime is None:
                raise ValueError("observed expert runtime disappeared")
            source = runtime.source
            metadata = storage_metadata(source) if source is not None else None
            if metadata is not None and metadata["bytes"]:
                key = metadata["device"], metadata["ptr"]
                if key in unique and unique[key] != metadata["bytes"]:
                    raise ValueError("same live storage has inconsistent size")
                unique[key] = metadata["bytes"]
            rows.append(
                dict(layer=layer, tokens=runtime.tokens, source=metadata, last_input=borrowed, aliases_last_input=metadata == borrowed))
        return dict(layers=rows, unique_storage_count=len(unique), unique_storage_bytes=sum(unique.values()))


def install_cost_trace(layer, repetitions=0, *, forward_impl=None):
    global ADAPTER_INSTALLED
    if (os.environ.get("PROBEEP_HOST_SUBMIT_AUDIT") != "1" or repetitions or os.environ.get("PROBEEP_NORMAL_PROFILER_ARM")):
        raise ValueError("host-only submit probe requires explicit mode without profiler/replay")
    import torch
    import torch.distributed as dist
    import triton
    from sglang.kernels.ops.moe import ep_moe_kernels
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.token_dispatcher.deepep import _DeepEPDispatcherImplNormal

    stat_keys = ("num_alloc_retries", "num_ooms", "allocated_bytes.all.current", "reserved_bytes.all.current", "active_bytes.all.current",
                 "inactive_split_bytes.all.current")

    def allocator_stats():
        stats = torch.musa.memory_stats()
        return {key: stats[key] for key in stat_keys}

    from deep_ep import Buffer
    from deep_ep.utils import EventOverlap
    from sglang.srt.layers.moe.token_dispatcher import deepep as dispatch_module
    trace = HostSubmitTrace(allocator_stats=allocator_stats)
    child_hooks = install_dispatch_children(trace, Buffer, EventOverlap, dispatch_module)
    for name in ("empty", "empty_like", "zeros", "zeros_like"):
        setattr(torch, name, trace.allocation(getattr(torch, name), name))
    original_gather = ep_moe_kernels.ep_gather
    measured_gather = trace.measure(original_gather, "gather")
    kernel = ep_moe_kernels._fwd_kernel_ep_gather
    if not callable(getattr(kernel, "run", None)):
        raise TypeError("installed Triton gather has no callable run entry")
    kernel.run = trace.measure(kernel.run, "jit_run")
    MoeRunner.run = trace.measure(MoeRunner.run, "ffn")
    for name in ("dispatch_a", "dispatch_b", "combine_a", "combine_b"):
        setattr(_DeepEPDispatcherImplNormal, name, trace.measure(getattr(_DeepEPDispatcherImplNormal, name), name))
    dist.all_gather_into_tensor = trace.measure(dist.all_gather_into_tensor, "counts_collective")
    gc.callbacks.append(trace.gc_event)
    arm = "probeep" if os.environ.get("PROBEEP_NORMAL_PREFILL") == "probeep" else "deepep"
    state = dict(step=0, rows=[], initialized=False)
    borrowed_inputs = BorrowedInputTrace()
    if arm == "probeep":
        from probeep_runtime.musa_experts import MusaExpertRuntime
        from probeep_runtime.musa_replica_cache import GPUReplicaCache
        from probeep_runtime import sglang_prefill, benchmark_toggle
        sglang_prefill._normal_layout_gate = trace.measure(sglang_prefill._normal_layout_gate, "gate_submit")
        decision = sglang_prefill._NormalLayoutGateDecision
        decision.resolve = trace.measure(decision.resolve, "gate_resolve")
        sglang_prefill.retire_normal_data_planes_at_batch_boundary = trace.measure(
            sglang_prefill.retire_normal_data_planes_at_batch_boundary, "batch_retirement")
        for name in ("synchronize", "empty_cache"):
            setattr(torch.musa, name, trace.measure(getattr(torch.musa, name), name))
        for owner, names in (
            (MusaExpertRuntime, ("plan", "sync_weights", "normal_route_ids")),
            (GPUReplicaCache, ("update", "wait_ready", "_pull")),
        ):
            for name in names:
                setattr(owner, name, trace.measure(getattr(owner, name), name))
        original_stage = MusaExpertRuntime.stage

        @functools.wraps(original_stage)
        def stage(runtime, activations, indices, gates, *, borrow_inputs=False):
            result = original_stage(runtime, activations, indices, gates, borrow_inputs=borrow_inputs)
            if trace.current is not None and borrow_inputs:
                borrowed_inputs.observe(runtime, activations)
            return result

        MusaExpertRuntime.stage = stage

    @functools.wraps(original_gather)
    def gather(*args, **kwargs):
        if trace.current is not None:
            names = ("input_tensor", "recv_topk_ids", "recv_topk_weight", "input_index", "output_tensor")
            inputs = dict(zip(names, args))
            inputs.update(kwargs)
            trace.current["gather_inputs"].append({name: tensor_metadata(inputs[name]) for name in names})
        return measured_gather(*args, **kwargs)

    ep_moe_kernels.ep_gather = gather
    original_forward = DeepEPMoE.forward_impl if forward_impl is None else forward_impl

    @functools.wraps(original_forward)
    def forward(module, hidden, topk):
        if torch.musa.is_current_stream_capturing() or not get_is_extend_in_batch():
            return original_forward(module, hidden, topk)
        rank = dist.get_rank()
        if not state["initialized"]:
            source = Path(ep_moe_kernels.__file__)
            emit(
                "HOST_SUBMIT_ENV",
                dict(rank=rank,
                     arm=arm,
                     torch=torch.__version__,
                     triton=triton.__version__,
                     source=str(source),
                     source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                     gc_enabled=gc.isenabled(),
                     gc_threshold=gc.get_threshold(),
                     control_probe="host_control_v1",
                     dispatch_b_hooks=child_hooks,
                     allocator_keys=stat_keys,
                     allocator_probe="ffn_python_allocations_v1",
                     input_lifetime_probe="weak_runtime_storage_v1",
                     scope="host_diagnostic_no_gpu_profiler_or_synchronization"))
            state["initialized"] = True
        if module.layer_id == 1:
            if state["rows"]:
                raise ValueError("unfinished host-submit batch")
            state["step"] += 1
        if not 1 <= state["step"] <= 126:
            raise ValueError("unexpected host-submit step")
        row = dict(layer=module.layer_id, tokens=hidden.shape[0], gc=[], stages=[], gather_inputs=[], allocations=[])
        row["start_ns"] = trace.wall()
        trace.current = row
        try:
            result = original_forward(module, hidden, topk)
        except Exception:
            emit(
                "HOST_SUBMIT_FAILURE",
                dict(rank=rank,
                     arm=arm,
                     step=state["step"],
                     scope="incomplete_diagnostic_not_performance",
                     failed_layer=row,
                     completed_layers=state["rows"]))
            raise
        finally:
            trace.current = None
        row["end_ns"] = trace.wall()
        state["rows"].append(row)
        if module.layer_id == 47:
            if [r["layer"] for r in state["rows"]] != list(range(1, 48)):
                raise ValueError("incomplete host-submit model layers")
            emit(
                "HOST_SUBMIT_BATCH",
                dict(rank=rank,
                     arm=arm,
                     step=state["step"],
                     scope="diagnostic_not_formal_performance",
                     layers=state["rows"],
                     benchmark_arm=(benchmark_toggle.current_arm() if arm == "probeep" else arm),
                     retained_inputs=borrowed_inputs.snapshot()))
            state["rows"] = []
        return result

    if forward_impl is None:
        DeepEPMoE.forward_impl = forward
    else:
        ADAPTER_INSTALLED = True
    print("HOST_SUBMIT_INSTALLED profiler=off gpu_sync=none gc_policy=unchanged", flush=True)
    return forward
