"""Opt-in root preparation and same-thread SGLang diagnostic completion hooks."""

import functools
import os

from . import layer_dump

_OWNER_ATTRIBUTE = "_probeep_deferred_official_owner"


def _reap_if_sealed(arena):
    if arena.state == "SEALED":
        arena.reap_ready()


def install_scheduler_completion_hooks(arena, scheduler_type=None, receiver_type=None):
    """Preserve actual result dispatch and request reception; never add a wait."""
    if scheduler_type is None:
        from sglang.srt.managers.scheduler import Scheduler

        scheduler_type = Scheduler
    if receiver_type is None:
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver, )

        receiver_type = SchedulerRequestReceiver
    previous = [kind.__dict__.get(_OWNER_ATTRIBUTE) for kind in (scheduler_type, receiver_type)]
    if any(value is not None for value in previous):
        if all(value is arena for value in previous):
            return
        raise RuntimeError("scheduler diagnostic hooks already have a different or partial owner")
    original_result = scheduler_type.process_batch_result
    original_receive = receiver_type.recv_requests

    @functools.wraps(original_result)
    def process_batch_result(self, batch, result):
        returned = original_result(self, batch, result)
        _reap_if_sealed(arena)
        return returned

    @functools.wraps(original_receive)
    def recv_requests(self):
        _reap_if_sealed(arena)
        return original_receive(self)

    scheduler_type.process_batch_result = process_batch_result
    receiver_type.recv_requests = recv_requests
    setattr(scheduler_type, _OWNER_ATTRIBUTE, arena)
    setattr(receiver_type, _OWNER_ATTRIBUTE, arena)


def root_capture_eligible(input_ids, positions, forward_batch):
    from .placement_reuse import normal_root_shape_key

    key = normal_root_shape_key(input_ids, positions, forward_batch)
    if key is None:
        return False
    counts = key[1]
    tokens = max(counts, default=0) if counts is not None else input_ids.numel()
    return tokens >= max(1, layer_dump._min_tokens())


def prepare_model_trace(runner, modules):
    """Freeze real model metadata at preparation, not at the first MoE layer."""
    if os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_DEFERRED", "0") != "1":
        return None
    if not layer_dump.enabled():
        raise ValueError("deferred tracing requires an explicit enabled diagnostic directory")
    import torch

    modules = tuple(modules)
    if not modules:
        raise ValueError("deferred tracing requires the actual ordered MoE manifest")
    first = modules[0]
    hidden_size, top_k, device = first.hidden_size, first.top_k, first.w13_weight.device
    if any(
            type(layer.hidden_size) is not int or type(layer.top_k) is not int or layer.hidden_size != hidden_size or layer.top_k != top_k
            or layer.w13_weight.device != device for layer in modules):
        raise ValueError("deferred trace preparation requires one declared geometry/device")
    root, requested_rows, max_files = layer_dump._config()
    first_batch = int(os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_FIRST_BATCH", "1"))
    max_batches = min(32, max_files // len(modules))
    if max_batches < 1:
        raise ValueError("diagnostic file budget cannot hold a complete MoE frame")
    full_rows = os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_FULL_ROWS", "0") == "1"
    row_capacity = requested_rows if full_rows else min(layer_dump.TOKENS_LIMIT, requested_rows)
    arena = layer_dump.DeferredOfficialTrace(
        root,
        layers=tuple(layer.layer_id for layer in modules),
        hidden_size=hidden_size,
        top_k=top_k,
        dtype=runner.dtype,
        device=device,
        rank=torch.distributed.get_rank(),
        tokens_limit=row_capacity,
        full_rows=full_rows,
        max_bytes=(512 << 20) if full_rows else (256 << 20),
        max_batches=max_batches,
        first_batch=first_batch,
    )
    install_scheduler_completion_hooks(arena)
    return arena
