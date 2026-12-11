"""Record why a ProbeEP prefill layer ran the official DeepEP body instead.

The ProbeEP wrapper returns the official result at several points: decode, a
warmup pass, a dispatcher that is not the normal impl, or the natural-safe
fallback.  From the outside those cases look exactly like a healthy run - same
logits, no error, just no ``SGLANG_NORMAL_PREFILL_AUDIT`` lines - so a run can
silently measure the official path while claiming to measure ProbeEP.

This module makes every such return self-documenting.  It is inert unless
``PROBEEP_NORMAL_PATH_TRACE=1``, and it prints once per (rank, reason), so the
trace costs one line per distinct fallback instead of one per layer.
"""

from __future__ import annotations

import json
import os
import threading
import time
import hashlib
from contextvars import ContextVar

_EXECUTION = ContextVar("probeep_execution_audit", default=None)
_PRECISION_FORWARD = ContextVar("probeep_precision_forward", default=None)
_DISTRIBUTED_COVERAGE = ()
DISTRIBUTED_AUDIT_APIS = (
    "all_reduce",
    "all_gather_into_tensor",
    "all_gather_object",
    "all_gather",
    "broadcast",
    "broadcast_object_list",
    "barrier",
    "batch_isend_irecv",
    "reduce",
    "reduce_scatter_tensor",
    "all_to_all_single",
)

_REASONS: dict[tuple, dict] = {}
_LOCK = threading.Lock()


def enabled() -> bool:
    return os.environ.get("PROBEEP_NORMAL_PATH_TRACE") == "1"


def reset() -> None:
    with _LOCK:
        _REASONS.clear()


def records() -> dict[tuple, dict]:
    with _LOCK:
        return dict(_REASONS)


def note(reason: str, rank: int | None = None, layer: int | None = None, **extra) -> bool:
    """Record one fallback; return True when this call printed a new line."""
    execution = _EXECUTION.get()
    if execution is not None:
        execution["rank"] = rank
        execution["layer"] = layer
        if reason not in execution["reasons"]:
            execution["reasons"].append(reason)
    if not enabled():
        return False
    key = (rank, reason)
    with _LOCK:
        if key in _REASONS:
            _REASONS[key]["count"] += 1
            return False
        record = dict(rank=rank, reason=reason, layer=layer, count=1)
        record.update(extra)
        _REASONS[key] = record
    print("SGLANG_NORMAL_OFFICIAL_PATH " + json.dumps(record), flush=True)
    return True


def _snapshot(runtime):
    if runtime is None:
        return {}
    counters = {name: getattr(runtime, name, None) for name in ("dynamic_plan_calls", "static_plan_calls")}
    for name, value in getattr(runtime, "normal_stage_counters", {}).items():
        counters["stage:" + name] = value
    for name, value in getattr(runtime, "normal_route_ns", {}).items():
        counters["route_ns:" + name] = value
    return {name: value for name, value in counters.items() if type(value) is int}


def resident_placement_state(runtime):
    cache = getattr(runtime, "cache", None)
    residents = getattr(cache, "residents", None)
    if type(residents) not in (list, tuple) or not residents:
        return None
    if any(type(row) not in (list, tuple) or any(type(expert) is not int for expert in row) for row in residents):
        return None
    world = getattr(cache, "world_size", None)
    slots = getattr(cache, "replica_slots", None)
    if (type(world) is not int or type(slots) is not int or len(residents) != world or any(len(row) != slots for row in residents)):
        return None
    fields = {
        "placement_generation": getattr(runtime, "placement_generation", None),
        "cache_generation": getattr(cache, "generation", None),
        "placement_version": getattr(runtime, "placement_version", None),
        "cache_weight_version": getattr(cache, "weight_version", None),
    }
    if any(type(value) is not int for value in fields.values()):
        return None
    fields.update(
        layout_sha256=hashlib.sha256(json.dumps(residents).encode()).hexdigest(),
        replica_count=sum(expert >= 0 for row in residents for expert in row),
        scope="committed_host_replica_table_not_device_hit_rate",
    )
    return fields


def begin_execution(runtime=None):
    """Diagnostics only: no tensor values, device events, or distributed calls."""
    if not enabled():
        return None
    return _EXECUTION.set({
        "started": time.perf_counter(),
        "before": _snapshot(runtime),
        "reasons": [],
        "wrapper_collectives": {},
        "rank": None,
        "layer": None,
        "variant": None,
        "batch_identity": None,
        "runtime_result": False,
        "distributed_api_coverage": _DISTRIBUTED_COVERAGE,
        "distributed_api_calls": {},
        "distributed_api_sites": {},
        "distributed_operand_devices": {},
    })


def execution_identity(variant, batch_identity):
    state = _EXECUTION.get()
    if state is not None:
        state["variant"] = variant
        # Do not serialize arbitrary runtime objects or pointer identities.
        state["batch_identity"] = batch_identity if type(batch_identity) is int else None


def execution_forward_context(forward_batch, epoch=None):
    state = _EXECUTION.get()
    if state is None or forward_batch is None:
        return
    current_mode = getattr(forward_batch, "forward_mode", None)
    original_mode = getattr(forward_batch, "_original_forward_mode", None)
    mode = original_mode if original_mode is not None else current_mode
    name = mode if type(mode) is str else getattr(mode, "name", None)
    current_name = (current_mode if type(current_mode) is str else getattr(current_mode, "name", None))
    current_size = getattr(forward_batch, "batch_size", None)
    original_size = getattr(forward_batch, "_original_batch_size", None)
    size = original_size if original_size is not None else current_size
    state["forward_mode"] = name if type(name) is str else None
    state["forward_batch_size"] = size if type(size) is int and size >= 0 else None
    state["forward_mode_after_padding"] = current_name if type(current_name) is str else None
    state["forward_batch_size_after_padding"] = (current_size if type(current_size) is int and current_size >= 0 else None)
    state["forward_context_scope"] = ("native_pre_padding_backup" if original_mode is not None else "current_mode_no_native_backup")
    state["forward_epoch"] = epoch if type(epoch) is int and epoch >= 0 else None


def collective_submitted(name):
    state = _EXECUTION.get()
    if state is not None:
        counts = state["wrapper_collectives"]
        counts[name] = counts.get(name, 0) + 1


def register_distributed_coverage(names):
    global _DISTRIBUTED_COVERAGE
    _DISTRIBUTED_COVERAGE = tuple(sorted(set(names)))


def distributed_submitted(name, site=None, operand_device=None):
    state = _EXECUTION.get()
    if state is not None:
        counts = state["distributed_api_calls"]
        counts[name] = counts.get(name, 0) + 1
        if site is not None:
            sites = state["distributed_api_sites"].setdefault(name, {})
            sites[site] = sites.get(site, 0) + 1
        devices = state["distributed_operand_devices"].setdefault(name, {})
        key = operand_device if isinstance(operand_device, str) else "non_tensor_or_unknown"
        devices[key] = devices.get(key, 0) + 1


def begin_precision_forward(observer):
    return _PRECISION_FORWARD.set(observer)


def end_precision_forward(token):
    _PRECISION_FORWARD.reset(token)


def _dispatch_count_sums(runtime, counts):
    home, slots = getattr(runtime, "home", None), getattr(runtime, "slots", None)
    if (type(home) is not int or type(slots) is not int or not 0 < home <= slots or type(counts) not in (list, tuple)
            or len(counts) != slots or any(type(value) is not int or value < 0 for value in counts)):
        return None
    return tuple(counts), sum(counts[:home]), sum(counts[home:])


def dispatch_observed(runtime, counts, submitted=False):
    if submitted:
        observer = _PRECISION_FORWARD.get()
        if observer is not None:
            home, slots = getattr(runtime, "home", None), getattr(runtime, "slots", None)
            sums = _dispatch_count_sums(runtime, counts)
            valid = sums is not None
            observer.note_precision_dispatch(
                dict(layer=getattr(runtime, "diagnostic_layer", None),
                     rank=getattr(runtime, "rank", None),
                     world=getattr(runtime, "world", None),
                     home=home,
                     slots=slots,
                     valid=valid,
                     reason=None if valid else "missing_or_invalid_CPU_dispatch_counts",
                     root_proposal_hit=bool(getattr(runtime, "_normal_root_proposal_hit", False)),
                     counts_host_handoff=bool(getattr(runtime, "_normal_counts_host_handoff_used", False)),
                     home_padded_rows=sums[1] if valid else None,
                     replica_padded_rows=sums[2] if valid else None))
        return
    state = _EXECUTION.get()
    if state is None:
        return
    state["dispatch_observations"] = state.get("dispatch_observations", 0) + 1
    sums = _dispatch_count_sums(runtime, counts)
    if sums is None:
        state["received_expert_rows"] = None
        state["received_home_rows_reported"] = None
        state["received_replica_rows_reported"] = None
        return
    state["received_expert_rows"], state["received_home_rows_reported"], state["received_replica_rows_reported"] = sums


def runtime_completed(mode, copied):
    state = _EXECUTION.get()
    if state is not None:
        state["runtime_result"] = True
        state["execution_mode"] = mode
        # Unknown device-side accounting stays unknown, never force .item().
        state["migration_bytes"] = copied if type(copied) is int and copied >= 0 else None


def finish_execution(token, runtime=None, error=None):
    if token is None:
        return None
    state = _EXECUTION.get()
    _EXECUTION.reset(token)
    after = _snapshot(runtime)
    delta = {}
    for name, value in after.items():
        change = value - state["before"].get(name, 0)
        delta[name] = change if change >= 0 else None
    reasons = state["reasons"]
    path = "unknown"
    if state["runtime_result"]:
        copied = state.get("migration_bytes")
        mode = state.get("execution_mode")
        if copied is not None and copied > 0:
            path = "migrating"
        elif (copied == 0 and delta.get("route_ns:owner", 0) > 0
              and all(delta.get("route_ns:" + name, 0) == 0 for name in ("slots", "map", "cached"))):
            path = "fallback"
        elif (copied == 0 and any(delta.get("route_ns:" + name, 0) > 0 for name in ("slots", "map", "cached"))
              and mode in ("official_normal_replica_slots", "official_normal_prefetched_slots")):
            path = "resident"
        elif mode in ("official_normal_counts_gate", "official_normal_imbalance_gate"):
            path = "fallback"
    elif "deepep_arm" in reasons or "decode_body" in reasons:
        path = "direct"
    elif any(reason.startswith("gate_") or reason in ("natural_safe_fallback", "dispatcher_impl") for reason in reasons):
        path = "fallback"
    collective_names = (
        "stage:metadata_owner_all_reduce",
        "stage:metadata_all_gather",
        "stage:migration_all_reduce",
    )
    extra_collectives = sum(state["wrapper_collectives"].values())
    if state["runtime_result"]:
        if all(delta.get(name) is not None for name in collective_names):
            extra_collectives += sum(delta[name] for name in collective_names)
        else:
            extra_collectives = None
    if error is not None:
        extra_collectives = None
    observed_calls = state["distributed_api_calls"]
    observed_collectives = (sum(value for name, value in observed_calls.items() if name != "batch_isend_irecv")
                            if set(DISTRIBUTED_AUDIT_APIS).issubset(state["distributed_api_coverage"]) and error is None else None)
    record = {
        "schema":
        "probeep_execution_audit_v1",
        "rank":
        state["rank"],
        "layer":
        state["layer"],
        "variant":
        state["variant"],
        "batch_identity":
        state["batch_identity"],
        "forward_mode":
        state.get("forward_mode"),
        "forward_batch_size":
        state.get("forward_batch_size"),
        "forward_epoch":
        state.get("forward_epoch"),
        "forward_mode_after_padding":
        state.get("forward_mode_after_padding"),
        "forward_batch_size_after_padding":
        state.get("forward_batch_size_after_padding"),
        "forward_context_scope":
        state.get("forward_context_scope"),
        "path_state":
        path,
        "status":
        "failed" if error is not None else "completed",
        "error_type":
        error,
        "reasons":
        reasons,
        "execution_mode":
        state.get("execution_mode"),
        "resident_placement": (resident_placement_state(runtime) if state["runtime_result"] else None),
        "replica_hit_tokens":
        None,
        "received_expert_rows_reported":
        state.get("received_expert_rows"),
        "received_home_rows_reported":
        state.get("received_home_rows_reported"),
        "received_replica_rows_reported":
        state.get("received_replica_rows_reported"),
        "dispatch_observations":
        state.get("dispatch_observations", 0),
        "received_rows_scope":
        "last_native_dispatch_cpu_counts_padding_semantics_not_inferred",
        "migration_bytes": (state.get("migration_bytes") if state["runtime_result"] else 0 if path in ("direct", "fallback") else None),
        "migration_bytes_scope": ("runtime_reported_payload_not_unique_link_bytes" if state["runtime_result"] else "no_runtime_transfer"),
        "planner_calls": (delta.get("stage:planner_plan") if state["runtime_result"] else 0),
        "planner_api_calls": (sum(delta[name] for name in ("dynamic_plan_calls", "static_plan_calls")) if all(
            delta.get(name) is not None for name in ("dynamic_plan_calls", "static_plan_calls")) else None),
        "extra_collective":
        observed_collectives,
        "extra_collective_lower_bound":
        extra_collectives,
        "distributed_api_submissions":
        observed_calls,
        "distributed_api_call_sites":
        state["distributed_api_sites"],
        "distributed_operand_devices":
        state["distributed_operand_devices"],
        "distributed_api_coverage":
        state["distributed_api_coverage"],
        "p2p_batch_submissions":
        (observed_calls.get("batch_isend_irecv", 0) if "batch_isend_irecv" in state["distributed_api_coverage"] else None),
        "collective_coverage": ("declared_python_distributed_apis_not_native_device_ops"
                                if state["distributed_api_coverage"] else "wrapper_complete_runtime_partial"),
        "fallback_count":
        int(path == "fallback"),
        "cross_migration_bytes": (0 if error is None and (path in ("direct", "fallback", "resident") and
                                                          (not state["runtime_result"] or state.get("migration_bytes") == 0)) else None),
        "wrapper_collective_submissions":
        state["wrapper_collectives"],
        "runtime_counter_deltas":
        delta,
        "host_elapsed_ms": (time.perf_counter() - state["started"]) * 1000,
        "timing_scope":
        "host_submission_not_device_completion",
        "instrumented":
        True,
    }
    print("SGLANG_NORMAL_EXECUTION_AUDIT " + json.dumps(record), flush=True)
    return record
