"""Bounded per-layer output dumps, for G4 localisation.

G4 has to answer "which layer, and did FP8 introduce it", which needs the same
layer's output from two arms.  The audit records carry counters, not tensors, and
the existing FP8 dump captures the *input* quantisation of the hot path only, so
neither can localise a divergence.

The dump is deliberately bounded and opt-in: it writes a slice of the first tokens
(activations are tokens x hidden, so a whole layer per rank is hundreds of
kilobytes and would otherwise turn a measurement into a disk benchmark) plus the
shape and a digest of the full tensor so a reader can tell a truncated record from
a different tensor.  Nothing here runs unless PROBEEP_NORMAL_LAYER_DUMP is set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import pickle
from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING

from .deferred_layer_dump import DeferredOfficialTrace

if TYPE_CHECKING:
    import torch

_adapter_entry = ContextVar("probeep_official_adapter_entry", default=None)
_executor_capture = ContextVar("probeep_executor_boundary_capture", default=None)
_executor_patch_lock = None

TOKENS_LIMIT = 64
DEFAULT_MAX_FILES = 256
# Only dump batches at least this wide.  A warmup or single-token call reaches the
# same layer first, and write-once then kept that one-token sample: the first G4
# attempt compared a [1, 4096] official record against a [64, 4096] ProbeEP one
# and every layer reported SHAPE instead of a distance.
DEFAULT_MIN_TOKENS = 32


def enabled():
    value = os.environ.get("PROBEEP_NORMAL_LAYER_DUMP", "")
    return value.strip() not in ("", "0")


def selected_layer(layer):
    """Return whether a diagnostic layer filter admits this layer."""
    value = os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_LAYER", "")
    return not value or (value.isdigit() and int(value) == int(layer))


def _config():
    root = os.environ.get("PROBEEP_NORMAL_LAYER_DUMP", "")
    try:
        limit = int(os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_TOKENS", TOKENS_LIMIT))
    except ValueError:
        limit = TOKENS_LIMIT
    try:
        max_files = int(os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_MAX", DEFAULT_MAX_FILES))
    except ValueError:
        max_files = DEFAULT_MAX_FILES
    return root, max(1, limit), max(1, max_files)


def _min_tokens():
    try:
        return int(os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_MIN_TOKENS", DEFAULT_MIN_TOKENS))
    except ValueError:
        return DEFAULT_MIN_TOKENS


TAIL_ROWS = 8


def _tail_requested():
    return os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_TAIL", "1") != "0"


def digest_of(tensor, rows=8):
    """Fingerprint the layer *input* so a pair can be proved to be the same call.

    Write-once keeps the first wide enough call per (arm, rank, layer), and the
    two arms need not reach a layer for the first time on the same request: the
    first G4 table reported rel-L2 1.33 on layer 1 and exactly 0.0 on layers 2-47,
    which is what two different prompts look like, not what two quantisers look
    like.  Carrying the input fingerprint makes that detectable instead of
    silently averaged into a layer ranking.
    """
    import torch

    full = tensor.detach()
    if full.dim() == 1:
        full = full.unsqueeze(0)
    count = max(1, int(rows))
    # The last rows are the ones that produce the logits.  Fingerprinting the
    # head said the arms agreed on 46 layers while their first-token
    # distributions differed by 2.115 nat: the rows that matter were never in the
    # sample.
    part = full[-count:] if _tail_requested() else full[:count]
    return hashlib.sha256(part.to("cpu").to(torch.float32).contiguous().numpy().tobytes()).hexdigest()


def path_for(root, variant, rank, layer):
    return pathlib.Path(root) / f"{variant}_rank{int(rank)}_layer{int(layer)}.pt"


def dump(
    root,
    variant,
    rank,
    layer,
    tensor,
    *,
    mode=None,
    tokens_limit=TOKENS_LIMIT,
    max_files=DEFAULT_MAX_FILES,
    input_digest=None,
):
    """Write one bounded record.  Returns the path, or None when it was refused.

    Refuses rather than growing without limit: an uncapped dump inside a loop
    over 47 layers and 8 ranks fills a disk and then the run fails for a reason
    that has nothing to do with what was being measured.
    """
    if not selected_layer(layer):
        return None
    directory = pathlib.Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    if len(list(directory.glob("*.pt"))) >= max_files:
        return None
    import torch

    rows_now = int(tensor.shape[0]) if tensor.dim() > 1 else 1
    if rows_now < _min_tokens():
        return None
    target = path_for(directory, variant, rank, layer)
    # Write once per (variant, rank, layer).  A layer executes for every request
    # in the batch, so writing unconditionally means tens of thousands of
    # torch.save calls and turns a timing run into a disk benchmark; the first
    # execution of each layer is the sample G4 needs.
    if target.exists() and os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_OVERWRITE", "0") != "1":
        return target
    rows = tensor.detach()
    if rows.dim() == 1:
        rows = rows.unsqueeze(0)
    full = rows.to("cpu")
    digest = hashlib.sha256(full.to(torch.float32).numpy().tobytes()).hexdigest()
    slice_ = (full[-int(tokens_limit):] if _tail_requested() else full[:int(tokens_limit)]).contiguous()
    # `mode` is the arm's arithmetic (fp8 or bf16), recorded explicitly: the
    # output of an fp8 compute path is a bf16 tensor, so the tensor's own dtype
    # cannot tell the arms apart - which is exactly the question G4 asks.
    torch.save(
        {
            "variant": str(variant),
            "rank": int(rank),
            "layer": int(layer),
            "mode": None if mode is None else str(mode),
            "shape": list(full.shape),
            "tokens_dumped": int(slice_.shape[0]),
            "dtype": str(full.dtype).replace("torch.", ""),
            "input_digest": input_digest,
            "digest": digest,
            "values": slice_,
        },
        target,
    )
    return target


def dump_boundary(root, name, rank, layer, fields, *, mode=None, metadata=None):
    """Save bounded CPU boundary tensors for one selected diagnostic layer."""
    if not enabled() or not selected_layer(layer):
        return None
    directory = pathlib.Path(root)
    _validate_capture_name(name)
    target = directory / f"{name}_rank{int(rank)}_layer{int(layer)}.pt"
    if target.exists() and os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_OVERWRITE", "0") != "1":
        return target
    frame = _new_boundary_frame(directory, target)
    torch = frame["torch"]
    owned = {}
    for key, value in fields.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"boundary field {key} is not a tensor")
        owned[key] = _boundary_snapshot(value, frame, f"fields.{key}")
    _save_boundary_record(
        frame, {
            "name": name,
            "rank": int(rank),
            "layer": int(layer),
            "mode": mode,
            "fields": owned,
            "metadata": metadata,
            "tensor_metadata": frame["tensor_metadata"],
            "scope": "diagnostic_same_input_actual_vs_home_boundary",
        })
    return target


class BoundaryCaptureBudgetError(RuntimeError):
    """A requested complete diagnostic record exceeds its declared quota."""


def _validate_capture_name(name):
    if (not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name):
        raise ValueError("boundary capture name must be one file-name component")


def _boundary_quota(frame, serialized_bytes=None):
    directory, target = frame["directory"], frame["target"]
    files = list(directory.rglob("*.pt")) if directory.exists() else []
    other_files = [path for path in files if path != target]
    if len(other_files) >= frame["max_files"]:
        raise BoundaryCaptureBudgetError(f"boundary capture max files exceeded: {len(other_files)} >= {frame['max_files']}")
    existing_bytes = sum(path.stat().st_size for path in other_files)
    total_limit = frame["file_bytes"] * frame["max_files"]
    additional = 1 if serialized_bytes is None else serialized_bytes
    if existing_bytes + additional > total_limit:
        raise BoundaryCaptureBudgetError(f"boundary capture total bytes exceeded: {existing_bytes + additional} > {total_limit}")
    if serialized_bytes is not None and serialized_bytes > frame["file_bytes"]:
        raise BoundaryCaptureBudgetError(f"boundary capture serialized file bytes exceeded: {serialized_bytes} > {frame['file_bytes']}")
    return total_limit - existing_bytes


def _new_boundary_frame(directory, target):
    # Reuse the existing file-count and dispatch byte settings. The byte limit
    # applies to each complete record; the total limit is max_files * file_bytes.
    _, _, max_files = _config()
    file_bytes = _dispatch_dump_limit()
    frame = {
        "directory": directory,
        "target": target,
        "max_files": max_files,
        "file_bytes": file_bytes,
        "remaining": file_bytes,
        "tensor_metadata": {}
    }
    frame["remaining"] = min(file_bytes, _boundary_quota(frame))
    import torch

    frame["torch"] = torch
    return frame


def _tensor_layout(value):
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "data_ptr": int(value.data_ptr()),
        "storage_offset": int(value.storage_offset())
    }


def _boundary_snapshot(value, frame, path, depth=0):
    if depth > 16:
        raise ValueError("boundary capture nesting exceeds 16 levels")
    torch = frame["torch"]
    if isinstance(value, torch.Tensor):
        byte_count = value.numel() * value.element_size()
        if byte_count > frame["remaining"]:
            # Check shape metadata before detach/copy: a hot expert can have
            # >1 GiB of rows, and a rejected capture must not copy that payload.
            raise BoundaryCaptureBudgetError(f"boundary capture tensor bytes exceeded at {path}: "
                                             f"{byte_count} > remaining {frame['remaining']}; coverage incomplete")
        frame["remaining"] -= byte_count
        frame["tensor_metadata"][path] = _tensor_layout(value)
        return value.detach().to("cpu").contiguous().clone()
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        byte_count = len(value.encode("utf-8"))
        if byte_count > frame["remaining"]:
            raise BoundaryCaptureBudgetError(f"boundary capture string bytes exceeded at {path}")
        frame["remaining"] -= byte_count
        return value
    if isinstance(value, dict):
        if any(not isinstance(key, (str, int)) for key in value):
            raise TypeError("boundary capture dictionary keys must be strings or integers")
        return {key: _boundary_snapshot(item, frame, f"{path}.{key}", depth + 1) for key, item in value.items()}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return {
            "namedtuple": type(value).__name__,
            "fields": {
                name: _boundary_snapshot(item, frame, f"{path}.{name}", depth + 1)
                for name, item in zip(value._fields, value)
            }
        }
    if isinstance(value, (tuple, list)):
        items = [_boundary_snapshot(item, frame, f"{path}[{index}]", depth + 1) for index, item in enumerate(value)]
        return tuple(items) if isinstance(value, tuple) else items
    # Events and opaque transport objects are recorded by type, never traversed.
    return {"opaque_type": f"{type(value).__module__}.{type(value).__qualname__}"}


def _save_boundary_record(frame, record):
    import fcntl
    import io
    import tempfile

    stream = io.BytesIO()
    frame["torch"].save(record, stream)
    serialized = stream.getbuffer()
    directory, target = frame["directory"], frame["target"]
    # Fail before creating even a temporary payload when the file is too large.
    _boundary_quota(frame, len(serialized))
    directory.mkdir(parents=True, exist_ok=True)
    # Rank processes can share a root. Serialize the final quota check and
    # atomic commit so concurrent captures cannot overrun the file-count cap.
    with (directory / ".boundary-capture.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _boundary_quota(frame, len(serialized))
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".boundary-", delete=False) as output:
            temporary = pathlib.Path(output.name)
            try:
                output.write(serialized)
                output.close()
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)


def executor_capture_size_estimate(*, source_rows, recv_rows, compact_rows, hidden, intermediate, topk=8):
    """Raw-byte lower bound for source, two FP8 GEMMs, gather, and final output.

    This includes repeated stage snapshots. Native handle/dispatch observations,
    weight layout metadata and serialization overhead must be budgeted on top.
    No tensor or device access is performed.
    """
    values = (source_rows, recv_rows, compact_rows, hidden, intermediate, topk)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("capture shape dimensions must be nonnegative integers")
    if hidden <= 0 or intermediate <= 0 or topk <= 0 or hidden % 128 or intermediate % 128:
        raise ValueError("FP8 capture requires positive dimensions divisible by scale group 128")
    parts = {
        "source_ids_gates": source_rows * (hidden * 2 + topk * 12),
        "gemm1": compact_rows * (hidden + hidden // 128 * 4 + 4 + intermediate * 4),
        "gemm2": compact_rows * (intermediate + intermediate // 128 * 4 + 4 + hidden * 2),
        "gather": compact_rows * hidden * 2 + recv_rows * (topk * 12 + hidden * 2),
        "combined_output": source_rows * hidden * 2,
    }
    return {
        "raw_tensor_bytes_lower_bound": sum(parts.values()),
        "parts": parts,
        "scope": "two_contiguous_fp8_gemms_plus_gather_without_dispatch_handle_or_serialization"
    }


def executor_capture_active():
    """Return whether boundary payload construction is currently requested."""
    return _executor_capture.get() is not None


def observe_executor_boundary(name, payload):
    """Snapshot a payload only within the current scoped executor capture."""
    frame = _executor_capture.get()
    if frame is None:
        return
    _validate_capture_name(name)
    index = len(frame["record"]["boundaries"])
    owned = _boundary_snapshot(payload, frame, f"boundaries[{index}].{name}")
    frame["record"]["boundaries"].append({"name": name, "payload": owned})


def _gemm_argument(args, kwargs, position, names):
    if len(args) > position:
        return args[position]
    for name in names:
        if name in kwargs:
            return kwargs[name]
    raise TypeError(f"boundary capture cannot locate GEMM argument {names[0]}")


def capture_executor_call(invoke, source, ids, gates, *, metadata):
    """Capture one actual/home executor call; return its exact original result.

    GPU-to-CPU copies synchronize diagnostic boundaries. This is never a
    performance measurement or a complete coverage claim without its manifest.
    Module imports and temporary patches occur only for an enabled selected layer.
    """
    if not enabled():
        return invoke()
    if not selected_layer(metadata["layer"]):
        return invoke()
    if _executor_capture.get() is not None:
        raise RuntimeError("nested executor captures are unsupported")
    for key in ("rank", "layer", "call"):
        if type(metadata.get(key)) is not int or metadata[key] < 0:
            raise ValueError(f"executor capture requires nonnegative integer {key}")
    if metadata.get("role") not in ("actual", "home"):
        raise ValueError("executor capture role must be actual or home")
    generation = metadata.get("root_generation")
    if generation is not None and (type(generation) is not int or generation < 0):
        raise ValueError("executor capture root_generation must be a nonnegative integer or None")
    root, _, _ = _config()
    name = (f"executor_{metadata['role']}_call{metadata['call']}_rank{metadata['rank']}"
            f"_layer{metadata['layer']}_root{generation}")
    target = pathlib.Path(root) / (name + ".pt")
    if target.exists():
        raise FileExistsError(f"executor capture already exists: {target}; refusing stale coverage")
    frame = _new_boundary_frame(pathlib.Path(root), target)
    record = {
        "metadata": dict(metadata),
        "boundaries": [],
        "complete": False,
        "scope": "diagnostic_executor_GPU_to_CPU_snapshots_not_performance",
        "coverage": {
            "gemms": 0,
            "ep_gather": 0
        },
        "quota": {
            "file_bytes": frame["file_bytes"],
            "max_files": frame["max_files"],
            "total_bytes": frame["file_bytes"] * frame["max_files"]
        }
    }
    frame["record"] = record
    record["inputs"] = _boundary_snapshot({"source": source, "ids": ids, "gates": gates}, frame, "inputs")
    import importlib
    import threading

    global _executor_patch_lock
    if _executor_patch_lock is None:
        _executor_patch_lock = threading.Lock()
    if not _executor_patch_lock.acquire(blocking=False):
        raise RuntimeError("another executor capture owns the temporary module patches")
    restored = []
    token = _executor_capture.set(frame)
    try:
        deep_gemm = importlib.import_module("sglang.srt.layers.deep_gemm_wrapper")
        ep_moe = importlib.import_module("sglang.kernels.ops.moe.ep_moe_kernels")
        original_gemm = deep_gemm.grouped_gemm_nt_f8f8bf16_contig
        original_gather = ep_moe.ep_gather

        def gemm(*args, **kwargs):
            if _executor_capture.get() is not frame:
                return original_gemm(*args, **kwargs)
            lhs = _gemm_argument(args, kwargs, 0, ("a", "lhs", "a_fp8"))
            weights = _gemm_argument(args, kwargs, 1, ("b", "rhs", "b_fp8"))
            output = _gemm_argument(args, kwargs, 2, ("d", "out", "output", "c"))
            m_indices = _gemm_argument(args, kwargs, 3, ("m_indices", ))
            number = record["coverage"]["gemms"] + 1
            observe_executor_boundary(f"gemm{number}_input", {"activation": lhs, "m_indices": m_indices})
            banks = weights if isinstance(weights, (tuple, list)) else (weights, )
            record.setdefault("weight_banks", []).append({
                "gemm": number,
                "parts": [_tensor_layout(value) for value in banks],
                "kwargs": {
                    key: value
                    for key, value in kwargs.items() if isinstance(value, (type(None), bool, int, float, str))
                }
            })
            result = original_gemm(*args, **kwargs)
            observe_executor_boundary(f"gemm{number}_output", output)
            record["coverage"]["gemms"] = number
            return result

        def gather(*args, **kwargs):
            if _executor_capture.get() is not frame:
                return original_gather(*args, **kwargs)
            names = (("hidden_states", "input"), ("topk_ids", ), ("topk_weights", ), ("output_index", ), ("gather_out", "output", "out"))
            values = [_gemm_argument(args, kwargs, index, aliases) for index, aliases in enumerate(names)]
            observe_executor_boundary("ep_gather_input", dict(zip(("expert_output", "local_ids", "gates", "output_index"), values[:4])))
            result = original_gather(*args, **kwargs)
            observe_executor_boundary("ep_gather_output_pre_native_combine", values[4])
            record["coverage"]["ep_gather"] += 1
            return result

        deep_gemm.grouped_gemm_nt_f8f8bf16_contig = gemm
        restored.append((deep_gemm, "grouped_gemm_nt_f8f8bf16_contig", original_gemm))
        ep_moe.ep_gather = gather
        restored.append((ep_moe, "ep_gather", original_gather))
        result = invoke()
        record["combined_output"] = _boundary_snapshot(result, frame, "combined_output")
        record["invocation_completed"] = True
        record["coverage"]["expected_contiguous_stages_observed"] = (record["coverage"]["gemms"] == 2
                                                                     and record["coverage"]["ep_gather"] == 1)
        names = {item["name"] for item in record["boundaries"]}
        required = {"dispatch_received", "before_native_combine", "after_native_combine"}
        missing = sorted(required - names)
        if record["coverage"]["gemms"] != 2:
            missing.append("exactly_two_contiguous_fp8_gemms")
        if record["coverage"]["ep_gather"] != 1:
            missing.append("exactly_one_ep_gather")
        if not any(item["name"] == "dispatch_received" and isinstance(item["payload"], dict) and item["payload"].get("handle") is not None
                   for item in record["boundaries"]):
            missing.append("dispatch_received.handle")
        record["missing_coverage"] = missing
        record["complete"] = not missing
    except BaseException as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)[:2048]}
        raise
    finally:
        for module, attribute, original in reversed(restored):
            setattr(module, attribute, original)
        _executor_capture.reset(token)
        _executor_patch_lock.release()
        record["tensor_metadata"] = frame["tensor_metadata"]
        # Incomplete records declare their missing coverage instead of turning a
        # setup error, fused bypass, or failed GEMM into a full-boundary pass.
        _save_boundary_record(frame, record)
    return result


_deferred_frame = ContextVar("probeep_deferred_official_frame", default=None)


def _frame_commit_path(directory, variant, rank, batch):
    return directory / f"{variant}_rank{rank}_batch{batch}.json"


def _cpu_owned_official_record(record):
    owned = dict(record)
    for key in DeferredOfficialTrace.fields:
        owned[key] = record[key].to("cpu").contiguous().clone()
    owned["timing_scope"] = "diagnostic_deferred_GPU_snapshot_lifecycle_CPU_drain_not_performance"
    return owned


def _persist_official_record(target, record, *, exclusive=False):
    import torch

    record.update(
        input_digest=_sample_digest(record["input_values"]),
        route_ids_digest=_sample_digest(record["topk_ids"]),
        route_weights_digest=_sample_digest(record["topk_weights"]),
        digest=_sample_digest(record["values"]),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with target.open("xb") as handle:
            torch.save(record, handle)
    else:
        torch.save(record, target)


def _official_trace_plan(source, topk_ids, topk_weights, metadata, capture_active):
    if not enabled() or capture_active():
        return None
    deferred = _deferred_frame.get()
    if deferred is not None and (deferred.state != "CAPTURING" or deferred.invalid_reason is not None):
        return None
    rows = int(source.shape[0])
    if rows < max(1, _min_tokens()):
        return None
    info = metadata()
    if not selected_layer(info["layer"]):
        return None
    if deferred is not None:
        return deferred.plan(source, topk_ids, topk_weights, info)
    if info.get("variant") not in ("deepep", "probeep") or any(
            type(info.get(key)) is not int or info[key] < 0 for key in ("rank", "layer", "batch")):
        raise ValueError("official trace requires explicit arm/rank/layer/batch metadata")
    root, requested_limit, max_files = _config()
    limit = min(TOKENS_LIMIT, requested_limit)
    directory = pathlib.Path(root) / "official" / f"rank{info['rank']}"
    target = directory / (f"{info['variant']}_rank{info['rank']}_layer{info['layer']}"
                          f"_batch{info['batch']}.pt")
    if directory.exists() and (target.exists() or len(list(directory.glob("*.pt"))) >= max_files):
        return None
    if (source.dim() != 2 or topk_ids.dim() != 2 or tuple(topk_weights.shape) != tuple(topk_ids.shape) or topk_ids.shape[0] != rows):
        raise ValueError("official trace requires aligned source and router tensors")
    start = max(0, rows - limit) if _tail_requested() else 0
    return {
        "info": info,
        "target": target,
        "shape": list(source.shape),
        "route_shape": list(topk_ids.shape),
        "start": start,
        "end": min(rows, start + limit),
    }


def _snapshot(tensor, plan, field):
    deferred = _deferred_frame.get()
    if deferred is not None:
        return deferred.snapshot(tensor, plan, field)
    return tensor.detach()[plan["start"]:plan["end"]].to("cpu").contiguous().clone()


def _sample_digest(tensor):
    import torch

    return hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()


def capture_adapter_call(
    invoke: Callable[[], object],
    source: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    metadata: Callable[[], dict],
    capture_active: Callable[[], bool],
) -> object:
    """Capture before gate work; one scoped record owner is completed by official."""
    plan = _official_trace_plan(source, topk_ids, topk_weights, metadata, capture_active)
    if plan is None:
        return invoke()
    if _adapter_entry.get() is not None:
        raise RuntimeError("nested adapter traces are unsupported")
    entry = {
        "plan": plan,
        "input_values": _snapshot(source, plan, "adapter_input_values"),
        "topk_ids": _snapshot(topk_ids, plan, "adapter_topk_ids"),
        "topk_weights": _snapshot(topk_weights, plan, "adapter_topk_weights"),
    }
    token = _adapter_entry.set(entry)
    try:
        return invoke()
    finally:
        _adapter_entry.reset(token)


def capture_official_call(
    invoke: Callable[[], object],
    source: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    metadata: Callable[[], dict],
    capture_active: Callable[[], bool],
) -> object:
    """Synchronous samples, not an unfenced-correctness or performance proof."""
    plan = _official_trace_plan(source, topk_ids, topk_weights, metadata, capture_active)
    if plan is None:
        return invoke()
    entry = _adapter_entry.get()
    deferred = _deferred_frame.get()
    if deferred is not None and entry is None:
        deferred.invalidate("deferred official trace lacks adapter entry")
        return invoke()
    if entry is not None:
        before = entry["plan"]
        if any(before[key] != plan[key] for key in ("info", "shape", "route_shape", "start", "end", "target")):
            if deferred is not None:
                deferred.invalidate("adapter and official trace identity or layout differs")
                return invoke()
            raise RuntimeError("adapter and official trace identity or layout differs")
    input_values = _snapshot(source, plan, "input_values")
    ids = _snapshot(topk_ids, plan, "topk_ids")
    weights = _snapshot(topk_weights, plan, "topk_weights")
    result = invoke()
    if list(result.shape) != plan["shape"]:
        if deferred is not None:
            deferred.invalidate("official trace output shape differs from source")
            return result
        raise ValueError("official trace output shape differs from source")
    output_values = _snapshot(result, plan, "values")
    record = dict(
        plan["info"],
        boundary="official_call",
        shape=plan["shape"],
        route_shape=plan["route_shape"],
        row_start=plan["start"],
        row_end=plan["end"],
        tokens_dumped=plan["end"] - plan["start"],
        dtype=str(source.dtype),
        output_dtype=str(result.dtype),
        hash_scope=plan.get("hash_scope", "sample_rows_only"),
        timing_scope="diagnostic_CPU_copy_sync_not_performance",
        input_values=input_values,
        topk_ids=ids,
        topk_weights=weights,
        values=output_values,
        adapter_entry_captured=entry is not None,
    )
    if entry is not None:
        for key in ("input_values", "topk_ids", "topk_weights"):
            record["adapter_" + key] = entry[key]
    if deferred is not None:
        deferred.append(plan, record)
    else:
        _persist_official_record(plan["target"], record)
    return result


def _dispatch_dump_enabled():
    value = os.environ.get("PROBEEP_NORMAL_DISPATCH_DUMP", "")
    return value.strip() not in ("", "0")


def _dispatch_dump_limit():
    try:
        return max(1, int(os.environ.get("PROBEEP_NORMAL_DISPATCH_DUMP_BYTES", str(32 << 20))))
    except ValueError:
        return 32 << 20


def _dispatch_tensor_snapshot(tensor, plan, *, budget):
    import torch

    if not isinstance(tensor, torch.Tensor):
        return None, budget
    value = tensor.detach()
    if value.device.type != "cpu":
        value = value.to("cpu")
    value = value.contiguous()
    if value.numel() * value.element_size() > budget:
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype).replace("torch.", ""),
            "device": str(tensor.device),
            "captured": False,
            "reason": "budget",
        }, budget
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype).replace("torch.", ""),
        "device": str(tensor.device),
        "captured": True,
        "values": value,
    }, budget - value.numel() * value.element_size()


def _dispatch_payload(value, plan, *, budget, depth=0):
    """Collect tensors from a dispatcher payload without traversing handles."""
    if depth > 2:
        return {"kind": type(value).__name__, "captured": False, "reason": "depth"}, budget
    import torch

    if isinstance(value, torch.Tensor):
        return _dispatch_tensor_snapshot(value, plan, budget=budget)
    if isinstance(value, (tuple, list)):
        items = []
        for index, item in enumerate(value):
            captured, budget = _dispatch_payload(item, plan, budget=budget, depth=depth + 1)
            if captured is not None:
                items.append((index, captured))
        return {"kind": type(value).__name__, "items": items}, budget
    if isinstance(value, dict):
        items = {}
        for key, item in value.items():
            if not isinstance(key, (str, int)):
                continue
            captured, budget = _dispatch_payload(item, plan, budget=budget, depth=depth + 1)
            if captured is not None:
                items[str(key)] = captured
        return {"kind": "dict", "items": items}, budget
    names = ("recv_x", "recv_topk_idx", "recv_topk_weights", "num_recv_tokens_per_expert", "x", "topk_idx", "topk_weights")
    items = {}
    for name in names:
        if hasattr(value, name):
            captured, budget = _dispatch_payload(getattr(value, name), plan, budget=budget, depth=depth + 1)
            if captured is not None:
                items[name] = captured
    if not items:
        return {"kind": type(value).__name__, "captured": False}, budget
    return {"kind": type(value).__name__, "items": items}, budget


def observe_dispatch_stage(stage, payload):
    """Persist one bounded S2/S3 payload beside the deferred official record.

    This is diagnostic-only and requires both the layer dump context and the
    explicit dispatch-dump switch. It records payload tensor shapes/dtypes and
    values when within budget; handles and transport internals are not guessed.
    """
    if not _dispatch_dump_enabled():
        return
    if stage not in ("dispatch_a", "dispatch_b"):
        raise ValueError("unsupported dispatch trace stage")
    entry = _adapter_entry.get()
    if entry is None:
        return
    plan = entry["plan"]
    target = pathlib.Path(plan["target"]).with_suffix(f".{stage}.pt")
    if target.exists() and os.environ.get("PROBEEP_NORMAL_DISPATCH_DUMP_OVERWRITE", "0") != "1":
        return
    payload, _ = _dispatch_payload(payload, plan, budget=_dispatch_dump_limit())
    target.parent.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save(
        {
            "variant": plan["info"]["variant"],
            "rank": plan["info"]["rank"],
            "layer": plan["info"]["layer"],
            "batch": plan["info"]["batch"],
            "stage": stage,
            "shape": plan["shape"],
            "route_shape": plan["route_shape"],
            "row_start": plan["start"],
            "row_end": plan["end"],
            "hash_scope": plan.get("hash_scope", "sample_rows_only"),
            "timing_scope": "diagnostic_CPU_copy_sync_not_performance",
            "payload": payload,
        }, target)


def compare_official_batches(
    root,
    *,
    rank,
    layers,
    left_batch,
    right_batch,
    require_adapter_entry=False,
    left_variant="deepep",
    right_variant="probeep",
):
    """Compare trusted local captures; no sample equality is a full G2 proof."""
    import torch

    if left_variant not in ("deepep", "probeep") or right_variant not in ("deepep", "probeep"):
        raise ValueError("official comparison requires actual deepep/probeep variants")

    ordered = tuple(layers)
    if (not ordered or any(type(value) is not int or value < 0 for value in ordered) or len(set(ordered)) != len(ordered)
            or any(type(value) is not int or value < 0 for value in (rank, left_batch, right_batch))):
        raise ValueError("official comparison requires explicit rank/layers/batch IDs")
    directory = pathlib.Path(root) / "official" / f"rank{rank}"
    pairs = []
    for layer in ordered:
        records = []
        for variant, batch in ((left_variant, left_batch), (right_variant, right_batch)):
            path = directory / f"{variant}_rank{rank}_layer{layer}_batch{batch}.pt"
            if not path.is_file():
                raise ValueError("incomplete official trace: missing " + path.name)
            record = load(path)
            if record.get("timing_scope", "").startswith("diagnostic_deferred_"):
                commit_path = _frame_commit_path(directory, variant, rank, batch)
                if not commit_path.is_file():
                    raise ValueError("incomplete deferred trace: missing frame commit")
                commit = json.loads(commit_path.read_text())
                expected = {
                    "complete": True,
                    "variant": variant,
                    "rank": rank,
                    "batch": batch,
                    "layers": list(ordered),
                    "snapshot_generation": record.get("snapshot_generation"),
                }
                if any(commit.get(key) != value for key, value in expected.items()):
                    raise ValueError("deferred trace frame identity, manifest or generation differs")
            if any(
                    record.get(key) != value for key, value in {
                        "variant": variant,
                        "batch": batch,
                        "rank": rank,
                        "layer": layer,
                        "boundary": "official_call",
                    }.items()):
                raise ValueError("official trace identity or scope differs")
            if record.get("hash_scope") not in ("sample_rows_only", "full_logical_tensor"):
                raise ValueError("unsupported official trace coverage scope")
            records.append(record)
        left, right = records
        for record in records:
            if record.get("hash_scope") == "full_logical_tensor" and (record.get("row_start") != 0
                                                                      or record.get("row_end") != record["shape"][0]):
                raise ValueError("full logical tensor coverage is incomplete")
            count = record.get("tokens_dumped")
            if (type(count) is not int or count <= 0 or type(record.get("row_start")) is not int or type(record.get("row_end")) is not int
                    or record["row_start"] < 0 or record["row_end"] - record["row_start"] != count):
                raise ValueError("official trace has an invalid or empty row interval")
            shape, routes = record.get("shape"), record.get("route_shape")
            if (type(shape) is not list or type(routes) is not list or len(shape) != 2 or len(routes) != 2
                    or any(type(v) is not int or v <= 0 for v in (*shape, *routes)) or shape[0] != routes[0]
                    or record["row_end"] > shape[0]):
                raise ValueError("official trace geometry or row bounds are invalid")
        for key in (
                "shape",
                "route_shape",
                "row_start",
                "row_end",
                "tokens_dumped",
                "mode",
                "hash_scope",
        ):
            if left.get(key) != right.get(key):
                raise ValueError("official trace sample alignment differs: " + key)
        if left.get("root_shape_key") != right.get("root_shape_key"):
            raise ValueError("official trace CPU root provenance differs")
        have_entry = left.get("adapter_entry_captured", False)
        if type(have_entry) is not bool or have_entry != right.get("adapter_entry_captured", False):
            raise ValueError("official trace adapter-entry coverage differs")
        if require_adapter_entry and not have_entry:
            raise ValueError("incomplete official trace: adapter entry is missing")
        keys = ("input_values", "topk_ids", "topk_weights", "values")
        if have_entry:
            keys += ("adapter_input_values", "adapter_topk_ids", "adapter_topk_weights")
        for key in keys:
            if key not in left or key not in right:
                raise ValueError("incomplete official trace tensor: " + key)
            a, b = left[key], right[key]
            route = key.removeprefix("adapter_") in ("topk_ids", "topk_weights")
            if (a.device.type != "cpu" or b.device.type != "cpu" or a.dtype != b.dtype or a.shape != b.shape or a.dim() != 2
                    or a.shape[0] != left["tokens_dumped"] or a.shape[1] != (left["route_shape"][1] if route else left["shape"][1])):
                raise ValueError("official trace tensor layout differs: " + key)
        pairs.append((layer, left, right))
    # Preflight every expected layer before reporting any agreement/difference;
    # a disk cap or missing peer artifact must not masquerade as a clean prefix.
    coverage = sorted({left["hash_scope"] for _, left, _ in pairs})
    result = {
        "scope": ("full_official_boundary_tensors_not_entire_model_or_quant_internals"
                  if coverage == ["full_logical_tensor"] else "sampled_official_boundary_not_full_tensor_or_model_G2"),
        "coverage_scopes":
        coverage,
        "rank":
        rank,
        "expected_layers":
        list(ordered),
        "left_variant":
        left_variant,
        "right_variant":
        right_variant,
        "left_batch":
        left_batch,
        "right_batch":
        right_batch,
        "complete":
        True,
        "first_sampled_divergence":
        None,
        "layers": [],
    }
    names = (
        ("input_values", "input"),
        ("topk_ids", "routing_ids"),
        ("topk_weights", "routing_weights"),
        ("values", "official_output"),
    )
    for layer, left, right in pairs:
        stages = {}
        sampled_names = names
        if left.get("adapter_entry_captured", False):
            sampled_names = (
                ("adapter_input_values", "adapter_input"),
                ("adapter_topk_ids", "adapter_routing_ids"),
                ("adapter_topk_weights", "adapter_routing_weights"),
            ) + names
        for key, stage in sampled_names:
            a, b = left[key].contiguous(), right[key].contiguous()
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            differing_bytes = int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())
            maximum = float((a.double() - b.double()).abs().max().item()) if finite else None
            stages[stage] = {
                "finite": finite,
                "differing_bytes": differing_bytes,
                "max_abs": maximum,
            }
            if (not finite or differing_bytes) and result["first_sampled_divergence"] is None:
                result["first_sampled_divergence"] = {"layer": layer, "stage": stage}
        changes = {}
        if left.get("adapter_entry_captured", False):
            labels = ((left_variant, right_variant) if left_variant != right_variant else ("left", "right"))
            for label, record in zip(labels, (left, right)):
                changes[label] = {
                    stage:
                    not torch.equal(
                        record["adapter_" + key].contiguous().view(torch.uint8),
                        record[key].contiguous().view(torch.uint8),
                    )
                    for key, stage in names[:3]
                }
        result["layers"].append({"layer": layer, "stages": stages, "sampled_gate_boundary_changes": changes})
    return result


def load(path):
    import torch

    record = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(record, dict) or "values" not in record:
        raise ValueError(f"{path} is not a layer dump")
    return record


def index(root):
    """Map (variant, rank, layer) to the record on disk."""
    table = {}
    for path in sorted(pathlib.Path(root).glob("*.pt")):
        try:
            record = load(path)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            logging.getLogger(__name__).warning("Skipping invalid layer dump %s: %s", path, type(error).__name__)
            continue
        table[(record["variant"], int(record["rank"]), int(record["layer"]))] = (path, record)
    return table


def manifest(root):
    return {"root": str(root), "files": len(list(pathlib.Path(root).glob("*.pt")))}
