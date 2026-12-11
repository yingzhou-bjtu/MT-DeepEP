"""Fixed-capacity device snapshots owned by the official layer recorder."""

import json
import pathlib


def _freeze_root_shape_key(key):
    if key is None:
        return None
    if type(key) not in (tuple, list) or len(key) != 5:
        raise ValueError("invalid CPU root key structure")
    shapes, counts, padding, input_dtype, position_dtype = key
    if type(shapes) not in (tuple, list) or len(shapes) != 2:
        raise ValueError("invalid CPU root shape pair")
    if any(type(shape) not in (tuple, list) or any(type(v) is not int or v < 0 for v in shape) for shape in shapes):
        raise ValueError("invalid CPU root dimensions")
    if counts is not None and (type(counts) not in (tuple, list) or any(type(v) is not int or v < 0 for v in counts)):
        raise ValueError("invalid CPU root token counts")
    if (padding is not None and type(padding) is not str or type(input_dtype) is not str or type(position_dtype) is not str):
        raise ValueError("invalid CPU root scalar metadata")
    return (
        tuple(tuple(shape) for shape in shapes),
        None if counts is None else tuple(counts),
        padding,
        input_dtype,
        position_dtype,
    )


class DeferredOfficialTrace:
    """One preallocated frame, one host owner and one caller stream.

    This removes per-layer CPU copies, not all diagnostic perturbation. A
    pending frame is skipped rather than waited on or reused by another root.
    Explicit drain is a lifecycle operation, never part of a sampled layer.
    """

    fields = (
        "adapter_input_values",
        "adapter_topk_ids",
        "adapter_topk_weights",
        "input_values",
        "topk_ids",
        "topk_weights",
        "values",
    )

    def __init__(
        self,
        root,
        *,
        layers,
        hidden_size,
        top_k,
        dtype,
        device,
        rank,
        tokens_limit,
        max_batches,
        first_batch,
        full_rows=False,
        device_module=None,
        max_bytes=256 << 20,
    ):
        from . import layer_dump

        self.owner = layer_dump
        import threading

        import torch

        self.layers = tuple(layers)
        if (not self.layers or len(set(self.layers)) != len(self.layers)
                or any(type(value) is not int or value < 0
                       for value in self.layers) or type(rank) is not int or rank < 0 or type(full_rows) is not bool
                or type(tokens_limit) is not int or tokens_limit < 1 or (not full_rows and tokens_limit > self.owner.TOKENS_LIMIT)
                or type(first_batch) is not int or first_batch < 0 or type(max_batches) is not int or not 1 <= max_batches <= 32
                or hidden_size <= 0 or top_k <= 0 or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("invalid deferred official trace geometry or capacity")
        size = torch.empty((), dtype=dtype).element_size()
        needed = len(self.layers) * tokens_limit * (3 * hidden_size * size + 2 * top_k * 16)
        if needed > max_bytes:
            raise ValueError("deferred official trace exceeds its storage budget")
        self.root = pathlib.Path(root).resolve()
        configured_root, _, max_files = self.owner._config()
        if (self.root != pathlib.Path(configured_root).resolve() or max_batches * len(self.layers) > max_files):
            raise ValueError("deferred trace namespace or complete-frame file budget differs")
        self.tail = self.owner._tail_requested()
        self.directory = self.root / "official" / f"rank{rank}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.rank, self.hidden_size, self.top_k = rank, hidden_size, top_k
        self.dtype, self.device = dtype, torch.device(device)
        self.tokens_limit, self.max_batches = tokens_limit, max_batches
        self.full_rows, self.storage_bytes = full_rows, needed
        self.first_batch, self.stop_batch = first_batch, first_batch + max_batches
        self.last_root = None
        self.root_shape_key = None
        self.status_error = None
        self.owner_thread = threading.get_ident()
        self.module = device_module
        if self.module is None and self.device.type != "cpu":
            self.module = torch.get_device_module(self.device)
        count = len(self.layers)
        self.activations = torch.empty((count, 3, tokens_limit, hidden_size), dtype=dtype, device=self.device)
        self.ids = torch.empty((count, 2, tokens_limit, top_k), dtype=torch.int64, device=self.device)
        self.ids_int32 = torch.empty((count, 2, tokens_limit, top_k), dtype=torch.int32, device=self.device)
        self.weights = torch.empty((count, 2, tokens_limit, top_k), dtype=torch.float32, device=self.device)
        self.event = None if self.module is None else self.module.Event(enable_timing=False)
        if self.event is not None:
            self.event.record(self.module.current_stream())
            self.event.synchronize()
        self.state = "FREE"
        self.poisoned = False
        self.retirement_error = None
        self._reaping = False
        self.accepted_frames = self.skipped_frames = self.invalid_frames = self.written_frames = 0
        self.seen_batches = set()
        self.records, self.references = [], []
        self.position, self.invalid_reason = 0, None
        self.stream = self.batch_id = self.variant = self.mode = None
        self._publish_status()

    def _publish_status(self):
        status = {
            "scope": "deferred_diagnostic_state_not_model_correctness",
            "rank": self.rank,
            "layers": list(self.layers),
            "device": str(self.device),
            "window_start": self.first_batch,
            "window_stop_exclusive": self.stop_batch,
            "max_batches": self.max_batches,
            "last_root": self.last_root,
            "last_captured_batch": self.batch_id,
            "last_captured_root_shape_key": self.root_shape_key,
            "last_captured_variant": self.variant,
            "state": self.state,
            "accepted": self.accepted_frames,
            "written": self.written_frames,
            "invalid": self.invalid_frames,
            "skipped": self.skipped_frames,
            "poisoned": self.poisoned,
            "invalid_reason": self.invalid_reason,
            "status_error": self.status_error,
            "router_index_storage_dtypes": ["int32", "int64"],
            "capture_scope": "full_logical_tensor" if self.full_rows else "sample_rows_only",
            "row_capacity": self.tokens_limit,
            "capture_storage_bytes": self.storage_bytes,
        }
        try:
            (self.directory / "status.json").write_text(json.dumps(status, indent=2))
        except (OSError, TypeError, ValueError) as error:
            self.status_error = type(error).__name__

    def storage_pointers(self):
        return tuple(value.data_ptr() for value in (self.activations, self.ids, self.ids_int32, self.weights))

    def invalidate(self, reason):
        if self.invalid_reason is None:
            self.invalid_reason = reason

    def _same_stream(self):
        if self.module is not None and self.module.current_stream() != self.stream:
            self.invalidate("caller stream changed inside one diagnostic root")
            return False
        return True

    def plan(self, source, ids, weights, info):
        if self.state != "CAPTURING" or self.invalid_reason is not None:
            return None
        layer_index = self.position // len(self.fields)
        if (layer_index >= len(self.layers) or info.get("layer") != self.layers[layer_index] or info.get("rank") != self.rank
                or info.get("batch") != self.batch_id or info.get("variant") not in ("deepep", "probeep")
                or self.variant is not None and (info.get("variant") != self.variant or info.get("mode") != self.mode) or source.dim() != 2
                or source.shape[1] != self.hidden_size or tuple(ids.shape) != (source.shape[0], self.top_k)
                or tuple(weights.shape) != tuple(ids.shape)
                or (self.full_rows and (source.shape[0] < 1 or source.shape[0] > self.tokens_limit))
                or (not self.full_rows and source.shape[0] < self.tokens_limit) or not self._same_stream()):
            self.invalidate("deferred trace metadata, order or geometry mismatch")
            return None
        self.variant, self.mode = info["variant"], info.get("mode")
        count = int(source.shape[0]) if self.full_rows else self.tokens_limit
        start = 0 if self.full_rows or not self.tail else int(source.shape[0]) - count
        target = self.directory / (f"{self.variant}_rank{self.rank}_layer{info['layer']}"
                                   f"_batch{self.batch_id}.pt")
        return {
            "info": info,
            "target": target,
            "shape": list(source.shape),
            "route_shape": list(ids.shape),
            "start": start,
            "end": start + count,
            "hash_scope": "full_logical_tensor" if self.full_rows else "sample_rows_only",
        }

    def snapshot(self, tensor, plan, field):
        import torch

        if self.invalid_reason is not None:
            return None
        index, stage = divmod(self.position, len(self.fields))
        activation = field in ("adapter_input_values", "input_values", "values")
        expected_dtypes = ((self.dtype, ) if activation else (torch.int32, torch.int64) if field.endswith("ids") else (torch.float32, ))
        width = self.hidden_size if activation else self.top_k
        if (index >= len(self.layers) or self.fields[stage] != field or tensor.dim() != 2
                or tuple(tensor.shape) != (plan["shape"][0], width) or tensor.dtype not in expected_dtypes or tensor.device != self.device
                or not self._same_stream()):
            self.invalidate("deferred trace stage, dtype, device or stream mismatch")
            return None
        slot = {"adapter_input_values": 0, "input_values": 1, "values": 2}.get(field)
        if activation:
            destination = self.activations[index, slot]
        else:
            slot = 0 if field.startswith("adapter_") else 1
            if field.endswith("ids"):
                storage = self.ids_int32 if tensor.dtype == torch.int32 else self.ids
            else:
                storage = self.weights
            destination = storage[index, slot]
        destination = destination[:plan["end"] - plan["start"]]
        self.references.append(tensor)
        if self.device.type != "cpu":
            tensor.record_stream(self.stream)
        try:
            destination.copy_(tensor.detach()[plan["start"]:plan["end"]])
        except RuntimeError:
            self.poisoned, self.state = True, "QUARANTINED"
            raise
        self.position += 1
        return destination

    def append(self, plan, record):
        if self.invalid_reason is not None:
            return
        if self.position != (len(self.records) + 1) * len(self.fields):
            self.invalidate("official trace record has incomplete stages")
            return
        record["snapshot_generation"] = self.accepted_frames
        record["root_shape_key"] = self.root_shape_key
        self.records.append((plan["target"], record))

    def _seal(self, aborted=False):
        if self.poisoned:
            return
        if (aborted or self.position != len(self.layers) * len(self.fields) or len(self.records) != len(self.layers)):
            self.invalidate("incomplete or aborted diagnostic frame")
        if self.event is not None:
            try:
                self.event.record(self.stream)
            except RuntimeError:
                self.poisoned, self.state = True, "QUARANTINED"
                raise
        self.state = "SEALED"

    def run(self, invoke, *, batch_id, capture_eligible=True, root_shape_key=None):
        import threading

        if (threading.get_ident() != self.owner_thread or self.owner._deferred_frame.get() is not None):
            raise RuntimeError("deferred official trace requires one non-nested host owner")
        capturing = self.module is not None and self.module.is_current_stream_capturing()
        if not capturing:
            self.reap_ready()
        try:
            frozen_root_key = _freeze_root_shape_key(root_shape_key)
            metadata_valid = True
        except ValueError:
            frozen_root_key, metadata_valid = None, False
        self.last_root = batch_id if type(batch_id) is int else None
        admitted = (metadata_valid and capture_eligible and not capturing and not self.poisoned and self.state == "FREE"
                    and type(batch_id) is int and self.first_batch <= batch_id < self.stop_batch and batch_id not in self.seen_batches
                    and self.accepted_frames < self.max_batches)
        if admitted:
            self.root_shape_key = frozen_root_key
            self.state, self.batch_id, self.variant = "CAPTURING", batch_id, None
            self.position, self.invalid_reason = 0, None
            self.records.clear()
            self.references.clear()
            self.stream = None if self.module is None else self.module.current_stream()
            self.seen_batches.add(batch_id)
            self.accepted_frames += 1
        else:
            self.skipped_frames += 1
        token = self.owner._deferred_frame.set(self)
        try:
            result = invoke()
        except BaseException as error:
            if admitted:
                try:
                    self._seal(aborted=True)
                except RuntimeError as retirement_error:
                    self.retirement_error = retirement_error
                    if error.__cause__ is None:
                        retirement_error.__context__ = None
                        error.__cause__ = retirement_error
                        error.__suppress_context__ = True
            raise
        else:
            if admitted:
                self._seal()
            return result
        finally:
            self.owner._deferred_frame.reset(token)
            if not capturing:
                self._publish_status()

    def _check_lifecycle_entry(self):
        import threading

        if (threading.get_ident() != self.owner_thread or self.owner._deferred_frame.get() is not None or self._reaping):
            raise RuntimeError("deferred official trace requires one host owner and non-nested lifecycle")

    def reap_ready(self):
        self._check_lifecycle_entry()
        self._reaping = True
        previous_state = self.state
        try:
            return self._reap_frame_ready()
        finally:
            self._reaping = False
            if self.state != previous_state:
                self._publish_status()

    def _reap_frame_ready(self):
        if self.state != "SEALED":
            return False
        try:
            if self.event is not None and not self.event.query():
                return False
        except RuntimeError:
            self.poisoned, self.state = True, "QUARANTINED"
            raise
        self.state = "DRAINING"
        if self.invalid_reason is not None:
            self.invalid_frames += 1
        else:
            try:
                cpu_records = [(target, self.owner._cpu_owned_official_record(record)) for target, record in self.records]
            except RuntimeError:
                self.poisoned, self.state = True, "QUARANTINED"
                raise
            try:
                for target, record in cpu_records:
                    self.owner._persist_official_record(target, record, exclusive=True)
                commit = {
                    "complete": True,
                    "variant": self.variant,
                    "rank": self.rank,
                    "batch": self.batch_id,
                    "layers": list(self.layers),
                    "snapshot_generation": self.accepted_frames,
                    "completion_scope": ("caller_event_ready" if self.event is not None else "CPU_reference"),
                }
                with self.owner._frame_commit_path(self.directory, self.variant, self.rank, self.batch_id).open("x") as handle:
                    json.dump(commit, handle)
            except (OSError, RuntimeError) as error:
                self.invalidate(type(error).__name__)
                self.invalid_frames += 1
            else:
                self.written_frames += 1
        self.records.clear()
        self.references.clear()
        self.state = "FREE"
        return True

    def drain(self):
        """Explicit lifecycle wait; never called by a sampled layer or run()."""
        self._check_lifecycle_entry()
        self._reaping = True
        previous_state = self.state
        try:
            if self.state == "SEALED" and self.event is not None:
                try:
                    self.event.synchronize()
                except RuntimeError:
                    self.poisoned, self.state = True, "QUARANTINED"
                    raise
            return self._reap_frame_ready()
        finally:
            self._reaping = False
            if self.state != previous_state:
                self._publish_status()
