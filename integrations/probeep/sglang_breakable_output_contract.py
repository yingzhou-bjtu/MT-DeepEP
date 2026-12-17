"""Extend SGLang's breakable Graph output contract for model dataclasses."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable

import torch


def _map_structure(value: Any, tensor_fn: Callable[[torch.Tensor], Any]) -> Any:
    if isinstance(value, torch.Tensor):
        return tensor_fn(value)
    if isinstance(value, list):
        return [_map_structure(item, tensor_fn) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_structure(item, tensor_fn) for item in value)
    if isinstance(value, dict):
        return {key: _map_structure(item, tensor_fn) for key, item in value.items()}
    if dataclasses.is_dataclass(value):
        result = copy.copy(value)
        for field in dataclasses.fields(value):
            item = getattr(value, field.name)
            setattr(result, field.name, _map_structure(item, tensor_fn))
        return result
    return value


def _copy_structure(source: Any, target: Any, num_rows: int) -> None:
    if isinstance(source, torch.Tensor):
        if not isinstance(target, torch.Tensor):
            raise TypeError("breakable Graph tensor/output structure mismatch")
        if source.ndim == 0:
            return
        target[:num_rows].copy_(source[:num_rows])
        return
    if isinstance(source, list) and isinstance(target, list):
        if len(source) != len(target):
            raise ValueError("breakable Graph list/output structure mismatch")
        for source_item, target_item in zip(source, target):
            _copy_structure(source_item, target_item, num_rows)
        return
    if isinstance(source, tuple) and isinstance(target, tuple):
        if len(source) != len(target):
            raise ValueError("breakable Graph tuple/output structure mismatch")
        for source_item, target_item in zip(source, target):
            _copy_structure(source_item, target_item, num_rows)
        return
    if isinstance(source, dict) and isinstance(target, dict):
        if source.keys() != target.keys():
            raise ValueError("breakable Graph dict/output structure mismatch")
        for key in source:
            _copy_structure(source[key], target[key], num_rows)
        return
    if dataclasses.is_dataclass(source) and dataclasses.is_dataclass(target):
        if type(source) is not type(target):
            raise TypeError("breakable Graph dataclass/output structure mismatch")
        for field in dataclasses.fields(source):
            _copy_structure(
                getattr(source, field.name),
                getattr(target, field.name),
                num_rows,
            )


def install() -> None:
    """Patch the class in place before Graph capture starts."""
    from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
        BreakableCudaGraphBackend, )
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner, )

    if getattr(BreakableCudaGraphBackend, "_probeep_dataclass_output", False):
        return

    original_alloc = BreakableCudaGraphBackend._alloc_full_buffer
    original_slice = BreakableCudaGraphBackend._slice_output
    original_copy = BreakableCudaGraphBackend._copy_output_to_buffer
    original_capture = DecodeCudaGraphRunner.capture

    def alloc_full_buffer(self, output: Any, size: int) -> Any:
        if dataclasses.is_dataclass(output):
            return _map_structure(
                output,
                lambda tensor: (tensor.clone() if tensor.ndim == 0 else tensor.new_empty((size, *tensor.shape[1:]))),
            )
        return original_alloc(self, output, size)

    def slice_output(self, output: Any, num_rows: int) -> Any:
        if dataclasses.is_dataclass(output):
            return _map_structure(
                output,
                lambda tensor: (tensor if tensor.ndim == 0 else tensor[:num_rows]),
            )
        return original_slice(self, output, num_rows)

    def copy_output_to_buffer(self, output: Any, output_buffer: Any, num_rows: int) -> None:
        if dataclasses.is_dataclass(output) and dataclasses.is_dataclass(output_buffer):
            _copy_structure(output, output_buffer, num_rows)
            return
        original_copy(self, output, output_buffer, num_rows)

    def capture(self, *args, **kwargs):
        result = original_capture(self, *args, **kwargs)
        # DeepEP owns external IPC/NVSHMEM allocations. Materialize it after
        # MUSA graph pools are complete but before the server publishes ready.
        from probeep_runtime.sglang_prefill import (
            run_pending_deepep_buffer_initializers, )

        run_pending_deepep_buffer_initializers()
        return result

    BreakableCudaGraphBackend._alloc_full_buffer = alloc_full_buffer
    BreakableCudaGraphBackend._slice_output = slice_output
    BreakableCudaGraphBackend._copy_output_to_buffer = copy_output_to_buffer
    DecodeCudaGraphRunner.capture = capture
    BreakableCudaGraphBackend._probeep_dataclass_output = True


__all__ = ["install"]
