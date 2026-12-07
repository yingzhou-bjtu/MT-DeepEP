"""Keep measured control costs separate from qualified copy-frame noise."""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
import math
from numbers import Real
import statistics
from typing import Hashable

from .expert_migration import FittedNoiseGate


@dataclass
class _CopyFrames:
    gate: FittedNoiseGate
    observations: int = 0


@dataclass
class _ContextFrames:
    control: deque
    control_observations: int = 0
    copies: OrderedDict = field(default_factory=OrderedDict)


class QualifiedFrameCosts:
    """Bound observations by exact producer context and positive copy size.

    Producers supply a stable, hashable context containing the relevant shape,
    transport and execution regime. Control observations charge control cost;
    only qualified copy observations enter the existing noise estimator.
    """

    def __init__(self, window: int = 32, min_samples: int = 8, max_contexts: int = 16, max_copy_sizes: int = 8):
        for name, value, minimum in (("window", window, 2), ("min_samples", min_samples, 2), ("max_contexts", max_contexts, 1),
                                     ("max_copy_sizes", max_copy_sizes, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if min_samples > window:
            raise ValueError("min_samples must not exceed window")
        self.window, self.min_samples = window, min_samples
        self.max_contexts, self.max_copy_sizes = max_contexts, max_copy_sizes
        self._contexts = OrderedDict()
        self._rejected_control, self._rejected_copy = Counter(), Counter()
        self._accepted_control = self._accepted_copy = 0
        self._context_evictions = self._copy_size_evictions = 0

    @staticmethod
    def _context_error(context: Hashable) -> str | None:
        if context is None:
            return "unknown_context"
        try:
            hash(context)
        except TypeError:
            return "unhashable_context"
        return None

    @staticmethod
    def _positive_elapsed(value: float) -> bool:
        return (isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value > 0)

    @staticmethod
    def _fallback(value: float) -> float:
        if (not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0):
            raise ValueError("fallback must be a finite nonnegative number")
        return value

    def _context(self, context: Hashable, *, create: bool = False) -> _ContextFrames | None:
        if self._context_error(context) is not None:
            return None
        frames = self._contexts.get(context)
        if frames is None and create:
            frames = _ContextFrames(deque(maxlen=self.window))
            self._contexts[context] = frames
            if len(self._contexts) > self.max_contexts:
                self._contexts.popitem(last=False)
                self._context_evictions += 1
        if frames is not None:
            self._contexts.move_to_end(context)
        return frames

    def observe_control(self, context: Hashable, elapsed_ms: float) -> bool:
        reason = self._context_error(context)
        if reason is None and not self._positive_elapsed(elapsed_ms):
            reason = "invalid_elapsed_ms"
        if reason is not None:
            self._rejected_control[reason] += 1
            return False
        frames = self._context(context, create=True)
        frames.control.append(float(elapsed_ms))
        frames.control_observations += 1
        self._accepted_control += 1
        return True

    def observe_copy(self, context: Hashable, copied_bytes: int, elapsed_ms: float) -> bool:
        reason = self._context_error(context)
        if reason is None and (type(copied_bytes) is not int or copied_bytes <= 0):
            reason = "invalid_copied_bytes"
        if reason is None and not self._positive_elapsed(elapsed_ms):
            reason = "invalid_elapsed_ms"
        if reason is not None:
            self._rejected_copy[reason] += 1
            return False
        frames = self._context(context, create=True)
        copy = frames.copies.get(copied_bytes)
        if copy is None:
            copy = _CopyFrames(FittedNoiseGate(window=self.window, min_samples=self.min_samples))
            frames.copies[copied_bytes] = copy
            if len(frames.copies) > self.max_copy_sizes:
                frames.copies.popitem(last=False)
                self._copy_size_evictions += 1
        frames.copies.move_to_end(copied_bytes)
        copy.gate.record_frame(elapsed_ms)
        copy.observations += 1
        self._accepted_copy += 1
        return True

    def control_ms(self, context: Hashable, fallback: float, repetitions: int = 1) -> float:
        fallback = self._fallback(fallback)
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError("repetitions must be a positive integer")
        frames = self._context(context)
        if frames is None or len(frames.control) < self.min_samples:
            return fallback
        return max(fallback, statistics.median(frames.control) * repetitions)

    def copy_ms(self, context: Hashable, copied_bytes: int) -> float | None:
        """A copy price has the same qualification budget as its noise sample."""
        if type(copied_bytes) is not int or copied_bytes <= 0:
            return None
        frames = self._context(context)
        copy = frames.copies.get(copied_bytes) if frames is not None else None
        return copy.gate.median_ms if copy is not None else None

    def floor_ms(self, context: Hashable, fallback: float) -> float:
        fallback = self._fallback(fallback)
        frames = self._context(context)
        if frames is None:
            return fallback
        return max([fallback] + [copy.gate.floor_ms(fallback=fallback) for copy in frames.copies.values() if copy.gate.ready])

    def report(self) -> dict:
        """Snapshot provenance without changing LRU order or observation history."""
        contexts = []
        for context, frames in self._contexts.items():
            contexts.append(
                dict(context=context,
                     control=dict(source="observed_control_elapsed_ms_not_noise",
                                  observations=frames.control_observations,
                                  retained_samples=len(frames.control),
                                  ready=len(frames.control) >= self.min_samples,
                                  median_ms=statistics.median(frames.control) if frames.control else None),
                     copies=[
                         dict(exact_class=(context, size),
                              copied_bytes=size,
                              source="qualified_positive_bytes_copy_elapsed_ms",
                              observations=copy.observations,
                              **copy.gate.report()) for size, copy in frames.copies.items()
                     ]))
        return dict(window=self.window,
                    min_samples=self.min_samples,
                    max_contexts=self.max_contexts,
                    max_copy_sizes=self.max_copy_sizes,
                    noise_estimator="existing_FittedNoiseGate",
                    accepted_control=self._accepted_control,
                    accepted_copy=self._accepted_copy,
                    rejected_control=dict(self._rejected_control),
                    rejected_copy=dict(self._rejected_copy),
                    context_evictions=self._context_evictions,
                    copy_size_evictions=self._copy_size_evictions,
                    contexts=contexts)
