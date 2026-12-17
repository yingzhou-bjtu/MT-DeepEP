"""Admission estimates, not a guarantee of speedup on future traffic."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MigrationEstimate:
    weight_version: int
    saved_ms_per_use: float
    reuse_count: int
    overlap_ms: float = 0.0
    overhead_ms: float = 0.0
    contention_ms: float = 0.0

    def __post_init__(self):
        values = (self.saved_ms_per_use, self.overlap_ms, self.overhead_ms, self.contention_ms)
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("migration estimates must be finite and nonnegative")
        if type(self.reuse_count) is not int or self.reuse_count < 1:
            raise ValueError("reuse_count must be a positive integer")


@dataclass(frozen=True)
class MigrationBudget:
    max_transfer_bytes: int
    bandwidth_bytes_per_ms: float
    min_net_saving_ms: float
    max_reuse_count: int = 1

    def __post_init__(self):
        if type(self.max_transfer_bytes) is not int or self.max_transfer_bytes < 0:
            raise ValueError("max_transfer_bytes must be a nonnegative integer")
        if (not math.isfinite(self.bandwidth_bytes_per_ms) or self.bandwidth_bytes_per_ms <= 0):
            raise ValueError("bandwidth_bytes_per_ms must be positive and finite")
        if not math.isfinite(self.min_net_saving_ms) or self.min_net_saving_ms < 0:
            raise ValueError("min_net_saving_ms must be finite and nonnegative")
        if type(self.max_reuse_count) is not int or self.max_reuse_count < 1:
            raise ValueError("max_reuse_count must be a positive integer")

    def permits(self, transfer_bytes, weight_version, estimate):
        if transfer_bytes < 0:
            raise ValueError("transfer_bytes must be nonnegative")
        if transfer_bytes == 0:
            return True
        if (transfer_bytes > self.max_transfer_bytes or estimate is None or estimate.weight_version != weight_version):
            return False
        transfer_ms = transfer_bytes / self.bandwidth_bytes_per_ms
        exposed_ms = max(0.0, transfer_ms - estimate.overlap_ms)
        saving_ms = estimate.saved_ms_per_use * min(estimate.reuse_count, self.max_reuse_count)
        cost_ms = exposed_ms + estimate.overhead_ms + estimate.contention_ms
        return saving_ms > cost_ms + self.min_net_saving_ms
