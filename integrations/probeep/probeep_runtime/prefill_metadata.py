"""Batch the dynamic placement control tables into one device-to-host read."""
from dataclasses import dataclass

import torch
import torch.distributed as dist


class PlannerCapacity:
    """All EP ranks must be able to construct the native planner for this layer."""

    def __init__(self, compiled_rows):
        self.compiled_rows = compiled_rows
        self.group_limits = {}

    @staticmethod
    def scratch_rows(rows, reserve, compiled_rows):
        if not 0 < rows <= compiled_rows:
            raise ValueError(f"planner input has {rows} rows, compiled capacity is {compiled_rows}")
        return min(max(rows, reserve), compiled_rows)

    def admits(self, group, local_rows, *, voted_max=None):
        if group not in self.group_limits:
            limit = torch.tensor(self.compiled_rows, device="cpu", dtype=torch.int64)
            dist.all_reduce(limit, op=dist.ReduceOp.MIN, group=group)
            self.group_limits[group] = int(limit)
        if voted_max is None:
            # The normal layout gate already agrees the maximum actual row count.
            # Diagnostic configurations without that gate still need rank agreement.
            rows = torch.tensor(local_rows, device="cpu", dtype=torch.int64)
            dist.all_reduce(rows, op=dist.ReduceOp.MAX, group=group)
            voted_max = int(rows)
        return max(1, voted_max) <= self.group_limits[group]


@dataclass(frozen=True)
class CountsHostHandoff:
    """A completed counts mirror; its producer retains the epoch authority."""

    producer: object
    epoch: int
    source: torch.Tensor


class CrossReadinessMetadata:
    """One fixed counts gather with destination-owned ready stamps attached.

    The tail stores interleaved expert/version pairs for each physical replica
    slot, followed by the actual source row count. Received global stamps are returned to the caller, never republished.
    """

    def __init__(self, world, experts, home, replicas, device, rank):
        if (any(type(value) is not int or value < 1 for value in (world, experts, home, replicas)) or experts != world * home
                or type(rank) is not int or not 0 <= rank < world):
            raise ValueError("invalid cross readiness geometry")
        self.world, self.experts, self.home = world, experts, home
        self.replicas, self.rank = replicas, rank
        self.device = torch.device(device)
        self.payload = torch.empty(experts + 2 * replicas + 1, dtype=torch.int32, device=self.device)
        self.gathered = torch.empty((world, experts + 2 * replicas + 1), dtype=torch.int32, device=self.device)
        self.local_tail = torch.full((2 * replicas + 1, ), -1, dtype=torch.int32, pin_memory=self.device.type != "cpu")
        self.local_stamps = self.local_tail[:2 * replicas]
        self.host_payload = torch.empty_like(self.gathered, device="cpu", pin_memory=self.device.type != "cpu")
        self.counts_host = self.host_payload[:, :experts]
        self.stamps_host = self.host_payload[:, experts:experts + 2 * replicas]
        self.source_rows_host = self.host_payload[:, -1]
        self.fallback_source_rows_host = torch.empty_like(self.source_rows_host, pin_memory=self.device.type != "cpu")
        self._current_source_rows_host = None
        self.previous_counts_host = torch.empty((world, experts), dtype=torch.int32, pin_memory=self.device.type != "cpu")
        self.fallback_counts_host = torch.empty_like(self.previous_counts_host, pin_memory=self.device.type != "cpu")
        self.counts_epoch = self.previous_counts_epoch = None
        self._counts_source = self._counts_origin = self._current_counts_host = None

    def _check_counts(self, counts):
        if (not isinstance(counts, torch.Tensor) or tuple(counts.shape) != (self.world, self.experts) or counts.dtype != torch.int32
                or counts.device != self.device):
            raise ValueError("cross readiness count shape, dtype or device differs")

    def _begin_counts_epoch(self, epoch):
        if (type(epoch) is not int or epoch < 0 or (self.counts_epoch is not None and epoch <= self.counts_epoch)):
            raise ValueError("counts epoch must increase for each new source step")
        self.counts_epoch = epoch
        self._current_source_rows_host = None
        self._counts_source = self._counts_origin = self._current_counts_host = None

    def counts_for_step(self, counts, *, epoch, source):
        """Use this collect's mirror, or explicitly own one external handoff."""
        self._check_counts(counts)
        if type(epoch) is not int or epoch < 0 or source not in ("collect", "external"):
            raise ValueError("counts require an explicit valid epoch and source")
        if source == "collect" or epoch == self.counts_epoch:
            if (epoch != self.counts_epoch or source != self._counts_origin or counts is not self._counts_source
                    or self._current_counts_host is None):
                raise RuntimeError("counts source does not match the current completed epoch")
            return self._current_counts_host
        self._begin_counts_epoch(epoch)
        self.fallback_counts_host.copy_(counts)
        self._counts_source, self._counts_origin = counts, source
        self._current_counts_host = self.fallback_counts_host
        return self._current_counts_host

    def source_rows_for_step(self, counts, *, epoch):
        """Return actual per-source row geometry, or UNKNOWN for this epoch."""
        self._completed_handoff_host(counts, epoch)
        rows = self._current_source_rows_host
        if rows is None:
            return None
        if (rows.device.type != "cpu" or rows.dtype != torch.int32 or tuple(rows.shape) != (self.world, )):
            raise RuntimeError("source row certificate has invalid host geometry")
        return rows

    def _completed_handoff_host(self, counts, epoch):
        self._check_counts(counts)
        if (type(epoch) is not int or epoch < 0 or epoch != self.counts_epoch or counts is not self._counts_source
                or self._counts_origin not in ("collect", "external")):
            raise RuntimeError("counts handoff requires the current completed source epoch")
        host = (self.counts_host if self._counts_origin == "collect" else self.fallback_counts_host)
        if (self._current_counts_host is not host or tuple(host.shape) != (self.world, self.experts) or host.dtype != torch.int32
                or host.device.type != "cpu"):
            raise RuntimeError("counts handoff requires its producer-owned host mirror")
        return host

    def export_counts_handoff(self, counts):
        """Export provenance for the existing completed read, never new values."""
        self._completed_handoff_host(counts, self.counts_epoch)
        return CountsHostHandoff(self, self.counts_epoch, counts)

    def import_counts_handoff(self, handoff, target_counts, *, epoch):
        """Copy the existing device counts and their certified CPU mirror once."""
        if (type(handoff) is not CountsHostHandoff or type(handoff.producer) is not CrossReadinessMetadata):
            raise ValueError("counts handoff requires an owned producer certificate")
        producer = handoff.producer
        if producer is self:
            raise ValueError("counts handoff requires a different consumer owner")
        self._check_counts(target_counts)
        host = producer._completed_handoff_host(handoff.source, handoff.epoch)
        source_rows = producer.source_rows_for_step(handoff.source, epoch=handoff.epoch)
        self._check_counts(handoff.source)
        if (type(epoch) is not int or epoch < 0 or self.counts_epoch is not None and epoch <= self.counts_epoch):
            raise ValueError("counts epoch must increase for each new source step")
        target_storage = target_counts.untyped_storage().data_ptr()
        if any(target_counts.device == tensor.device and target_storage == tensor.untyped_storage().data_ptr()
               for tensor in (handoff.source, host, self.fallback_counts_host)):
            raise ValueError("counts handoff target must not alias a source or host mirror")
        # All provenance and geometry checks precede the first write. The host
        # copy is CPU-to-CPU; the producer's completed read remains authoritative.
        target_counts.copy_(handoff.source)
        self.fallback_counts_host.copy_(host)
        if source_rows is not None:
            self.fallback_source_rows_host.copy_(source_rows)
        self._current_source_rows_host = (self.fallback_source_rows_host if source_rows is not None else None)
        self.counts_epoch = epoch
        self._counts_source, self._counts_origin = target_counts, "external"
        self._current_counts_host = self.fallback_counts_host
        return self._current_counts_host

    def remember_counts_for_cache(self, *, epoch):
        """Commit a stable CPU certificate only when the caller caches a plan."""
        if (type(epoch) is not int or epoch != self.counts_epoch or self._current_counts_host is None):
            raise RuntimeError("cached counts require the current completed epoch")
        self.previous_counts_host.copy_(self._current_counts_host)
        self.previous_counts_epoch = epoch
        return self.previous_counts_host

    def collect(self, histogram, counts, group, runtime=None, prepare=None, *, epoch=None, source_rows=None):
        if (source_rows is not None and (type(source_rows) is not int or not 0 <= source_rows <= torch.iinfo(torch.int32).max)):
            raise ValueError("source rows require the actual nonnegative int32 row count")
        self._check_counts(counts)
        if (not isinstance(histogram, torch.Tensor) or tuple(histogram.shape) != (self.experts, ) or histogram.dtype != torch.int32
                or histogram.device != self.device):
            raise ValueError("cross readiness count shape, dtype or device differs")
        self._begin_counts_epoch((0 if self.counts_epoch is None else self.counts_epoch + 1) if epoch is None else epoch)
        self.local_tail.fill_(-1)
        self.local_tail[-1] = -1 if source_rows is None else source_rows
        cache = getattr(runtime, "cache", None)
        version = getattr(cache, "weight_version", None)
        residents = getattr(cache, "residents", ())
        if (runtime is not None and getattr(runtime, "rank", None) == self.rank and type(version) is int and version == 0
                and len(residents) == self.world):
            row = residents[self.rank]
            ready = getattr(runtime, "_cross_ready_slots", ())
            stamps = getattr(runtime, "_cross_ready_experts", {})
            for slot in range(min(self.replicas, len(row))):
                address = (self.rank, self.home + slot)
                stamp = stamps.get(address)
                if (address in ready and type(stamp) is tuple and len(stamp) == 2 and all(type(value) is int for value in stamp)
                        and 0 <= stamp[0] < self.experts and stamp[1] == version and type(row[slot]) is int and row[slot] == stamp[0]):
                    self.local_stamps[2 * slot] = stamp[0]
                    self.local_stamps[2 * slot + 1] = version
        self.payload[:self.experts].copy_(histogram)
        # Submit before the collective without a host-side device drain. The
        # blocking stamp readback below completes this source's use before reuse.
        self.payload[self.experts:].copy_(self.local_tail, non_blocking=True)
        if prepare is None:
            dist.all_gather_into_tensor(self.gathered.view(-1), self.payload, group=group)
        else:
            work = dist.all_gather_into_tensor(self.gathered.view(-1), self.payload, group=group, async_op=True)
            try:
                prepare()
            finally:
                work.wait()
        counts.copy_(self.gathered[:, :self.experts])
        # The existing blocking read owns counts and stamps from one epoch.
        self.host_payload.copy_(self.gathered)
        self._counts_source, self._counts_origin = counts, "collect"
        self._current_counts_host = self.counts_host
        self._current_source_rows_host = (self.source_rows_host if all(n >= 0 for n in self.source_rows_host.tolist()) else None)
        result = {}
        for destination, row in enumerate(self.stamps_host.tolist()):
            for slot in range(self.replicas):
                expert, stamp_version = row[2 * slot:2 * slot + 2]
                if 0 <= expert < self.experts and stamp_version == 0:
                    result[(destination, self.home + slot)] = (expert, stamp_version)
        return result


def read_planner_metadata(placement,
                          counts,
                          home,
                          *,
                          include_expert_counts=False,
                          observed_counts=None,
                          include_demand=False,
                          counts_host=None):
    """Return host tables; optional per-rank demand belongs to this call only."""
    if include_demand and observed_counts is not None:
        raise ValueError("per-rank demand cannot be reconstructed from aggregated counts")
    if observed_counts is not None and counts_host is not None:
        raise ValueError("planner counts must have one authoritative host source")
    if counts_host is not None:
        if (not isinstance(counts_host, torch.Tensor) or counts_host.device.type != "cpu" or tuple(counts_host.shape) != tuple(counts.shape)
                or counts_host.dtype != counts.dtype or counts_host.dtype not in (torch.int32, torch.int64)):
            raise ValueError("planner host counts must match the count shape and integer dtype")
        replicas, assigned = placement["replica_expert"], placement["slot_count"]
        packed = torch.cat((replicas.reshape(-1), assigned.reshape(-1))).cpu()
        replicas_host, assigned_host = packed.split((replicas.numel(), assigned.numel()))
        expert_counts = counts_host.sum(0, dtype=torch.int64)
        result = (replicas_host.view(replicas.shape).tolist(), assigned_host.view(assigned.shape).tolist(),
                  expert_counts.view(counts.shape[0], home).sum(1).tolist())
        if include_expert_counts:
            result = (*result, expert_counts.tolist())
        return (*result, counts_host.tolist()) if include_demand else result
    replicas, assigned = placement["replica_expert"], placement["slot_count"]
    world = counts.shape[0]
    if observed_counts is not None:
        packed = torch.cat((replicas.reshape(-1), assigned.reshape(-1))).cpu()
        replicas_host, assigned_host = packed.split((replicas.numel(), assigned.numel()))
        result = (replicas_host.view(replicas.shape).tolist(), assigned_host.view(assigned.shape).tolist(),
                  [sum(observed_counts[r * home:(r + 1) * home]) for r in range(world)])
        return (*result, list(observed_counts)) if include_expert_counts else result
    # Small int32 tables cost less to copy once than to cast and reduce on device.
    if (include_demand or (counts.numel() <= 4096 and counts.dtype == replicas.dtype == assigned.dtype == torch.int32)):
        packed = torch.cat((replicas.reshape(-1), assigned.reshape(-1), counts.reshape(-1))).cpu()
        replicas_host, assigned_host, counts_host = packed.split((replicas.numel(), assigned.numel(), counts.numel()))
        expert_counts = counts_host.view(counts.shape).sum(0, dtype=torch.int64)
        result = (replicas_host.view(replicas.shape).tolist(), assigned_host.view(assigned.shape).tolist(),
                  expert_counts.view(world, home).sum(1).tolist())
        if include_expert_counts:
            result = (*result, expert_counts.tolist())
        return (*result, counts_host.view(counts.shape).tolist()) if include_demand else result
    expert_counts = counts.sum(0)
    loads = expert_counts if include_expert_counts else expert_counts.view(world, home).sum(1)
    packed = torch.cat((replicas.reshape(-1).to(torch.int64), assigned.reshape(-1).to(torch.int64), loads)).cpu()
    replicas_host, assigned_host, loads_host = packed.split((replicas.numel(), assigned.numel(), loads.numel()))
    if include_expert_counts:
        return (replicas_host.view(replicas.shape).tolist(), assigned_host.view(assigned.shape).tolist(),
                loads_host.view(world, home).sum(1).tolist(), loads_host.tolist())
    return (replicas_host.view(replicas.shape).tolist(), assigned_host.view(assigned.shape).tolist(), loads_host.tolist())
