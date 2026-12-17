"""GPU-resident replica decisions and immutable peer pulls, opt-in only."""

import ctypes
import json
import math
import os

import torch
import torch.distributed as dist

from .expert_migration import amortize_admission_costs
from .musa_weight_ipc import stream_runtime
import contextlib


def _control_dtype(device):
    return torch.float32 if device.type == "musa" else torch.float64


class ReplicaBankLifecycle:
    """Single-thread-owned lease state for one physical bank (not yet integrated).

    Completion objects implement nonblocking ``query()``. Keep payload references
    until all writer/reader completions succeed; a logical cancel is not a fence.
    Published contents remain reusable until explicit retirement, not last release.
    """

    def __init__(self, owner, *, max_consumers=16):
        if type(max_consumers) is not int or max_consumers < 1:
            raise ValueError("max_consumers must be positive")
        self.owner = owner
        self.max_consumers = max_consumers
        self.state = "absent"
        self.ticket = None
        self._serial = 0
        self._lease_serial = 0
        self._leases = {}
        self._released = {}
        self._writer = None
        self._retiring = False
        self._retained = ()

    @property
    def consumer_count(self):
        return len(self._leases) + len(self._released)

    def _check(self, ticket):
        if ticket is None or ticket != self.ticket:
            raise RuntimeError("replica ticket is stale")

    @staticmethod
    def _completion(completion):
        if not callable(getattr(completion, "query", None)):
            raise TypeError("completion must provide nonblocking query")
        return completion

    def reserve(self, epoch, version, *, owner=None, retained=()):
        if self.state not in ("absent", "retired"):
            raise RuntimeError("replica bank busy; drain before reuse")
        if (self.owner if owner is None else owner) != self.owner:
            raise ValueError("replica bank owner mismatch")
        if any(type(v) is not int or v < 0 for v in (epoch, version)):
            raise ValueError("replica ticket requires nonnegative epoch/version")
        refs = tuple(retained)
        self._serial += 1
        self.ticket = (self._serial, epoch, version)
        self._retained = refs
        self._retiring = False
        self.state = "reserved"
        return self.ticket

    def begin_fill(self, ticket, completion):
        self._check(ticket)
        if self.state != "reserved":
            raise RuntimeError("begin_fill requires reserved bank")
        self._writer = self._completion(completion)
        self.state = "filling"

    def mark_ready(self, ticket):
        self._check(ticket)
        if self.state != "filling" or self._retiring:
            raise RuntimeError("ready requires a live filling ticket")
        if not self._writer.query():
            return False
        self._writer = None
        self.state = "ready"
        return True

    def publish(self, ticket):
        self._check(ticket)
        if self.state != "ready" or self._retiring:
            raise RuntimeError("publish requires completed live bank")
        self.state = "published"

    def acquire(self, ticket):
        self._check(ticket)
        if self._retiring or self.state not in ("published", "consumed"):
            raise RuntimeError("replica bank is not available for consumption")
        if self.consumer_count >= self.max_consumers:
            raise RuntimeError("replica consumer queue full")
        self._lease_serial += 1
        lease = (ticket, self._lease_serial)
        self._leases[lease] = True
        self.state = "consumed"
        return lease

    def release(self, lease, completion):
        if lease not in self._leases:
            raise RuntimeError("replica consumer lease is stale or already released")
        event = self._completion(completion)
        del self._leases[lease]
        self._released[lease] = event
        # Submission of release is not completion. reap() owns retirement.

    def retire(self, ticket):
        self._check(ticket)
        if self.state not in ("published", "consumed"):
            raise RuntimeError("retire requires published bank")
        self._retiring = True
        self.reap()

    def cancel(self, ticket):
        self._check(ticket)
        if self.state not in ("reserved", "filling", "ready"):
            raise RuntimeError("cancel cannot revoke published consumers")
        self._retiring = True
        self.reap()

    def reap(self):
        # Gather completion results before mutation. A query error leaves all
        # handles and retained storage pinned for explicit error recovery.
        writer_done = self._writer is None or self._writer.query()
        done = [lease for lease, event in self._released.items() if event.query()]
        if writer_done and self._retiring:
            self._writer = None
        for lease in done:
            del self._released[lease]
        if self._retiring and self._writer is None and not self.consumer_count:
            self.state = "retired"
            self.ticket = None
            self._retained = ()
        elif not self._retiring and self.state == "consumed" and not self.consumer_count:
            self.state = "published"
        return self.state


def enable_peer_reads(device, peer):
    """Use the official runtime to expose retained IPC imports to this device."""
    runtime = stream_runtime()
    runtime.musaDeviceCanAccessPeer.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    runtime.musaDeviceCanAccessPeer.restype = ctypes.c_int
    runtime.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    runtime.musaDeviceEnablePeerAccess.restype = ctypes.c_int
    runtime.musaGetErrorName.argtypes = [ctypes.c_int]
    runtime.musaGetErrorName.restype = ctypes.c_char_p
    runtime.musaGetLastError.argtypes = []
    runtime.musaGetLastError.restype = ctypes.c_int
    accessible = ctypes.c_int()
    with torch.musa.device(device):
        status = runtime.musaDeviceCanAccessPeer(ctypes.byref(accessible), device.index, peer.index)
        if status or not accessible.value:
            raise RuntimeError(f"GPU replica pull requires peer access: {device} -> {peer}, status={status}")
        status = runtime.musaDeviceEnablePeerAccess(peer.index, 0)
        if status:
            if runtime.musaGetErrorName(status) != b"musaErrorPeerAccessAlreadyEnabled":
                raise RuntimeError(f"musaDeviceEnablePeerAccess failed: {status}")
            runtime.musaGetLastError()


class GPUReplicaCache:
    """Immutable version-zero cache, with optional asynchronous peer pulls.

    The official IPC owner must outlive this cache and all its kernels. All
    requested experts must be on the destination's server. Only the server-local
    planner may feed this internal path; it has no cross-node transfer fallback.
    Call wait_ready on the consumer stream before reading replica weights. Updates
    and consumers are serialized on that stream, including prior FFN reads.
    """

    def __init__(self, ipc, kernels, *, overlap=False, separate_pull_check=False, pull_stream=None):
        if ipc.closed or not ipc.destination_stream_copies:
            raise ValueError("GPU replica cache requires open destination-stream IPC")
        self.ipc, self.kernels = ipc, kernels
        self.normal_bank_binding = getattr(ipc, "normal_bank_binding", None)
        if self.normal_bank_binding is not None:
            self.normal_bank_binding.check_ipc(ipc)
        self.separate_pull_check = separate_pull_check
        device = ipc.replica_weights[0].device
        if pull_stream is not None and (not overlap or pull_stream.device != device):
            raise ValueError("an explicit pull stream requires overlap on the replica device")
        replicas = ipc.replica_weights[0].shape[0]
        parts = len(ipc.home_weights)
        sizes = [t[0].numel() * t.element_size() for t in ipc.home_weights]
        if any(size <= 0 or size % 16 for size in sizes):
            raise ValueError("GPU IPC payload slices must be nonempty and 16-byte aligned")
        sources = [[0] * parts for _ in range(ipc.world)]
        banks = {ipc.rank: ipc.home_weights}
        source_pointers = {}
        for rank, handles in ipc.owners.items():
            if not getattr(ipc, "owners_by_expert", False):
                tensors = tuple(h.tensor for h in handles)
                banks[rank] = tensors
                continue
            expert, first = next(iter(handles.items()))
            tensors = tuple(h.tensor for h in first)
            bases = tuple(tensor.data_ptr() - expert * size for tensor, size in zip(tensors, sizes))
            for expert, expert_handles in handles.items():
                for index, handle in enumerate(expert_handles):
                    if handle.tensor.data_ptr() - expert * sizes[index] != bases[index]:
                        raise ValueError("GPU IPC expert slices do not share one source bank")
            banks[rank] = tensors
            source_pointers[rank] = list(bases)
        for rank, tensors in banks.items():
            if any(not t.is_contiguous() or t.data_ptr() % 16 for t in tensors):
                raise ValueError("GPU IPC source banks must be contiguous and aligned")
            sources[rank] = source_pointers.get(rank, [t.data_ptr() for t in tensors])
            if rank != ipc.rank and tensors[0].device != device:
                enable_peer_reads(device, tensors[0].device)
        if any(not t.is_contiguous() or t.shape[0] != replicas or t.data_ptr() % 16 for t in ipc.replica_weights):
            raise ValueError("GPU IPC destination banks must have matching contiguous aligned slots")
        # A blocking H2D here can wait behind peers entering their next collective.
        # Retain the pinned source for the lifetime of the asynchronous upload.
        self._pointer_table_host = torch.tensor(sources + [[t.data_ptr() for t in ipc.replica_weights], sizes],
                                                dtype=torch.int64,
                                                device="cpu",
                                                pin_memory=device.type != "cpu")
        self._pointer_table = torch.empty(self._pointer_table_host.shape, dtype=torch.int64, device=device)
        self._pointer_table.copy_(self._pointer_table_host, non_blocking=True)
        self.sources = self._pointer_table[:ipc.world]
        self.destinations = self._pointer_table[ipc.world]
        self.sizes = self._pointer_table[ipc.world + 1]
        self.bytes_per_expert = sum(sizes)
        self.residents = torch.full((ipc.world, replicas), -1, dtype=torch.int32, device=device)
        self.changed = torch.empty_like(self.residents)
        self.admitted = torch.zeros_like(self.residents, dtype=torch.bool)
        # Admission reads and writes only these two buffers: the requested layout
        # with unimportable slots blanked, and the priced mask limited to the
        # imported sources.  Allocating either per batch would put an allocator
        # call in the per-batch path.
        self.requested_importable = torch.empty_like(self.residents)
        self.admitted_limited = torch.empty_like(self.admitted)
        self.producer_wait_enqueued = False
        self.pull_stream = pull_stream
        if overlap and self.pull_stream is None:
            self.pull_stream = torch.musa.Stream(device=device)
        self.ready = torch.musa.Event() if overlap else None
        self.pull_submitted = False
        self._last_requested = None
        self._last_admitted = None
        self._admission_traced = False
        self._admission_reported = False
        # Endogenous pricing: fit the pair's own frames instead of trusting a
        # shipped per-machine calibration.  Off by default until a live run has
        # shown the measured price beside the shipped one.
        self.cost_meter = None
        self._pending_frame_window = None
        self._reported_sources = set()
        self._frames_seen = 0
        self._meter_warmup_frames = int(os.environ.get("PROBEEP_ADMISSION_METER_WARMUP_FRAMES", "64"))
        self._meter_warmup_reported = False
        self.gain_ledger = None
        # `endogenous` prices from this pair's own frames; `report` does the same
        # fit but keeps the shipped profile for the decision, so one cell can put
        # the two prices side by side without changing what gets admitted.
        self.cost_source_name = os.environ.get("PROBEEP_ADMISSION_COSTS", "")
        if self.cost_source_name in ("endogenous", "report"):
            from .expert_migration import MigrationGainLedger, NormalCostMeter
            if os.environ.get("PROBEEP_MIGRATION_GAIN", "1") == "1":
                self.gain_ledger = MigrationGainLedger(window=int(os.environ.get("PROBEEP_MIGRATION_GAIN_WINDOW", "16")))
            self.cost_meter = NormalCostMeter(window=int(os.environ.get("PROBEEP_ADMISSION_METER_WINDOW", "64")),
                                              min_samples=int(os.environ.get("PROBEEP_ADMISSION_METER_MIN_SAMPLES", "8")))

    def importable_requested(self, requested):
        """The requested layout with every cross-node slot blanked.

        This configuration imports weight banks from same-node peers only, so a
        slot whose owner sits on the other machine cannot be filled at any price.
        The device selector treats such a candidate as malformed input and drops
        the whole batch, so the slots are removed before it sees them instead of
        being silently filtered afterwards.
        """
        allowlist = self.ipc.expert_allowlist
        experts = allowlist.numel()
        importable = allowlist[requested.clamp(0, experts - 1)]
        self.requested_importable.copy_(requested)
        self.requested_importable.masked_fill_(~importable, -1)
        return self.requested_importable

    def _select_admission_for_mask(self, requested, assigned, counts, costs, *, alignment=256):
        """The selector `admission_mask` uses, indirect so a subclass can pin it.

        A direct `self.select_admission(...)` call is virtual dispatch, so a
        subclass that refuses the steady-state selector also refused the cold
        fill that `admit_current` documents as permitted - the prefetch cache
        raised `prefetch cache requires current globally ready residents` on the
        first admitted batch and took the scheduler down with it.  The indirection
        keeps the refusal for direct callers and gives the cold fill its own
        answer.
        """
        return self.select_admission(requested, assigned, counts, costs, alignment=alignment)

    def select_admission(self, requested, assigned, counts, costs, *, alignment=256):
        """Device endpoint-cost selector, not an IPC calibration provider.

        Costs must describe this batch/shape and the current IPC implementation.
        Synthetic costs are useful for correctness only. The returned reusable
        mask and all input metadata stay on the serialized consumer stream.
        """
        if self.ipc.closed:
            raise RuntimeError("GPU replica cache IPC owner is closed")
        self.wait_ready()
        priced = amortize_admission_costs(costs) or costs
        self.kernels.select_replica_admission(requested, assigned, counts, self.residents, self.admitted, self.ipc.home,
                                              self.ipc.ranks_per_server, alignment, priced["ms_per_route"], priced["transfer_ms"],
                                              priced["control_ms"], priced["route_ms"], priced["min_gain_ms"])
        return self.admitted

    def apply_host_update(self, update):
        """Execute the admitted *physical* destination slots; do not select or remap."""
        ipc = self.ipc
        if (ipc.closed or not ipc.owners_by_expert or not ipc.destination_stream_copies or self.pull_stream is None or self.ready is None
                or update.weight_version != 0):
            raise ValueError("host replica writer needs sliced destination-stream IPC")
        transfers = tuple(t for t in update.transfers if t[0] == ipc.rank)
        changed = [-1] * self.changed.shape[1]
        for _, slot, ex in transfers:
            owner, local = divmod(ex, ipc.home)
            if (owner == ipc.rank or local not in ipc.open_experts.get(owner, ()) or slot < ipc.home or slot >= ipc.home + len(changed)
                    or changed[slot - ipc.home] != -1 or update.residents[ipc.rank][slot - ipc.home] != ex):
                raise ValueError("host replica transfer does not match open IPC slots")
            changed[slot - ipc.home] = ex
        # Protect prior cache scratch, then fence this writer behind the current
        # caller and the last FFN consumer. copy_local owns the source-ready wait.
        self.wait_ready()
        caller = torch.musa.current_stream(self.residents.device)
        self.pull_stream.wait_stream(caller)
        with torch.musa.stream(self.pull_stream):
            copied = ipc.copy_local(transfers)
            if copied != len(transfers) * self.bytes_per_expert:
                raise RuntimeError("incomplete direct IPC payload")
            self.changed[ipc.rank].copy_(torch.tensor(changed, dtype=self.changed.dtype, device=self.changed.device))
            self.residents.copy_(torch.tensor(update.residents, dtype=self.residents.dtype, device=self.residents.device))
            self.ready.record(self.pull_stream)
        self.pull_submitted = True
        self._direct_copy_bytes = copied
        return copied

    def update(self, requested, route_map, *, admitted=None):
        """Apply an optional device per-expert mask, identical on all ranks.

        Rejected slots route home in the same normal executor. The mask is an
        execution contract, not a cost model or an end-to-end benefit guarantee.
        Returns False when the requested/admitted layout is already resident,
        allowing callers to bypass the pull kernel and ready event entirely.
        """
        if self.ipc.closed:
            raise RuntimeError("GPU replica cache IPC owner is closed")
        meter_report_requested = (requested is not None and self.cost_meter is not None
                                  and self.cost_source_name in ("endogenous", "report"))
        if meter_report_requested:
            requested_signature = requested.detach().to("cpu").tolist()
            admitted_signature = (None if admitted is None else admitted.detach().to("cpu").tolist())
        else:
            requested_signature = None
            admitted_signature = None
        if (meter_report_requested and requested_signature == self._last_requested and admitted_signature == self._last_admitted):
            return False
        # Protect changed/resident scratch even if the preceding caller did not
        # consume weights. The caller stream also orders previous FFN bank reads.
        self.wait_ready()
        started = None
        if self.cost_meter is not None:
            started = self._timing_event()
            started.record(torch.musa.current_stream(self.residents.device))
        args = (requested, self.residents, self.changed, route_map, self.ipc.home, self.ipc.ranks_per_server)
        if admitted is None:
            self.kernels.prepare_replica_cache(*args)
        else:
            self.kernels.prepare_replica_cache(*args, admitted)
        if self.cost_meter is not None:
            # The native table contains expert IDs, including zero; -1 means
            # unchanged. A sum of IDs can cancel a real fill. Use the global
            # predicate for the return contract and local fills for local time.
            changed = self.changed >= 0
            any_changed, frame_slots = torch.stack((changed.any().to(torch.int64), changed[self.ipc.rank].sum())).cpu().tolist()
            frame_bytes = frame_slots * int(self.bytes_per_expert)
        if self.cost_meter is not None and not any_changed:
            if started is not None:
                ended = self._timing_event()
                ended.record(torch.musa.current_stream(self.residents.device))
                self._queue_frame_window(started, ended, 0, requested_signature, 0)
            self._last_requested = requested_signature
            self._last_admitted = admitted_signature
            return False
        if self.pull_stream is None:
            self._pull()
        else:
            prepare_ready = torch.musa.Event()
            prepare_ready.record(torch.musa.current_stream(self.residents.device))
            self.prepare_ready = prepare_ready
            with torch.musa.stream(self.pull_stream):
                self.pull_stream.wait_event(prepare_ready)
                self._pull()
                self.ready.record(self.pull_stream)
            self.pull_submitted = True
            if started is not None:
                # The pull frame is the interval the device spends turning the
                # demand vector into resident weights, copies included.
                self._queue_frame_window(started, self.ready, frame_bytes, requested_signature, frame_slots)
        self._last_requested = requested_signature
        self._last_admitted = admitted_signature
        return True

    def _queue_frame_window(self, started, ended, copied, signature=None, filled=0):
        """Remember one device-timed frame and read it back sparsely.

        Reading an elapsed time synchronises, so only every eighth frame is
        drained: a price drifts slowly, batches do not.
        """
        if self.cost_meter is None:
            return
        self._drain_frame_window()
        self._pending_frame_window = (started, ended, int(copied), signature, int(filled))
        self._frames_seen += 1

    def _drain_frame_window(self):
        if self.cost_meter is None:
            return
        pending = self._pending_frame_window
        if pending is None or self._frames_seen % 8 != 0:
            return
        started, ended, copied, signature, filled = pending
        value = self._elapsed_ms(started, ended)
        if value is not None:
            self.cost_meter.record_frame(copied_bytes=copied, frame_ms=value)
            if self.gain_ledger is not None:
                # A frame that filled slots starts a comparison; a later frame
                # with the same demand closes it and books the difference.
                if filled > 0:
                    self.gain_ledger.note_fill(signature=signature, slots=filled, frame_ms=value)
                else:
                    self.gain_ledger.note_frame(signature=signature, frame_ms=value)
        self._pending_frame_window = None

    def admit_current(
        self,
        requested,
        assigned,
        counts,
        route_map,
        costs,
        *,
        alignment=256,
        allowed=None,
    ):
        """Apply current-demand admission through the concrete cache path."""
        admitted = self.admission_mask(requested, assigned, counts, costs, alignment=alignment, allowed=allowed)
        return self.update(requested, route_map, **({} if admitted is None else {"admitted": admitted}))

    def admission_mask(self, requested, assigned, counts, costs, *, alignment=256, allowed=None):
        """The one admission policy: price the slots, then keep what can be filled.

        ``allowed`` is importability, not a decision: this configuration imports
        weight banks from same-node peers only, so a slot whose owner sits on the
        other machine can never be filled whatever it is worth.  Treating that
        mask *as* the decision is what copied every importable replica on every
        hot batch regardless of whether it paid back.  With no price the mask is
        the whole answer, which is the declared fallback.
        """
        if self.gain_ledger is not None and not self.gain_ledger.admits():
            if not getattr(self, "_gain_stop_reported", False):
                self._gain_stop_reported = True
                print("[MIGRATION_GAIN_STOP] the last window did not pay; "
                      "admitting nothing", flush=True)
            return (torch.zeros_like(allowed) if allowed is not None else self.admitted)
        if self.cost_meter is not None:
            measured = self.cost_meter.costs(payload_bytes=self.bytes_per_expert)
            if measured is None and self.cost_source_name == "report":
                # Report-only must not change admission: an unidentifiable fit
                # simply means there is nothing to compare yet.
                measured = None
            elif measured is None:
                # The price cannot be identified without ever copying, so the
                # first frames are a bounded exploration: admit the importable
                # slots for a fixed number of frames, then price what was
                # measured.  Past the budget the answer is "admit nothing",
                # never "admit everything".
                if self._frames_seen < self._meter_warmup_frames:
                    if not self._meter_warmup_reported:
                        self._meter_warmup_reported = True
                        print("[ADMISSION_METER_WARMUP] exploring for %d frames "
                              "to identify the price" % self._meter_warmup_frames,
                              flush=True)
                    return allowed
                return (torch.zeros_like(allowed) if allowed is not None else self.admitted)
            if self.cost_source_name == "report":
                # Report-only: the fit runs and is printed beside the price the
                # profile is charging, and the profile still decides.  Nothing
                # about admission changes, which is what makes the comparison
                # safe to run on a live cell.
                if "report" not in self._reported_sources:
                    self._reported_sources.add("report")
                    shipped = costs or {}
                    print("[ADMISSION_METER_REPORT] measured_control_ms=%.4f "
                          "measured_transfer_ms=%.4f profile_control_ms=%.4f "
                          "profile_transfer_ms=%.4f profile_transfer_ms_local=%.4f "
                          "measured_min_gain_ms=%.4f profile_min_gain_ms=%.4f "
                          "samples=%d copy_samples=%d" %
                          (measured["control_ms"], measured["transfer_ms"], float(shipped.get(
                              "control_ms", -1.0)), float(shipped.get("transfer_ms", -1.0)), float(shipped.get("transfer_ms_local", -1.0)),
                           measured["min_gain_ms"], float(shipped.get("min_gain_ms", -1.0)), measured["samples"], measured["copy_samples"]),
                          flush=True)
                costs = costs if costs is not None else measured
            else:
                costs = measured
            if ("measured" not in self._reported_sources and self.cost_source_name == "endogenous"):
                self._reported_sources.add("measured")
                print("[ADMISSION_METER] source=measured control_ms=%.4f "
                      "transfer_ms=%.4f copy_marginal_ms=%.4f min_gain_ms=%.4f "
                      "samples=%d copy_samples=%d" % (measured["control_ms"], measured["transfer_ms"], measured["copy_marginal_ms"],
                                                      measured["min_gain_ms"], measured["samples"], measured["copy_samples"]),
                      flush=True)
        if costs is None:
            if os.environ.get("PROBEEP_ADMISSION_PRICING") != "0":
                # The unpriced path is not a policy, it is a wiring bug: a
                # cache with no price admitted every importable slot and every
                # run called that "the cost model did not run".  Refuse loudly
                # instead of silently admitting everything.
                raise RuntimeError("admission pricing is required but no costs were supplied; "
                                   "set PROBEEP_ADMISSION_PRICING=0 to run the declared "
                                   "unpriced fallback deliberately")
            # The one declared fallback: no price, so importability is the whole
            # answer.  It is loud and counted because a silent fallback is what
            # let an unpriced pair look priced for a whole night.
            if not getattr(self, "_admission_fallback_reported", False):
                self._admission_fallback_reported = True
                print("[ADMISSION_FALLBACK] unpriced by "
                      "PROBEEP_ADMISSION_PRICING=0", flush=True)
            return allowed
        if (not self._admission_traced and os.environ.get("PROBEEP_ADMISSION_TRACE") == "1"):
            # Printed before the selector so a stall after this line localises
            # to the kernel rather than to the runtime wiring.
            self._admission_traced = True
            print("[ADMISSION_BEFORE_SELECT] requested=%d replicas=%d home=%d" %
                  (int(requested.numel()), int(requested.shape[1]), int(self.ipc.home)),
                  flush=True)
        admitted = self._select_admission_for_mask(
            requested if allowed is None else self.importable_requested(requested),
            assigned,
            counts,
            costs,
            alignment=alignment,
        )
        if allowed is not None:
            torch.bitwise_and(admitted, allowed, out=self.admitted_limited)
            admitted = self.admitted_limited
        self._retain_admitted(admitted)
        if (not self._admission_reported and os.environ.get("PROBEEP_ADMISSION_TRACE") == "1"):
            # One host readback per process proves the served path was priced.
            # Without it a run cannot tell "the selector ran and refused" from
            # "the selector was never called", which is the defect being fixed.
            self._admission_reported = True
            requested_count = int((requested >= 0).sum().item())
            admitted_count = int(admitted.sum().item())
            importable = ("n/a" if allowed is None else int(allowed.sum().item()))
            print("[ADMISSION_TRACE] requested=%d importable=%s admitted=%d "
                  "control_ms=%.4f transfer_ms=%.4f min_gain_ms=%.4f" %
                  (requested_count, importable, admitted_count, float(costs["control_ms"]), float(
                      costs["transfer_ms"]), float(costs["min_gain_ms"])),
                  flush=True)
        return admitted

    def _retain_admitted(self, admitted):
        """Keep the mask alive while the asynchronous pull still reads it."""
        retained = getattr(self, "_admitted_tensors", [])
        retained.append(admitted)
        if len(retained) > 32:
            retained.pop(0)
        self._admitted_tensors = retained

    def wait_ready(self):
        if self.pull_submitted:
            torch.musa.current_stream(self.residents.device).wait_event(self.ready)

    def _pull(self, *, completed_blocks=None):
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None:
            binding.check_ipc(self.ipc)
            binding.before_write(binding.owner)
        if not self.producer_wait_enqueued:
            # Only peer reads need these fences, not initialization or earlier collectives.
            stream = torch.musa.current_stream(self.residents.device)
            for event in self.ipc.ready_events.values():
                stream.wait_event(event)
            self.producer_wait_enqueued = True
        if (completed_blocks is None and getattr(self.ipc, "owners_by_expert", False)
                and os.environ.get("PROBEEP_NORMAL_DIRECT_IPC_COPY", "1") == "1"):
            # copy_local only consumes this destination's transfers. Avoid
            # downloading and decoding every other rank's slot table.
            destination = self.ipc.rank
            row = self.changed[destination].detach().cpu().tolist()
            transfers = [(destination, slot + self.ipc.home, expert) for slot, expert in enumerate(row) if expert >= 0]
            self._direct_copy_bytes = self.ipc.copy_local(transfers)
            return
        if os.environ.get("PROBEEP_MUSA_IPC_AUDIT") == "1":
            changed = self.changed.detach().cpu().tolist()
            pointers = self.sources.detach().cpu().tolist()
            for destination, row in enumerate(changed):
                del destination
                for part, expert in enumerate(row):
                    if expert < 0:
                        continue
                    owner = expert // self.ipc.home
                    local_expert = expert % self.ipc.home
                    if (getattr(self.ipc, "owners_by_expert", False) and local_expert not in self.ipc.open_experts[owner]):
                        raise RuntimeError("IPC admission references unimported expert "
                                           f"{expert} from owner {owner}, part {part}")
                    if pointers[owner][part] == 0:
                        raise RuntimeError("IPC admission references unimported expert "
                                           f"{expert} from owner {owner}, part {part}")
        args = (self.changed, self.sources, self.destinations, self.sizes, self.ipc.rank, self.ipc.home)
        if completed_blocks is not None:
            self.kernels.pull_replica_weights(*args, True, completed_blocks)
        elif self.separate_pull_check:
            self.kernels.pull_replica_weights(*args, True)
        else:
            self.kernels.pull_replica_weights(*args)


class GPUReplicaPrefetchCache(GPUReplicaCache):
    """Experimental per-layer prefetch with nonblocking publication.

    One instance owns one layer's immutable weights and demand history. Call
    prefetch before independent compute, gather ready_row alongside the current
    histogram, then publish_ready using that *global* table and current demand.
    finish_consumption must follow the FFN submission on the same stream. A late
    pull hides changed slots, while prepared, unchanged slots remain available.
    It never delays the consumer or exposes a partially overwritten slot.

    Windows and costs are caller-supplied estimates, not timing measurements.
    This class does not infer next-layer demand from the current layer.
    """

    def __init__(self, ipc, kernels, *, publish_slots=False, preserves_owner_groups=False):
        self.preserves_owner_groups = preserves_owner_groups
        with ipc.destination_prefetch_stream() as pull_stream:
            super().__init__(ipc, kernels, overlap=True, separate_pull_check=True, pull_stream=pull_stream)
            self.completed_blocks = (torch.empty(self.residents.shape[1], dtype=torch.int32, device=self.residents.device)
                                     if publish_slots else None)
            self.history = None
            self.history_read = torch.musa.Event()
            self.history_read_pending = False
            self.consumer_active = False
            self.consumer_done = torch.musa.Event()
            self.consumer_done_pending = False
            self._consumer_stream = None
            self.windows = torch.empty(ipc.world, dtype=_control_dtype(self.residents.device), device=self.residents.device)
            self.benefits = torch.zeros_like(self.residents, dtype=self.windows.dtype)
            self.prefetch_map = torch.empty(
                ipc.world * (ipc.home + self.residents.shape[1]),
                dtype=torch.int64,
                device=self.residents.device,
            )
            self.visible_residents = torch.empty_like(self.residents)
            self.visible_changed = torch.empty_like(self.residents)
            self.visible_admitted = torch.empty_like(self.admitted)
            self.ready_state = torch.zeros(3, dtype=torch.int32, device=self.residents.device)
            self.ready_state[0].fill_(1)
            width = ipc.world * ipc.home + self.residents.shape[1]
            self.count_payload = torch.empty(width, dtype=torch.int32, device=self.residents.device)
            self.gathered_payload = torch.empty((ipc.world, width), dtype=torch.int32, device=self.residents.device)
            self.globally_ready = torch.empty_like(self.residents)
            self.counters = dict(
                submitted=0,
                busy=0,
                late=0,
                no_history=0,
                published=0,
                history_skipped=0,
                unpriced_route=0,
                predicted_experts=0,
                actual_experts=0,
                predicted_hits=0,
                wasted_bytes=0,
            )
            self.prefetch_stats_enabled = (os.environ.get("PROBEEP_PREFETCH_STATS", "0") == "1"
                                           or os.environ.get("PROBEEP_PREFETCH_TIMELINE", "0") == "1")
            self._predicted_experts = None
            self._last_prediction_stats = dict(
                predicted_expert_hit_rate=None,
                predicted_expert_count=0,
                actual_expert_count=0,
                wasted_bytes=0,
            )
            # Native normal execution does not expose a dispatch/FFN split. Keep
            # the timeline strictly diagnostic and opt-in so the default prefetch
            # path pays no event construction or host synchronization cost.
            self.timeline_enabled = os.environ.get("PROBEEP_PREFETCH_TIMELINE") == "1"
            self.timeline_records = []
            self._timeline_seq = 0
            self._timeline = None
            self._consumer_start_event = None
            self._consumer_end_event = None
            self.timeline_layer = None

    @staticmethod
    def _timing_event():
        try:
            return torch.musa.Event(enable_timing=True)
        except (TypeError, RuntimeError):
            return torch.musa.Event()

    @staticmethod
    def _elapsed_ms(start, end):
        if start is None or end is None:
            return None
        try:
            value = float(start.elapsed_time(end))
        except (AttributeError, RuntimeError, TypeError):
            return None
        return value if math.isfinite(value) else None

    def mark_consumer_start(self):
        """Record first use of the prefetched bank on the consumer stream."""
        if not self.timeline_enabled or self._timeline is None:
            return
        event = self._timing_event()
        event.record(torch.musa.current_stream(self.residents.device))
        self._consumer_start_event = event
        self._timeline["consumer_start"] = event

    def mark_consumer_end(self):
        """Record the end of the opaque native dispatch+FFN call."""
        if not self.timeline_enabled or self._timeline is None:
            return
        event = self._timing_event()
        event.record(torch.musa.current_stream(self.residents.device))
        self._consumer_end_event = event
        self._timeline["consumer_end"] = event

    def _finish_timeline(self):
        if not self.timeline_enabled or self._timeline is None:
            return
        timeline = self._timeline
        transfer_start = timeline.get("transfer_start")
        transfer_done = timeline.get("transfer_done")
        consumer_start = timeline.get("consumer_start")
        consumer_end = timeline.get("consumer_end")
        # Diagnostic mode must wait for the recorded device events before
        # reading elapsed_time; this synchronization is opt-in and never runs
        # on the normal prefetch path.
        for event in (transfer_start, transfer_done, consumer_start, consumer_end):
            if event is not None:
                with contextlib.suppress(AttributeError, RuntimeError):
                    event.synchronize()
        transfer_ms = self._elapsed_ms(transfer_start, transfer_done)
        first_use_ms = self._elapsed_ms(transfer_start, consumer_start)
        finish_ms = self._elapsed_ms(transfer_start, consumer_end)
        late = bool(timeline.get("late"))
        # ``transfer_done -> consumer_start`` is the idle gap after the copy;
        # it is not communication hidden by computation.  The only safe
        # overlap window exposed by the opaque native executor is the time from
        # submission until first use.  Cap it by the measured copy duration.
        hidden_ms = None
        overlap_success = False
        if (not late and transfer_ms is not None and first_use_ms is not None and transfer_done is not None and consumer_start is not None
                and transfer_ms > 0.0 and 0.0 < first_use_ms < transfer_ms):
            # The consumer entered before the copy completed.  If it entered
            # after transfer_done, there is no communication hidden by compute.
            hidden_ms = first_use_ms
            overlap_success = True
        elif (not late and transfer_ms is not None and first_use_ms is not None and transfer_done is not None
              and consumer_start is not None):
            hidden_ms = 0.0
        record = dict(
            seq=timeline["seq"],
            layer=self.timeline_layer,
            rank=self.ipc.rank,
            transfer_done=transfer_done is not None,
            first_use=consumer_start is not None,
            late=late,
            overlap_success=overlap_success,
            wait_ms=0.0,  # late fallback is nonblocking; no current-layer wait
            hidden_ms=hidden_ms,
            transfer_ms=transfer_ms,
            first_use_ms=first_use_ms,
            finish_ms=finish_ms,
            **self._last_prediction_stats,
        )
        self.timeline_records.append(record)
        if os.environ.get("PROBEEP_PREFETCH_TIMELINE_TRACE") == "1":
            print("PROBEEP_PREFETCH_TIMELINE " + json.dumps(record), flush=True)
        self._timeline = None
        self._consumer_start_event = None
        self._consumer_end_event = None

    def wait_ready(self):
        # Only globally published, completed slots are routed to this bank.
        # OfficialNormalExecutor retains this hook, but must not wait for a
        # speculative copy that missed its deadline.
        return

    def _pull(self):
        super()._pull(completed_blocks=self.completed_blocks)

    def update(self, *args, **kwargs):
        raise RuntimeError("prefetch cache requires ready-row publication")

    def select_admission(self, *args, **kwargs):
        raise RuntimeError("prefetch cache requires current globally ready residents")

    def _select_admission_for_mask(self, requested, assigned, counts, costs, *, alignment=256):
        """Cold fill only: use the ordinary selector this class refuses elsewhere.

        `admit_current` retires the speculative pull and then fills the hot slot
        exactly like the current-demand cache, so the base selector is the right
        arithmetic here.  Every other path keeps the refusal above.
        """
        return GPUReplicaCache.select_admission(self, requested, assigned, counts, costs, alignment=alignment)

    def admit_current(
        self,
        requested,
        assigned,
        counts,
        route_map,
        costs,
        *,
        alignment=256,
        allowed=None,
    ):
        """Cold-fill a new hotspot after all published prefetches complete."""
        # A miss can occur on the first hot batch, before any ready-row has
        # published a replica.  The current-demand copy is still required to
        # make progress.  Retire the preceding speculative pull first, then
        # use the ordinary cache path so no partially overwritten slot can be
        # exposed.  Later publications remain ready-row constrained.
        GPUReplicaCache.wait_ready(self)
        admitted = GPUReplicaCache.admission_mask(self, requested, assigned, counts, costs, alignment=alignment, allowed=allowed)
        return GPUReplicaCache.update(self, requested, route_map, **({} if admitted is None else {"admitted": admitted}))

    def _record_prediction_hit(self, counts):
        if not self.prefetch_stats_enabled or self._predicted_experts is None:
            return
        try:
            predicted = set(int(value) for value in self._predicted_experts.detach().cpu().tolist() if int(value) >= 0)
            actual_rows = counts.detach().cpu().reshape(-1).tolist()
            actual = {index for index, value in enumerate(actual_rows) if int(value) > 0}
        except (RuntimeError, TypeError, ValueError):
            return
        hits = len(predicted & actual)
        wasted = (len(predicted) - hits) * self.bytes_per_expert
        self._last_prediction_stats = dict(predicted_expert_hit_rate=(hits / len(predicted) if predicted else None),
                                           predicted_expert_count=len(predicted),
                                           actual_expert_count=len(actual),
                                           wasted_bytes=wasted)
        self.counters["predicted_experts"] += len(predicted)
        self.counters["actual_experts"] += len(actual)
        self.counters["predicted_hits"] += hits
        self.counters["wasted_bytes"] += wasted
        self._predicted_experts = None

    def observe(self, requested, assigned, counts):
        """Save this layer's current demand, without overwriting an active reader."""
        if self.ipc.closed:
            raise RuntimeError("GPU replica cache IPC owner is closed")
        inputs = (requested, assigned, counts)
        world, replicas = self.residents.shape
        shapes = ((world, replicas), (world, self.ipc.home + replicas), (world, world * self.ipc.home))
        if any(value.shape != shape or value.dtype != torch.int32 or value.device != self.residents.device or not value.is_contiguous()
               for value, shape in zip(inputs, shapes)):
            raise ValueError("prefetch history requires fixed device int32 metadata")
        self._record_prediction_hit(counts)
        if self.history_read_pending and not self.history_read.query():
            self.counters["history_skipped"] += 1
            return False
        self.history_read_pending = False
        if self.history is None:
            self.history = tuple(value.clone() for value in inputs)
        else:
            for output, value in zip(self.history, inputs):
                output.copy_(value)
        return True

    def prefetch(self, costs, windows, *, alignment=256):
        """Queue a positive-benefit prefix from this layer's own history.

        windows uses float32 on MUSA and float64 on CPU/CUDA, in milliseconds per rank.
        No scalar metadata is copied to the host. A busy bank keeps its old
        transaction; callers must not use history age as a correctness promise.
        """
        costs = getattr(self, "admission_costs", None) or costs
        if self.ipc.closed:
            raise RuntimeError("GPU replica cache IPC owner is closed")
        # A positive expert gain is meaningless until the extra normal data
        # plane work is priced.  The route term covers the additional
        # dispatch/combine traffic caused by a replica; treating an omitted
        # value as zero would turn the selector into an optimistic migration
        # gate.  Keep the consumer on the official path until a measured
        # profile supplies it.
        route_cost = costs.get("route_ms", 0.0)
        if not math.isfinite(route_cost) or route_cost <= 0:
            self.counters["unpriced_route"] += 1
            return False
        if (windows.shape != self.windows.shape or windows.dtype != self.windows.dtype or windows.device != self.windows.device
                or not windows.is_contiguous()):
            raise ValueError(f"prefetch windows require a device {str(self.windows.dtype)[6:]} vector per rank")
        if self.consumer_active:
            raise RuntimeError("finish the current consumer before prefetching its bank")
        if self.history is None:
            self.counters["no_history"] += 1
            return False
        if self.pull_submitted and not self.ready.query():
            self.counters["busy"] += 1
            return False
        caller = self._check_consumer_stream()
        self.windows.copy_(windows)
        self.ready_state[0].zero_()
        self.pull_stream.wait_stream(caller)
        if self.timeline_enabled:
            self._timeline_seq += 1
            self._timeline = dict(seq=self._timeline_seq,
                                  late=False,
                                  transfer_start=self._timing_event(),
                                  transfer_done=None,
                                  consumer_start=None,
                                  consumer_end=None)
        with torch.musa.stream(self.pull_stream):
            if self._timeline is not None:
                self._timeline["transfer_start"].record(self.pull_stream)
            requested, assigned, counts = self.history
            # Prefetch windows are physical remaining compute.  Do not
            # amortize transfer/control here: a copy still occupies 1.18 ms
            # of the current layer's overlap window.
            self.kernels.select_replica_admission(requested, assigned, counts, self.residents, self.admitted, self.ipc.home,
                                                  self.ipc.ranks_per_server, alignment, costs["ms_per_route"], costs["transfer_ms"],
                                                  costs["control_ms"], costs["route_ms"], costs["min_gain_ms"], self.windows, self.benefits,
                                                  **({
                                                      "owner_groups": True
                                                  } if self.preserves_owner_groups else {}))
            if self.prefetch_stats_enabled:
                self._predicted_experts = requested.masked_select(self.admitted).clone()
            prepare_args = (requested, self.residents, self.changed, self.prefetch_map, self.ipc.home, self.ipc.ranks_per_server,
                            self.admitted, self.ready_state, self.ipc.rank)
            if self.completed_blocks is not None:
                prepare_args += (self.completed_blocks, )
            self.kernels.prepare_replica_cache(*prepare_args)
            self.history_read.record(self.pull_stream)
            self._pull()
            self.kernels.publish_replica_ready(self.ready_state)
            self.ready.record(self.pull_stream)
            if self._timeline is not None:
                self._timeline["transfer_done"] = self._timing_event()
                self._timeline["transfer_done"].record(self.pull_stream)
        self.history_read_pending = True
        self.pull_submitted = True
        self.counters["submitted"] += 1
        return True

    def ready_row(self, output):
        """Append this row to the *existing* counts collective, not a new vote."""
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None:
            binding.check_ipc(self.ipc)
        if self.ipc.closed:
            raise RuntimeError("GPU replica cache IPC owner is closed")
        if (output.shape != self.residents.shape[1:] or output.dtype != torch.int32 or output.device != self.residents.device
                or not output.is_contiguous()):
            raise ValueError("ready row requires a device int32 slot vector")
        if self.consumer_active:
            raise RuntimeError("a prefetch bank already has an active consumer")
        self._check_consumer_stream()
        # ``ready_state`` is written by the pull stream after the replica
        # weights have been copied and published.  Do not wait for a late
        # speculative pull on the consumer stream: a missed window must fall
        # back to the official home route for this batch.  ``query`` is a
        # nonblocking event poll; only a completed event makes it safe to
        # snapshot the device state.  Clearing the output is independent of
        # the pull stream and therefore cannot race its writes.
        if self.pull_submitted and not self.ready.query():
            output.fill_(-1)
            self.ready_state[2] += 1
            self.consumer_active = True
            self.counters["late"] += 1
            if self._timeline is not None:
                self._timeline["late"] = True
            return output
        self.consumer_active = True
        args = (self.residents, self.ready_state, output, self.ipc.rank, self.changed)
        if self.completed_blocks is not None:
            args += (self.completed_blocks, len(self.ipc.home_weights))
        self.kernels.snapshot_replica_ready(*args)
        return output

    def publish_ready(self, requested, assigned, counts, globally_ready, route_map, costs, *, alignment=256):
        """Reprice current routes, using only globally agreed completed slots."""
        if not self.consumer_active:
            raise RuntimeError("gather ready_row before publishing routes")
        if self.ipc.closed:
            raise RuntimeError("GPU replica cache IPC owner is closed")
        if (globally_ready.shape != self.residents.shape or globally_ready.dtype != torch.int32
                or globally_ready.device != self.residents.device or not globally_ready.is_contiguous()):
            raise ValueError("global readiness requires a device int32 resident matrix")
        self.visible_residents.copy_(globally_ready)
        costs = getattr(self, "admission_costs", None) or costs
        priced = amortize_admission_costs(costs) or costs
        self.kernels.select_replica_admission(requested, assigned, counts, self.visible_residents, self.visible_admitted, self.ipc.home,
                                              self.ipc.ranks_per_server, alignment, priced["ms_per_route"], priced["transfer_ms"],
                                              priced["control_ms"], priced["route_ms"], priced["min_gain_ms"], None, None, True,
                                              **({
                                                  "owner_groups": True
                                              } if self.preserves_owner_groups else {}))
        # The old cache mapper retains matching physical slots. Restricting its
        # input to residents makes this a pure route publication: no peer pull,
        # cache mutation, or dependency on a late speculative transaction.
        self.kernels.prepare_replica_cache(requested, self.visible_residents, self.visible_changed, route_map, self.ipc.home,
                                           self.ipc.ranks_per_server, self.visible_admitted)
        self.counters["published"] += 1
        return self.visible_admitted

    def collect_counts(self, histogram, counts, group, prepare_input=None):
        """One counts collective also publishes completed physical slots."""
        experts = self.ipc.world * self.ipc.home
        self.count_payload[:experts].copy_(histogram)
        self.ready_row(self.count_payload[experts:])
        if prepare_input is None:
            dist.all_gather_into_tensor(self.gathered_payload.view(-1), self.count_payload, group=group)
        else:
            work = dist.all_gather_into_tensor(self.gathered_payload.view(-1), self.count_payload, group=group, async_op=True)
            try:
                prepare_input()
            finally:
                work.wait()
        counts.copy_(self.gathered_payload[:, :experts])
        self.globally_ready.copy_(self.gathered_payload[:, experts:])

    def _check_consumer_stream(self):
        stream = torch.musa.current_stream(self.residents.device)
        if self._consumer_stream is None:
            self._consumer_stream = stream
        elif stream != self._consumer_stream:
            raise RuntimeError("prefetch bank consumption requires its owning stream")
        return stream

    def finish_consumption(self):
        if not self.consumer_active:
            raise RuntimeError("no active prefetch bank consumer")
        stream = self._check_consumer_stream()
        self.consumer_done.record(stream)
        self.consumer_done_pending = True
        self._finish_timeline()
        self.consumer_active = False


class LayerPrefetchScheduler:
    """Bound one speculative transaction per EP layout, using measured costs.

    The profile names the submission layer and target layer separately. Only
    the target runtime supplies demand history; the source layer supplies an
    execution opportunity, never its router counts. Host queries bound backlog,
    while GPU snapshots remain authoritative for replica publication.
    """

    def __init__(self, profile):
        self.current_layout = profile.get("scope") == "current_layout_compute_windows"
        if (profile.get("scope") not in ("measured_layer_entry_windows", "current_layout_compute_windows") or not profile.get("evidence")
                or not profile.get("transitions")):
            raise ValueError("prefetch requires measured windows or compute costs with evidence")
        self.transitions = {}
        for row in profile["transitions"]:
            source, target = row["source_layer"], row["target_layer"]
            if (type(source) is not int or type(target) is not int or source >= target or source in self.transitions):
                raise ValueError("invalid or ambiguous prefetch transition")
            if self.current_layout:
                if (not math.isfinite(row["ms_per_padded_row"]) or row["ms_per_padded_row"] <= 0 or not math.isfinite(row["reserve_ms"])
                        or row["reserve_ms"] < 0):
                    raise ValueError("invalid source compute costs")
            else:
                tokens, windows = row["tokens_by_rank"], row["milliseconds_by_rank"]
                if (not tokens or len(tokens) != len(windows) or any(type(n) is not int or n < 0 for n in tokens)
                        or any(not math.isfinite(v) or v < 0 for v in windows)):
                    raise ValueError("invalid or ambiguous prefetch transition")
            self.transitions[source] = row
        self.runtimes = {}
        self.windows = {}
        self.pending = {}
        self.counters = dict(submitted=0, missing_target=0, shape_mismatch=0, busy=0, no_history=0)

    def register(self, layout, layer, runtime):
        self.runtimes[layout, layer] = runtime
        if self.current_layout:
            if layer in self.transitions:
                self.windows[layout, layer] = torch.empty(runtime.world, dtype=_control_dtype(runtime.device), device=runtime.device)
                runtime.normal_prefetch_submit = lambda: self.after_layout(layout, layer)
            return
        for source, row in self.transitions.items():
            if row["target_layer"] != layer:
                continue
            if len(row["tokens_by_rank"]) != runtime.world:
                raise ValueError("prefetch window EP size differs from runtime")
            # Initialization only; retained pinned storage avoids an implicit
            # blocking scalar upload when the next forward submits a prefetch.
            host = torch.tensor(row["milliseconds_by_rank"], dtype=_control_dtype(runtime.device), pin_memory=runtime.device.type != "cpu")
            device = torch.empty(runtime.world, dtype=_control_dtype(runtime.device), device=runtime.device)
            device.copy_(host, non_blocking=True)
            self.windows[layout, source] = (host, device)

    def enter(self, layout, source_layer, tokens):
        if self.current_layout:
            return False  # Current placement is not available at layer entry.
        row = self.transitions.get(source_layer)
        if row is None:
            return False
        target = self.runtimes.get((layout, row["target_layer"]))
        if target is None:
            self.counters["missing_target"] += 1
            return False
        if (tokens != row["tokens_by_rank"][target.rank] or target.tokens != max(1, tokens)):
            self.counters["shape_mismatch"] += 1
            return False
        return self.submit(layout, target, self.windows[layout, source_layer][1])

    def after_layout(self, layout, source_layer):
        """Use source work for time, and target history for expert identity.

        Run on the source caller stream before dispatch/FFN. The one small
        kernel reads the final route map, including rejected replicas, and
        pads only after merging logical assignments into physical experts.
        No count collective, host scalar or tensor allocation is added here.
        Costs must be calibrated for the deployed FFN and copy contention;
        this work-based estimate is not a guarantee of idle compute capacity.
        """
        row = self.transitions[source_layer]
        target = self.runtimes.get((layout, row["target_layer"]))
        if target is None:
            self.counters["missing_target"] += 1
            return False
        # The target cache owns the only demand history that can identify
        # useful experts.  On the first batch (and after a history read is
        # still in flight), no prefetch can be admitted.  Check this host
        # attribute before launching the layout-window kernel; the check does
        # not read a device scalar or synchronize a stream.
        cache = getattr(target, "normal_prefetch_cache", None)
        if cache is None or getattr(cache, "history", None) is None:
            self.counters["no_history"] += 1
            return False
        prior = self.pending.get(layout)
        if prior is not None and not prior.ready.query():
            self.counters["busy"] += 1
            return False
        source = self.runtimes[layout, source_layer]
        windows = self.windows[layout, source_layer]
        executor = getattr(source, "normal_executor", None)
        slot_expert = source.normal_placement.get("slot_expert")
        origin_counts = getattr(source, "counts", None)
        dependencies = (getattr(source, "normal_prepare_input_overlap", None) is False and executor is not None
                        and getattr(executor, "prepared_input", self) is None and isinstance(slot_expert, torch.Tensor)
                        and isinstance(origin_counts, torch.Tensor))
        if dependencies:
            source.planner_extension.estimate_layout_compute_windows(source.normal_placement["slot_count"],
                                                                     source.route_map,
                                                                     windows,
                                                                     source.normal_alignment,
                                                                     row["ms_per_padded_row"],
                                                                     row["reserve_ms"],
                                                                     slot_expert=slot_expert,
                                                                     origin_counts=origin_counts)
        else:
            source.planner_extension.estimate_layout_compute_windows(source.normal_placement["slot_count"], source.route_map, windows,
                                                                     source.normal_alignment, row["ms_per_padded_row"], row["reserve_ms"])
        # FFN-only windows are ~1 ms on the 1P1D hotspot, shorter than the
        # measured 1.18 ms replica copy.  Long prefill attention is several
        # milliseconds and is the actual overlap budget for the next layer.
        try:
            floor = float(os.environ.get("PROBEEP_NORMAL_PREFETCH_WINDOW_FLOOR_MS", "0") or "0")
        except ValueError:
            floor = 0.0
        if floor > 0:
            windows.clamp_(min=floor)
        return self.submit(layout, target, windows, check_pending=False)

    def submit(self, layout, target, windows, *, check_pending=True):
        prior = self.pending.get(layout)
        if check_pending and prior is not None and not prior.ready.query():
            self.counters["busy"] += 1
            return False
        cache = target.normal_prefetch_cache
        if cache.prefetch(target.normal_admission, windows, alignment=target.normal_alignment):
            self.pending[layout] = cache
            self.counters["submitted"] += 1
            return True
        return False
