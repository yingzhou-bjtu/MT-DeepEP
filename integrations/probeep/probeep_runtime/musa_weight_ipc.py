"""Same-host pulls from immutable FP8 home banks using official MUSA IPC."""

import ctypes
import os
import socket
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache

import torch
import torch.distributed as dist


@lru_cache(maxsize=1)
def stream_runtime():
    runtime = ctypes.CDLL("libmusart.so")
    runtime.musaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    runtime.musaStreamCreateWithFlags.restype = ctypes.c_int
    runtime.musaStreamDestroy.argtypes = [ctypes.c_void_p]
    runtime.musaStreamDestroy.restype = ctypes.c_int
    runtime.musaMemcpyPeerAsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    runtime.musaMemcpyPeerAsync.restype = ctypes.c_int
    return runtime


def copy_on_destination_stream(dst, src, stream):
    """Copy immutable, contiguous weight slices; the caller supplies readiness."""
    if (not src.is_contiguous() or not dst.is_contiguous() or src.dtype != dst.dtype or src.shape != dst.shape or src.is_conj()
            or dst.is_conj() or src.is_neg() or dst.is_neg() or src.device.type != "musa" or dst.device.type != "musa"
            or stream.device != dst.device):
        raise ValueError("native IPC copy requires matching contiguous MUSA slices and destination stream")
    with torch.musa.device(dst.device):
        status = stream_runtime().musaMemcpyPeerAsync(dst.data_ptr(), dst.device.index, src.data_ptr(), src.device.index,
                                                      src.numel() * src.element_size(), stream.musa_stream)
    if status:
        raise RuntimeError(f"musaMemcpyPeerAsync failed: {status}")


def _release_unopened(handle):
    counter, offset = handle.shared_storage_info[4:6]
    torch.UntypedStorage._release_ipc_counter_musa(counter, offset)


def _exchange_ipc_phase(group, world, phase, operation, *args):
    local_error = None
    try:
        message = (None, operation(*args))
    except Exception as exc:
        # A local device failure must not skip the rendezvous with healthy peers.
        local_error = exc
        message = (type(exc).__name__, None)
    replies = [None] * world
    dist.all_gather_object(replies, message, group=group)
    for rank, (error, _) in enumerate(replies):
        if error is not None:
            raise RuntimeError(f'weight IPC {phase} failed on rank {rank}: {error}') from local_error
    return [payload for _, payload in replies]


class PeerStream:
    """One nonblocking stream per peer device, shared by serial rank-local layers.

    Acquire/release run on the rank's model thread, outside graph capture.
    ExternalStream avoids initializing a full Torch-MUSA pool on every peer.
    """

    pool = {}

    @classmethod
    def acquire(cls, device):
        if device in cls.pool:
            owner = cls.pool[device]
            owner.users += 1
            return owner
        owner = cls(device)
        cls.pool[device] = owner
        return owner

    def __init__(self, device):
        self.device, self.users = device, 1
        self.runtime = stream_runtime()
        self.pointer = ctypes.c_void_p()
        with torch.musa.device(device):
            # musaStreamNonBlocking = 0x01 in the installed MUSA driver_types.h.
            status = self.runtime.musaStreamCreateWithFlags(ctypes.byref(self.pointer), 1)
            if status:
                raise RuntimeError(f"musaStreamCreateWithFlags failed: {status}")
            try:
                self.stream = torch.musa.ExternalStream(self.pointer.value, device=device)
            except Exception:
                self.runtime.musaStreamDestroy(self.pointer)
                raise

    def release(self):
        if self.users <= 0:
            raise RuntimeError("peer stream already released")
        if self.users > 1:
            self.users -= 1
            return
        self.stream.synchronize()
        with torch.musa.device(self.device):
            status = self.runtime.musaStreamDestroy(self.pointer)
        if status:
            raise RuntimeError(f"musaStreamDestroy failed: {status}")
        self.users = 0
        del self.pool[self.device]


class ImmutableWeightIPC:
    """Keep producer banks and imported owners alive until all readers finish.

    Initialization is collective on the full-world Gloo group. Home weights
    must remain immutable for this object's lifetime. Copies are ordered on
    the caller's current MUSA stream; no source-rank participation is needed.
    """

    def __init__(self,
                 home_weights,
                 replica_weights,
                 home,
                 cpu_group,
                 ranks_per_server=8,
                 isolate_peer_streams=False,
                 destination_stream_copies=False,
                 open_sources=None,
                 open_experts=None,
                 coalesce_experts=False):
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        if dist.get_backend(cpu_group) != 'gloo' or dist.get_world_size(cpu_group) != self.world:
            raise ValueError('weight IPC requires a full-world Gloo group')
        self.home, self.ranks_per_server = home, ranks_per_server
        self.cpu_group = cpu_group
        self.destination_stream_copies = destination_stream_copies
        self.coalesce_experts = coalesce_experts
        sliced_by_expert = open_experts is not None
        # Complete all rank-local input validation before allocating an export credit.
        # Share failures at the same rendezvous so peers never advance alone.
        try:
            host = socket.gethostname()
            if ranks_per_server <= 0 or self.world % ranks_per_server or home <= 0:
                raise ValueError('IPC requires complete nodes and positive home count')
            if isolate_peer_streams and destination_stream_copies:
                raise ValueError('choose one IPC stream protocol')
            if coalesce_experts and not (sliced_by_expert and destination_stream_copies):
                raise ValueError('coalescing requires receiver-local expert IPC')
            self.home_weights = tuple(t.detach() for pair in home_weights for t in pair)
            self.replica_weights = tuple(t for pair in replica_weights for t in pair)
            if (not self.home_weights or len(self.home_weights) != len(self.replica_weights)
                    or any(src.shape[0] != home or src.shape[1:] != dst.shape[1:] or src.dtype != dst.dtype or src.device != dst.device
                           for src, dst in zip(self.home_weights, self.replica_weights))):
                raise ValueError('IPC home/replica bank contract mismatch')
            begin = self.rank // ranks_per_server * ranks_per_server
            local = tuple(range(begin, begin + ranks_per_server))
            open_sources = (tuple(r for r in local
                                  if r != self.rank) if open_sources is None else tuple(sorted(set(int(src) for src in open_sources))))
            if any(src not in local or src == self.rank for src in open_sources):
                raise ValueError('IPC open_sources must be local peer ranks')
            if sliced_by_expert:
                open_experts = {int(src): tuple(sorted(set(int(e) for e in experts))) for src, experts in open_experts.items()}
                if set(open_experts) != set(open_sources):
                    raise ValueError('IPC open_experts must match open_sources')
                if any(e < 0 or e >= home for experts in open_experts.values() for e in experts):
                    raise ValueError('IPC expert slice outside the source home bank')
                if coalesce_experts and (not all(open_experts.values()) or not all(t.is_contiguous() for t in self.home_weights)):
                    raise ValueError('expert spans require nonempty requests and contiguous home banks')
            banks = tuple((tuple(t.shape[1:]), t.dtype, t.device.type) for t in self.home_weights)
            # Reject mixed workers before either wire protocol allocates any credits.
            protocol = (ranks_per_server, home, sliced_by_expert, destination_stream_copies, isolate_peer_streams, banks,
                        3 if coalesce_experts else 2)
            request = open_experts if sliced_by_expert else open_sources
            descriptor = (self.rank, host, protocol, request, None)
        except Exception as exc:
            descriptor = (self.rank, None, None, None, str(exc))
        descriptors = [None] * self.world
        dist.all_gather_object(descriptors, descriptor, group=cpu_group)
        for rank, (sender, _hostname, signature, _, error) in enumerate(descriptors):
            if error is not None:
                raise ValueError(f'IPC descriptor rejected by rank {rank}: {error}')
            if sender != rank or signature != descriptors[0][2]:
                raise ValueError('inconsistent IPC rank order or protocol')
        # Test topology on all nodes identically, including ranks not requested here.
        hosts = [row[1] for row in descriptors]
        if any(len(set(hosts[i:i + ranks_per_server])) != 1
               for i in range(0, self.world, ranks_per_server)) or len(set(hosts)) != self.world // ranks_per_server:
            raise ValueError('IPC rank grouping does not match host topology')
        consumers = {dst: row[3] for dst, row in enumerate(descriptors) if self.rank in row[3]}
        self.owners_by_expert = sliced_by_expert
        self.open_experts = open_experts
        with ExitStack() as rollback:
            gathered = _exchange_ipc_phase(cpu_group, self.world, 'export', self._export_weights, consumers, rollback)
            rollback.pop_all()  # Each receiver now owns its fresh export credits.
            _exchange_ipc_phase(cpu_group, self.world, 'import', self._import_weights, gathered, open_sources, isolate_peer_streams,
                                rollback)
            rollback.pop_all()  # close() owns the established mappings and streams.
        self.closed = False

    def _export_weights(self, consumers, rollback):

        def export(tensor):
            handle = torch.musa.ipc.export_tensor(tensor)
            rollback.callback(_release_unopened, handle)
            return handle

        consumer_experts = ({dst: request[self.rank] for dst, request in consumers.items()} if self.owners_by_expert else {})
        # Each consumer needs its own export/refcounter, even for the same bank.
        # Export only the source-local expert slices this layer can consume.
        # Importing a full home bank per layer consumes enough device virtual
        # address space to OOM after roughly thirty MoE layers.
        if self.coalesce_experts:
            # One storage credit per part and receiver. The lower endpoint is
            # also the expert index used to recover the native pointer base.
            self.exported_slices = {}
            exports = {}
            for dst, experts in consumer_experts.items():
                lo, end = experts[0], experts[-1] + 1
                span = tuple(t[lo:end] for t in self.home_weights)
                self.exported_slices[dst] = span
                exports[dst] = {lo: tuple(export(t) for t in span)}
        elif self.owners_by_expert:
            requested_experts = sorted({expert for experts in consumer_experts.values() for expert in experts})
            # Export views of the home bank itself.  The consumer recovers the
            # owner base as `slice_ptr - expert * slice_bytes` and rejects
            # handles that disagree, so the slices must come from one
            # allocation: cloning each expert separately broke that identity,
            # and cloning one private bank per layer cost ~1.2 GB per layer and
            # made the launch OOM at 0.78/.72/.74.  A view costs nothing and
            # keeps every expert on the home bank base.
            self.exported_slices = {expert: tuple(tensor[expert] for tensor in self.home_weights) for expert in requested_experts}
            exports = {
                dst: {
                    expert: tuple(export(tensor) for tensor in self.exported_slices[expert])
                    for expert in consumer_experts.get(dst, ())
                }
                for dst in consumers
            }
        else:
            self.exported_slices = {}
            exports = {dst: [export(t) for t in self.home_weights] for dst in consumers}
        self.producer_ready = None
        if self.destination_stream_copies:
            # Fence immutable weights on their producer, not a consumer's peer stream.
            self.producer_ready = torch.musa.Event(interprocess=True)
            self.producer_ready.record(torch.musa.current_stream(self.home_weights[0].device))
            exports["producer_ready"] = self.producer_ready.ipc_handle()
        if self.destination_stream_copies and self.owners_by_expert:
            exports["producer_uuid"] = str(torch.musa.get_device_properties(self.home_weights[0].device).uuid)
        return exports

    def _import_weights(self, gathered, open_sources, isolate_peer_streams, rollback):
        unopened = {}
        for src in open_sources:
            entry = gathered[src][self.rank]
            for handles in (entry.values() if self.owners_by_expert else (entry, )):
                unopened.update((id(h), h) for h in handles)

        def consume(handle, src):
            # An attempted open may already have transferred the credit to a
            # native storage deleter even if its Python wrapper later raises.
            del unopened[id(handle)]
            if self.owners_by_expert and self.destination_stream_copies:
                owner = open_receiver_view(handle, self.replica_weights[0].device, gathered[src]['producer_uuid'])
            else:
                owner = torch.musa.ipc.open_tensor(handle)
            rollback.callback(owner.close)
            return owner

        try:
            if self.owners_by_expert and self.destination_stream_copies:
                from deep_ep.peer_weights import open_receiver_view
            if self.owners_by_expert:
                self.owners = {
                    src: {
                        expert: tuple(consume(h, src) for h in gathered[src][self.rank][expert])
                        for expert in (self.open_experts[src][:1] if self.coalesce_experts else self.open_experts[src])
                    }
                    for src in open_sources
                }
                if self.coalesce_experts:
                    for src, experts in self.open_experts.items():
                        parts = self.owners[src][experts[0]]
                        width = experts[-1] - experts[0] + 1
                        if len(parts) != len(self.home_weights) or any(
                                h.tensor.shape != (width, *t.shape[1:]) or h.tensor.dtype != t.dtype or not h.tensor.is_contiguous()
                                for h, t in zip(parts, self.home_weights)):
                            raise ValueError('peer expert span does not match the home bank')
            else:
                self.owners = {src: tuple(consume(h, src) for h in gathered[src][self.rank]) for src in open_sources}
        finally:
            for handle in unopened.values():
                _release_unopened(handle)
        self.expert_allowlist = torch.zeros(self.world * self.home, dtype=torch.bool, device=self.home_weights[0].device)
        for owner in self.owners:
            if self.owners_by_expert:
                for expert in self.open_experts[owner]:
                    self.expert_allowlist[owner * self.home + expert] = True
            else:
                self.expert_allowlist[owner * self.home:(owner + 1) * self.home] = True
        self.peer_streams = {}
        self.peer_stream_owners = {}
        self.ready_events = {}
        if self.destination_stream_copies:
            for src, handles in self.owners.items():
                if not handles:
                    continue
                first = (next(iter(handles.values())) if self.owners_by_expert else handles)
                self.ready_events[src] = torch.musa.Event.from_ipc_handle(first[0].tensor.device, gathered[src]["producer_ready"])
        if isolate_peer_streams:
            for src, handles in self.owners.items():
                if not handles:
                    continue
                first = (next(iter(handles.values())) if self.owners_by_expert else handles)
                device = first[0].tensor.device
                owner = PeerStream.acquire(device)
                rollback.callback(owner.release)
                self.peer_stream_owners[src] = owner
                # Every layer imports its own readiness events before reuse.
                owner.stream.wait_stream(torch.musa.current_stream(device))
                self.peer_streams[src] = owner.stream

    @contextmanager
    def destination_prefetch_stream(self):
        """Retain one unpooled local producer queue for this IPC's lifetime.

        Construction failure rolls back only an owner acquired by this call.
        Peer copy streams keep their rank-keyed meaning in ``peer_streams``.
        """
        if self.closed:
            raise RuntimeError("weight IPC is closed")
        if not self.destination_stream_copies:
            raise ValueError("prefetch producer requires destination-stream IPC")
        device = self.replica_weights[0].device
        if device.type != "musa" or any(tensor.device != device for tensor in self.home_weights + self.replica_weights):
            raise ValueError("prefetch producer requires matching local MUSA banks")
        key = "destination-prefetch"
        owner = self.peer_stream_owners.get(key)
        acquired = owner is None
        if acquired:
            owner = PeerStream.acquire(device)
            self.peer_stream_owners[key] = owner
        try:
            if owner.device != device or owner.stream.device != device:
                raise ValueError("prefetch producer stream belongs to a different device")
            yield owner.stream
        except BaseException:  # Roll back constructor ownership, then propagate.
            if acquired:
                owner.release()
                del self.peer_stream_owners[key]
            raise

    def allowed_mask(self, requested):
        """Device mask for expert candidates backed by retained imports."""
        expert = requested.to(dtype=torch.int64)
        index = (expert // self.home) * self.home + (expert % self.home)
        valid = (expert >= 0) & (expert < self.world * self.home)
        index = index.clamp(0, self.world * self.home - 1)
        return valid & self.expert_allowlist[index]

    def _expert_sources(self, owner, local_expert):
        if self.coalesce_experts:
            experts = self.open_experts[owner]
            if local_expert not in experts:
                raise ValueError("expert not admitted in peer span")
            lo = experts[0]
            return tuple(handle.tensor[local_expert - lo] for handle in self.owners[owner][lo])
        return tuple(handle.tensor for handle in self.owners[owner][local_expert])

    def copy_local(self, transfers):
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None:
            check = getattr(binding, "check_ipc", None)
            if not callable(check):
                raise RuntimeError("invalid normal IPC bank binding")
            check(self)
            binding.before_write(binding.owner)
        if self.closed:
            raise RuntimeError("weight IPC is closed")
        copied = 0
        copy_events = []
        for destination, slot, expert in transfers:
            owner, local_expert = divmod(expert, self.home)
            if (destination != self.rank or owner // self.ranks_per_server != self.rank // self.ranks_per_server):
                continue
            replica = slot - self.home
            if not 0 <= replica < self.replica_weights[0].shape[0]:
                raise ValueError("IPC destination outside replica bank")
            if owner != self.rank and owner not in self.owners:
                raise ValueError(f"IPC source rank {owner} was not opened")
            if owner == self.rank:
                sources = self.home_weights
            elif self.owners_by_expert:
                sources = self._expert_sources(owner, local_expert)
            else:
                sources = tuple(handle.tensor for handle in self.owners[owner])
            if self.destination_stream_copies and owner != self.rank:
                stream = torch.musa.current_stream(self.replica_weights[0].device)
                stream.wait_event(self.ready_events[owner])
                for src, dst in zip(sources, self.replica_weights):
                    source = src if self.owners_by_expert else src[local_expert]
                    if source.device == dst.device:
                        dst[replica].copy_(source, non_blocking=True)
                    else:
                        copy_on_destination_stream(dst[replica], source, stream)
                    copied += dst[replica].numel() * dst.element_size()
                copy_event = torch.musa.Event()
                copy_event.record(stream)
                copy_events.append(copy_event)
                if os.environ.get("PROBEEP_MUSA_IPC_SYNC_COPY") == "1":
                    stream.synchronize()
                continue
            context = (torch.musa.stream(self.peer_streams[owner]) if owner in self.peer_streams else nullcontext())
            with context:
                for src, dst in zip(sources, self.replica_weights):
                    # Torch-MUSA copies on the source stream and fences the destination.
                    source = src if self.owners_by_expert else src[local_expert]
                    dst[replica].view(torch.uint8).copy_(
                        source.view(torch.uint8),
                        non_blocking=os.environ.get("PROBEEP_MUSA_IPC_SYNC_COPY") != "1",
                    )
                    copied += dst[replica].numel() * dst.element_size()
        if copy_events:
            consumer_stream = torch.musa.current_stream(self.replica_weights[0].device)
            for copy_event in copy_events:
                consumer_stream.wait_event(copy_event)
            self.copy_ready_events = copy_events
        return copied

    def close(self, *, synchronize=True, collective=True):
        if self.closed:
            return
        if synchronize:
            torch.musa.synchronize()
            for stream in self.peer_streams.values():
                stream.synchronize()
        if collective:
            dist.barrier(group=self.cpu_group)
        for owned in self.owners.values():
            groups = owned.values() if self.owners_by_expert else (owned, )
            for handles in groups:
                for handle in handles:
                    handle.close()
        self.owners.clear()
        self.ready_events.clear()
        self.peer_streams.clear()
        for owner in self.peer_stream_owners.values():
            owner.release()
        self.peer_stream_owners.clear()
        if collective:
            dist.barrier(group=self.cpu_group)
        self.producer_ready = None
        if getattr(self, "exported_slices", None) is not None:
            self.exported_slices.clear()
        self.closed = True
