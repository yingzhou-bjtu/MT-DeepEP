"""Serialized graph-capable expert runtime shared by MoE and model runners."""
import math
import hashlib
import os
import contextlib
import json
import time
import weakref
import torch
import torch.distributed as dist
from dataclasses import dataclass, replace
from datetime import timedelta

from .diagnostic_capture import (
    LayerWallSampler,
    layer_wall_record,
    samples_path as diagnostic_samples_path,
    wall_timing_requested as diagnostic_wall_timing,
)
from . import admission_policy
from .group_placement import owner_locality_offsets
from . import hot_gate_endogenous
from .musa_ffn import (
    copy_fp8_transfer_slots,
    dequantize_dispatch,
    fp8_weight_transfer_ops,
    finish_masked_roundtrip,
    masked_roundtrip,
    normal_fp8_roundtrip,
    prepare_masked_roundtrip,
)

try:
    from .musa_ffn import quantize_expert_weight_slots, quantize_expert_weights
except ImportError:  # lightweight control-plane test doubles may omit it
    quantize_expert_weight_slots = None
    quantize_expert_weights = None
from .replica_cache import ReplicaCache, replica_transfer_rounds
from .expert_migration import (AsyncLag1CrossPlanner, choice_table_device, choice_table_rows, cross_plan_switch, cross_server_plan_mode,
                               publish_expert_set, publish_plan_from_residents, mirrored_batch_dummy_edges, padded_batch_edges,
                               validate_replica_write_plan, validate_cross_replica_writer, memory_fields, shared_bank,
                               admit_normal_replicas, cross_slot_count, cross_server_enabled, must_publish_cross_server,
                               cross_server_layer_enabled, cross_server_migration_switch, plan_cross_replicas, plan_cross_replicas_device)

from .prefill_metadata import CrossReadinessMetadata, CountsHostHandoff, read_planner_metadata
from .native_admission import configure_admission
from .frame_observations import QualifiedFrameCosts
from .proposal_reuse import (normal_proposal_key, take_normal_proposal, capture_normal_proposal)

# Shared replica storage: one buffer per geometry for all layers.
_REPLICA_BANK_CACHE = {}


def _trace_memory(device, stage, **fields):
    """Print the allocator state a migration stage starts from.

    Gated: the trace is diagnostic and each line costs a synchronising query.
    """
    if os.environ.get("PROBEEP_MEM_TRACE", "0") != "1":
        return
    try:
        allocated = torch.musa.memory_allocated(device)
        reserved = torch.musa.memory_reserved(device)
        free, _total = torch.musa.mem_get_info(device)
    except Exception:
        return
    print("SGLANG_NORMAL_MEM " + json.dumps(dict(stage=stage, **memory_fields(allocated, reserved, free), **fields)), flush=True)


def _runtime_fake_skew_percent() -> int:
    try:
        from sglang_fake_skew import current_skew

        return int(current_skew())
    except (ImportError, TypeError, ValueError):
        return int(os.environ.get("PROBEEP_FAKE_SKEW", "0") or "0")


def retire_ready_normal_data_planes(states, current_layer):
    """Retire imports whose copy event completed; keep resident banks."""
    has_data_plane = any(getattr(runtime, "weight_ipc", None) is not None for runtime in states.values())
    if not has_data_plane:
        return 0
    layer_number = getattr(current_layer, "layer_id", current_layer)
    if not isinstance(layer_number, int) or layer_number % 8 != 7:
        return 0
    cpu_group = next(
        (getattr(runtime, "normal_ipc_cpu_group", None)
         for runtime in states.values() if getattr(runtime, "normal_ipc_cpu_group", None) is not None),
        None,
    )
    if cpu_group is None:
        return 0
    # A scheduled group boundary makes it impossible for one rank to close an
    # exporter while another rank is still importing or copying this layer.
    # Local copy events cover speculative prefetches whose source is an older
    # layer, so wait for the data plane rather than only the producer FFN.
    for runtime in states.values():
        cache = getattr(runtime, "gpu_replica_cache", None)
        ready = getattr(cache, "ready", None) if cache is not None else None
        if getattr(cache, "pull_submitted", False) and ready is not None:
            ready.synchronize()
    dist.barrier(group=cpu_group)
    retired = 0
    for layer, runtime in states.items():
        if layer is current_layer:
            continue
        retire = getattr(runtime, "retire_normal_data_plane", None)
        if retire is not None and retire():
            retired += 1
    return retired


def normal_retirement_required(runtimes):
    """Unknown resource capabilities are pending, never a local skip proof."""
    missing = object()
    fields = ("weight_ipc", "gpu_replica_cache", "normal_prefetch_cache", "data_graph", "weight_stream", "normal_weight_stream",
              "normal_weight_pending_update")
    for runtime in runtimes:
        if any(getattr(runtime, name, missing) is not None for name in fields):
            return True
        mode = getattr(runtime, "ffn_mode", None)
        if type(mode) is not str or mode != "fp8":
            return True
        async_weights = getattr(runtime, "normal_async_weight_transfer_enabled", missing)
        # The dedicated publisher does not use the local async IPC stream.
        # Actual streams, imports and pending work still require the original
        # fences; an unused enabled capability is not a live resource.
        idle_cross_async = (async_weights is True and (getattr(runtime, "_normal_cross_server_active", missing) is True or
                                                       (getattr(runtime, "normal_cross_server_enabled", missing) is True
                                                        and getattr(runtime, "_normal_cross_server_active", missing) is False)))
        if async_weights is not False and not idle_cross_async:
            return True
        if getattr(runtime, "normal_prepare_input_overlap", missing) is not False:
            return True
        if getattr(runtime, "_lag1_cross_planner", None) is not None:
            return True
        for name, default in (("_normal_async_tensors", ()), ("_cross_pending_batches", ()), ("normal_weight_pending_requests", missing)):
            retained = getattr(runtime, name, default)
            if type(retained) not in (list, tuple) or len(retained) != 0:
                return True
    return False


def retire_normal_data_planes_at_batch_boundary(states, cpu_group):
    """Retire imports globally; a Gloo vote can certify the empty-resource case."""
    runtimes = tuple(states.values())
    backend = str(dist.get_backend(cpu_group)).lower()
    if backend == "gloo":
        pending = torch.tensor(int(normal_retirement_required(runtimes)), dtype=torch.int32, device="cpu")
        dist.all_reduce(pending, op=dist.ReduceOp.MAX, group=cpu_group)
        if not bool(pending.item()):
            return 0
    # The vote is not the consumer fence.  When any rank may own resources,
    # retain device completion AND the following global barrier before closing.
    torch.musa.synchronize()
    dist.barrier(group=cpu_group)
    retired = 0
    retained_only = bool(runtimes)
    for runtime in runtimes:
        # A single-node immutable host writer owns exactly one sliced IPC table
        # per layer. _apply_host_transaction votes on coverage and retires it
        # before replacement. Closing all 47 tables here serializes the next
        # batch on the importing rank even when the same bank is reused.
        ipc = getattr(runtime, "weight_ipc", None)
        gpu_cache = getattr(runtime, "gpu_replica_cache", None)
        if (getattr(runtime, "normal_host_writer_group", None) is not None and not getattr(runtime, "_normal_host_writer_failed", True)
                and not getattr(runtime, "normal_cross_server_enabled", True) and getattr(runtime, "normal_prefetch_cache", None) is None
                and getattr(runtime, "normal_weight_pending_update", None) is None
                and not getattr(runtime, "normal_weight_pending_requests",
                                ()) and ipc is not None and not ipc.closed and ipc.owners_by_expert and ipc.destination_stream_copies
                and gpu_cache is not None and gpu_cache.ipc is ipc and not getattr(gpu_cache, "consumer_active", False)):
            continue
        retained_only = False
        if runtime.retire_normal_data_plane():
            retired += 1
    # A persistent writer held all its banks: flushing the device allocator
    # cannot reclaim those banks. Preserve both original fences, and keep
    # the purge on every rank if any participant attempted retirement.
    if backend == 'gloo' and dist.get_world_size() == 8 and dist.get_world_size(cpu_group) == 8:
        purge = torch.tensor(int(not retained_only), dtype=torch.int32, device='cpu')
        dist.all_reduce(purge, op=dist.ReduceOp.MAX, group=cpu_group)
        if not purge.item():
            return retired
    torch.musa.empty_cache()
    return retired


def normal_ipc_bindings(transfers, rank, home):
    """Map this rank's remote replica demand to source-local experts."""
    if home <= 0:
        raise ValueError("normal IPC home expert count must be positive")
    bindings = {}
    for destination, _, expert in transfers:
        if destination != rank:
            continue
        owner, local_expert = divmod(expert, home)
        if owner != rank:
            bindings.setdefault(owner, set()).add(local_expert)
    return {owner: tuple(sorted(experts)) for owner, experts in sorted(bindings.items())}


_PROBE_TRACE_SEEN = {}
_CROSS_COLLECTIVE_EPOCH = 0
_CROSS_READY_EPOCH = 0


def _probe_trace(event, **fields):
    """Bounded per-rank trace of the cross-server publish path.

    The ProbeEP arm stops completing forwards after the containers were rebuilt
    and every cheaper cause has been excluded by measurement (addendum 31), so
    the staging and publish surface is traced instead of guessed at.  Bounded on
    purpose: an unbounded trace on this path floods a 350 MB log.
    """
    if os.environ.get("PROBEEP_PROBE_TRACE", "0") != "1":
        return
    key = (fields.get("rank"), event)
    seen = _PROBE_TRACE_SEEN.get(key, 0)
    limit = 3 if event in ("PUBLISH_BEGIN", "FWD_ENTER", "FWD_EXIT") else 1
    if seen >= limit:
        return
    _PROBE_TRACE_SEEN[key] = seen + 1
    payload = dict(fields)
    payload["event"] = event
    payload["n"] = seen
    with contextlib.suppress(Exception):
        print("SGLANG_PROBE_TRACE " + json.dumps(payload), flush=True)


@dataclass(frozen=True, slots=True)
class _CrossPublishUpdate:
    """Just the `transfers` field the weight-round batch reads."""

    transfers: tuple = ()


@dataclass(frozen=True)
class StaticPlan:
    routed: torch.Tensor
    replicas: torch.Tensor
    replicas_host: tuple[tuple[int, ...], ...]


def validate_reuse_metadata_group(data_group, control_group):
    if control_group is None:
        return None
    if str(dist.get_backend(control_group)).lower() != "gloo":
        raise ValueError("reuse CPU metadata group must use Gloo")
    data_ranks = tuple(dist.get_process_group_ranks(data_group))
    control_ranks = tuple(dist.get_process_group_ranks(control_group))
    if not data_ranks or data_ranks != control_ranks:
        raise ValueError("reuse metadata group membership differs from the data group")
    return control_group


class MusaExpertRuntime:
    """Borrow a DeepEP buffer and a home/replica weight bank.

    All calls must use the construction stream. Returned output is borrowed
    until the next forward(). Concurrent callers need independent runtimes.
    Home-weight writes must also use this stream and advance weight_version.
    An optional migration budget rejects unpriced updates; estimates must
    include planning and contention costs and refer to observed traffic.
    Weight overlap is opt-in and reuses the allocated replica bank. It does
    not turn this expanded-slot runtime into fixed-slot native placement.
    replan_interval bounds placement reuse in forward calls, not token-route
    reuse. All ranks must use the same interval and weight-version sequence.
    Demand changes remain correct but may be imbalanced until the next plan.
    """

    # Printed once per process when the cross-server capability is resolved.
    _capability_reported = False
    _cross_publish_runtimes = {}

    def __init__(self,
                 buffer,
                 weights,
                 metadata_group,
                 *,
                 tokens,
                 chunk_tokens,
                 experts=256,
                 topk=8,
                 planner_extension=None,
                 activation=None,
                 ffn_mode="bf16",
                 replica_policy="auto",
                 migration_budget=None,
                 overlap_weights=False,
                 replan_interval=1,
                 masked_dequant=None,
                 replicas=0,
                 fp8_source=None,
                 packed_home_w13=None,
                 normal_admission=None,
                 borrow_native_inputs=False,
                 reuse_metadata_group=None):
        if normal_admission is not None and (ffn_mode != "fp8" or migration_budget is not None or planner_extension is None
                                             or replica_policy != "transfer"):
            raise ValueError("normal admission requires FP8 transfer planning without legacy budget")
        configure_admission(self, normal_admission, planner_extension)
        self._normal_frame_costs = (QualifiedFrameCosts(window=int(os.environ.get("PROBEEP_GAIN_FLOOR_WINDOW", "32")),
                                                        min_samples=int(os.environ.get("PROBEEP_GAIN_FLOOR_MIN_SAMPLES", "8")))
                                    if normal_admission is not None else None)
        self._normal_frame_context = None
        self.normal_prefetch_costs = None
        self.normal_prefetch_cache = None
        self.normal_prefetch_submit = None
        self._normal_prefetch_prepared = False
        self.normal_admission_report = None
        self.normal_placement = None
        self._normal_plan_host_metadata = None
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.normal_group_ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
        self.home = experts // self.world
        if fp8_source is not None:
            if len(fp8_source) != 3 or any(not isinstance(bank, (tuple, list)) or len(bank) != 2 for bank in fp8_source):
                raise ValueError("FP8 source bank must contain packed/scales pairs")
            source_packed = [bank[0] for bank in fp8_source]
            if any(packed.ndim != 3 for packed in source_packed):
                raise ValueError("FP8 source weights must be expert matrices")
            input_slots, self.intermediate, self.hidden = source_packed[0].shape
            self.slots = input_slots
            self.device = source_packed[0].device
        else:
            if weights is None or len(weights) != 3:
                raise ValueError("BF16 expert weights are required without an FP8 source bank")
            self.slots, self.intermediate, self.hidden = weights[0].shape
            input_slots = self.slots
            self.device = weights[0].device
        if tokens <= 0 or chunk_tokens <= 0 or tokens % chunk_tokens or experts % self.world:
            raise ValueError("invalid fixed-shape expert runtime capacity")
        if weights is not None:
            if (weights[1].shape != weights[0].shape or weights[2].shape != (self.slots, self.hidden, self.intermediate)):
                raise ValueError("expert weights must be gate/up/down matrices")
            if any(weight.device != self.device or weight.dtype != torch.bfloat16 or not weight.is_contiguous() for weight in weights):
                raise ValueError("expert weights must be contiguous BF16 on one device")
        if fp8_source is not None:
            gate, up, down = (bank[0] for bank in fp8_source)
            if (up.shape != gate.shape or down.shape != (self.slots, self.hidden, self.intermediate)):
                raise ValueError("FP8 source bank has inconsistent matrix shapes")
            if any(packed.device != self.device or packed.dtype != torch.float8_e4m3fn or not packed[0].is_contiguous()
                   for packed in (gate, up, down)):
                raise ValueError("FP8 source weights must be contiguous MATE FP8")
            if packed_home_w13 is None and any(not packed.is_contiguous() for packed in (gate, up)):
                raise ValueError("strided gate/up banks require packed home w13")
        self.packed_home_w13 = packed_home_w13
        if planner_extension is not None and planner_extension.get_balanced_world_size() != self.world:
            raise ValueError("planner topology differs from process group")
        if self.slots < self.home or (planner_extension is None and self.slots != self.home):
            raise ValueError("weight slots differ from the selected data plane")
        self.buffer, self.weights, self.metadata = buffer, weights, metadata_group
        self.reuse_metadata = validate_reuse_metadata_group(metadata_group, reuse_metadata_group)
        self._reuse_cpu_vote = (torch.empty(1, dtype=torch.int32, device="cpu") if self.reuse_metadata is not None else None)
        self._normal_plan_cache_vote = (self._reuse_cpu_vote
                                        if self.reuse_metadata is not None else torch.empty(1, dtype=torch.int32, device=self.device))
        self.activation = activation
        self.ffn_mode = ffn_mode
        if self.ffn_mode not in ("bf16", "fp8"):
            raise ValueError("ffn_mode must be bf16 or fp8")
        if replicas and (self.ffn_mode != "fp8" or input_slots != self.home):
            raise ValueError("FP8 replica expansion requires home-only source weights")
        if self.ffn_mode == "fp8":
            self.slots = input_slots + replicas
        if replica_policy not in ("auto", "transfer", "owner_only"):
            raise ValueError("replica_policy must be auto, transfer or owner_only")
        if replica_policy == "auto":
            # At large EP scale, replica slots double the native low-latency
            # expert/QP layout. Use home experts directly when the caller has
            # not allocated a replica bank; an explicitly expanded bank keeps
            # the legacy transfer behavior.
            replica_policy = ("owner_only" if self.world >= 8 and self.slots == self.home else "transfer")
        self.replica_policy = replica_policy
        if (migration_budget is not None or overlap_weights) and (replica_policy != "transfer" or planner_extension is None):
            raise ValueError("guarded weight migration requires a replica planner")
        if overlap_weights and ffn_mode != "bf16":
            raise ValueError("overlapped weight migration currently requires BF16")
        self.migration_budget = migration_budget
        self.overlap_weights = overlap_weights
        if replan_interval < 1 or not isinstance(replan_interval, int):
            raise ValueError("replan_interval must be a positive integer")
        if replan_interval > 1 and (planner_extension is None or replica_policy != "transfer"):
            raise ValueError("placement reuse requires a replica planner")
        if masked_dequant is not None and ffn_mode != "bf16":
            raise ValueError("masked dequant requires BF16 FFN")
        self.replan_interval = replan_interval
        self.masked_dequant = masked_dequant
        if borrow_native_inputs and ffn_mode != "fp8":
            raise ValueError("native input borrowing requires eager normal FP8")
        # SGLang's official normal executor already owns the caller's FP8
        # inputs.  In that mode keep only planner/routing scratch here and
        # bind the current tensors in stage(); BF16 and standalone runtimes
        # retain the historical private staging buffers.
        self.native_input_borrowing = bool(borrow_native_inputs)
        self.topk = topk
        self.placement_age = replan_interval
        self.placement_generation = None
        self.placement_version = None
        self.placement_reuse_calls = 0
        self.migrations_accepted = 0
        self.migrations_rejected = 0
        self.owner_direct_alias = (self.replica_policy == "owner_only" and self.slots == self.home)
        self.fp8_weights = None
        self.home_fp8_weights = None
        self.replica_fp8_weights = None
        self.fp8_transfer_storage = None
        self.fp8_transfer_banks = None
        self.weight_ipc = None
        self.gpu_replica_cache = None
        self.fp8_weight_p2p = (self.ffn_mode == "fp8" and os.environ.get("PROBEEP_FP8_WEIGHT_P2P", "1") != "0")
        if self.ffn_mode == "fp8":
            if fp8_source is None and quantize_expert_weights is None:
                raise RuntimeError("FP8 expert path requires MATE weight quantization")
            if fp8_source is not None:
                if len(fp8_source) != 3:
                    raise ValueError("FP8 source bank must contain gate/up/down")
                home_bank = []
                replica_bank = []
                replica_slots = self.slots - self.home
                for part, (packed, scales) in enumerate(fp8_source):
                    if packed.shape[0] != self.home:
                        raise ValueError("FP8 source bank must contain home experts")
                    if packed.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32:
                        raise ValueError("FP8 source bank must use MATE dtypes")
                    home_bank.append((packed, scales))
                    if replica_slots:
                        replica_bank.append((
                            shared_bank(
                                _REPLICA_BANK_CACHE,
                                ("packed", part, self.device, replica_slots, packed.shape[1], packed.shape[2], packed.dtype),
                                lambda shape=(replica_slots, packed.shape[1], packed.shape[2]), dtype=packed.dtype: torch.zeros(
                                    shape, dtype=dtype, device=self.device),
                            ),
                            shared_bank(
                                _REPLICA_BANK_CACHE,
                                ("scales", part, self.device, replica_slots, scales.shape[1], scales.shape[2], scales.dtype),
                                lambda shape=(replica_slots, scales.shape[1], scales.shape[2]), dtype=scales.dtype: torch.zeros(
                                    shape, dtype=dtype, device=self.device),
                            ),
                        ))
                self.home_fp8_weights = tuple(home_bank)
                self.replica_fp8_weights = tuple(replica_bank)
            else:
                fp8_storage = []
                for weight in weights:
                    fp8_storage.append((
                        torch.zeros(
                            (self.slots, weight.shape[1], weight.shape[2]),
                            dtype=torch.float8_e4m3fn,
                            device=self.device,
                        ),
                        torch.zeros(
                            (self.slots, weight.shape[1] // 128, weight.shape[2] // 128),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                    ))
                self.fp8_weights = quantize_expert_weights(weights, fp8_storage)
            if self.fp8_weight_p2p:
                # The normal FP8 data plane and P2P migration use only the
                # quantized bank. Retaining the BF16 dequantized checkpoint
                # bank across all layers needlessly doubles the resident
                # expert-weight footprint and can OOM late in model init.
                self.weights = None
        self.tokens, self.chunk_tokens = tokens, chunk_tokens
        self.stream = torch.musa.current_stream(self.device)
        self.weight_stream = torch.musa.Stream() if overlap_weights else None
        self.weights_ready = torch.musa.Event() if overlap_weights else None
        self.dispatch_graph = None
        self.dequant_graph = None
        self.pending_update = None
        self.pending_requests = []
        self.prepared_dispatch = None
        self.execution_routes = None
        if getattr(self, "native_input_borrowing", False):
            self.source = self.selected = self.gates = None
        else:
            self.source = torch.empty((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            self.selected = torch.empty((tokens, topk), dtype=torch.int64, device=self.device)
            self.gates = torch.empty((tokens, topk), dtype=torch.float32, device=self.device)
        self.routed = torch.empty((tokens, topk), dtype=torch.int64, device=self.device)
        self._routed_storage = self.routed
        self.routed_capacity = tokens
        self.route_map = torch.arange(self.slots * self.world, device=self.device)
        self._normal_route_map_host = tuple(range(self.slots * self.world))
        self._normal_pending_route_map = None
        self.planner_extension = planner_extension
        self.normal_routes = (torch.empty_like(self.routed)
                              if planner_extension is not None and os.environ.get("PROBEEP_FUSED_NORMAL_ROUTES") == "1" else None)
        self._normal_routes_storage = self.normal_routes
        self.normal_routes_capacity = tokens if self.normal_routes is not None else 0
        normal_route_blocks = min((tokens * topk + 255) // 256, 1024)
        self.normal_route_invalid = (torch.empty(
            (normal_route_blocks, ), dtype=torch.int32, device=self.device) if self.normal_routes is not None else None)
        self.normal_route_invalid_capacity = (normal_route_blocks if self.normal_route_invalid is not None else 0)
        # Scratch capacity reuse is independent of whether placement is replanned.
        self.fixed_planner = planner_extension is not None and (ffn_mode == "fp8" or replan_interval > 1)
        if planner_extension is not None:
            configured_capacity = (int(os.environ.get("PROBEEP_MUSA_PLANNER_CAPACITY", "2048")) if self.fixed_planner else tokens)
            if configured_capacity < tokens:
                configured_capacity = tokens
            self.planner_capacity = configured_capacity
            if self.fixed_planner:
                self.planner_selected = torch.full((self.planner_capacity, topk), -1, dtype=torch.int64, device=self.device)
                self.planner_routed = torch.empty_like(self.planner_selected)
            elif self.native_input_borrowing:
                # The native input tensors are transient caller-owned views;
                # the dynamic planner still needs a writable histogram input.
                self.planner_selected = torch.full((self.planner_capacity, topk), -1, dtype=torch.int64, device=self.device)
                self.planner_routed = torch.empty_like(self.planner_selected)
            else:
                self.planner_selected = self.selected
                self.planner_routed = self.routed
            self.planner = planner_extension.CountsPlanner(self.planner_selected)
        else:
            self.planner_capacity = 0
            self.planner_selected = None
            self.planner_routed = None
            self.planner = None
        self.cache = (ReplicaCache(self.world, self.home, self.slots -
                                   self.home) if self.planner is not None and self.replica_policy != "owner_only" else None)
        self.counts = torch.empty((self.world, experts), dtype=torch.int32, device=self.device)
        self.replicas = torch.empty((self.world, self.slots - self.home), dtype=torch.int32, device=self.device)
        self.normal_cross_server_enabled = cross_server_enabled(
            self.ffn_mode,
            self.planner is not None,
            # The switch file is the only channel that reaches the scheduler
            # processes; the env name is dropped by its filter.
            cross_server_migration_switch())
        self.cross_readiness_metadata = (CrossReadinessMetadata(self.world, experts, self.home, self.slots -
                                                                self.home, self.device, self.rank)
                                         if self.normal_cross_server_enabled and self.slots > self.home else None)
        self._cross_global_ready_experts = {}
        self._normal_counts_host = None
        self._normal_counts_host_epoch = None
        # One line per rank, independent of the trace switch: whether the cross
        # path is armed is the first thing to check when a cell shows no effect,
        # and the env-gated line below cannot answer it on a launch that passes
        # `PROBEEP_CROSS_SERVER_TRACE=0` (r135-r137 measured the official path
        # for exactly that reason).
        if not MusaExpertRuntime._capability_reported:
            MusaExpertRuntime._capability_reported = True
            print("SGLANG_CROSS_SERVER_CAPABILITY " + json.dumps(
                dict(rank=self.rank,
                     enabled=self.normal_cross_server_enabled,
                     ffn_mode=self.ffn_mode,
                     switch=cross_server_migration_switch(),
                     env=os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION"),
                     planner=self.planner is not None,
                     trace_env=os.environ.get("PROBEEP_CROSS_SERVER_TRACE"))),
                  flush=True)
        # The publish collective is entered from this flag, so a rank that
        # answers differently deadlocks the EP group.  Print it once per rank
        # when tracing: ranks 0-7 entering while 8-15 skip was exactly how the
        # 300 s watchdog crash presented itself.
        if os.environ.get("PROBEEP_CROSS_SERVER_TRACE", "1") == "1":
            print("SGLANG_CROSS_SERVER_FLAG " + __import__("json").dumps(
                dict(rank=self.rank,
                     enabled=self.normal_cross_server_enabled,
                     ffn_mode=self.ffn_mode,
                     planner=self.planner is not None,
                     env=os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION", "0"))),
                  flush=True)
        self._normal_cross_server_active = False
        self._normal_cross_admitted = None
        self._normal_cross_deferred_update = None
        self._normal_cross_deferred_registered = False
        self._normal_cross_deferred_posts = 0
        # Filled only while `PROBEEP_PLAN_TIMING=1` measures one plan call.
        self._plan_marks = None
        # A layer whose choice table really lists a replica slot has to route
        # through it, priced or not: the owner-slot shortcut is only valid when
        # the table proved no replica exists.
        self._normal_cross_has_choices = False
        # Which route namespace each normal layer actually used.  The
        # owner-only shortcut and the slot namespace differ by more than
        # twenty points of throughput (addendum 154), so the audit has to
        # say which one ran instead of inferring it from the plan table.
        self.normal_route_ns = dict(owner=0, slots=0, cached=0, map=0)
        # A cross-layer counts pipeline (issue at layer k, consume at k+1) is
        # recorded as rejected: ranks are not in lockstep, so a layer-stale
        # count matrix differs per rank, the admission predicate forks, and the
        # scheduler hung on the watchdog at bs1 (addendum 29).  Any future
        # attempt has to make the predicate rank-invariant first.
        self._normal_cross_plan_split = dict(intra=0, cross=0)
        self._normal_cross_admit_report = None
        self._normal_cross_server_active_slots = 0
        self._normal_cross_server_active_bytes = 0
        if self.normal_cross_server_enabled:
            # No byte budget any more: the compiled planner that consumed it is
            # gone, and the python placement is bounded by how many slots the
            # replica bank actually has (plus PROBEEP_CROSS_SERVER_MAX_PAIRS).
            self.normal_cross_server_trace = os.environ.get("PROBEEP_CROSS_SERVER_TRACE", "1") == "1"
        self.gate = self.up = self.down = None
        if self.ffn_mode != "fp8":
            self.gate = torch.zeros((self.slots, self.world * chunk_tokens, self.intermediate), dtype=torch.bfloat16, device=self.device)
            self.up = torch.zeros_like(self.gate)
            self.down = torch.zeros((self.slots, self.world * chunk_tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
        # Native FP8 execution returns the official combine output directly.
        # Allocate this scratch only if the chunked compute path is used.
        self.combined = None if self.ffn_mode == "fp8" else torch.empty_like(self.source)
        self.plan_graph = None
        self.data_graph = None
        self.staged = torch.musa.Event()
        self.static_plans = {}
        self._last_static_sync = None
        self._static_execution_routes = {}
        self._active_execution_routes = None
        self._active_static_plan_key = None
        self._captured_plan_key = None
        self.dynamic_plan_calls = 0
        self.static_plan_calls = 0
        self.replica_gpu_to_host_reads = 0
        self.fp8_refreshes = 0
        self.eager_forward_count = 0
        self.native_normal_calls = 0
        self.balanced_compute_calls = 0
        self.last_execution_mode = "uninitialized"
        # The eager normal path can avoid the ProbeEP placement/cache control
        # plane when the current token layout is already balanced.  Keep the
        # decision local after the planner histogram.  The opt-in path uses a
        # compact cross-rank decision bit; that synchronization is the reason
        # it is not enabled by default for multi-layer prefill.
        self.normal_imbalance_gate = os.environ.get(
            # The batch context amortizes the cross-rank decision across the
            # MoE layers. Keep the optimization enabled by default; setting
            # this flag to 0 remains an explicit rollback switch.
            "PROBEEP_NORMAL_IMBALANCE_GATE",
            "1") != "0"
        self.normal_gate_calls = 0
        self.normal_gate_bypass_calls = 0
        self.normal_gate_hot_calls = 0
        self.normal_gate_batch_decision_calls = 0
        self.normal_gate_batch_reuse_calls = 0
        # Audit only: hot-layout calls that overlap official dispatch_a input
        # preparation with the planner metadata gather.
        self.normal_prepare_input_overlap_calls = 0
        self.normal_gate_batch_reuse_safe = False
        self.normal_gate_last_decision = None
        self.normal_gate_last_load_ratio = None
        self.normal_gate_last_expert_ratio = None
        self.normal_gate_last_hot_share = None
        self.normal_gate_last_tokens_per_rank = None
        self.normal_gate_last_share_min_used = None
        # Seeded and reset per round: `getattr(..., None)` in the record builder
        # kept these safe from AttributeError, but a batch without a gate then
        # reported the *previous* batch's price as its own.
        self.normal_gate_last_predicted_gain_ms = None
        self.normal_gate_last_fixed_ms = None
        # key_used and planner_ms were emitted under `getattr(..., None)` while
        # never being seeded, so they could only ever hold a stale value from an
        # earlier round: the same attribution bug the price fields had.
        self.normal_gate_last_key_used = None
        self.normal_gate_last_planner_ms = None
        self.normal_gate_last_share_min_raised = None
        self.normal_gate_last_share_min_vote = None
        self.normal_gate_last_predicted_gain_source = None
        self.normal_gate_last_hot_gate_table_sha256 = None
        self.normal_gate_last_overlap_routes = None
        self.normal_gate_last_gain_routes = None
        self.normal_gate_last_transfer_routes = None
        self.normal_gate_shared_plan_reuse_calls = 0
        # ``layout_gain`` uses only the histogram already needed by the
        # planner.  ``ratio`` is retained as an explicit compatibility mode
        # for experiments, but is deliberately not the default decision rule.
        self.normal_gate_model = os.environ.get("PROBEEP_NORMAL_GATE_MODEL", "layout_gain")
        self.normal_gate_trace = os.environ.get("PROBEEP_NORMAL_GATE_TRACE", "0") == "1"
        # A hot layout can still produce no admitted replica after the full
        # planner/admission pass. In that case the official normal executor
        # only needs the immutable home layout; publishing an identical
        # route-map and advancing the cache generation adds host work without
        # changing the data path.
        self.normal_no_migration_fast_exit = os.environ.get("PROBEEP_NORMAL_NO_MIGRATION_FAST_EXIT", "1") != "0"
        # note (Codex): Input preparation overlap still needs an isolated
        # liveness comparison; a dispatch timeout alone does not identify its cause.
        self.normal_prepare_input_overlap = os.environ.get("PROBEEP_NORMAL_PREPARE_OVERLAP", "0") == "1"
        self._normal_gate_counts_ready = False
        self._normal_gate_ordinal_refresh = False
        self._normal_gate_ordinal_ready = False
        self._normal_gate_planner_topk = None
        self._normal_gate_histogram = None
        self._normal_gate_ordinal_ready = False
        self._normal_gate_shared_route_state = None
        self._normal_counts_gate_no_migration = False
        self._normal_counts_gate_prefer_probeep = False
        self.normal_counts_gate_enabled = os.environ.get("PROBEEP_NORMAL_COUNTS_GATE", "1") != "0"
        self.normal_async_weight_transfer_enabled = (self.ffn_mode == "fp8" and self.replica_policy == "transfer"
                                                     and os.environ.get("PROBEEP_NORMAL_ASYNC_WEIGHT_TRANSFER", "1") != "0")
        self.normal_weight_stream = None
        self.normal_cross_migration_stream = None
        self._normal_route_map_hosts = []
        self.normal_weight_pending_update = None
        self.normal_weight_pending_requests = []
        self.normal_stage_timings_ms = {
            "gate": 0.0,
            "planner": 0.0,
            "migration": 0.0,
            "gate_decision_all_reduce": 0,
            "input_stage": 0.0,
            "pre_dispatch": 0.0,
            "publish": 0.0,
            "cross_publish_drain": 0.0,
            "dispatch": 0.0,
            "counts_gather": 0.0,
            "route_ids": 0.0,
        }
        # Whole-forward wall time, so the layer total can be compared with the
        # stage sum: the stage counters cannot see work that happens around them,
        # and that gap is where the cross-rack cells hide their 3 ms.
        self.normal_layer_wall_ms = 0.0
        self.normal_layer_wall_calls = 0
        self.normal_event_timeline_enabled = os.environ.get("PROBEEP_NORMAL_EVENT_TIMELINE", "0") == "1"
        self.normal_event_trace = os.environ.get("PROBEEP_NORMAL_EVENT_TRACE", "0") == "1"
        self.normal_event_records = []
        self._normal_events = None
        self.normal_event_seq = 0
        self.normal_stage_counters = {
            "histogram": 0,
            "metadata_owner_all_reduce": 0,
            "metadata_all_gather": 0,
            "planner_plan": 0,
            "replica_metadata_read": 0,
            "cache_prepare": 0,
            "migration_all_reduce": 0,
            "route_map_copy": 0,
            "cache_commit": 0,
            "gate_gain_estimate": 0,
            "gate_fast_path": 0,
            "no_migration_fast_exit": 0,
            "shared_plan_reuse": 0,
            "gpu_cache_update": 0,
            "counts_gate": 0,
            "counts_gate_fast_path": 0,
            "counts_gate_hot_path": 0,
            "counts_gate_probeep_balanced": 0,
        }

    def resize_tokens(self, tokens):
        """Resize normal FP8 inputs without resetting replicated cache history."""
        if self.ffn_mode != "fp8" or self.data_graph is not None or self.dispatch_graph is not None or self.static_plans:
            raise ValueError("token resize requires eager normal FP8 without static plans")
        if tokens <= 0:
            raise ValueError("normal FP8 inputs must be nonempty")
        if tokens == self.tokens:
            return
        topk = getattr(self, "topk", None)
        if self.selected is not None:
            topk = self.selected.size(1)
        elif self.planner_selected is not None:
            topk = self.planner_selected.size(1)
        if topk is None:
            raise RuntimeError("normal FP8 runtime has no route scratch")
        self.tokens = self.chunk_tokens = tokens
        if getattr(self, "native_input_borrowing", False):
            self.source = self.selected = self.gates = None
        else:
            self.source = torch.empty((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            self.selected = torch.empty((tokens, topk), dtype=torch.int64, device=self.device)
            self.gates = torch.empty((tokens, topk), dtype=torch.float32, device=self.device)
        grow_only_scratch = (os.environ.get("PROBEEP_MUSA_GROW_ONLY_SCRATCH", "1") == "1")
        routed_storage = getattr(self, "_routed_storage", getattr(self, "routed", None))
        routed_capacity = getattr(
            self,
            "routed_capacity",
            routed_storage.size(0) if routed_storage is not None else 0,
        )
        if not grow_only_scratch or tokens > routed_capacity:
            self.routed_capacity = tokens
            self._routed_storage = torch.empty((tokens, topk), dtype=torch.int64, device=self.device)
        else:
            self.routed_capacity = routed_capacity
            self._routed_storage = routed_storage
        self.routed = self._routed_storage[:tokens]
        self.combined = None
        if self.normal_routes is not None:
            normal_routes_storage = getattr(self, "_normal_routes_storage", self.normal_routes)
            normal_routes_capacity = getattr(self, "normal_routes_capacity", normal_routes_storage.size(0))
            if not grow_only_scratch or tokens > normal_routes_capacity:
                self.normal_routes_capacity = tokens
                self._normal_routes_storage = torch.empty((tokens, topk), dtype=torch.int64, device=self.device)
            else:
                self.normal_routes_capacity = normal_routes_capacity
                self._normal_routes_storage = normal_routes_storage
            self.normal_routes = self._normal_routes_storage[:tokens]
            invalid_blocks = min((tokens * topk + 255) // 256, 1024)
            invalid_capacity = getattr(self, "normal_route_invalid_capacity", 0)
            if (not grow_only_scratch or invalid_blocks > invalid_capacity or getattr(self, "normal_route_invalid", None) is None):
                self.normal_route_invalid = torch.empty((invalid_blocks, ), dtype=torch.int32, device=self.device)
                self.normal_route_invalid_capacity = invalid_blocks
        if getattr(self, "planner", None) is not None:
            if not getattr(self, "fixed_planner", False):
                self.planner_capacity = tokens
                if getattr(self, "native_input_borrowing", False):
                    self.planner_selected = torch.full((tokens, topk), -1, dtype=torch.int64, device=self.device)
                    self.planner_routed = torch.empty_like(self.planner_selected)
                else:
                    self.planner_selected = self.selected
                    self.planner_routed = self.routed
                self.planner = self.planner_extension.CountsPlanner(self.planner_selected)
            elif tokens > self.planner_capacity:
                self.planner_capacity = tokens
                self.planner_selected = torch.full((self.planner_capacity, topk), -1, dtype=torch.int64, device=self.device)
                self.planner_routed = torch.empty_like(self.planner_selected)
                self.planner = self.planner_extension.CountsPlanner(self.planner_selected)
                # A capacity growth rebuilds the planner object. Force one fresh
                # global placement before allowing cached routing again.
                self.eager_forward_count = 0
                self.placement_generation = None
                self.placement_version = None
        self._active_execution_routes = None

    def gate_live_counts(self, ids, experts):
        # Counts have no ordinal lifetime. A subsequent route must still obtain
        # its own full-shape ordinal proof, even on the same planner instance.
        count = getattr(self.planner, "live_counts", None)
        if (count is None or self.normal_cross_server_enabled or self.data_graph is not None or experts != self.world * self.home
                or ids.ndim != 2 or ids.shape[1] != self.topk or not 0 < ids.shape[0] <= self.planner_capacity or ids.device != self.device
                or ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous()
                or self.stream != torch.musa.current_stream(ids.device)):
            return None
        return count(ids)

    def gate_histogram(self, ids):
        """Produce both outputs under the same shape contract as route_cached_state."""
        token = object()
        self._gate_ordinal_token = token
        scratch = self.planner_selected
        if (self.normal_cross_server_enabled or not self.fixed_planner or self.data_graph is not None or self.replan_interval != 1
                or self.planner is None or scratch is None or self.normal_prefetch_cache is not None
                or self.stream != torch.musa.current_stream(ids.device) or ids.ndim != 2 or ids.shape[1] != scratch.shape[1]
                or not 0 < ids.shape[0] <= scratch.shape[0] or ids.dtype not in (torch.int32, torch.int64)):
            return None
        live = scratch[:ids.shape[0]]
        # Very large int64 IDs must not wrap into real experts inside the
        # native int32 lookup. Genuine IDs and -1 padding remain unchanged.
        live.copy_(ids if ids.dtype == torch.int32 else ids.clamp(-1, self.world * self.home))
        scratch[ids.shape[0]:].fill_(-1)
        histogram = self.planner.histogram(scratch)
        return histogram, (self.planner, scratch, ids, token)

    def consume_gate_topk(self, proof, indices):
        token = getattr(self, '_gate_ordinal_token', None)
        self._gate_ordinal_token = None
        if (proof is not None and proof[0] is self.planner and proof[1] is self.planner_selected and proof[2] is indices
                and proof[3] is token and self.selected is indices and indices.shape[0] == self.tokens):
            return self.planner_selected, True
        return self._planner_topk(), False

    def _planner_topk(self):
        if self.planner is None:
            raise RuntimeError("planner scratch is not allocated")
        if not self.fixed_planner:
            return self.selected
        self.planner_selected[self.tokens:].fill_(-1)
        self.planner_selected[:self.tokens].copy_(self.selected)
        return self.planner_selected

    def stage(self, activations, indices, gates, *, borrow_inputs=False):
        if torch.musa.current_stream(self.device) != self.stream:
            raise RuntimeError("expert runtime called on a different stream")
        token_count = getattr(self, "tokens", None)
        if token_count is None:
            token_count = self.source.shape[0]
        hidden = getattr(self, "hidden", None)
        if hidden is None:
            hidden = self.source.shape[1]
        source_shape = (token_count, hidden)
        route_topk = getattr(self, "topk", None)
        if route_topk is None:
            route_topk = self.selected.shape[1]
        route_shape = (source_shape[0], route_topk)
        if (activations.shape != source_shape or indices.shape != route_shape or gates.shape != route_shape):
            raise ValueError("expert input shape changed after allocation")
        if activations.dtype != torch.bfloat16 or indices.dtype != torch.int64:
            raise ValueError("expert inputs require BF16 activations and int64 routes")
        if any(tensor.device != self.device for tensor in (activations, indices, gates)):
            raise ValueError("expert inputs must reside on the weight device")
        # This marker belongs to one layout only. Native normal execution
        # sets it after admission; the next layer/batch must use the regular
        # route map again.
        self._normal_no_migration = False
        if borrow_inputs:
            if self.ffn_mode != "fp8" or self.data_graph is not None:
                raise ValueError("input borrowing requires eager normal FP8")
            # Native normal dispatch owns its input lifetime on this stream.
            self.source = activations.contiguous()
            self.selected = indices.contiguous()
            self.gates = gates.to(torch.float32).contiguous()
            return
        if self.source is None:
            if torch.musa.is_current_stream_capturing():
                raise RuntimeError("warm up input staging before graph capture")
            self.source = torch.empty_like(activations)
        if self.selected is None:
            self.selected = torch.empty_like(indices)
        if self.gates is None:
            self.gates = torch.empty_like(gates, dtype=torch.float32)
        self.source.copy_(activations)
        self.selected.copy_(indices)
        self.gates.copy_(gates)

    def plan(self, plan_key=None, *, native_only=False, prepare_input=None, shared_plan=None):
        """Time the whole planning step, then run it.

        The measurement wraps the *entry*, not one branch: the layout-cache fast
        path returns early (musa_experts.py `_normal_no_migration`), and the
        cross-placement block that used to hold the instrument is only reached on
        a re-plan, so measuring inside it reports nothing on the cells that take
        the fast path (addendum 146).  Off unless `PROBEEP_PLAN_TIMING=1`.
        """
        if os.environ.get("PROBEEP_PLAN_TIMING", "0") != "1":
            return self._plan_impl(plan_key, native_only=native_only, prepare_input=prepare_input, shared_plan=shared_plan)
        started = time.perf_counter()
        self._plan_marks = []
        try:
            return self._plan_impl(plan_key, native_only=native_only, prepare_input=prepare_input, shared_plan=shared_plan)
        finally:
            marks = getattr(self, "_plan_marks", None) or []
            segments = {}
            previous = started
            for moment, name in marks:
                segments[name] = round((moment - previous) * 1000.0, 3)
                previous = moment
            segments["tail"] = round((time.perf_counter() - previous) * 1000.0, 3)

            self._plan_marks = None
            self._normal_plan_timing(
                plan_total_ms=(time.perf_counter() - started) * 1000.0,
                segments=segments,
                cache_hit=float(bool(getattr(self, "_normal_plan_last_hit", False))),
                # Same line, so a cell that never reaches the audit dump still
                # reports how long the whole forward took (addendum 157): the
                # cross-OFF cells print no audit line at all, which is why their
                # stages could not be compared with the cross-ON ones.
                wall_ms=round(getattr(self, "_normal_wall_since_print_ms", 0.0) * 1000.0, 3),
                wall_n=getattr(self, "_normal_wall_since_print_n", 0),
                no_migration=float(bool(getattr(self, "_normal_no_migration", False))),
                shared=float(shared_plan is not None),
                static=float(plan_key is not None))
            # The accumulators are per print, so the line describes the layers
            # since the previous line rather than the whole run.
            self._normal_wall_since_print_ms = 0.0
            self._normal_wall_since_print_n = 0

    def _plan_impl(self, plan_key=None, *, native_only=False, prepare_input=None, shared_plan=None):
        # The host snapshot belongs to this plan transaction, including misses
        # and early exits; it must never survive into a later count generation.
        self._normal_plan_started_ns = time.perf_counter_ns() if self.normal_admission is not None else None
        self._normal_plan_host_metadata = None
        self._normal_counts_host = None
        self._normal_counts_host_epoch = None
        self._normal_frame_context = None
        self._normal_root_proposal_hit = False
        local_snapshot = None
        self._local_price_counts = None
        self._local_counts_proposal_hit = False
        self._local_miss_agreed = self._local_admit_agreed = False
        if os.environ.get("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC") == "1":
            self._cross_async_diagnostic("plan_enter", native_only=native_only)
        # These are per-layer outcomes; retaining either flag across batches can
        # bypass the current count matrix and reuse stale placement state.
        self._normal_counts_gate_no_migration = False
        self._normal_counts_gate_prefer_probeep = False
        self._normal_no_migration = False
        group_plan_prices = {}
        if prepare_input is not None and (not native_only or self.planner is None or plan_key is not None):
            raise ValueError("overlapped input preparation requires fresh native planning")
        if plan_key is not None:
            self.static_plan_calls += 1
            plan = self.static_plans[plan_key]
            self.routed.copy_(plan.routed)
            self.replicas.copy_(plan.replicas)
            return
        if self.replica_policy == "owner_only":
            self.dynamic_plan_calls += 1
            if not self.owner_direct_alias:
                self.routed.copy_((self.selected // self.home) * self.slots + self.selected % self.home)
            return
        # D1: recompute the count decision on an interval instead of on every
        # layer.  The refusal path is the common one (the gate bound 95.6% of
        # layers), and it pays a cross-server counts all-gather whose slowest
        # rank costs up to 10.8 ms (addendum 28).  The interval is anchored on a
        # layer ordinal, and it may only be taken when the previous verdict is
        # still cached as "no migration", so a skipped layer reuses that verdict
        # rather than inventing one.
        gate_period = int(os.environ.get("PROBEEP_NORMAL_GATE_PERIOD", "1") or 1)
        if gate_period > 1 and getattr(self, "normal_counts_gate_enabled", False):
            self._normal_gate_ordinal = getattr(self, "_normal_gate_ordinal", 0) + 1
            if ((self._normal_gate_ordinal % gate_period) != 1 and getattr(self, "_normal_layout_no_migration", False)
                    and getattr(self, "_normal_layout_cache_valid", False)):
                self._normal_counts_gate_no_migration = True
                self._normal_no_migration = True
                self._normal_gate_periodic_skip = (getattr(self, "_normal_gate_periodic_skip", 0) + 1)
                self.dynamic_plan_calls += 1
                return
        if self.planner is None:
            self.dynamic_plan_calls += 1
            self.routed.copy_(self.selected)
        else:
            self.dynamic_plan_calls += 1
            trace = (os.environ.get("PROBEEP_PLANNER_TRACE_LAYER") == str(getattr(self, "diagnostic_layer", None)))

            def trace_stage(stage):
                if self._plan_marks is not None:
                    self._plan_marks.append((time.perf_counter(), stage))
                if trace:
                    print("PLANNER_STAGE " + json.dumps(
                        dict(rank=self.rank, layer=self.diagnostic_layer, call=self.dynamic_plan_calls, tokens=self.tokens, stage=stage)),
                          flush=True)

            trace_stage("input")
            if getattr(self, "_normal_gate_counts_ready", False):
                local_snapshot = getattr(self, "_incoming_local_counts", None)
                self._incoming_local_counts = None
                self._local_miss_agreed, self._local_admit_agreed = getattr(self, "_incoming_vote_proof", (False, False))
                self._incoming_vote_proof = (False, False)
                # Compatibility path for callers that already supplied the
                # complete count matrix; reuse it rather than communicating
                # the same layout twice.
                planner_topk = getattr(self, "_normal_gate_planner_topk", None)
                histogram = None
                self._normal_gate_counts_ready = False
                self._normal_gate_planner_topk = None
                self._normal_gate_histogram = None
            elif getattr(self, "_normal_gate_histogram", None) is not None:
                # The gate already launched this histogram. Hot traffic still
                # needs the full all-gather below, but must not launch a
                # second histogram kernel. The wrapper gate does not produce
                # the planner's ordinal scratch, so plan() may append the
                # ordinal-only kernel after placement is known.
                planner_topk = getattr(self, "_normal_gate_planner_topk", None)
                histogram = self._normal_gate_histogram
                self._normal_gate_histogram = None
                self._normal_gate_planner_topk = None
            else:
                planner_topk = self._planner_topk()
                histogram = self.planner.histogram(planner_topk)
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["histogram"] += 1
            if trace and histogram is not None:
                histogram.cpu()
            trace_stage("histogram_ready")
            # Decide *before* the collective whether this layer can reuse the
            # cached layout.  The gate already publishes a signature of the
            # route counts (`_normal_gate_counts_key`), and every rank derives
            # the same value from the same all-gathered decision, so a matching
            # key lets the whole plan skip its counts all-gather.  That is one
            # 16-rank collective per layer off the critical path, and it is
            # deterministic: all ranks agree before the skip because the key
            # came from the gate's own all-gather (addendum 147).
            counts_key_early = getattr(self, "_normal_gate_counts_key", None)
            skip_counts_gather = bool(
                # Opt-in only.  The signatures agree per rank, not across ranks:
                # the live cell hung with ranks 0/4 one layer ahead of the rest
                # (91 vs 90 plan calls, last layer 4 vs 3), which is a rank
                # skipping a collective its peers are waiting in (addendum 148).
                os.environ.get("PROBEEP_PLAN_SKIP_COUNTS_GATHER", "0") == "1" and counts_key_early is not None
                and getattr(self, "_normal_layout_cache_valid", False) and counts_key_early == getattr(self, "_normal_plan_sign", None))
            # Replica IPC/cache storage for the selected prefetch owner may
            # already exist at the hot gate. Readiness shares this collective;
            # ordinary demand copies still initialize only after admission.
            if skip_counts_gather:
                # The layout is unchanged, so the gathered counts would be the
                # bytes already in `self.counts`.  Consume the gate's staged
                # histogram without launching the collective.
                histogram = None
                self._normal_gate_histogram = None
                self._normal_gate_planner_topk = None
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["counts_gather_skipped"] = counters.get("counts_gather_skipped", 0) + 1
            # histogram is rank-local, while the pending MCCL Work belongs to a
            # collective group. Drain on every rank before this branch so a rank
            # with no local histogram cannot enter dispatch ahead of its peers.
            # A fresh layer has no local plan or pending batch yet, but the
            # preceding layer may still own work on this same metadata group.
            if (getattr(self, "normal_cross_server_enabled", False) or getattr(self, "_normal_cross_server_active", False)
                    or getattr(self, "_cross_pending_batches", None)):
                drain_started = time.perf_counter()
                self._wait_cross_server_publishes_before_collective()
                getattr(self, "_normal_stage_timing", lambda *_: None)("cross_publish_drain", drain_started)
            if (os.environ.get('PROBEEP_NORMAL_PREFETCH', '0')
                    == '1') and (not getattr(self, '_normal_gate_decision_authoritative', False) and
                                 (not getattr(self, '_normal_prefetch_protocol_checked', False))):
                protocol = getattr(self, "_normal_prefetch_protocol_flags", None)
                if protocol is None:
                    protocol = self.counts.new_empty((2, ))
                    self._normal_prefetch_protocol_flags = protocol
                protocol[0].fill_(int(histogram is None))
                protocol[1].fill_(int(getattr(self, "normal_prefetch_cache", None) is not None))
                dist.all_reduce(protocol, op=dist.ReduceOp.SUM, group=self.metadata)
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["prefetch_protocol_all_reduce"] = counters.get("prefetch_protocol_all_reduce", 0) + 1
                handed_off, caches = protocol.tolist()
                if (handed_off not in (0, self.world) or caches not in (0, self.world)):
                    raise RuntimeError("normal prefetch collective protocol mismatch: "
                                       f"counts_handoff={handed_off}/{self.world}, "
                                       f"cache_present={caches}/{self.world}; "
                                       "no counts/readiness gather submitted")
                # The wrapper gate is the batch-level authority for the normal
                # path.  For callers that enter plan() without that handoff,
                # retain one local certificate and do not pay the same
                # protocol all-reduce on every replan of this runtime.
                self._normal_prefetch_protocol_checked = True
            counts_collected_here = False
            if histogram is not None:
                counters = getattr(self, "normal_stage_counters", None)
                # Price the collective before anyone tries to remove it: the
                # skip predicate diverges across ranks (addendum 148), so the
                # ceiling of any skip or overlap work is exactly this number.
                counts_gather_started = time.perf_counter()
                collective_epoch = self._next_cross_collective_epoch()
                if counters is not None:
                    counters["metadata_all_gather"] += 1
                prefetch_cache = getattr(self, "normal_prefetch_cache", None)
                if prefetch_cache is not None:
                    late_before = prefetch_cache.counters.get("late", 0)
                    prepare = (None if prepare_input is None else lambda: prepare_input(self.source, self.selected, self.gates))
                    prefetch_cache.collect_counts(histogram, self.counts, self.metadata, prepare)
                    counters = getattr(self, "normal_stage_counters", None)
                    if counters is not None:
                        late = prefetch_cache.counters.get("late", 0) - late_before
                        if late:
                            counters["prefetch_late"] = counters.get("prefetch_late", 0) + late
                elif getattr(self, "cross_readiness_metadata", None) is not None:
                    prepare = (None if prepare_input is None else lambda: prepare_input(self.source, self.selected, self.gates))
                    self._cross_global_ready_experts = self.cross_readiness_metadata.collect(histogram,
                                                                                             self.counts,
                                                                                             self.metadata,
                                                                                             runtime=self,
                                                                                             prepare=prepare,
                                                                                             source_rows=int(self.tokens))
                    counts_collected_here = True
                elif prepare_input is None:
                    self._cross_async_diagnostic("collective_enter",
                                                 op="metadata_all_gather",
                                                 layer=getattr(self, "diagnostic_layer", None),
                                                 sequence=getattr(self, "dynamic_plan_calls", 0),
                                                 collective_epoch=collective_epoch,
                                                 ready_epoch=getattr(self, "_cross_ready_epoch", 0))
                    dist.all_gather_into_tensor(self.counts.view(-1), histogram, group=self.metadata)
                    self._cross_async_diagnostic("collective_exit",
                                                 op="metadata_all_gather",
                                                 layer=getattr(self, "diagnostic_layer", None),
                                                 sequence=getattr(self, "dynamic_plan_calls", 0),
                                                 collective_epoch=collective_epoch,
                                                 ready_epoch=getattr(self, "_cross_ready_epoch", 0))
                else:
                    self._cross_async_diagnostic("collective_enter",
                                                 op="metadata_all_gather_async",
                                                 layer=getattr(self, "diagnostic_layer", None),
                                                 sequence=getattr(self, "dynamic_plan_calls", 0),
                                                 collective_epoch=collective_epoch,
                                                 ready_epoch=getattr(self, "_cross_ready_epoch", 0))
                    counts_ready = dist.all_gather_into_tensor(self.counts.view(-1), histogram, group=self.metadata, async_op=True)
                    try:
                        prepare_input(self.source, self.selected, self.gates)
                    finally:
                        counts_ready.wait()
                    self._cross_async_diagnostic("collective_exit",
                                                 op="metadata_all_gather_async",
                                                 layer=getattr(self, "diagnostic_layer", None),
                                                 sequence=getattr(self, "dynamic_plan_calls", 0),
                                                 collective_epoch=collective_epoch,
                                                 ready_epoch=getattr(self, "_cross_ready_epoch", 0))
                getattr(self, "_normal_stage_timing", lambda *_: None)("counts_gather", counts_gather_started)
            elif getattr(self, "normal_prefetch_cache", None) is not None:
                # The wrapper already gathered the counts. Slot readiness is
                # still live, so publish only that part of the prefetch payload
                # into the cache-owned fixed buffer instead of gathering counts
                # twice or reusing readiness from a previous layer.
                readiness_started = time.perf_counter()
                prefetch_cache = self.normal_prefetch_cache
                ready_row = prefetch_cache.count_payload[self.counts.shape[1]:]
                late_before = prefetch_cache.counters.get("late", 0)
                prefetch_cache.ready_row(ready_row)
                dist.all_gather_into_tensor(prefetch_cache.globally_ready.view(-1), ready_row, group=self.metadata)
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["prefetch_readiness_all_gather"] = counters.get("prefetch_readiness_all_gather", 0) + 1
                    late = prefetch_cache.counters.get("late", 0) - late_before
                    if late:
                        counters["prefetch_late"] = counters.get("prefetch_late", 0) + late
                getattr(self, "_normal_stage_timing", lambda *_: None)("counts_gather", readiness_started)
            if trace:
                counts = self.counts.cpu().tolist()
                if self.rank == 0:
                    print("PLANNER_COUNTS " +
                          json.dumps(dict(layer=self.diagnostic_layer, call=self.dynamic_plan_calls, tokens=self.tokens, counts=counts)),
                          flush=True)
            if not skip_counts_gather:
                self._normal_plan_sign = counts_key_early
            trace_stage("counts_ready")
            # The readiness producer already read this exact count generation.
            # CPU decisions share that mirror instead of draining GPU scalars.
            if self.counts.device.type == "cpu":
                self._normal_counts_host = self.counts
                count_owner = getattr(self, "cross_readiness_metadata", None)
                if (count_owner is not None and getattr(count_owner, "_counts_source", None) is self.counts):
                    self._normal_counts_host_epoch = count_owner.counts_epoch
            elif (self._cross_server_plan_mode() == "python" and getattr(self, "cross_readiness_metadata", None) is not None):
                count_owner = self.cross_readiness_metadata
                imported_epoch = getattr(self, "_normal_gate_counts_mirror_epoch", None)
                epoch = (count_owner.counts_epoch if counts_collected_here else imported_epoch
                         if imported_epoch is not None else 0 if count_owner.counts_epoch is None else count_owner.counts_epoch + 1)
                self._normal_counts_host = count_owner.counts_for_step(self.counts,
                                                                       epoch=epoch,
                                                                       source="collect" if counts_collected_here else "external")
                self._normal_counts_host_epoch = epoch
                self._normal_gate_counts_mirror_epoch = None
            if self._normal_counts_host is not None and self.normal_admission is not None:
                digest = hashlib.sha256(self._normal_counts_host.numpy().tobytes()).hexdigest()
                self._normal_frame_context = (self.world, self.home, self.slots, int(self.tokens), "normal_admission",
                                              int(self.normal_admission.get("horizon",
                                                                            1)), "mirrored" if self.uses_cross_server_now() else "local",
                                              "native_fp64_v1" if getattr(self, "normal_admission_search", None) else "reference", digest)
            if (getattr(getattr(self, "planner_extension", None), "owner_group_costed", False) and self.normal_admission is not None):
                prices = self._normal_admission_costs()
                denominator = prices["ms_per_route"] * max(1, int(prices.get("horizon", 1)))
                expert_demand = (self._normal_counts_host.sum(dim=0).tolist() if self._normal_counts_host is not None else ())
                group_plan_prices = dict(
                    # A cold-only proposal must not hide a verified warm bank.
                    # This broadens enumeration only; final admission still
                    # charges every cold candidate its unchanged real price.
                    group_copy_rows=(0.0 if admission_policy.gate_has_ready_replicas(self, expert_demand=expert_demand) else
                                     prices.get("transfer_ms_local", prices["transfer_ms"]) / denominator),
                    group_fixed_rows=(prices["control_ms"] + prices["min_gain_ms"]) / denominator,
                    group_alignment=int(getattr(self, "normal_alignment", 256)))
            # Reuse the exact top-k view already consumed by the per-layer
            # histogram gate.  Calling _planner_topk() again duplicates the
            # route view and can silently reintroduce the wrapper's cached
            # state instead of the current layer's routes.
            planner_topk_full = planner_topk
            planner_topk = planner_topk_full[:self.tokens]
            counts_key = counts_key_early
            prefix = getattr(local_snapshot, '_probeep_resident_prefix', 0)
            if prefix and self.world == 8 and self._local_admit_agreed and group_plan_prices:
                # Price each new destination at the original positive copy price.
                # The header attests only the complete contiguous prefix in the
                # planner's destination order for this layer's active owner.
                group_plan_prices['group_copy_rows'] = prices.get('transfer_ms_local', prices['transfer_ms']) / denominator
                group_plan_prices['resident_prefix'] = prefix
            # Only the counts bound to the cached placement can certify reuse.
            # Token count/share/decision keys do not identify expert demand: a
            # hotspot can move to different experts without changing any of
            # those scalars. The gate's snapshot is current input, not the
            # previous placement's certificate.
            cached_counts = getattr(self, "_normal_layout_cache_counts", None)
            current_counts = (self._normal_counts_host if self._normal_counts_host is not None else self.counts)
            if local_snapshot is not None:
                current_counts = self._local_price_counts = local_snapshot
                if cached_counts is not None and cached_counts.device != current_counts.device:
                    cached_counts = cached_counts.cpu()
            if (cached_counts is not None and cached_counts.device.type == "cpu" and current_counts.device.type != "cpu"):
                current_counts = current_counts.detach().cpu()
            same_counts = (cached_counts is not None and cached_counts.shape == current_counts.shape
                           and torch.equal(cached_counts, current_counts))
            group_cache = (getattr(self, "normal_cross_server_enabled", False) and self._cross_server_plan_mode() == "python")
            group_rows_key = self._normal_group_rows_key() if group_cache else None
            plan_cache_hit = (getattr(self, "_normal_layout_cache_valid", False) and same_counts and
                              (not group_cache
                               or group_rows_key is not None and group_rows_key == getattr(self, "_normal_layout_group_rows_key", None)))
            if self._local_miss_agreed:
                if plan_cache_hit:
                    raise RuntimeError("current-layer cache-miss proof differs from planner")
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["plan_cache_consensus"] = counters.get("plan_cache_consensus", 0) + 1
            elif (dist.is_available() and dist.is_initialized() and getattr(self, "metadata", None) is not None):
                # A cache hit skips the priced gate and publication protocol.
                # Local cache history must not select a different PG sequence.
                control = getattr(self, "reuse_metadata", None)
                if getattr(self, "normal_host_writer_group", None) is not None:
                    # This writer was selected unanimously at construction on the
                    # full EP group. Use its ordered CPU MIN for this boolean too.
                    plan_cache_hit = bool(self._host_writer_vote([int(plan_cache_hit)])[0])
                else:
                    vote = self._normal_plan_cache_vote
                    vote.fill_(int(plan_cache_hit))
                    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=control if control is not None else self.metadata)
                    plan_cache_hit = bool(vote.item())
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["plan_cache_consensus"] = counters.get("plan_cache_consensus", 0) + 1
            self._normal_plan_last_hit = plan_cache_hit
            self._normal_plan_cache_hit = plan_cache_hit
            if plan_cache_hit:
                self._normal_route_cache_valid = False
                if (getattr(self, "_normal_layout_no_migration", False) or getattr(self, "_normal_cached_host_home", False)):
                    self._normal_no_migration = True
                    return
                shared_plan = {
                    "placement": self.normal_placement,
                    "route_state": self._normal_layout_route_state,
                }
            if (not plan_cache_hit and native_only and getattr(self, "normal_counts_gate_enabled", False)
                    and not getattr(self, "_normal_gate_decision_authoritative", False)):
                gate_started = __import__("time").perf_counter()
                no_positive = getattr(self, "_normal_counts_cheap_gate", lambda: False)()
                getattr(self, "_normal_stage_timing", lambda *_: None)("gate", gate_started)
                if no_positive:
                    # The count matrix is already globally consistent.  Keep
                    # the immutable owner-slot route and avoid plan_counts,
                    # replica admission, route-map publication, and cache
                    # barriers for this layer.
                    self._normal_counts_gate_no_migration = True
                    self._normal_no_migration = True
                    self.normal_placement = None
                    self._active_execution_routes = None
                    self.routed.copy_(self.selected)
                    self._normal_layout_cache_valid = False
                    self._normal_layout_no_migration = True
                    return
            root_proposal_key = None
            fresh_root_proposal = False
            if native_only and shared_plan is None:
                root_proposal_key = normal_proposal_key(self, group_plan_prices)
                shared_plan = take_normal_proposal(self, root_proposal_key)
                self._normal_root_proposal_hit = shared_plan is not None
            if native_only:
                if shared_plan is not None:
                    if not isinstance(shared_plan, dict):
                        raise ValueError("shared normal planner state must be a dict")
                    placement = shared_plan.get("placement")
                    route_state = shared_plan.get("route_state")
                    if not isinstance(placement, dict) or route_state is None:
                        raise ValueError("shared normal planner state is incomplete")
                    for key in ("slot_expert", "replica_expert", "slot_count"):
                        if key not in placement:
                            raise ValueError("shared normal placement is missing " + key)
                    self.normal_placement = placement
                    self.normal_gate_shared_plan_reuse_calls += 1
                    self._normal_gate_shared_route_state = route_state
                    counters = getattr(self, "normal_stage_counters", None)
                    if counters is not None:
                        counters["shared_plan_reuse"] += 1
                else:
                    fresh_root_proposal = root_proposal_key is not None
                    if self.uses_cross_server_now():
                        if os.environ.get("PROBEEP_CROSS_SERVER_PRE_SYNC", "0") == "1":
                            # Drain everything launched by earlier layers first.
                            # Without this the fault reported right after the plan
                            # cannot be attributed to the plan's own kernels: an
                            # asynchronous error from the previous layer's copy or
                            # publish surfaces at the same call.
                            torch.musa.synchronize(self.device)
                        # Commit whatever publish finished since the last plan
                        # before the route table is built from it.
                        self._reap_cross_server_publishes()
                        # Cross-rack placement is computed here, in python, from
                        # the all-gathered route counts.  The compiled
                        # `plan_cross_server` faults on any real cross-rack
                        # replica and cannot be reproduced outside a live EP
                        # group, so that path is gone rather than kept beside
                        # this one (addendum 132).
                        plan_t0 = time.perf_counter()
                        placement = dict(self.planner.plan_counts(self.counts, self.rank, **group_plan_prices))
                        plan_counts_ms = (time.perf_counter() - plan_t0) * 1000.0
                        ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
                        replica_expert = placement["replica_expert"]
                        cross_plan_mode = self._cross_server_plan_mode()
                        seed_count = 0
                        if cross_plan_mode == "device":
                            placed_t, req_cross_t = plan_cross_replicas_device(replica_expert, self.counts, self.home,
                                                                               int(self.slots) - int(self.home), ranks_per_server,
                                                                               self._cross_server_placement_limit())
                            place_ms = (time.perf_counter() - plan_t0) * 1000.0
                            placement["replica_expert"] = placed_t
                            self._normal_cross_admitted = (self._cross_admit_from_device(placed_t) if os.environ.get(
                                "PROBEEP_CROSS_SERVER_PRICE", "0") == "1" else None)
                            table_t0 = time.perf_counter()
                            choice_table, route_counts = choice_table_device(placed_t,
                                                                             self.home,
                                                                             self.slots,
                                                                             self.world,
                                                                             ranks_per_server,
                                                                             ready_mask=self._cross_ready_mask_device(placed_t),
                                                                             admitted_mask=self._cross_admitted_mask_device(),
                                                                             max_choices=1 + max(1,
                                                                                                 int(self.world) - ranks_per_server),
                                                                             include_intra=True)
                            table_ms = (time.perf_counter() - table_t0) * 1000.0
                            self._normal_plan_timing(plan_counts_ms=plan_counts_ms,
                                                     placement_ms=place_ms - plan_counts_ms,
                                                     choice_table_ms=table_ms)
                            self._normal_cross_route_choices = choice_table
                            self._normal_cross_route_counts = route_counts
                            self._normal_cross_has_choices = bool(getattr(self, "_cross_ready_slots", None))
                            # Avoid host readback unless trace explicitly needs it
                            if self.normal_cross_server_trace:
                                requested_cross = int(req_cross_t.item())
                            else:
                                requested_cross = max(1, int(self.slots) - int(self.home))
                            self._cross_device_requested_cross = requested_cross
                            # The placement only exists on the device here, so the
                            # cache transaction keeps its single readback unless
                            # `_cross_admit_from_device` already read it back.
                            self._cross_plan_replicas_host = getattr(self, "_cross_admit_replicas_host", None)
                            self._cross_admit_replicas_host = None
                        elif cross_plan_mode == "async_lag1":
                            lag1 = self._ensure_lag1_cross_planner()
                            self._normal_cross_admitted = None
                            lag1.poll_and_commit(ranks_per_server, self._cross_server_placement_limit(), self._cross_slot_ready,
                                                 self._normal_cross_admitted)
                            lag1.enqueue(self.counts, replica_expert, getattr(self, "stream", None))
                            place_ms = (time.perf_counter() - plan_t0) * 1000.0
                            table_t0 = time.perf_counter()
                            (placed_t, choice_table, route_counts, requested_cross) = lag1.active_state(replica_expert)
                            placement["replica_expert"] = placed_t
                            table_ms = (time.perf_counter() - table_t0) * 1000.0
                            self._normal_plan_timing(plan_counts_ms=plan_counts_ms,
                                                     placement_ms=place_ms - plan_counts_ms,
                                                     choice_table_ms=table_ms)
                            self._normal_cross_route_choices = choice_table
                            self._normal_cross_route_counts = route_counts
                            self._normal_cross_has_choices = bool(choice_table.shape[1] > 1)
                            self._cross_device_requested_cross = requested_cross
                            # The commit already produced this layer's placement
                            # as host rows, so `sync_weights` must not drain the
                            # stream to read the same table back.
                            self._cross_plan_replicas_host = (lag1.committed_placed_list)
                        else:
                            self._cross_device_requested_cross = None
                            metadata = read_planner_metadata(placement,
                                                             self.counts,
                                                             self.home,
                                                             include_expert_counts=True,
                                                             include_demand=True,
                                                             counts_host=self._normal_counts_host)
                            rows, assigned, loads, expert_counts, demand = metadata
                            placed = plan_cross_replicas(rows, demand, self.home,
                                                         int(self.slots) - int(self.home), ranks_per_server,
                                                         self._cross_server_placement_limit())
                            place_ms = (time.perf_counter() - plan_t0) * 1000.0
                            if placed != rows:
                                placement["replica_expert"] = torch.tensor(placed, dtype=replica_expert.dtype, device=self.device)
                            requested = placed
                            self._normal_plan_host_metadata = (self.dynamic_plan_calls, placement, (placed, assigned, loads, expert_counts,
                                                                                                    demand))
                            # `plan_cross_replicas` already returned this layer's
                            # placement as host rows; reuse them instead of
                            # reading the uploaded table back.
                            self._cross_plan_replicas_host = tuple(tuple(row) for row in placed)
                            # Same gate, two links: the cross rows are priced by the
                            # selector the intra-node path uses, with the fitted
                            # noise floor as the only new term.  `None` means "no
                            # price available", in which case the rows stay on their
                            # owner exactly like an unready publish would.
                            # Opt-in: pricing the cross rows changes which slots
                            # are routed and (optionally) which bytes are shipped,
                            # and the publish path is a collective.  A priced run
                            # aborted the EP group with an MCCL error in r169 while
                            # every unpriced run was clean, so the price stays off
                            # until the collective side is proven.
                            self._normal_cross_admitted = (self._normal_cross_admit(requested) if os.environ.get(
                                "PROBEEP_CROSS_SERVER_PRICE", "0") == "1" else None)
                            requested_cross = sum(
                                expert >= 0 and (expert // self.home) // ranks_per_server != destination // ranks_per_server
                                for destination, row in enumerate(requested) for expert in row)
                            table_t0 = time.perf_counter()
                            # A cross-server replica is only a valid choice once
                            # its bytes are committed.  An unready slot falls back to
                            # the owner by simply not being listed, so the FFN never
                            # waits for a publish (the owner slot is always choice 0).
                            ranks_per_server_choices = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
                            admitted_now = self._normal_cross_admitted
                            pairs = []
                            intra_pairs = 0
                            for destination, row in enumerate(requested):
                                server = int(destination) // ranks_per_server_choices
                                for replica_index, expert in enumerate(row):
                                    if expert is None or int(expert) < 0:
                                        continue
                                    expert = int(expert)
                                    # Both links publish through the same
                                    # rank-symmetric batch and both land in
                                    # `_cross_ready_slots`, so a same-server
                                    # replica is exactly as routeable as a
                                    # remote one.  Dropping it here filled the
                                    # slot with bytes that no route ever read:
                                    # `plan_counts` places it, the publisher
                                    # ships it, and the table then hid it.
                                    if not self._cross_slot_ready(destination, self.home + replica_index, expert=expert):
                                        continue
                                    # Priced and rejected: the slot must not be
                                    # routed to even though its bytes are there.
                                    if admitted_now is not None and \
                                            (int(destination), expert) not in admitted_now:
                                        continue
                                    if (expert // int(self.home)) // \
                                            ranks_per_server_choices == server:
                                        intra_pairs += 1
                                    pairs.append((int(destination), replica_index, expert))
                            self._normal_cross_has_choices = bool(pairs)
                            self._normal_cross_plan_split = dict(intra=intra_pairs, cross=len(pairs) - intra_pairs)
                            choice_table = route_counts = None
                            # One upload for the whole table instead of one per
                            # expert: the old loop did 256 small H2D copies inside
                            # the layer (addendum 145).
                            if pairs:
                                flat, max_choices = choice_table_rows(self.world * self.home, self.home, self.slots, self.world, pairs)
                                choice_table = torch.tensor(flat, dtype=torch.int32,
                                                            device=self.device).view(self.world * self.home, max_choices)
                                route_counts = (choice_table >= 0).sum(dim=1)
                            table_ms = (time.perf_counter() - table_t0) * 1000.0
                            self._normal_plan_timing(plan_counts_ms=plan_counts_ms,
                                                     placement_ms=place_ms - plan_counts_ms,
                                                     choice_table_ms=table_ms)
                            self._normal_cross_route_choices = choice_table
                            self._normal_cross_route_counts = route_counts
                        # Replica placement is a global device table, so every
                        # rank reaches this decision from the same bytes.  Do
                        # not add a planner-time collective: the normal gate
                        # may legitimately skip planning on another layer.
                        if requested_cross > 0 and self.gpu_replica_cache is not None:
                            # Two data planes, one slot table.  IPC fills a
                            # replica from a same-node peer; the cross-server
                            # publisher broadcasts the expert over the EP group.
                            # Running both let the cache branch return before the
                            # planner, so the cross-node request was voided by
                            # the import mask and no bytes crossed the link.
                            raise RuntimeError("cross-server replicas require the CPU planner; "
                                               "disable PROBEEP_MUSA_GPU_REPLICA_CACHE or "
                                               "PROBEEP_CROSS_SERVER_MIGRATION")
                        if (self.normal_cross_server_trace and self.rank == 0):
                            exec_rank = placement.get("exec_rank")
                            exec_hist = (torch.bincount(exec_rank[:self.tokens].flatten().long(), minlength=self.world).cpu().tolist()
                                         if exec_rank is not None else [])
                            print("SGLANG_CROSS_SERVER_PLAN " + __import__("json").dumps(
                                dict(layer=getattr(self, "diagnostic_layer", None),
                                     seed_count=seed_count,
                                     requested_cross=requested_cross,
                                     exec_rank_hist=exec_hist,
                                     layer_index=getattr(self, "normal_moe_layer_index", None),
                                     pair_cap=int(os.environ.get("PROBEEP_CROSS_SERVER_MAX_PAIRS", "0") or 0))),
                                  flush=True)
                    else:
                        if local_snapshot is not None and self.fixed_planner and self.replan_interval == 1:
                            from .proposal_reuse import local_counts_proposal
                            placement, local_state, local_metadata = local_counts_proposal(self, local_snapshot, group_plan_prices)
                            if local_state is not None:
                                shared_plan = {"route_state": local_state}
                                self._local_counts_proposal_hit = True
                            if local_metadata is not None:
                                self._normal_plan_host_metadata = (self.dynamic_plan_calls, placement, local_metadata)
                        else:
                            placement = self.planner.plan_counts(self.counts, self.rank, **group_plan_prices)
                        self._normal_cross_server_active = False
                        self._normal_cross_server_active_slots = 0
                        self._cross_plan_replicas_host = None
                    counters = getattr(self, "normal_stage_counters", None)
                    if counters is not None:
                        counters["planner_plan"] += 1
                    self.normal_placement = placement
                    self._normal_gate_shared_route_state = (shared_plan["route_state"] if shared_plan is not None else None)
            else:
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["planner_plan"] += 1
                placement = self.planner.plan(planner_topk, self.counts, self.rank)
            # One owner for the cross-server flag: whether a replica lives on the
            # other machine is a property of the placement, not of which rank
            # computed it.  Setting it only on the computing rank made the
            # publisher asymmetric - ranks 8-15 skipped it while ranks 0-7
            # blocked in its all_reduce until the 300 s watchdog (-3).
            if self._cross_server_enabled_now():
                cached_cross = getattr(self, "_cross_device_requested_cross", None)
                host_rows = getattr(self, "_cross_plan_replicas_host", None)
                if host_rows is not None:
                    requested_cross = cross_slot_count(host_rows, self.home,
                                                       int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world)))))
                elif cached_cross is not None and not trace:
                    requested_cross = int(cached_cross)
                else:
                    requested_cross = cross_slot_count(placement["replica_expert"].cpu().tolist(), self.home,
                                                       int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world)))))
                self._normal_cross_server_active = requested_cross > 0
                self._normal_cross_server_active_slots = requested_cross
            else:
                self._normal_cross_server_active = False
                self._normal_cross_server_active_slots = 0
            if not self._normal_cross_server_active:
                # No cross plane for this layout: the table belongs to the
                # previous layer and must not answer for this one.
                self._normal_cross_has_choices = False
                self._normal_cross_plan_split = dict(intra=0, cross=0)
            if trace:
                placement["replica_expert"].cpu()
            if os.environ.get("PROBEEP_PLAN_TRACE", "0") == "1":
                # "No copies" and "no profitable move" look identical from the
                # copy side, so the plan itself reports what it decided.
                replica = placement.get("replica_expert")
                used = int((replica != -1).sum().item()) if replica is not None else 0
                print("SGLANG_NORMAL_PLAN " + json.dumps(
                    dict(rank=self.rank,
                         layer=getattr(self, "diagnostic_layer", None),
                         replicas_used=used,
                         slots=int(self.slots),
                         home=int(self.home),
                         cross=getattr(self, "_normal_cross_server_active", None),
                         cross_slots=getattr(self, "_normal_cross_server_active_slots", None),
                         cross_limit=(self.normal_admission_report or {}).get("cross_limit"),
                         cross_admitted=(self.normal_admission_report or {}).get("cross_admitted"),
                         cross_transfers=(self.normal_admission_report or {}).get("cross_transfers"))),
                      flush=True)
            trace_stage("plan_ready")
            cached_route_state = (self._normal_gate_shared_route_state
                                  if self._normal_gate_shared_route_state is not None else self.planner.export_cached_state())
            if (placement["replica_expert"].shape != self.replicas.shape or placement["slot_expert"].shape != (self.world, self.slots)):
                raise ValueError("planner slot capacity differs from runtime weight bank")
            if native_only:
                target = self.planner_routed if self.fixed_planner else self.routed
                # ``plan_counts`` builds the global placement but deliberately
                # does not materialize the per-token local ordinal.  The
                # layout gate's torch histogram is sufficient for the
                # cross-rank counts, but it does not populate the planner's
                # ordinal scratch.  Refresh that tiny device-side ordinal
                # before cached routing; otherwise a later layer can route
                # with stale ordinals from the previous batch.  This remains
                # one device kernel per hot layer and avoids the host
                # histogram/all-gather that the layout gate already removed.
                ordinal_ready = getattr(self, "_normal_gate_ordinal_ready", False)
                ordinal = getattr(self.planner, "ordinal", None)
                cross_active = getattr(self, "_normal_cross_server_active", False)
                if not cross_active and not ordinal_ready and ordinal is not None:
                    # The wrapper layout gate already paid for the local
                    # histogram. Rebuild only the route ordinals needed
                    # by cached routing; do not count the same top-k twice.
                    try:
                        ordinal(planner_topk_full)
                    except (ValueError, RuntimeError) as exc:
                        if "tensor contract" not in str(exc):
                            raise
                        # Older extension builds require the exact planner
                        # capacity for ordinal(). histogram() accepts the
                        # validated <=capacity input and refreshes ordinals.
                        self.planner.histogram(planner_topk_full)
                elif not cross_active and not ordinal_ready:
                    # Compatibility with an older extension build that has
                    # no ordinal-only entry point.
                    self.planner.histogram(planner_topk_full)
                self._normal_gate_ordinal_refresh = False
                self._normal_gate_ordinal_ready = False
                if getattr(self, "_normal_cross_server_active", False):
                    route_topk = planner_topk[:self.tokens]
                    if self._normal_cross_has_choices:
                        self._route_normal_cross_choices(route_topk, self.routed)
                    planner_tokens = route_topk.shape[0]
                    if (self._normal_cross_has_choices and getattr(self, "normal_cross_server_trace", False) and self.rank == 0
                            and getattr(self, "diagnostic_layer", None) == 1):
                        live_routes = self.routed[:planner_tokens][route_topk >= 0].long()
                        live_rank_hist = torch.bincount(live_routes // self.slots, minlength=self.world).cpu().tolist()
                        print("SGLANG_CROSS_SERVER_ROUTE " + __import__("json").dumps(dict(exec_rank_hist=live_rank_hist)), flush=True)
                elif shared_plan is not None:
                    self.planner.route_cached_state(planner_topk_full, self.rank, target, shared_plan["route_state"], histogram_ready=True)
                else:
                    try:
                        self.planner.route_cached(planner_topk_full, self.rank, target, histogram_ready=True)
                    except RuntimeError as exc:
                        if "tensor contract" not in str(exc):
                            raise
                        self.planner.histogram(planner_topk)
                        self.planner.route_cached(planner_topk_full, self.rank, target, histogram_ready=True)
                if (self.fixed_planner and not getattr(self, "_normal_cross_server_active", False)):
                    self.routed.copy_(target[:self.tokens])
            else:
                self.routed.copy_(placement["exec_rank"][:self.tokens].long() * self.slots + placement["exec_slot"][:self.tokens].long())
            self.replicas.copy_(placement["replica_expert"])
            self._normal_layout_route_state = cached_route_state
            self._normal_route_cache_valid = False
            self._normal_layout_cache_valid = True
            self._normal_layout_cache_key = counts_key
            self._normal_layout_group_rows_key = group_rows_key
            self._normal_layout_sign = counts_key
            if self._normal_counts_host_epoch is not None:
                self._normal_layout_cache_counts = self.cross_readiness_metadata.remember_counts_for_cache(
                    epoch=self._normal_counts_host_epoch)
            else:
                self._normal_layout_cache_counts = current_counts.clone()
            self._normal_layout_no_migration = False
            self._normal_cached_host_home = False
            if fresh_root_proposal:
                capture_normal_proposal(self, root_proposal_key)

    def export_normal_gate_plan(self):
        """Export the device placement workspace for later layers in a batch."""
        if self.planner is None or self.normal_placement is None:
            return None
        placement = {key: self.normal_placement[key] for key in ("slot_expert", "replica_expert", "slot_count")}
        return {"route_state": self.planner.export_cached_state(), "placement": placement}

    def _route_normal_cross_choices(self, topk, target):
        if topk.device.type != "cpu":
            self.planner_extension.route_normal_cross_choices(topk, self._normal_cross_route_choices, self._normal_cross_route_counts,
                                                              self.home, int(self.rank), target[:topk.shape[0]])
            return
        # CPU arithmetic reference for host contract checks. GPU execution
        # uses the fused kernel and the existing group guard remains active.
        safe = topk.clamp_min(0)
        table = self._normal_cross_route_choices[safe]
        counts = self._normal_cross_route_counts[safe]
        offset = (torch.arange(topk.shape[0], device=topk.device).unsqueeze(1) + safe // self.home + int(self.rank))
        selected = offset % counts.long()
        routed = table.gather(2, selected.unsqueeze(2)).squeeze(2)
        target[:topk.shape[0]].copy_(routed.masked_fill(topk < 0, -1))

    def _route_resident_cross_layout(self, planner_topk, *, committed_update=None):
        """Refresh choices from committed ready banks; always route current tokens."""
        self._normal_cross_has_choices = False
        cache = getattr(self, "cache", None)
        if committed_update is not None:
            if (cache is None or cache.generation != committed_update.generation + 1
                    or cache.weight_version != committed_update.weight_version):
                raise RuntimeError("cross routes do not match committed placement")
            self.placement_generation = cache.generation
            self.placement_version = committed_update.weight_version
        report = getattr(self, "normal_admission_report", None)
        if report is not None and "admitted_pairs" in report:
            # The final admission owns authorization, including resident reuse.
            # A pre-price mask cannot authorize a subsequently rejected expert.
            self._normal_cross_admitted = set(map(tuple, report["admitted_pairs"]))
        version = getattr(self, "placement_version", None)
        if (cache is None or type(version) is not int or getattr(cache, "weight_version", None) != version
                or getattr(cache, "generation", None) != getattr(self, "placement_generation", None)
                or getattr(cache, "world_size", None) != self.world or getattr(cache, "replica_slots", None) != self.slots - self.home):
            return False
        rows = getattr(cache, "residents", ())
        if (len(rows) != self.world or any(len(row) != self.slots - self.home for row in rows)
                or any(type(expert) is not int for row in rows for expert in row)):
            return False
        committed = tuple(tuple(row) for row in rows)
        admitted = getattr(self, "_normal_cross_admitted", None)
        ready = []
        for destination, row in enumerate(committed):
            mask = []
            for index, expert in enumerate(row):
                slot = (destination, self.home + index)
                verified = (expert >= 0 and self._cross_slot_ready(destination, slot[1], expert=expert, weight_version=version)
                            and (admitted is None or (destination, expert) in admitted))
                mask.append(verified)
            ready.append(tuple(mask))
        if not any(any(row) for row in ready):
            return False
        # Generation was validated above; table contents depend only on the
        # physical layout, weight version, readiness and final authorization.
        ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
        width = 1 + max(1, self.world - ranks_per_server)
        key = (width, version, committed, tuple(ready), None if admitted is None else frozenset(admitted))
        if getattr(self, "_resident_cross_choices_key", None) != key:
            # Committed slots and ready stamps already live on the host. Pack
            # the verified pairs there instead of expanding [experts, candidates]
            # and sorting them again on the consumer stream.
            pairs = ((dst, i, expert) for dst, row in enumerate(committed) for i, expert in enumerate(row)
                     if ready[dst][i] and dst != expert // self.home)
            flat, width = choice_table_rows(self.world * self.home, self.home, self.slots, self.world, pairs, max_choices=width)
            table = torch.tensor(flat, dtype=torch.int32, device=self.device).view(-1, width)
            counts = (table >= 0).sum(dim=1)
            self._resident_cross_choice_table = table
            self._resident_cross_choice_counts = counts
            self._resident_cross_choices_key = key
        self._normal_cross_route_choices = self._resident_cross_choice_table
        self._normal_cross_route_counts = self._resident_cross_choice_counts
        topk = planner_topk[:self.tokens]
        # Only complete, disjoint owner pools with the current global row
        # certificate can reassign source rows without changing priced loads.
        geometry = getattr(self, "_normal_layout_group_rows_key", None)
        localized = False
        if (geometry is not None and geometry[0] == topk.shape[1] and len(geometry[1]) == self.world
                and geometry[1][self.rank] == self.tokens and report
                and report.get("row_geometry_proof") == "dense_distinct_topk_complete_pool"):
            locality_key = (key, geometry, self.rank, ranks_per_server)
            if getattr(self, "_resident_locality_key", None) != locality_key:
                active = {}
                for dst, row in enumerate(committed):
                    for i, e in enumerate(row):
                        if ready[dst][i] and dst != e // self.home:
                            active.setdefault(e, []).append(dst)
                columns = owner_locality_offsets(active, geometry[0], geometry[1], self.home, width, ranks_per_server, self.rank)
                offsets = None
                if len(columns) == 1:
                    offsets = torch.tensor(next(iter(columns.values())), dtype=torch.long, device=self.device).view(-1, 1)
                elif columns:
                    # One cached upload, outside every per-token forward. All
                    # experts of an owner use the same quota even if columns of
                    # TopK are permuted independently on every row.
                    zero = [0] * self.tokens
                    offsets = torch.tensor([columns.get(owner, zero) for owner in range(self.world)], dtype=torch.long,
                                           device=self.device).T.contiguous()
                self._resident_locality_key, self._resident_locality_offsets = locality_key, offsets
            offsets = self._resident_locality_offsets
            if offsets is not None:
                safe = topk.clamp_min(0)
                if offsets.size(1) != 1:
                    offsets = offsets.gather(1, (safe // self.home).long())
                base = safe * width
                table = self._resident_cross_choice_table.view(-1)
                chosen = table[base + offsets]
                self.routed[:self.tokens].copy_(torch.where(topk < 0, -1, torch.where(chosen >= 0, chosen, table[base])))
                localized = True
        if not localized:
            self._route_normal_cross_choices(topk, self.routed)
        self._normal_cross_has_choices = True
        return True

    def normal_route_ids(self):
        """Resolve accepted slots in one namespace, preserving masked routes.

        Timed as one stage: the owner-only shortcut builds the namespace with
        four device ops per layer, and the executor window that used to hide
        them also hid the executor, so the two could not be priced apart.
        """
        started = time.perf_counter()
        routes = self._normal_route_ids_impl()
        if self.selected.device.type == "musa":
            self.planner_extension.guard_normal_route_groups(self.selected, routes, self.home, self.slots, self.world,
                                                             self.normal_group_ranks_per_server)
        getattr(self, "_normal_stage_timing", lambda *_: None)("route_ids", started)
        return routes

    def _normal_route_ids_impl(self):
        """Resolve accepted slots in one namespace, preserving masked routes."""
        if getattr(self, "_normal_cross_server_active", False):
            if getattr(self, "_normal_cross_has_choices", False):
                # Admission and readiness are encoded in the published table.
                # Admitted-but-unready slots must never bypass owner routing.
                self.normal_route_ns["slots"] += 1
                return self.routed
            # Cross-rack publishing is enabled but nothing was admitted for this
            # layout, so every route still executes at its owner and the slot
            # namespace is pure overhead: the executor then carries `slots`
            # experts per rank instead of `home`, which measured as the whole
            # difference between -11% and +14% (addendum 154).
            self.normal_route_ns["owner"] += 1
            selected = self.selected
            routes = ((selected // self.home) * self.slots + selected.remainder(self.home))
            return routes.masked_fill(selected < 0, -1)
        if getattr(self, "_normal_no_migration", False):
            # No replica was admitted for this layout. Derive the immutable
            # home-slot namespace directly and avoid route-map scratch that
            # would otherwise require a host publication in sync_weights().
            self.normal_route_ns["owner"] += 1
            selected = self.selected
            routes = ((selected // self.home) * self.slots + selected.remainder(self.home))
            return routes.masked_fill(selected < 0, -1)
        # Admitted replica slots must consume the published route map.  The
        # home-slot shortcut above is only valid when admission proved that
        # every route still executes at its owner.
        self._ensure_normal_route_map()
        route_map_version = getattr(self.route_map, "_version", None)
        if (getattr(self, "_normal_route_cache_valid", False) and getattr(self, "_normal_route_cache_version", None) == route_map_version
                and self.normal_routes is not None):
            self.normal_route_ns["cached"] += 1
            return self.normal_routes
        if self.normal_routes is not None:
            self.planner_extension.resolve_normal_routes(self.selected, self.routed, self.route_map, self.normal_routes,
                                                         self.normal_route_invalid)
            self._normal_route_cache_valid = True
            self._normal_route_cache_version = route_map_version
            self.normal_route_ns["cached"] += 1
            return self.normal_routes
        self.normal_route_ns["map"] += 1
        routes = self.route_map[self.routed.clamp_min(0)]
        return routes.masked_fill(self.selected < 0, -1)

    def prepare_static_plans(self, routes):
        """Materialize immutable route plans before the measured forward."""
        if self.planner is None:
            raise ValueError("static plans require the ProbeEP planner")
        for layer_id, microbatch, indices in routes:
            self.selected.copy_(indices)
            self.plan()
            replicas_host = (tuple(tuple(row) for row in self.replicas.cpu().tolist()) if self.cache is not None else ())
            planned_routes = (self.selected.clone() if self.owner_direct_alias else self.routed.clone())
            self.static_plans[(layer_id, microbatch)] = StaticPlan(routed=planned_routes,
                                                                   replicas=self.replicas.clone(),
                                                                   replicas_host=replicas_host)

    def prepare_normal_prefetch(self, control_group):
        """Prepare an empty GPU owner once, before this hot layer's first plan.

        The caller supplies the already-validated EP Gloo group. No expert
        weight is copied here; the existing GPU selector and ready publication
        decide which later speculative copies may be consumed.
        """
        if (os.environ.get("PROBEEP_NORMAL_PREFETCH") != "1" or self.uses_cross_server_now()
                or getattr(self, "_normal_prefetch_prepared", False)):
            return False
        if control_group is None:
            raise ValueError("normal prefetch preparation requires the EP Gloo control group")
        started = time.perf_counter()
        print("SGLANG_NORMAL_PREFETCH_PREPARE " + json.dumps(
            dict(rank=self.rank,
                 layer=getattr(self, "diagnostic_layer", None),
                 phase="begin",
                 scope="cold_data_plane_setup_not_steady_timing")),
              flush=True)
        eligible = (self.normal_admission is not None and getattr(self, "normal_prefetch_costs", None) is not None)
        present = getattr(self, "normal_prefetch_cache", None) is not None
        protocol = torch.tensor([int(eligible), int(present)], dtype=torch.int32, device="cpu")
        dist.all_reduce(protocol, op=dist.ReduceOp.SUM, group=control_group)
        eligible_count, present_count = protocol.tolist()
        if (eligible_count not in (0, self.world) or present_count not in (0, self.world)):
            raise RuntimeError("normal prefetch preparation differs across EP ranks")
        prepared = False
        if eligible_count == self.world and present_count == 0:
            self.normal_executor._init_replica_data_plane(getattr(self, "diagnostic_layer", "unknown"), prefetch=True)
            if self.normal_prefetch_cache is None:
                raise RuntimeError("normal prefetch preparation did not create its GPU owner")
            self.defer_weight_ipc = False
            self.defer_gpu_replica_cache = False
            prepared = True
        self._normal_prefetch_prepared = True
        self.normal_prefetch_prepare_ms = (time.perf_counter() - started) * 1000.0
        print("SGLANG_NORMAL_PREFETCH_PREPARE " + json.dumps(
            dict(rank=self.rank,
                 layer=getattr(self, "diagnostic_layer", None),
                 phase="done",
                 prepared=prepared,
                 measured=eligible_count == self.world,
                 weight_bytes_copied=0,
                 host_elapsed_ms=self.normal_prefetch_prepare_ms,
                 scope="cold_data_plane_setup_not_steady_timing")),
              flush=True)
        return prepared

    def _publish_normal_route_map(self, update, *, defer=False):
        """Keep one logical map; upload only when a mapped consumer needs it."""
        self._normal_route_map_host = update.route_map
        self._normal_route_cache_valid = False
        if defer:
            self._normal_pending_route_map = update
            return
        route_map_host = torch.tensor(update.route_map, dtype=torch.int64, pin_memory=self.route_map.device.type != "cpu")
        self._normal_route_map_hosts.append(route_map_host)
        if len(self._normal_route_map_hosts) > 256:
            self._normal_route_map_hosts.pop(0)
        self.route_map.copy_(route_map_host, non_blocking=True)
        self._normal_pending_route_map = None
        counters = getattr(self, "normal_stage_counters", None)
        if counters is not None:
            counters["route_map_copy"] += 1

    def _ensure_normal_route_map(self):
        update = getattr(self, "_normal_pending_route_map", None)
        if update is None:
            return
        if (self.cache.generation != update.generation + 1 or self.cache.weight_version != update.weight_version):
            raise RuntimeError("deferred route map does not match committed placement")
        self._publish_normal_route_map(update)

    def _host_writer_vote(self, values):
        from . import host_min
        fields = torch.tensor(values, dtype=torch.int64, device="cpu")
        host_min.submit(fields, self.normal_host_writer_group).wait()
        return fields.tolist()

    def _apply_host_transaction(self, update, requested, weight_version, *, collect_migration_bytes):
        """Agree on the exact host transaction before touching an imported slot."""
        cache = self.cache
        layer = self.diagnostic_layer
        failure = None
        try:
            if (weight_version != 0 or self._normal_cross_server_active or self.dispatch_graph is not None or self.data_graph is not None
                    or self.migration_budget is not None or self.normal_prefetch_cache is not None or self.normal_admission is None):
                raise RuntimeError("host-priced writer no longer owns this eager immutable bank")
            if update is None:
                tx = None
                transfers = ()
            else:
                if update.generation != cache.generation or update.weight_version != weight_version:
                    raise ValueError("stale host replica transaction")
                transfers = validate_replica_write_plan(update.transfers, self.world, self.home, self.slots)
                # Each retained slot must already contain that immutable expert.
                # Validate the route actually published for every requested expert.
                writes = {(d, s): e for d, s, e in transfers}
                for d, row in enumerate(update.residents):
                    if len(row) != self.slots - self.home:
                        raise ValueError("bad physical replica bank")
                    for offset, ex in enumerate(row):
                        slot = self.home + offset
                        previous = cache.residents[d][offset] if cache.weight_version == weight_version else -1
                        if writes.get((d, slot), previous) != ex:
                            raise ValueError("unwritten host replica slot")
                    for j, ex in enumerate(requested[d]):
                        if ex < 0:
                            continue
                        target, slot = divmod(update.route_map[d * self.slots + self.home + j], self.slots)
                        if slot < self.home:
                            if ex != target * self.home + slot:
                                raise ValueError("wrong home fallback")
                        elif target != d or row[slot - self.home] != ex:
                            raise ValueError("host route and resident differ")
                tx = (update.generation, update.weight_version, update.residents, update.route_map, transfers)
            home_only = update is None or (self.normal_no_migration_fast_exit and self.normal_admission_report is not None
                                           and self.normal_admission_report.get("admitted_count", 0) == 0)
            if home_only and transfers:
                raise ValueError("home-only transaction has writers")
            wanted = normal_ipc_bindings(transfers, self.rank, self.home)
            ipc = self.weight_ipc
            can_write = (not transfers
                         or (ipc is not None and not ipc.closed and ipc.owners_by_expert and self.gpu_replica_cache is not None
                             and self.gpu_replica_cache.ipc is ipc
                             and all(set(experts) <= set(ipc.open_experts.get(owner, ())) for owner, experts in wanted.items())))
            same = (not home_only and not transfers and cache.weight_version == weight_version and cache.residents == update.residents
                    and getattr(self, "_normal_route_map_host", None) == update.route_map)
            raw = hashlib.sha256(repr((layer, weight_version, cache.generation, home_only, same, tx)).encode()).digest()
            words = [int.from_bytes(raw[i:i + 4], 'little') for i in range(0, 32, 4)]
        except Exception as exc:
            failure = exc
            words = [0] * 8
            can_write = False
        result = self._host_writer_vote([int(failure is None), int(can_write), *words, *[-x for x in words]])
        if not result[0] or result[2:10] != [-x for x in result[10:]]:
            self._normal_host_writer_failed = True
            raise RuntimeError("host replica transaction failed validation or differs across ranks") from failure
        # The cached planner layout is a proposal, not permission to read its
        # replica slots. Remember the agreed disposition for exact layout hits.
        self._normal_cached_host_home = home_only
        if home_only:
            self._normal_no_migration = True
            self._last_static_sync = self._active_execution_routes = None
            return 0
        self._normal_no_migration = False
        if same:
            return 0
        copied = 0
        if transfers:
            # A missing handle on one destination makes every rank re-open the same
            # collective. Retiring the optional IPC transport does not retire banks.
            self._normal_host_writer_failed = True
            if not result[1]:
                torch.musa.synchronize(self.device)
                dist.barrier(group=self.normal_host_writer_group)
                failure = None
                try:
                    if self.weight_ipc is not None and not self.retire_normal_data_plane():
                        raise RuntimeError("previous host writer/reader could not retire")
                    if self.weight_ipc is not None or self.gpu_replica_cache is not None:
                        raise RuntimeError("incomplete old IPC retirement")
                except Exception as exc:
                    failure = exc
                if not self._host_writer_vote([int(failure is None)])[0]:
                    raise RuntimeError("host IPC replacement failed") from failure
                self.normal_weight_ipc_sources = tuple(wanted)
                self.normal_weight_ipc_experts = wanted
                try:
                    self.normal_executor._init_replica_data_plane(layer)
                except Exception as exc:
                    failure = exc
                if not self._host_writer_vote([int(failure is None)])[0]:
                    raise RuntimeError("scoped IPC opening failed; writer is poisoned") from failure
                self.defer_weight_ipc = self.defer_gpu_replica_cache = False
            failure = None
            try:
                copied = self.gpu_replica_cache.apply_host_update(update)
                # Device-side error propagation before publishing a host authority.
                # No sync or handle allocation is issued on a resident-only update.
                self.gpu_replica_cache.ready.synchronize()
                self.gpu_replica_cache.wait_ready()
            except Exception as exc:
                failure = exc
            if not self._host_writer_vote([int(failure is None)])[0]:
                cache.invalidate()
                raise RuntimeError("incomplete expert copy; host replica writer is poisoned") from failure
        self._normal_host_writer_failed = True
        failure = None
        try:
            self._publish_normal_route_map(update)
            cache.commit(update)
        except Exception as exc:
            failure = exc
        if not self._host_writer_vote([int(failure is None)])[0]:
            cache.invalidate()
            raise RuntimeError("host replica map publication failed; writer is poisoned") from failure
        self._normal_host_writer_failed = False
        self._last_static_sync = self._active_execution_routes = None
        return copied if collect_migration_bytes else None

    def sync_weights(self, weight_version, replicas_host=None, migration_estimate=None, *, collect_migration_bytes=True):
        if getattr(self, "_normal_host_writer_failed", False):
            raise RuntimeError("failed host replica writer cannot re-enter")
        if os.environ.get("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC") == "1":
            self._cross_async_diagnostic("sync_weights_enter")
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None and binding.access.get("batch_certificate") is not None:
            raise RuntimeError("cannot update weights while batch certificate is active")
        """Update weights; unrequested GPU byte accounting returns None, not zero."""
        counters = getattr(self, "normal_stage_counters", None)
        # Only this synchronization's group vote may certify no new transfers.
        self._normal_cross_publish_needed = True
        prefetch_cache = getattr(self, "normal_prefetch_cache", None)
        # Dynamic Python planning also hands off host rows. Only an explicit
        # static plan key authorizes caching execution routes from self.routed.
        static_host_plan = (replicas_host is not None and getattr(self, "_active_static_plan_key", None) is not None)
        direct_cross_routes = (getattr(self, "_normal_cross_server_active", False) and getattr(self, "normal_executor", None) is not None
                               and self.ffn_mode == "fp8" and self.dispatch_graph is None and getattr(self, "data_graph", None) is None
                               and not static_host_plan and prefetch_cache is None and getattr(self, "gpu_replica_cache", None) is None
                               and getattr(self, "normal_prefetch_submit", None) is None)
        if not direct_cross_routes:
            self._ensure_normal_route_map()
        if getattr(self, "_normal_plan_cache_hit", False):
            self._normal_plan_cache_hit = False
            if counters is not None:
                counters["layout_cache_hit"] = counters.get("layout_cache_hit", 0) + 1
            if getattr(self, "_normal_cross_server_active", False):
                # Counts can stay identical while the previous publication
                # finishes. Reuse its placement, but refresh visibility and
                # routes for the current inputs rather than caching owner-only
                # choices forever. No planner or new weight copy is needed.
                self._reap_cross_server_publishes()
                if not self._route_resident_cross_layout(self._planner_topk()):
                    self._normal_cross_has_choices = False
                return None if not collect_migration_bytes else 0
            if (prefetch_cache is None or not getattr(prefetch_cache, "consumer_active", False)):
                return None if not collect_migration_bytes else 0
            # An identical placement can have newly completed physical slots.
            # It must still publish this consumer's freshly gathered readiness.
        if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
            print("SGLANG_CROSS_SERVER_SYNC_BEGIN " + __import__("json").dumps(
                dict(layer=getattr(self, "diagnostic_layer", None),
                     active=getattr(self, "_normal_cross_server_active", False),
                     prefetch=prefetch_cache is not None,
                     gpu_cache=getattr(self, "gpu_replica_cache", None) is not None,
                     deferred=getattr(self, "defer_gpu_replica_cache", False),
                     admission=self.normal_admission is not None)),
                  flush=True)
        if (prefetch_cache is not None and getattr(prefetch_cache, "consumer_active", False)
                and not getattr(self, "_normal_cross_server_active", False)):
            if (weight_version != 0 or replicas_host is not None or self.normal_placement is None or self.normal_admission is None
                    or self.dispatch_graph is not None or self.migration_budget is not None):
                raise ValueError("prefetch publication requires immutable current normal placement")
            prefetch_cache.publish_ready(self.replicas,
                                         self.normal_placement["slot_count"],
                                         self.counts,
                                         prefetch_cache.globally_ready,
                                         self.route_map,
                                         self.normal_admission,
                                         alignment=self.normal_alignment)
            self.cache.generation += 1
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None:
                counters["prefetch_publish"] = counters.get("prefetch_publish", 0) + 1
            # An unready or rejected slot stays at home for this consumer.
            # Falling through to a demand pull would publish routes before the
            # prefetch owner's nonblocking wait_ready() can certify the bytes.
            # The successful consumer epilogue records current history, so the
            # existing scheduler can fill a new hotspot in a later window.
            return None
        # The ordinary demand path creates its data plane only after a priced
        # admission. Empty prefetch preparation above never admits a copy.
        host_writer = getattr(self, "normal_host_writer_group", None) is not None
        if (not host_writer and getattr(self, "gpu_replica_cache", None) is not None
                and not getattr(self, "_normal_cross_server_active", False)):
            if (weight_version != 0 or replicas_host is not None or self.migration_budget is not None or self.dispatch_graph is not None):
                raise ValueError("GPU replica cache requires immutable eager normal placement")
            gpu_cache = self.gpu_replica_cache
            ipc = getattr(self, "weight_ipc", None)
            admitted_mask = (ipc.allowed_mask(self.replicas) if ipc is not None else None)
            if admitted_mask is not None:
                retained = getattr(self, "_normal_async_tensors", [])
                retained.append(admitted_mask)
                if len(retained) > 32:
                    retained.pop(0)
                self._normal_async_tensors = retained
            if self.normal_admission is not None:
                if self.normal_placement is None:
                    raise ValueError("GPU cost admission requires current normal placement")
                # The cache owns horizon amortization; preserve the raw price here.
                admission_costs = self.normal_admission
            elif os.environ.get("PROBEEP_ADMISSION_PRICING") == "0":
                # The one declared fallback: no price, importability decides.
                admission_costs = None
            else:
                # Fail at the call site, not inside the cache on every batch:
                # a cache with no price used to admit every importable slot and
                # the run then reported itself as priced.
                raise ValueError("GPU replica admission requires a cost model; set "
                                 "PROBEEP_ADMISSION_PRICING=0 to run the declared unpriced "
                                 "fallback deliberately")
            cache_changed = gpu_cache.admit_current(
                self.replicas,
                (self.normal_placement["slot_count"] if getattr(self, "normal_placement", None) is not None else None),
                self.counts,
                self.route_map,
                admission_costs,
                alignment=self.normal_alignment,
                allowed=admitted_mask,
            )
            self.cache.generation += 1
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None:
                counters["gpu_cache_update"] += 1
                if cache_changed is False:
                    counters["gpu_cache_noop"] = counters.get("gpu_cache_noop", 0) + 1
            if cache_changed is False:
                return None if not collect_migration_bytes else 0
            if not collect_migration_bytes:
                return None
            # Keep accounting on device; only diagnostics may materialize it on CPU.
            return (gpu_cache.changed[self.rank] >= 0).sum() * gpu_cache.bytes_per_expert
        if self.replica_policy == "owner_only":
            return 0
        if self.cache is None:
            return 0
        if static_host_plan:
            static_sync = (self._active_static_plan_key, replicas_host, weight_version)
            if static_sync == self._last_static_sync:
                self._active_execution_routes = self._static_execution_routes.get(self._active_static_plan_key)
                return 0
        # Cross-server placement is still a normal admission transaction.  The
        # old guard excluded active cross layers and fell through to
        # ``self.replicas`` (the owner-only table), so the planner could report
        # remote slots while ``cache.prepare`` saw an empty request and emitted
        # zero transfers.  Keep the GPU-cache fast path excluded below, but let
        # both links share the same requested/assigned/route-map transaction.
        if (self.normal_admission is not None
                and (not getattr(self, "_normal_cross_server_active", False) or self._cross_server_enabled_now())):
            # Cross-server Python planning owns the placement as host rows and
            # forwards those rows to this transaction.  They are the current
            # planner metadata, not a stale legacy override.  Keep rejecting
            # host rows on the ordinary local path, where the native planner
            # metadata must remain authoritative.
            if (self.normal_placement is None or (replicas_host is not None and not getattr(self, "_normal_cross_server_active", False))):
                raise ValueError("normal admission requires current native planner metadata")
            if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
                print("SGLANG_CROSS_SERVER_METADATA_BEGIN " + __import__("json").dumps(dict(layer=getattr(self, "diagnostic_layer", None))),
                      flush=True)
            cross_enabled = self._cross_server_enabled_now()
            grouped_admission = (getattr(self, "_normal_cross_server_active", False) and self._cross_server_plan_mode() == "python")
            need_demand = (cross_enabled or os.environ.get("PROBEEP_CROSS_SERVER_DERIVE_PLACEMENT", "0") == "1")
            plan_metadata = getattr(self, "_normal_plan_host_metadata", None)
            self._normal_plan_host_metadata = None
            if plan_metadata is not None:
                generation, placement, metadata = plan_metadata
                if (generation != self.dynamic_plan_calls or placement is not self.normal_placement):
                    raise RuntimeError("planner metadata snapshot generation or placement differs")
            else:
                metadata = read_planner_metadata(self.normal_placement,
                                                 self.counts,
                                                 self.home,
                                                 include_expert_counts=True,
                                                 include_demand=need_demand,
                                                 counts_host=getattr(self, "_normal_counts_host", None))
            requested, assigned, _, expert_counts = metadata[:4]
            demand = metadata[4] if need_demand else None
            requested = self._derive_cross_server_requests(requested, demand)
            # Every placed row must reach the admission, otherwise the publisher
            # never learns which experts to move: dropping unready rows here was
            # a chicken-and-egg dead end (r82 moved zero bytes forever).  The
            # readiness is enforced one step later, on the route map.
            if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
                print("SGLANG_CROSS_SERVER_METADATA_READY " + __import__("json").dumps(
                    dict(layer=getattr(self, "diagnostic_layer", None), assigned=sum(assigned[0]) if assigned else 0)),
                      flush=True)
            # A cross row placed by python has no route count yet: the kernel's
            # slot counts only describe its own assignment, so every cross slot
            # priced as "0 tokens" and the admission never moved a byte (r82/r83
            # published nothing).  The demand is exactly the number of tokens this
            # destination routed to that expert, which is in the all-gathered
            # counts already.
            if cross_enabled and requested and not grouped_admission:
                if not assigned or len(assigned) < len(requested):
                    # `plan_counts` returns no per-slot counts for the rows python
                    # added, and an empty table made every cross row invisible to
                    # the pricing (r84 still published nothing).
                    assigned = [[0] * int(self.slots) for _ in requested]
                assigned = [list(row) + [0] * (int(self.slots) - len(row)) if len(row) < int(self.slots) else list(row) for row in assigned]
                ranks_per_server_demand = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
                home_demand = int(self.home)
                filled = 0
                for destination, row in enumerate(requested):
                    for index, expert in enumerate(row):
                        if expert is None or int(expert) < 0:
                            continue
                        expert = int(expert)
                        if (expert // home_demand) // ranks_per_server_demand == \
                                int(destination) // ranks_per_server_demand:
                            continue
                        slot = home_demand + index
                        if slot >= len(assigned[destination]):
                            continue
                        if assigned[destination][slot]:
                            continue
                        count = getattr(self, "_cross_derived_demand", {}).get((int(destination), int(expert)))
                        if count is None:
                            count = demand[destination][expert] if (destination < len(demand) and expert < len(demand[destination])) else 0
                        if count > 0:
                            assigned[destination][slot] = int(count)
                            filled += 1
                if filled and getattr(self, "normal_cross_server_trace", False):
                    print("SGLANG_CROSS_SERVER_DEMAND " +
                          __import__("json").dumps(dict(rank=self.rank, layer=getattr(self, "diagnostic_layer", None), filled=filled)),
                          flush=True)
            self.replica_gpu_to_host_reads += 1
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None:
                counters["replica_metadata_read"] += 1
            resident_fn = None
            if self._cross_server_enabled_now():
                ranks_per_server_ready = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))

                def resident_fn(destination, slot, expert):
                    owner_server = (int(expert) // int(self.home)) // ranks_per_server_ready
                    destination_server = int(destination) // ranks_per_server_ready
                    if (owner_server == destination_server and not getattr(self, "_normal_cross_server_active", False)):
                        return True
                    # The cache's resident table is logical state; only the
                    # ready-slot set proves that the remote bytes landed.
                    return self._cross_slot_ready(int(destination), int(slot), expert=int(expert), weight_version=weight_version)

            group_context = None
            if grouped_admission:
                count_owner = getattr(self, "cross_readiness_metadata", None)
                count_epoch = getattr(self, "_normal_counts_host_epoch", None)
                source_rows = (count_owner.source_rows_for_step(self.counts, epoch=count_epoch)
                               if count_owner is not None and count_epoch is not None else None)
                ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
                posted = self._cross_publish_bookkeeping(weight_version=weight_version)
                posted_cross = sum(
                    int(destination) // ranks_per_server != (int(expert) // self.home) // ranks_per_server
                    for (destination, _slot), (expert, _version) in posted.items())
                cap = self._cross_server_pair_cap()
                group_context = dict(roundtrip_row_bytes=(3 * getattr(self, "hidden", 0) if self.ffn_mode == "fp8" else 0),
                                     weight_payload_bytes=self._normal_bank_bytes(),
                                     source_counts=demand,
                                     source_rows=None if source_rows is None else source_rows.tolist(),
                                     topk=int(self.topk),
                                     max_choices=1 + max(1, self.world - ranks_per_server),
                                     max_cross_transfers=(None if cap == 0 else max(0, cap - posted_cross)))

            update, self.normal_admission_report = admit_normal_replicas(
                self.cache,
                requested,
                assigned,
                expert_counts,
                weight_version,
                self._normal_admission_costs(),
                alignment=self.normal_alignment,
                fast_empty=getattr(self, "normal_no_migration_fast_exit", False),
                resident_fn=resident_fn,
                cross_only=False,
                native_search=getattr(self, "normal_admission_search", None),
                online_local=(self.world == 8 and not getattr(self, "normal_cross_server_enabled", False) and group_context is None
                              and int(os.environ.get("DEEPEP_RANKS_PER_SERVER", "8")) >= self.world),
                group_context=group_context,
                group_search=getattr(self, "normal_group_admission_search", None))
            # A replica whose bytes have not landed must not be routed to: the
            # route map is what the executor follows, so rewrite every unready
            # cross slot to its owner here.  The owner slot is always present and
            # always current, which is what makes this fallback non-blocking
            # instead of a wait.  The row still goes to the admission, so the
            # publisher still knows which experts to send.
            if (update is not None and update.route_map and getattr(self, "normal_cross_server_enabled", False)):
                ranks_per_server_cross = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
                update, rewrites = self.cache.resolve_ready_routes(
                    update, requested, ranks_per_server_cross, lambda destination, slot: self._cross_slot_ready(
                        destination, slot, expert=update.residents[destination][slot - self.home], weight_version=weight_version))
                if (rewrites) and (getattr(self, 'normal_cross_server_trace', False)):
                    print("SGLANG_CROSS_SERVER_PENDING " + __import__("json").dumps(
                        dict(rank=self.rank,
                             layer=getattr(self, "diagnostic_layer", None),
                             owner_fallback=rewrites,
                             ready=len(getattr(self, "_cross_ready_slots", ())))),
                          flush=True)
            # What the admission itself priced this batch, not what the gate
            # hoped for.  The tighten-only feedback loop was being fed the gate's
            # own optimistic estimate, so a bucket whose admissions never paid
            # could never be tightened: at bs1 skew100 the gate priced 7.11 ms
            # against a 2.16 ms fixed cost on every batch while the planner
            # returned predicted_net_gain_ms 0.0 and moved nothing, and the loop
            # that exists to notice exactly that had no way to see it.
            try:
                report_now = self.normal_admission_report or {}
                self.normal_gate_last_predicted_net_ms = float(report_now.get("predicted_net_gain_ms") or 0.0)
                self.normal_gate_last_admitted_count = int(report_now.get("admitted_count") or 0)
            except (TypeError, ValueError):
                self.normal_gate_last_predicted_net_ms = None
                self.normal_gate_last_admitted_count = None
            if (update is not None and update.transfers and not getattr(self, "defer_weight_ipc", False)
                    and getattr(self, "weight_ipc", None) is None and not getattr(self, "gpu_replica_cache", None)
                    and not getattr(self, "normal_cross_server_enabled", False)
                    and not getattr(self, "_normal_missing_plane_reported", False)):
                # Admission can decide to move weights while no data plane
                # exists to move them.  Committing only the residency table
                # then makes the route map point at a bank nothing ever filled,
                # so say it once, loudly, instead of silently reading garbage.
                self._normal_missing_plane_reported = True
                print("SGLANG_NORMAL_MISSING_PLANE " + __import__("json").dumps(
                    dict(layer=getattr(self, "diagnostic_layer", None), rank=self.rank, transfers=len(update.transfers))),
                      flush=True)
            if os.environ.get("PROBEEP_PLAN_TRACE", "0") == "1" and self.rank == 0:
                # The plan places replicas; whether any of them is *admitted*
                # is what decides if a single byte moves, and the two numbers
                # were indistinguishable in the logs.
                report_trace = self.normal_admission_report or {}
                print("SGLANG_NORMAL_ADMIT " + __import__("json").dumps(
                    dict(layer=getattr(self, "diagnostic_layer", None),
                         transfers=(len(update.transfers) if update is not None else -1),
                         admitted=report_trace.get("admitted_count"),
                         net_ms=report_trace.get("predicted_net_gain_ms"))),
                      flush=True)
            if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
                report = self.normal_admission_report or {}
                print("SGLANG_CROSS_SERVER_ADMISSION_READY " + __import__("json").dumps(
                    dict(layer=getattr(self, "diagnostic_layer", None),
                         transfers=(len(update.transfers) if update is not None else -1),
                         candidates=report.get("candidate_count"),
                         locality_exchange=report.get("locality_exchange"),
                         normal_placement=self.normal_placement is not None,
                         native_plan_metadata=("current_cached_generation_and_placement"
                                               if plan_metadata is not None else "read_planner_metadata"),
                         admitted=report.get("admitted_count"),
                         predicted_net_gain_ms=report.get("predicted_net_gain_ms"),
                         pruned_by_compute_bound=report.get("pruned_by_compute_bound"),
                         horizon=report.get("horizon"),
                         transfer_ms=report.get("transfer_ms"),
                         min_gain_ms=report.get("min_gain_ms"),
                         control_ms=report.get("control_ms"),
                         pricing_scope="qualified_control_window_and_completed_copy_frames")),
                      flush=True)
        else:
            if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
                print("SGLANG_CROSS_SERVER_CACHE_PREPARE_BEGIN " +
                      __import__("json").dumps(dict(layer=getattr(self, "diagnostic_layer", None), has_host=replicas_host is not None)),
                      flush=True)
            requested = self.replicas.cpu().tolist() if replicas_host is None else replicas_host
            if replicas_host is None:
                self.replica_gpu_to_host_reads += 1
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["replica_metadata_read"] += 1
            update = self.cache.prepare(requested, weight_version)
            if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
                print("SGLANG_CROSS_SERVER_CACHE_PREPARE_READY " +
                      __import__("json").dumps(dict(layer=getattr(self, "diagnostic_layer", None), transfers=len(update.transfers))),
                      flush=True)
        counters = getattr(self, "normal_stage_counters", None)
        # 0: no admission; 1: resident admission; 2: new bytes required.
        # One group vote certifies both routing activity and bulk publication.
        if host_writer:
            return self._apply_host_transaction(update, requested, weight_version, collect_migration_bytes=collect_migration_bytes)
        publish_state = (0 if update is None else 2 if update.transfers else 1)
        if (getattr(self, "_normal_cross_server_active", False) and dist.is_available() and dist.is_initialized()
                and getattr(self, "metadata", None) is not None):
            # Resident histories differ across ranks. A local empty admission
            # cannot skip the publish collective required by another rank.
            control = getattr(self, "reuse_metadata", None)
            vote = self._normal_plan_cache_vote
            vote.fill_(publish_state)
            dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=control if control is not None else self.metadata)
            publish_state = int(vote.item())
            if counters is not None:
                counters["publish_consensus"] = counters.get("publish_consensus", 0) + 1
        publish_needed = publish_state > 0
        self._normal_cross_publish_needed = publish_state == 2
        if update is None:
            # This rank keeps owner routes, but must join peers with admissions.
            # Only a group-wide empty decision can retire the publish protocol.
            if getattr(self, "_normal_cross_server_active", False):
                self._normal_cross_server_active = publish_needed
                self._normal_cross_server_active_slots = 0
                self._normal_cross_has_choices = False
                self._normal_cross_admitted = set()
                self._normal_cross_plan_split = dict(intra=0, cross=0)
                if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
                    report = self.normal_admission_report or {}
                    print("SGLANG_CROSS_SERVER_NO_ADMISSION " + __import__("json").dumps(
                        dict(layer=getattr(self, "diagnostic_layer", None),
                             candidates=report.get("candidate_count"),
                             admitted=report.get("admitted_count"),
                             predicted_net_gain_ms=report.get("predicted_net_gain_ms"),
                             publish_needed=publish_needed,
                             reason="admission_floor_or_compute_bound")),
                          flush=True)
            self._join_cross_server_publish()
            self._normal_no_migration = True
            if counters is not None:
                counters["no_migration_fast_exit"] += 1
            self._last_static_sync = None
            self._active_execution_routes = None
            return 0
        if (getattr(self, "normal_no_migration_fast_exit", False) and not getattr(self, "_normal_cross_server_active", False)
                and not update.transfers and update.weight_version == self.cache.weight_version and update.residents == self.cache.residents
                and update.route_map == getattr(self, "_normal_route_map_host", None)):
            # The logical replica layout and its physical slots are unchanged
            # for this runtime.  ``route_map`` is a pure function of those
            # residents and the requested placement, so the map already
            # published by the previous forward remains valid for every new
            # token batch.  Keep the cache generation stable and avoid the
            # host route-map copy plus commit on every MoE layer.
            self._normal_no_migration = False
            if counters is not None:
                counters["no_migration_fast_exit"] += 1
            self._join_cross_server_publish()
            self._last_static_sync = None
            self._active_execution_routes = None
            return 0
        # A planner may reject every replica while still returning an
        # unchanged cache transaction.  When no logical replica was
        # requested, the immutable home layout is already the complete route
        # map; publishing the same map and committing a new generation only
        # adds host work.  Keep this fast exit independent of the optional
        # admission profile so the ordinary layout gate gets the same
        # no-migration behavior.
        if (getattr(self, "normal_no_migration_fast_exit", False) and not getattr(self, "_normal_cross_server_active", False)
                and not update.transfers and all(expert < 0 for row in requested for expert in row)):
            self._normal_no_migration = True
            if counters is not None:
                counters["no_migration_fast_exit"] += 1
            self._last_static_sync = None
            self._active_execution_routes = None
            return 0
        if counters is not None:
            counters["cache_prepare"] += 1
        # The admission pass has already priced this layout. If it admitted
        # no warm or cold replica, every route resolves to immutable home
        # weights. Native DeepEP does not consume route_map in this case, so
        # skip the host route-map publication and cache transaction.
        if (self.normal_admission is not None and getattr(self, "normal_no_migration_fast_exit", False) and self.dispatch_graph is None
                and replicas_host is None and self.normal_admission_report is not None
                and self.normal_admission_report.get("admitted_count", 0) == 0):
            self._join_cross_server_publish(replace(update, transfers=()))
            self._normal_no_migration = True
            if counters is not None:
                counters["no_migration_fast_exit"] += 1
            self._last_static_sync = None
            self._active_execution_routes = None
            return 0
        if self.migration_budget is not None and update.transfers:
            transfer_bytes = len(update.transfers) * 3 * self.hidden * self.intermediate * 2
            permitted = self.migration_budget.permits(transfer_bytes, weight_version, migration_estimate)
            # A local veto must suppress the same sparse P2P schedule everywhere.
            vote = torch.tensor(int(permitted), dtype=torch.int32, device=self.device)
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None:
                counters["migration_all_reduce"] += 1
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.metadata)
            if vote.item():
                self.migrations_accepted += 1
            else:
                self.migrations_rejected += 1
                update = self.cache.prepare_resident(requested, weight_version)
                counters = getattr(self, "normal_stage_counters", None)
                if counters is not None:
                    counters["cache_prepare"] += 1
        # A veto or an unchanged placement must never enter the IPC/P2P path.
        # It still publishes the route map and commits the cache state, which
        # are required by the next normal dispatch.
        if not update.transfers and self.dispatch_graph is None:
            self._join_cross_server_publish(update)
            self._publish_normal_route_map(update, defer=direct_cross_routes)
            self.cache.commit(update)
            if direct_cross_routes:
                self._route_resident_cross_layout(self.selected, committed_update=update)
            if counters is not None:
                counters["cache_commit"] += 1
            if static_host_plan:
                self._last_static_sync = (self._active_static_plan_key, replicas_host, weight_version)
                self._active_execution_routes = self.route_map[self.routed].clone()
                self._static_execution_routes[self._active_static_plan_key] = self._active_execution_routes
            else:
                self._last_static_sync = None
                self._active_execution_routes = None
            return 0
        # The layout gate and planner have now produced a concrete transfer
        # schedule.  Only this branch is allowed to pay MUSA IPC export and
        # GPU replica-cache construction.  Balanced/no-transfer batches return
        # above without touching the data plane at all.
        lazy_gpu_cache = None
        if update.transfers and getattr(self, "defer_weight_ipc", False):
            executor = getattr(self, "normal_executor", None)
            if executor is None or not hasattr(executor, "_init_replica_data_plane"):
                raise RuntimeError("deferred normal data plane is unavailable")
            bindings = normal_ipc_bindings(update.transfers, self.rank, self.home)
            self.normal_weight_ipc_sources = tuple(bindings)
            self.normal_weight_ipc_experts = bindings
            executor._init_replica_data_plane(getattr(self, "diagnostic_layer", "unknown"))
            lazy_gpu_cache = getattr(executor, "gpu_replica_cache", None)
            if os.environ.get("PROBEEP_PLAN_TRACE", "0") == "1" and self.rank == 0:
                # The lazy branch is the only place IPC export and the GPU cache
                # are paid for; if it never runs, no byte ever moves.
                print("SGLANG_NORMAL_LAZY_PLANE " + json.dumps(
                    dict(layer=getattr(self, "diagnostic_layer", None),
                         transfers=len(update.transfers),
                         cache=bool(lazy_gpu_cache),
                         weight_ipc=bool(getattr(self, "weight_ipc", None)))),
                      flush=True)
            self.defer_weight_ipc = False
            self.defer_gpu_replica_cache = False
        if lazy_gpu_cache is not None:
            admitted_mask = self.weight_ipc.allowed_mask(self.replicas)
            route_map_device = torch.tensor(update.route_map, dtype=torch.int64, device=self.device).reshape(-1)
            retained = getattr(self, "_normal_async_tensors", [])
            retained.extend((admitted_mask, route_map_device))
            if len(retained) > 32:
                del retained[:-32]
            self._normal_async_tensors = retained
            cache_changed = lazy_gpu_cache.admit_current(
                self.replicas.to(dtype=torch.int32),
                self.normal_placement["slot_count"],
                self.counts,
                route_map_device,
                self.normal_admission,
                alignment=self.normal_alignment,
                allowed=admitted_mask,
            )
            if cache_changed is not False:
                lazy_gpu_cache.wait_ready()
            copied = sum(3 * self.hidden * self.intermediate * 2 for destination, _, _ in update.transfers if destination == self.rank)
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None:
                counters["gpu_cache_update"] += 1
                if cache_changed is False:
                    counters["gpu_cache_noop"] = counters.get("gpu_cache_noop", 0) + 1
        if self.dispatch_graph is not None:
            self.pending_update = update
            copied = sum(3 * self.hidden * self.intermediate * 2 for destination, _, _ in update.transfers if destination == self.rank)
        elif lazy_gpu_cache is None:
            async_normal_transfer = (getattr(self, "normal_async_weight_transfer_enabled", False) and not self.uses_cross_server_now()
                                     and getattr(self, "normal_executor", None) is not None)
            async_cross_transfer = (self.uses_cross_server_now() and os.environ.get("PROBEEP_CROSS_SERVER_ASYNC", "0") == "1")
            if async_cross_transfer:
                # The cross publish is a collective and a P2P operation. Running
                # it here put it immediately before dispatch_b and made MCCL and
                # DeepEP contend in the same critical path on MUSA, ending in a
                # 300 s dispatch timeout. Register the frame now; the executor
                # posts it only after this layer's FFN consumer has retired.
                copied = self._join_cross_server_publish(update)
            elif async_normal_transfer:
                if self.normal_weight_stream is None:
                    # Give intra-node weight copies the same auxiliary-stream
                    # priority used by TensorRT-LLM/DeepEP EPLB. Keep a narrow
                    # API fallback for older torch_musa wheels only.
                    try:
                        self.normal_weight_stream = torch.musa.Stream(priority=-1)
                    except TypeError:
                        self.normal_weight_stream = torch.musa.Stream()
                self.normal_weight_stream.wait_stream(self.stream)
                with torch.musa.stream(self.normal_weight_stream):
                    self.pending_requests = []
                    copied = self.transfer_weights(update, defer_wait=True)
                    self.normal_weight_pending_requests = list(self.pending_requests)
                    self.pending_requests = []
                self.normal_weight_pending_update = update
            else:
                copied = self.transfer_weights(update)
        self._publish_normal_route_map(update, defer=direct_cross_routes)
        counters = getattr(self, "normal_stage_counters", None)
        if getattr(self, "normal_weight_pending_update", None) is None:
            self.cache.commit(update)
            if direct_cross_routes:
                self._route_resident_cross_layout(self.selected, committed_update=update)
        if counters is not None:
            counters["cache_commit"] += 1
        if static_host_plan:
            self._last_static_sync = (self._active_static_plan_key, replicas_host, weight_version)
            self._active_execution_routes = self.route_map[self.routed].clone()
            self._static_execution_routes[self._active_static_plan_key] = self._active_execution_routes
        else:
            self._last_static_sync = None
            self._active_execution_routes = None
        return copied

    def wait_normal_weights(self):
        """Wait for a normal-path migration only before FFN first use."""
        update = self.normal_weight_pending_update
        if update is None:
            return False
        try:
            for request in self.normal_weight_pending_requests:
                request.wait()
            self.stream.wait_stream(self.normal_weight_stream)
            self._normal_event_mark("p2p_done", self.normal_weight_stream)
            self.cache.commit(update)
            return True
        except RuntimeError:
            self.cache.invalidate()
            raise
        finally:
            self.normal_weight_pending_update = None
            self.normal_weight_pending_requests = []

    def post_normal_cross_migration(self):
        """Post a deferred cross publish after the current FFN consumer.

        The copy then overlaps the rest of the model frame and, for a stable
        hotspot, later requests. A replica is still invisible to the route map
        until both its MCCL Work and migration-stream event complete.
        """
        if os.environ.get("PROBEEP_CROSS_SERVER_ASYNC", "0") != "1":
            return 0
        if not self.uses_cross_server_now():
            return 0
        if not getattr(self, "_normal_cross_deferred_registered", False):
            return 0
        update = getattr(self, "_normal_cross_deferred_update", None)
        self._normal_cross_deferred_registered = False
        self._normal_cross_deferred_update = None
        self._normal_cross_deferred_posts += 1
        return self._join_cross_server_publish(update, defer_async=False)

    def release_normal_data_plane(self):
        """Release per-layer IPC handles after resident weights are committed.

        Each layer owns distinct immutable weights, so its IPC imports are no
        longer needed after the copy completes.  Keeping them alive leaks
        roughly 7 peer exports per layer and eventually produces delayed MUSA
        illegal-memory-access failures.  The CPU replica cache and the resident
        GPU weight bank survive this release; a later layout change recreates
        the IPC data plane on demand.
        """
        ipc = getattr(self, "weight_ipc", None)
        if ipc is None:
            return False
        if not ipc.closed:
            ipc.close()
        self.weight_ipc = None
        if hasattr(self, "normal_weight_ipc_sources"):
            self.normal_weight_ipc_sources = ()
        if hasattr(self, "normal_weight_ipc_experts"):
            self.normal_weight_ipc_experts = {}
        self.gpu_replica_cache = None
        if hasattr(self, "normal_prefetch_cache"):
            self.normal_prefetch_cache = None
        if getattr(self, "gpu_replica_cache", None) is not None:
            self.gpu_replica_cache = None
        self.defer_weight_ipc = True
        self.defer_gpu_replica_cache = True
        self._normal_prefetch_prepared = False
        # MUSA keeps IPC tensors and allocator segments alive through Python
        # references.  Drop them before reclaiming so a later layer does not
        # exhaust device memory after dozens of independent MoE layers.
        import gc
        gc.collect()
        torch.musa.empty_cache()
        return True

    def retire_normal_data_plane(self):
        """Drop completed imports without synchronizing the whole device."""
        if getattr(self, "_cross_pending_batches", None):
            return False
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None and not binding.consumer_complete(self):
            return False
        cache = getattr(self, "gpu_replica_cache", None)
        if cache is not None:
            if getattr(cache, "consumer_active", False):
                return False
            if getattr(cache, "consumer_done_pending", False):
                consumer_done = getattr(cache, "consumer_done", None)
                if consumer_done is None or not consumer_done.query():
                    return False
                cache.consumer_done_pending = False
            ready = getattr(cache, "ready", None)
            if (getattr(cache, "pull_submitted", False) and (ready is None or not ready.query())):
                return False
        ipc = getattr(self, "weight_ipc", None)
        if ipc is None:
            return False
        if not ipc.closed:
            # The cache completion event covers every imported tensor used by
            # this layer. Producer weights remain alive with the layer
            # Parameter, so local imports can retire without a device sync or
            # cross-rank barrier.
            if os.environ.get("PROBEEP_NORMAL_RELEASE_FULL_SYNC") == "1":
                ipc.close()
            else:
                ipc.close(synchronize=False, collective=False)
        self.weight_ipc = None
        if hasattr(self, "normal_weight_ipc_sources"):
            self.normal_weight_ipc_sources = ()
        if hasattr(self, "normal_weight_ipc_experts"):
            self.normal_weight_ipc_experts = {}
        self.gpu_replica_cache = None
        if hasattr(self, "normal_prefetch_cache"):
            self.normal_prefetch_cache = None
        self.defer_weight_ipc = True
        self.defer_gpu_replica_cache = True
        self._normal_prefetch_prepared = False
        return True

    def transfer_weights(self, update, *, defer_wait=False):
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None:
            binding.before_write(self)
        if self.uses_cross_server_now():
            validate_cross_replica_writer(getattr(self, "weight_ipc", None), getattr(self, "gpu_replica_cache", None),
                                          getattr(self, "normal_prefetch_cache", None))
        if update.transfers and getattr(self, "normal_event_timeline_enabled", False):
            getattr(self, "_normal_event_mark", lambda *_: None)("p2p_start", torch.musa.current_stream(self.device))
        # MCCL matches batched P2P requests by ordinal on the validated MUSA
        # stack.  Keep the sparse schedule deterministic across ranks before
        # either the BF16 or FP8 path consumes it.
        original_transfers = tuple(update.transfers)
        if getattr(self, "normal_executor", None) is not None:
            original_transfers = validate_replica_write_plan(original_transfers, self.world, self.home, self.slots)
        transfers = tuple(sorted(original_transfers, key=lambda item: (item[0], item[2], item[1])))
        if self.home_fp8_weights is None:
            if defer_wait:
                self.pending_requests = []
            copied = 0
            for batch in replica_transfer_rounds(transfers, self.home):
                batch_update = replace(update, transfers=tuple(batch))
                copied += self.transfer_weight_batch(batch_update, defer_wait=defer_wait)
            # Work.wait() only waits for the host-side request on this MUSA
            # stack.  One fence after the complete sparse schedule is enough
            # for the eager BF16 path and avoids serializing every round.
            if (not defer_wait and any(destination == self.rank for destination, _, _ in transfers)):
                torch.musa.synchronize(self.device)
            if (update.transfers and not defer_wait and getattr(self, "normal_event_timeline_enabled", False)):
                getattr(self, "_normal_event_mark", lambda *_: None)("p2p_done", torch.musa.current_stream(self.device))
            return copied
        if defer_wait and getattr(self, "packed_replica_transfer", False):
            raise ValueError("packed FP8 transfer requires eager completion")
        copied = 0
        _trace_memory(self.device, "local_ipc_begin", transfers=len(original_transfers))
        if self.weight_ipc is not None:
            if (getattr(self, "normal_cross_server_trace", False) and self.rank == 0):
                print("SGLANG_CROSS_SERVER_LOCAL_IPC_BEGIN " +
                      __import__("json").dumps(dict(layer=getattr(self, "diagnostic_layer", None), transfers=len(original_transfers))),
                      flush=True)
            if update.weight_version != 0:
                raise ValueError("weight IPC requires immutable version-zero home weights")
            try:
                # The IPC copier owns its local ordering; preserve the
                # planner order there.  Only the subsequent MCCL P2P rounds
                # need the deterministic ordinal ordering above.
                copied = self.weight_ipc.copy_local(original_transfers)
            except RuntimeError:
                self.cache.invalidate()
                raise
            ranks_per_server = self.weight_ipc.ranks_per_server
            transfers = tuple(t for t in original_transfers if t[0] // ranks_per_server != t[2] // self.home // ranks_per_server)
            transfers = tuple(sorted(transfers, key=lambda item: (item[0], item[2], item[1])))
        if transfers and getattr(self, "normal_cross_server_trace", False) and self.rank == 0:
            print("SGLANG_CROSS_SERVER_TRANSFER " + __import__("json").dumps(
                dict(layer=getattr(self, "diagnostic_layer", None),
                     transfers=len(transfers),
                     rounds=len(replica_transfer_rounds(transfers, self.home)))),
                  flush=True)
        # The gate must be identical on every rank: `replica_fp8_weights` is
        # allocated per rank, so including it let one rank skip the layer while
        # its peers blocked in the mirrored batch until the dispatch watchdog
        # fired (addendum 125).
        if must_publish_cross_server(self.uses_cross_server_now(), self.home_fp8_weights is not None):
            copied += self._broadcast_cross_server_weights(update, transfers)
            if (update.transfers and getattr(self, "normal_event_timeline_enabled", False)):
                getattr(self, "_normal_event_mark", lambda *_: None)("p2p_done", torch.musa.current_stream(self.device))
            return copied
        # Multi-peer grouped P2P corrupts payloads on the validated MUSA stack.
        # Disjoint rank pairs retain parallelism without changing placement.
        if defer_wait:
            self.pending_requests = []
        for batch in replica_transfer_rounds(transfers, self.home):
            batch_update = replace(update, transfers=tuple(batch))
            if defer_wait:
                copied += self.transfer_weight_batch(batch_update, defer_wait=True)
            else:
                copied += self.transfer_weight_batch(batch_update)
        if (update.transfers and not defer_wait and getattr(self, "normal_event_timeline_enabled", False)):
            getattr(self, "_normal_event_mark", lambda *_: None)("p2p_done", torch.musa.current_stream(self.device))
        return copied

    def _join_cross_server_publish(self, update=None, *, defer_async=True):
        """Join the uniform publish, contributing this rank's admitted plan."""
        # A late IPC/prefetch layer must retire the previous cross publish
        # before constructing its same-node data plane or replacing its route
        # map. Returning here left the layer-local publish pending and surfaced
        # later as an asynchronous MUSA fault on the next layer.
        # A cross-capable runtime can still have a zero-admission layer. In that
        # case the placement is only virtual and the owner route is authoritative;
        # entering the mirrored publish with an empty update pays the collective
        # control cost and can strand peers in a rank-local watchdog. The
        # admission decision is made from the global counts, so this branch is
        # collective-uniform for the current layer.
        if not getattr(self, "_normal_cross_server_active", False):
            return self._reap_cross_server_publishes()
        if not self.uses_cross_server_now():
            return self._reap_cross_server_publishes()
        if not getattr(self, "_normal_cross_publish_needed", True):
            # Resident routing stays active. Only a group-certified empty
            # transfer schedule may omit bulk union; old writers still retire.
            return self._reap_cross_server_publishes()
        if (defer_async and os.environ.get("PROBEEP_CROSS_SERVER_ASYNC", "0") == "1"):
            self._normal_cross_deferred_update = update
            self._normal_cross_deferred_registered = True
            return 0
        # Same uniform gate as the transfer path: including the per-rank replica
        # bank made one rank skip a layer the others had already entered.
        if not must_publish_cross_server(True, self.home_fp8_weights is not None):
            return 0
        transfers = () if update is None else update.transfers
        return self._broadcast_cross_server_weights(update, transfers)

    def _broadcast_cross_server_weights(self, update, transfers):
        """Publish each selected expert once through the existing EP group."""
        # All ranks must enter this collective; a single rank that skips it
        # stalls the EP group until the scheduler watchdog fires (exit -3).  The
        # trace is per rank and brackets entry and exit, so the log names the
        # rank that never arrived instead of leaving only a watchdog timeout.
        ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
        transfer_destinations = sorted({int(item[0]) for item in transfers})
        transfer_owners = sorted({int(item[2]) // int(self.home) for item in transfers})
        transfer_cross_edges = sum(
            (int(item[2]) // int(self.home)) // ranks_per_server != int(item[0]) // ranks_per_server for item in transfers)
        if getattr(self, "normal_cross_server_trace", False):
            print("SGLANG_CROSS_SERVER_PUBLISH_BEGIN " + __import__("json").dumps(
                dict(rank=self.rank,
                     layer=getattr(self, "diagnostic_layer", None),
                     local_transfers=len(transfers),
                     active=True,
                     destinations=transfer_destinations,
                     owners=transfer_owners,
                     cross_edges=transfer_cross_edges)),
                  flush=True)
        # Derived locally on purpose: `update.transfers` is the global admitted
        # list, so the union does not need a collective.  An empty round then
        # enters no collective, which is what stops a rank that skips the layer
        # from deadlocking the ranks that do not (addendum 111).
        experts = publish_expert_set(transfers)
        self._cross_publish_weight_version = getattr(update, "weight_version", getattr(getattr(self, "cache", None), "weight_version",
                                                                                       None))
        copied = 0
        _trace_memory(self.device, "publish_begin", experts=len(experts))
        self._cross_publish_batch_ops = 0
        # Entry must not depend on this rank's own transfer count: the publish
        # path starts with an all_gather of the endpoints, so a rank that skips
        # because its `transfers` happened to be empty leaves its peers waiting
        # in that collective (r80 hung in startup warmup exactly this way).
        if not getattr(self, "_cross_server_publish_disabled", False):
            copied = self._publish_cross_server_pairs(transfers)
        if getattr(self, "normal_cross_server_trace", False):
            print("SGLANG_CROSS_SERVER_PUBLISH_END " + __import__("json").dumps(
                dict(rank=self.rank,
                     layer=getattr(self, "diagnostic_layer", None),
                     experts=len(experts),
                     copied=copied,
                     batch_ops=getattr(self, "_cross_publish_batch_ops", 0),
                     transfers=len(transfers),
                     destinations=transfer_destinations,
                     owners=transfer_owners,
                     cross_edges=transfer_cross_edges)),
                  flush=True)
        return copied

    def _cross_publish_bookkeeping(self, *, weight_version=None):
        """Lazily create the per-version publish sets and return the posted one.

        One owner for the lazy init and the weight-version reset, so a path that
        skips the union gather cannot leave a stale set behind and silently
        suppress every later publish.
        """
        if not hasattr(self, "_cross_ready_slots"):
            self._cross_ready_slots = set()
            self._cross_posted_pairs = {}
            self._cross_published_total = 0
            self._cross_ready_version = None
            self._cross_pending_batches = []
            self._cross_reaped_bytes = 0
            if self.metadata is not None:
                # Completion belongs to the layer whose banks the writer owns.
                # Group peers discover that owner without sharing a mutable queue.
                pending_key = (self.rank, self.world)
                self._cross_publish_runtimes.setdefault(pending_key, weakref.WeakSet()).add(self)
        # A synchronous publish runs before cache.commit(update). Bind its
        # records to the transaction version so commit keeps the landed copy.
        version = (getattr(getattr(self, "cache", None), "weight_version", None) if weight_version is None else weight_version)
        if self._cross_ready_version != version:
            if not self._drain_cross_server_publishes():
                raise RuntimeError("cross publication version change requires completed writer drain")
            # Both sets are per weight version, because a replica slot holds this
            # layer's expert: the ready set decides routing, and the posted set
            # stops the layer from sending the same pair twice.  The posted set
            # lives on every rank (the todo is the all-gathered union), so the
            # rank that sends and the ranks that only watch agree on the byte
            # count - the per-rank ready set alone did not, and the owner
            # re-posted 25 MB every layer while the destinations were already
            # satisfied (r87: 1128 copies where 135 were expected).
            self._cross_ready_slots = set()
            self._cross_ready_experts = {}
            self._cross_global_ready_experts = {}
            self._cross_posted_pairs = {}
            self._cross_published_total = 0
            self._normal_cross_has_choices = False
            self._cross_ready_version = version
        return self._cross_posted_pairs

    def _cross_server_pair_cap(self):
        return int(os.environ.get("PROBEEP_CROSS_SERVER_MAX_PAIRS", self.topk) or self.topk)

    def _normal_group_rows_key(self):
        """Bind a reusable group placement to its current source-row geometry."""
        owner = getattr(self, "cross_readiness_metadata", None)
        epoch = getattr(self, "_normal_counts_host_epoch", None)
        if owner is None or epoch is None:
            return None
        rows = owner.source_rows_for_step(self.counts, epoch=epoch)
        return None if rows is None else (int(self.topk), tuple(rows.tolist()))

    def _cross_publish_todo(self, transfers, *, weight_version=None):
        """Which of this layer's cross transfers still need bytes.

        One function for both the synchronous and the deferred publish, because
        the two used to disagree about the cap and the ready set: the cap only
        applied to the deferred path, so `PROBEEP_CROSS_SERVER_MAX_PAIRS` was a
        no-op in the default configuration.
        """
        self._cross_publish_bookkeeping(weight_version=weight_version)
        version = self._cross_ready_version
        todo = [item for item in transfers if self._cross_posted_pairs.get((int(item[0]), int(item[1]))) != (int(item[2]), version)]
        # Never ship bytes the gate rejected: the price is the decision, and a
        # slot that was priced out stays on its owner for that layer.
        admitted = getattr(self, "_normal_cross_admitted", None)
        if admitted is not None and os.environ.get("PROBEEP_CROSS_SERVER_PRICE_PUBLISH", "0") == "1":
            # Filtering the publish list changes how many transfers each rank
            # posts, and the post is a collective: this stays a separate opt-in
            # from the pricing itself.
            todo = [item for item in todo if (int(item[0]), int(item[2])) in admitted]
        # The compiled planner always placed eight cross replicas and no budget
        # knob moved that (addenda 128/129); the python placement is bounded here
        # instead.  An unpublished slot never becomes ready, so the route map
        # keeps sending its tokens to the owner - the fallback the contract
        # already requires.
        # The default lifetime budget covers one complete TopK owner group.
        # A partial cross group cannot pass the normal routing guard; explicit
        # smaller caps remain diagnostic limits. Admission and readiness still
        # decide which of these slots may actually be used.
        pair_cap = self._cross_server_pair_cap()
        # Live on/off switch for a same-cell A/B: a marker file is cheaper than a
        # second launch (~35 min) and the only way to interleave both arms in one
        # thermal/clock window.  The file is consulted once per layer.
        toggle = os.environ.get("PROBEEP_CROSS_SERVER_OFF_FILE", "")
        if toggle and os.path.exists(toggle):
            return []
        if pair_cap < 0:
            # Diagnostic: place replicas, never move a byte, every token stays on
            # its owner.  That separates a placement fault from a publish fault.
            self._cross_publish_diagnostic_no_bytes = True
            return []
        if pair_cap > 0:
            # Per layer, because a replica holds *this* layer's expert: skipping
            # a later layer would leave last layer's bank under a route that
            # still points at it.  The budget counts what this layer already
            # posted on any rank, not what this rank happens to have marked
            # ready - that per-rank view is what made the owner re-post the same
            # 25 MB every layer (r87 put 9.5 GB on the link with a "3 pair" cap).
            ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))

            def crosses(destination, expert):
                return int(destination) // ranks_per_server != (int(expert) // self.home) // ranks_per_server

            posted_cross = sum(
                crosses(destination, expert) for (destination, _slot), (expert, _version) in self._cross_posted_pairs.items())
            budget = pair_cap - posted_cross
            bounded = []
            for item in todo:
                key = (int(item[0]), int(item[1]))
                if not crosses(item[0], item[2]) or key in self._cross_posted_pairs:
                    bounded.append(item)
                elif budget > 0:
                    bounded.append(item)
                    budget -= 1
            todo = bounded
        return todo

    def _cross_server_pair_timeout_seconds(self, *, include_warmup=True):
        steady_ms = max(1.0, float(os.environ.get("PROBEEP_CROSS_SERVER_PUBLISH_TIMEOUT_MS", "2000")))
        # The first staged publish pays communicator/stream warm-up on this
        # MUSA stack (historically about 5.3 s); applying the steady-state
        # 2-second deadline to that one transition aborts a healthy async
        # plane before it can become ready.  Give only the first successful
        # publish a bounded warm-up budget, then return to the strict steady
        # deadline.  This is a warm-up allowance, not a relaxed production
        # timeout: a later stalled publish still fails closed at 2 s.
        if (include_warmup and os.environ.get("PROBEEP_CROSS_SERVER_ASYNC", "0") == "1"
                and not getattr(self, "_cross_async_warmup_complete", False)):
            warmup_ms = max(steady_ms, float(os.environ.get("PROBEEP_CROSS_SERVER_WARMUP_TIMEOUT_MS", "8000")))
            return warmup_ms / 1000.0
        return steady_ms / 1000.0

    def _next_cross_collective_epoch(self):
        """Return the local epoch for the next shared MCCL collective.

        ``dynamic_plan_calls`` identifies a planner invocation, not the
        sequence consumed by the shared process group.  Keeping a separate
        monotonically increasing epoch lets a remote run distinguish a
        ready-to-collective ordering mismatch from a planner-layer mismatch.
        """
        global _CROSS_COLLECTIVE_EPOCH
        _CROSS_COLLECTIVE_EPOCH += 1
        self._cross_collective_epoch = _CROSS_COLLECTIVE_EPOCH
        return _CROSS_COLLECTIVE_EPOCH

    def _cross_async_diagnostic(self, event, state=None, **fields):
        """Emit bounded async-publish state at the collective boundary."""
        if os.environ.get("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC", "0") != "1":
            return
        budget = int(getattr(self, "_cross_async_diag_budget", 32))
        if budget <= 0:
            return
        self._cross_async_diag_budget = budget - 1
        state = state or {}
        works = state.get("works") or []
        completed = []
        work_debug = []
        for work in works:
            try:
                completed.append(bool(work.is_completed()))
            except (AttributeError, RuntimeError):
                completed.append(None)
            attrs = {}
            for name in ("seq", "sequence", "seq_num", "op_type"):
                value = getattr(work, name, None)
                if isinstance(value, (int, str)):
                    attrs[name] = value
            work_debug.append(dict(id=id(work), type=type(work).__name__, attrs=attrs))
        event_handle = state.get("completion_event")
        event_query = None
        if event_handle is not None:
            try:
                event_query = bool(event_handle.query())
            except (AttributeError, RuntimeError):
                event_query = None
        device = getattr(self, "device", None)
        consumer_device = getattr(getattr(self, "stream", None), "device", None)
        migration_device = getattr(getattr(self, "normal_cross_migration_stream", None), "device", None)
        current_device, current_device_error = None, None
        if getattr(device, "type", None) == "musa":
            current = getattr(getattr(torch, "musa", None), "current_device", None)
            if callable(current):
                try:
                    current_device = int(current())
                except RuntimeError as error:
                    current_device_error = str(error)
        payload = dict(
            rank=getattr(self, "rank", -1),
            layer=getattr(self, "diagnostic_layer", None),
            event=event,
            runtime_device=None if device is None else str(device),
            consumer_stream_device=(None if consumer_device is None else str(consumer_device)),
            migration_stream_device=(None if migration_device is None else str(migration_device)),
            current_musa_device=current_device,
            current_musa_device_error=current_device_error,
            tokens=getattr(self, "tokens", None),
            counts_handoff=bool(getattr(self, "_normal_gate_counts_ready", False)),
            histogram_handoff=getattr(self, "_normal_gate_histogram", None) is not None,
            cache_valid=bool(getattr(self, "_normal_layout_cache_valid", False)),
            cache_hit=bool(getattr(self, "_normal_plan_cache_hit", False)),
            gate_authoritative=bool(getattr(self, "_normal_gate_decision_authoritative", False)),
            cross_active=bool(getattr(self, "_normal_cross_server_active", False)),
            pending_batches=len(getattr(self, "_cross_pending_batches", ()) or ()),
            transfers=len(state.get("transfers") or ()),
            works=len(works),
            works_completed=completed,
            work_debug=work_debug,
            event_query=event_query,
            staging=len(state.get("staging") or ()),
            posting_complete=state.get("posting_complete"),
            posted_at=state.get("posted_at"),
            deadline=state.get("deadline"),
            warmup_complete=bool(getattr(self, "_cross_async_warmup_complete", False)),
            active_timeout_ms=round(self._cross_server_pair_timeout_seconds() * 1000.0, 3),
            steady_timeout_ms=round(self._cross_server_pair_timeout_seconds(include_warmup=False) * 1000.0, 3),
        )
        payload.update(fields)
        print("SGLANG_CROSS_ASYNC_DIAGNOSTIC " + json.dumps(payload), flush=True)

    @staticmethod
    def _cross_writer_finished(state):
        # A completed Work only covers the transport. The migration stream
        # may still own packing/staging storage, even on a rank with no Work.
        event = state.get("completion_event")
        return (all(work.is_completed() for work in state.get("works") or ()) and (event is None or event.query()))

    def _drain_cross_server_publishes(self):
        """Drop completed cancelled tickets only; never wait or publish them.

        An empty/malformed handle set is not completion evidence. Evaluate all
        queries before mutation so query failures keep the original references.
        The caller must already have revoked visibility before using this drain.
        """
        batches = getattr(self, "_cross_pending_batches", ())
        completion = []
        for state in batches:
            completion.append(not state.get("posting_failed", False) and state.get("posting_complete") is True
                              and self._cross_writer_finished(state))
        keep = [state for state, done in zip(batches, completion) if not done]
        self._cross_pending_batches = keep
        return not keep

    def _abandon_cross_server_publish(self, reason, **fields):
        """Stop publishing and route owners again for the rest of the run.

        A replica whose bytes are partial must never be routed to, so the cache
        is invalidated rather than left half-written; the layer falls back to the
        home slots exactly as if no replica had been requested.
        """
        if getattr(self, "_cross_server_publish_disabled", False):
            return
        batches = getattr(self, "_cross_pending_batches", ()) or ()
        self._cross_async_diagnostic("abandon", batches[0] if batches else None, reason=reason, pending_before=len(batches), **fields)
        self._cross_server_publish_disabled = True
        self._normal_cross_server_active = False
        # Logical cancellation revokes visibility, not device access. Keep both
        # plan and pending Work/staging references until a later proven drain.
        self._cross_ready_slots = set()
        self._cross_ready_experts = {}
        self._cross_global_ready_experts = {}
        self._normal_cross_has_choices = False
        cache = getattr(self, "gpu_replica_cache", None) or getattr(self, "cache", None)
        if cache is not None and hasattr(cache, "invalidate"):
            cache.invalidate()
        payload = dict(rank=self.rank, layer=getattr(self, "diagnostic_layer", None), reason=reason, **fields)
        print("SGLANG_CROSS_SERVER_PUBLISH_ABANDON " + json.dumps(payload), flush=True)
        raise RuntimeError("cross-server async publish abandoned; refusing rank-local collective disable")

    def _cross_server_staging_sets(self, count):
        """One scratch set per in-flight transfer, allocated on demand.

        A set holds one staging buffer per weight bank so a pair can be posted
        without touching the buffer of another pair that is still in flight.
        Pending batches retain their sets until the MCCL work and completion
        event are reaped; selecting only unleased sets is what makes the async
        overlap safe when the next layer posts before the previous one lands.
        """
        pool = getattr(self, "_cross_server_staging_pool", None)
        if pool is None:
            pool = []
            self._cross_server_staging_pool = pool
        pending = getattr(self, "_cross_pending_batches", ()) or ()
        leased = {id(staging) for state in pending for staging in (state.get("staging") or ())}
        available = [staging for staging in pool if id(staging) not in leased]
        _probe_trace("STAGING", rank=getattr(self, "rank", -1), want=count, have=len(pool), leased=len(leased), available=len(available))
        transfer_banks = getattr(self, "fp8_transfer_banks", None)
        source_banks = self.home_fp8_weights if transfer_banks is None else transfer_banks[0]
        while len(available) < count:
            staging = [(torch.empty_like(home_packed[0]), torch.empty_like(home_scale[0])) for home_packed, home_scale in source_banks]
            pool.append(staging)
            available.append(staging)
        return available[:count]

    def _cross_publish_plan_for_generation(self):
        """The committed replica residents, as a rank-independent transfer plan.

        Rebuilt whenever the cache generation changes; every rank recomputes the
        same list from the same residents, which is what makes an unmatched post
        impossible (addendum 119).
        """
        cache = getattr(self, "cache", None)
        if cache is None:
            return ()
        generation = getattr(cache, "generation", None)
        if getattr(self, "_cross_publish_plan_generation", None) == generation:
            return self._cross_publish_plan
        self._cross_publish_plan = publish_plan_from_residents(cache.residents, int(self.home))
        self._cross_publish_plan_generation = generation
        self._cross_publish_cursor = 0
        return self._cross_publish_plan

    def _global_cross_transfers(self):
        """This layer's admitted replicas, as seen by every rank.

        `update.transfers` only exists on ranks that ran the layer's admission, so
        a rank whose gate skipped has no idea which experts are moving.  The
        mirrored MCCL batch needs the same endpoints everywhere, so publish the
        list with one fixed-size all_gather: every rank enters with 3 * 256
        int32, independent of the gate (addendum 124).
        """
        # Bound comes from the replica bank, not a constructor attribute: the
        # slot count is what actually exists on this rank.
        # `slots` must be identical on every rank (all_gather_into_tensor needs
        # equal shapes), so size it from the run-level slot count, not from this
        # rank's banks - a bystander rank has none.
        self._wait_cross_server_publishes_before_collective()
        replica_slots = int(self.slots) - int(self.home)
        slots = 3 * int(self.world) * max(replica_slots, 1)
        packed = torch.full((slots, ), -1, dtype=torch.int32, device=self.device)
        local = getattr(self, "_cross_publish_local_transfers", ())
        for index, (destination, slot, expert) in enumerate(list(local)[:slots // 3]):
            base = 3 * index
            packed[base] = int(destination)
            packed[base + 1] = int(slot)
            packed[base + 2] = int(expert)
        gathered = torch.full((int(self.world), slots), -1, dtype=torch.int32, device=self.device)
        dist.all_gather_into_tensor(gathered.view(-1), packed, group=self.metadata)
        rows = gathered.tolist()
        entries = set()
        for row in rows:
            for index in range(0, len(row) - 2, 3):
                destination, slot, expert = row[index], row[index + 1], row[index + 2]
                if expert < 0:
                    break
                entries.add((int(destination), int(slot), int(expert)))
        return tuple(sorted(entries, key=lambda item: (item[2], item[0])))

    def _cross_server_placement_limit(self):
        """How many cross replicas to place; `-1` means place normally.

        `PROBEEP_CROSS_SERVER_MAX_PAIRS < 0` is the diagnostic that keeps the
        placement but never publishes a byte, which is the only way to prove the
        owner fallback on a live cell.
        """
        # Placement is always full: capping it would hide destinations from the
        # route table entirely, and the point of the cap is to bound the bytes,
        # not to change which replicas the plan knows about.  `_cross_publish_todo`
        # is where the cap applies.
        return 0

    def _publish_cross_server_pairs(self, transfers):
        """Publish a layer's admitted replicas through the proven weight batch.

        MCCL's batch is collective over the whole group and requires a mirrored
        op count on every rank, which `transfer_weight_batch` already provides:
        it pairs inactive ranks with each other and pads with same-count dummies
        (`musa_experts.py:2078`).  Hand-rolled posts - single ops, grouped ops,
        or self-addressed dummies - are invalid usage on this backend
        (addendum 121), so the publish simply reuses that batch instead of
        re-implementing the symmetry.
        """
        # A rank without replica banks cannot receive, but it still enters the
        # batch as a bystander: the planner pads every rank to the same arity,
        # so leaving it out would stall its peers (addendum 125).
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None:
            binding.check(self)
        validate_cross_replica_writer(getattr(self, "weight_ipc", None), getattr(self, "gpu_replica_cache", None),
                                      getattr(self, "normal_prefetch_cache", None))
        self._cross_publish_local_transfers = tuple(transfers)
        _probe_trace("PUBLISH_BEGIN", rank=getattr(self, "rank", -1), pairs=len(transfers))
        # Every rank must observe replacements even after the slot budget is
        # full. Local admission may be empty on bystanders, so the shared plan
        # cannot be inferred from a rank-local transfer list.
        version = getattr(self, "_cross_publish_weight_version", None)
        self._cross_publish_bookkeeping(weight_version=version)
        transfers = self._global_cross_transfers()
        # Duplicate expert/version tickets are suppressed by the bounded slot
        # map. A different expert at the same address still needs new bytes.
        todo = list(
            validate_replica_write_plan(self._cross_publish_todo(transfers, weight_version=version), self.world, self.home, self.slots))
        if not todo:
            return self._reap_cross_server_publishes()
        local_endpoint = any(
            int(expert) // int(self.home) == int(self.rank) or int(destination) == int(self.rank) for destination, _slot, expert in todo)
        if binding is not None:
            binding.before_write(self)
        # Posted-once bookkeeping happens on every rank, before the bytes exist:
        # `todo` is the all-gathered union, so the four ranks that will not send
        # this pair must agree with the one that does, otherwise the next layer
        # re-posts it from the sender's side alone and desynchronises the batch.
        for destination, slot, expert in todo:
            key = (int(destination), int(slot))
            self._cross_posted_pairs[key] = (int(expert), getattr(self, "_cross_publish_weight_version", None))
            self._cross_ready_slots.discard(key)
            getattr(self, "_cross_ready_experts", {}).pop(key, None)
            getattr(self, "_cross_global_ready_experts", {}).pop(key, None)
        self._cross_published_total = int(getattr(self, "_cross_published_total", 0)) + len(todo)
        # The async post is opt-in: deferring the wait leaves the MCCL send
        # referencing the home bank, and the next layer's quantize rewrites it
        # (MUSA abort, r73/r74).  A truthful async publish needs a per-batch
        # staging copy of the source, which is its own change; until then the
        # synchronous publish is the only correct one and stays the default.
        if os.environ.get("PROBEEP_CROSS_SERVER_ASYNC", "0") != "1":
            # This synchronous batch *is* one migration frame: it posts the
            # bytes and returns only when they have landed.  Timing it is how
            # the endogenous floor sees this machine's real spread without a
            # single extra synchronisation - the call already waits.
            frame_started = time.perf_counter()
            try:
                self.transfer_weight_batch(_CrossPublishUpdate(transfers=list(todo)), defer_wait=False, migration_batch=True)
            except BaseException:
                for destination, slot, _expert in todo:
                    key = (int(destination), int(slot))
                    self._cross_ready_slots.discard(key)
                    getattr(self, "_cross_ready_experts", {}).pop(key, None)
                    self._cross_posted_pairs.pop(key, None)
                self._cross_published_total -= len(todo)
                self._normal_cross_has_choices = False
                raise
            finally:
                # This is the synchronous 25 MB-per-pair publish that runs inside
                # the layer.  It is the cost that turns the intra-node +14% into
                # the cross-rack -11%, and until now no stage counter covered it
                # (addendum 153).
                getattr(self, "_normal_stage_timing", lambda *_: None)("publish", frame_started)
            # The synchronous batch is complete when it returns, so those slots
            # are ready to route to right now.  Marking them also stops the next
            # layer from re-posting the same 25 MB per expert (addendum 126).
            copied = 0
            publication_start = self._cross_published_total - len(todo)
            for publication_index, (destination, slot, expert) in enumerate(todo):
                self._cross_ready_slots.add((int(destination), int(slot)))
                version = getattr(self, "_cross_publish_weight_version", None)
                if type(version) is int:
                    ready_experts = getattr(self, "_cross_ready_experts", None)
                    if ready_experts is None:
                        ready_experts = self._cross_ready_experts = {}
                    ready_experts[(int(destination), int(slot))] = (int(expert), version)
                # The bank helper takes the replica-local index, not the
                # executor's global slot (r86 died on index 16 of 16).
                payload = self._cross_publish_payload_bytes(int(slot) - int(self.home))
                copied += int(payload)
                # The deferred path reports each landed replica from the reap;
                # the synchronous batch is finished here, so it must report the
                # same line or a working publish looks like zero bytes (r85).
                if getattr(self, "normal_cross_server_trace", False):
                    print("SGLANG_CROSS_SERVER_COPY " + json.dumps(
                        dict(schema="probeep_copy_event_v1",
                             rank=self.rank,
                             layer=getattr(self, "diagnostic_layer", None),
                             publication_sequence=publication_start + publication_index,
                             source=int(expert) // int(self.home),
                             world_size=int(self.world),
                             home_experts=int(self.home),
                             ranks_per_server=int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world)))),
                             destination=int(destination),
                             slot=int(slot),
                             expert=int(expert),
                             weight_version=version,
                             byte_scope="unique_replica_payload_excludes_protocol_and_padding",
                             status="published",
                             bytes=int(payload),
                             deferred=False)),
                          flush=True)
            context = getattr(self, "_normal_frame_context", None)
            if context is not None and copied > 0:
                self._normal_accept_copy_cost(context, self._cross_publish_cost_plane(todo), copied,
                                              (time.perf_counter() - frame_started) * 1000.0)
            self._cross_reaped_bytes = getattr(self, "_cross_reaped_bytes", 0) + copied
            self._reap_cross_server_publishes()
            return copied
        # Post and return: the layer that follows routes to the owner until the
        # reap marks these slots, which is the whole point of the async publish
        # (a synchronous 25 MB batch inside the FFN path is what stalled the
        # data plane).
        # Stage first, then post.  The send is asynchronous, so the source has to
        # be a copy that no later layer touches: sending the home bank directly
        # is what aborted the device as soon as the next layer re-quantized it
        # (r73/r74). One staging set per pair, posted through one mirrored MCCL
        # batch so every rank observes the same collective sequence.
        started_at = time.monotonic()
        owner_indices = [
            index for index, (_destination, _slot, expert) in enumerate(todo) if int(expert) // int(self.home) == int(self.rank)
        ]
        sets = self._cross_server_staging_sets(len(owner_indices))
        staging_by_index = dict(zip(owner_indices, sets))
        works, staged = [], []
        # Own both endpoints BEFORE the first device copy/post. A failed post
        # may still leave device work alive even if no Work was returned.
        transfer_banks = getattr(self, "fp8_transfer_banks", None)
        source_banks = self.home_fp8_weights if transfer_banks is None else transfer_banks[0]
        state = dict(works=works,
                     transfers=tuple(todo),
                     staging=staged,
                     pending_requests_before=len(self.pending_requests),
                     source_banks=source_banks,
                     destination_banks=self.replica_fp8_weights,
                     weight_version=getattr(self, "_cross_publish_weight_version", None),
                     posting_complete=False,
                     posted_at=None,
                     completion_event=None,
                     copy_cost_context=getattr(self, "_normal_frame_context", None),
                     copy_cost_started_at=started_at,
                     copy_cost_plane=self._cross_publish_cost_plane(todo),
                     deadline=started_at + self._cross_server_pair_timeout_seconds())
        self._cross_pending_batches.append(state)
        # Zero-Work ranks must acknowledge the same publication before any
        # peer reuses the shared GPU communicator, even after an early reap.
        self._cross_collective_fence_pending = True
        self._cross_async_diagnostic("post_state", state, todo=len(todo), local_endpoint=local_endpoint)
        try:
            migration_stream = self._cross_migration_stream()
            stream_context = (torch.musa.stream(migration_stream) if migration_stream is not None else contextlib.nullcontext())
            with stream_context:
                banks_by_transfer = []
                for index, (_destination, _slot, expert) in enumerate(todo):
                    staging = staging_by_index.get(index)
                    if staging is None:
                        banks_by_transfer.append(None)
                        continue
                    staged.append(staging)
                    owner, home_slot = divmod(int(expert), int(self.home))
                    for (packed, scale), (staged_packed, staged_scale) in zip(state["source_banks"], staging):
                        staged_packed.copy_(packed[home_slot], non_blocking=True)
                        staged_scale.copy_(scale[home_slot], non_blocking=True)
                    banks_by_transfer.append([(staged_packed.unsqueeze(0), staged_scale.unsqueeze(0))
                                              for staged_packed, staged_scale in staging])
                before = len(self.pending_requests)
                try:
                    self.transfer_weight_batch(_CrossPublishUpdate(transfers=[(int(destination), int(slot),
                                                                               int(expert) // int(self.home) * int(self.home))
                                                                              for destination, slot, expert in todo]),
                                               defer_wait=True,
                                               staging_batches=banks_by_transfer,
                                               bank_ticket=state,
                                               migration_batch=True)
                finally:
                    works.extend(self.pending_requests[before:])
                    del self.pending_requests[before:]
                state["pending_requests_after"] = len(self.pending_requests)
                state["work_count_after_post"] = len(works)
                if migration_stream is not None:
                    # Completion is observed by the MCCL Work handle. The event
                    # supplies the consumer-stream ordering once those bytes are
                    # visible; it avoids a device-wide synchronize on every
                    # publish and lets the current layer compute from the owner
                    # slots while the staged copy is still in flight.  A
                    # bystander in the sparse direct protocol has no Work
                    # handle, but still receives a generation-local completion
                    # event so retirement never relies on an empty handle set.
                    completion_event = torch.musa.Event()
                    completion_event.record(migration_stream)
                    state["completion_event"] = completion_event
            if not works and local_endpoint:
                raise RuntimeError("cross publication posted without completion handles")
            posted_at = time.monotonic()
            state.update(posting_complete=True,
                         posted_at=posted_at,
                         post_ms=(posted_at - started_at) * 1000.0,
                         deadline=posted_at + self._cross_server_pair_timeout_seconds())
            self._cross_async_diagnostic("posted", state)
        except BaseException:
            # Unknown native post state: retain all referenced storage until an
            # explicit error recovery fences the device. Never publish/recycle.
            state["posting_failed"] = True
            raise

        # Nothing is counted here: the bytes are still in flight.  The reap
        # owns the accounting, which is why a layer cannot bill a copy it has
        # not received.
        return self._reap_cross_server_publishes()

    def _cross_publish_payload_bytes(self, replica_slot):
        """Bytes one expert bank carries into a replica slot, over all layers."""
        total = 0
        for layer in range(len(self.replica_fp8_weights)):
            for bank in (0, 1):
                total += (int(self.replica_fp8_weights[layer][bank][replica_slot].numel()) *
                          self.replica_fp8_weights[layer][bank].element_size())
        return total

    def _cross_slot_ready(self, destination, slot, *, expert=None, weight_version=None):
        """Whether routing to this cross-server replica slot is safe."""
        key = (int(destination), int(slot))
        global_stamp = getattr(self, "_cross_global_ready_experts", {}).get(key)
        # With a distributed layout the receiver's completion is input to the
        # next counts/readiness gather, not an early commit on that one rank.
        local_stamp = None
        if (getattr(self, "cross_readiness_metadata", None) is None and key in getattr(self, "_cross_ready_slots", ())):
            local_stamp = getattr(self, "_cross_ready_experts", {}).get(key)
        if expert is None:
            return local_stamp is not None or global_stamp is not None
        if weight_version is None:
            weight_version = getattr(getattr(self, "cache", None), "weight_version", None)
        expected = (int(expert), weight_version)
        return local_stamp == expected or global_stamp == expected

    def _cross_migration_stream(self):
        """A dedicated stream for cross-server weight movement.

        TensorRT-LLM uses a separate high-priority EPLB copy stream and orders
        it with main-stream events. ProbeEP keeps the same ownership split here;
        the stream is lazy so CPU/unit runtimes do not require MUSA.
        """
        if getattr(self, "normal_cross_migration_stream", None) is not None:
            return self.normal_cross_migration_stream
        if not hasattr(torch, "musa") or not hasattr(torch.musa, "Stream"):
            return None
        # Keep migration ahead of ordinary background work, matching the
        # dedicated high-priority EPLB copy stream used by TensorRT-LLM and
        # DeepEP.  Older torch_musa builds may not expose the priority keyword;
        # that interface mismatch is the only compatibility fallback allowed.
        try:
            self.normal_cross_migration_stream = torch.musa.Stream(priority=-1)
        except TypeError:
            self.normal_cross_migration_stream = torch.musa.Stream()
        return self.normal_cross_migration_stream

    @staticmethod
    def _confirm_completed_cross_server_works(state):
        """Check Work errors and bind internal streams after completion queries."""
        if state.get("works_confirmed", False):
            return
        for work in state.get("works") or ():
            # is_completed() also returns true for a failed MCCL Work. Since
            # its completion has already been observed, wait checks that error
            # and records stream ordering without polling live device work.
            if work.wait() is not True:
                raise RuntimeError("completed cross publication Work did not succeed")
        state["works_confirmed"] = True

    def _reap_cross_server_publishes(self):
        """Commit finished async publishes without ever blocking the layer.

        Called at the start of a plan and at the end of a publish.  A batch that
        has not completed stays pending, and the layer that follows simply keeps
        routing to the owner; only a batch that outlives the deadline abandons
        the cross-server plane, because a replica whose bytes are partial must
        never be routed to.
        """
        batches = getattr(self, "_cross_pending_batches", None)
        if not batches:
            return 0
        if getattr(self, "_cross_server_publish_disabled", False):
            self._drain_cross_server_publishes()
            return 0
        copied = 0
        keep = []
        trace = getattr(self, "normal_cross_server_trace", False)
        replica_slots = (0 if self.replica_fp8_weights is None else int(self.replica_fp8_weights[0][0].shape[0]))
        for state in batches:
            if state.get("posting_failed", False):
                raise RuntimeError("cross publication post failed; retaining endpoint storage")
            works = state.get("works") or []
            if state.get("posting_complete") is not True:
                raise RuntimeError("cross publication posting is not complete")
            if "destination_banks" not in state:
                raise RuntimeError("cross publication missing destination ownership")
            if (state["destination_banks"] is not self.replica_fp8_weights
                    or state.get("weight_version") != getattr(self, "_cross_publish_weight_version", None)):
                # The bytes may still complete, but their ticket is stale. Keep
                # the slot owner conservative and never expose mixed-version data.
                if self._cross_writer_finished(state):
                    self._confirm_completed_cross_server_works(state)
                    continue
                keep.append(state)
                continue
            if not all(work.is_completed() for work in works):
                if time.monotonic() > state["deadline"]:
                    self._abandon_cross_server_publish("publish_timeout",
                                                       transfers=len(state["transfers"]),
                                                       timeout_s=self._cross_server_pair_timeout_seconds())
                    return 0
                keep.append(state)
                continue
            completion_event = state.get("completion_event")
            if completion_event is not None and not completion_event.query():
                if time.monotonic() > state["deadline"]:
                    self._abandon_cross_server_publish("publish_stream_timeout",
                                                       transfers=len(state["transfers"]),
                                                       timeout_s=self._cross_server_pair_timeout_seconds())
                    return 0
                keep.append(state)
                continue
            self._confirm_completed_cross_server_works(state)
            if completion_event is not None:
                # Readiness is published to the consumer stream only after both
                # the MCCL Work and the migration stream have completed.
                self.stream.wait_event(completion_event)
            self._cross_async_warmup_complete = True
            completed = []
            for destination, slot, expert in state["transfers"]:
                if int(destination) != self.rank:
                    continue
                replica_slot = int(slot) - int(self.home)
                if not 0 <= replica_slot < replica_slots:
                    raise ValueError("cross-server replica slot out of range: {} vs {} "
                                     "(dest {})".format(replica_slot, replica_slots, destination))
                completed.append((int(destination), int(slot), int(expert), self._cross_publish_payload_bytes(replica_slot)))
            version = state.get("weight_version")
            if type(version) is not int:
                raise ValueError("completed cross publication requires an integer weight version")
            ready_experts = getattr(self, "_cross_ready_experts", None)
            if ready_experts is None:
                ready_experts = self._cross_ready_experts = {}
            self._normal_observe_landed_copy(state, completed)
            if trace and completed:
                # Bank geometry is shared by every landed slot; indexing each
                # device tensor just to read its shape creates redundant views.
                bank_shape = list(self.replica_fp8_weights[0][0].shape)
                dst_shape = bank_shape[1:]
                src_shape = list(self.home_fp8_weights[0][0].shape[1:])
            for destination, slot, expert, payload_bytes in completed:
                self._cross_ready_slots.add((destination, slot))
                ready_experts[(destination, slot)] = (expert, version)
                copied += payload_bytes
                if trace:
                    replica_slot = int(slot) - int(self.home)
                    print("SGLANG_CROSS_SERVER_COPY " + json.dumps(
                        dict(rank=self.rank,
                             layer=getattr(self, "diagnostic_layer", None),
                             source=int(expert) // int(self.home),
                             destination=int(destination),
                             home_experts=int(self.home),
                             weight_version=version,
                             physical_slot=int(slot),
                             expert=int(expert),
                             slot=replica_slot,
                             dst_shape=dst_shape,
                             src_shape=src_shape,
                             bank=bank_shape,
                             bytes=int(payload_bytes),
                             deferred=True)),
                          flush=True)
            posted_at = state.get("posted_at")
            if trace and posted_at is not None:
                # The link term is the post-to-landing time and `post_ms` is the
                # host cost, so their ratio is the publish's on-path share - the
                # overlap factor MoonEP's break-even has to be given.  This path
                # is the deferred one; the synchronous publish has no window to
                # measure and therefore does not overlap anything.
                # Measured 2026-11-10: every copy went through the synchronous
                # path (`deferred: false` x 72), so the factor is 0, not 0.85.
                landing_ms = (time.monotonic() - posted_at) * 1000.0
                post_ms = float(state.get("post_ms") or 0.0)
                print("SGLANG_CROSS_PUBLISH_LANDING " + json.dumps(
                    dict(rank=int(self.rank),
                         layer=getattr(self, "diagnostic_layer", None),
                         experts=len(state["transfers"]),
                         post_ms=round(post_ms, 3),
                         landing_ms=round(landing_ms, 3),
                         on_path_share=round(post_ms / landing_ms, 4) if landing_ms > 0 else None)),
                      flush=True)
        self._cross_pending_batches = keep
        self._cross_reaped_bytes = getattr(self, "_cross_reaped_bytes", 0) + copied
        return copied

    def _wait_cross_server_publishes_before_collective(self, *, _local_only=False):
        """Finish posted cross sends before reusing the shared MCCL group.

        ``PUBLISH_END`` means the copy was posted on the migration stream, not
        that its MCCL Work completed. Starting the next layer's metadata
        all-gather or DeepEP dispatch while that Work is live can reorder
        collectives on the same MCCL group. Wait only if a collective is about
        to start, so point-to-point publication still overlaps the intervening
        compute. The normal publish deadline remains the fail-closed bound.
        """
        if not _local_only and self.metadata is not None:
            peers = list(self._cross_publish_runtimes.get((self.rank, self.world), ()))
            if self not in peers:
                peers.append(self)
            copied = 0
            for owner in peers:
                if (getattr(owner, "_cross_collective_fence_failed", False) or
                    (getattr(owner, "_cross_collective_fence_pending", False) and getattr(owner, "_cross_server_publish_disabled", False))):
                    raise RuntimeError("async publication control fence previously failed")
                if (getattr(owner, "_cross_pending_batches", None) or getattr(owner, "_cross_collective_fence_pending", False)):
                    landed = owner._wait_cross_server_publishes_before_collective(_local_only=True)
                    if owner is self:
                        copied = landed
            fenced = [owner for owner in peers if getattr(owner, "_cross_collective_fence_pending", False)]
            if fenced:
                control = getattr(self, "reuse_metadata", None)
                if control is None:
                    raise RuntimeError("async publication requires the validated EP Gloo control group")
                steady_ms = max(1.0, float(os.environ.get("PROBEEP_CROSS_SERVER_PUBLISH_TIMEOUT_MS", "2000")))
                warmup_ms = max(steady_ms, float(os.environ.get("PROBEEP_CROSS_SERVER_WARMUP_TIMEOUT_MS", "8000")))
                # Use the same bound on endpoints and early-reaped bystanders.
                timeout = timedelta(milliseconds=warmup_ms + max(100.0, steady_ms))
                self._cross_async_diagnostic("group_fence_enter", owners=len(fenced))
                try:
                    work = dist.barrier(group=control, async_op=True)
                    if work.wait(timeout=timeout) is not True:
                        raise RuntimeError("async publication Gloo control fence did not complete")
                except BaseException:
                    for owner in fenced:
                        owner._cross_collective_fence_failed = True
                    raise
                for owner in fenced:
                    owner._cross_collective_fence_pending = False
                self._cross_async_diagnostic("group_fence_ready", owners=len(fenced))
            return copied
        batches = getattr(self, "_cross_pending_batches", None)
        if not batches or getattr(self, "_cross_server_publish_disabled", False):
            return 0
        for state in batches:
            if state.get("posting_failed", False):
                raise RuntimeError("cross publication post failed; retaining endpoint storage")
            works = state.get("works") or []
            if state.get("posting_complete") is not True:
                raise RuntimeError("cross publication posting is not complete")
            completion_event = state.get("completion_event")
            # Poll completion rather than calling Work.wait()/Event.synchronize
            # unconditionally: those calls can block past the deadline and
            # strand the next collective.  A bounded grace window accepts a
            # publish that is already making progress while still failing
            # closed when the data plane genuinely stalls.
            soft_deadline = float(state["deadline"])
            grace_deadline = soft_deadline + max(0.1, self._cross_server_pair_timeout_seconds(include_warmup=False))
            self._cross_async_diagnostic("wait_enter", state, grace_deadline=grace_deadline)
            while True:
                works_complete = all(getattr(work, "is_completed", lambda: True)() for work in works)
                event_complete = (completion_event is None or not hasattr(completion_event, "query") or completion_event.query())
                if works_complete and event_complete:
                    self._confirm_completed_cross_server_works(state)
                    self._cross_async_warmup_complete = True
                    global _CROSS_READY_EPOCH
                    _CROSS_READY_EPOCH += 1
                    ready_epoch = _CROSS_READY_EPOCH
                    self._cross_ready_epoch = ready_epoch
                    self._cross_async_diagnostic(
                        "ready",
                        state,
                        elapsed_ms=(time.monotonic() - float(state.get("posted_at") or time.monotonic())) * 1000.0,
                        ready_epoch=ready_epoch,
                        next_collective_epoch=(int(getattr(self, "_cross_collective_epoch", 0)) + 1),
                    )
                    break
                if time.monotonic() > grace_deadline:
                    self._cross_async_diagnostic("timeout", state, grace_deadline=grace_deadline)
                    self._abandon_cross_server_publish(
                        "pre_collective_publish_timeout",
                        transfers=len(state["transfers"]),
                        timeout_s=self._cross_server_pair_timeout_seconds(),
                    )
                    return 0
                time.sleep(0.001)
            # Work completion and event visibility are now both observed.  The
            # completion event already represents the migration stream's
            # device work; wait on the consumer stream instead of issuing a
            # device-wide synchronize that stalls unrelated FFN/attention
            # work.  `_reap_cross_server_publishes` repeats this stream wait
            # before exposing the ready slots, so no device-wide fence is
            # needed here.
            if completion_event is not None:
                self.stream.wait_event(completion_event)
            if time.monotonic() > grace_deadline and not (works_complete and event_complete):
                self._abandon_cross_server_publish(
                    "pre_collective_publish_timeout",
                    transfers=len(state["transfers"]),
                    timeout_s=self._cross_server_pair_timeout_seconds(),
                )
                return 0
        return self._reap_cross_server_publishes()

    def transfer_weight_batch(self,
                              update,
                              *,
                              defer_wait=False,
                              staging=None,
                              bank_ticket=None,
                              migration_batch=False,
                              staging_batches=None):
        """Run one weight-round batch.

        `staging` replaces the home bank as the send source for the cross-server
        publish: the MCCL send is asynchronous, so the home bank is rewritten by
        the next layer's quantize long before the plane has drained (that abort
        is why the deferred publish was opt-in, r73/r74).  A staged copy is the
        only way to defer the wait and still be correct.
        """
        binding = getattr(self, "normal_bank_binding", None)
        if binding is not None:
            binding.before_write(self, ticket=bank_ticket)
        if staging is not None and staging_batches is not None:
            raise ValueError("use either one staged bank or one per transfer")
        if (staging_batches is not None and len(staging_batches) != len(update.transfers)):
            raise ValueError("staged transfer count must match the update")
        # The remote volume cap must not truncate a local owner group. Keep
        # each native post bounded while publishing every admitted local slot.
        # Mirrored MCCL batches also need disjoint endpoints below that cap.
        rounds = (replica_transfer_rounds(update.transfers, self.home) if migration_batch else ())
        if migration_batch and (len(update.transfers) > 3 or
                                (len(rounds) > 1 and os.environ.get("PROBEEP_CROSS_SERVER_DIRECT_P2P", "0") != "1")):
            indices = {tuple(item): i for i, item in enumerate(update.transfers)}
            copied = 0
            for round_transfers in rounds:
                for begin in range(0, len(round_transfers), 3):
                    part = round_transfers[begin:begin + 3]
                    part_staging = ([staging_batches[indices[tuple(item)]] for item in part] if staging_batches is not None else None)
                    copied += self.transfer_weight_batch(replace(update, transfers=tuple(part)),
                                                         defer_wait=defer_wait,
                                                         staging=staging,
                                                         staging_batches=part_staging,
                                                         bank_ticket=bank_ticket,
                                                         migration_batch=True)
            return copied
        cross_batch = (migration_batch or getattr(self, "_normal_cross_server_active", False))
        p2p_group = getattr(self, "metadata", None)
        if getattr(self, "normal_executor", None) is not None:
            validate_replica_write_plan(update.transfers, self.world, self.home, self.slots)
        requests, copied = [], 0
        updated_slots = []
        received = []
        ops_per_edge = None
        if getattr(self, "packed_replica_transfer", False):
            from .musa_ffn import packed_fp8_weight_transfer_ops
            if defer_wait:
                raise ValueError("packed replica transfer requires eager completion")
            requests, copied, received = packed_fp8_weight_transfer_ops(update.transfers, self.rank, self.home, self.metadata,
                                                                        self.home_fp8_weights, self.replica_fp8_weights)
            ops_per_edge = 1
        elif self.home_fp8_weights is not None and self.replica_fp8_weights is not None:
            home_weights, replica_weights = (self.fp8_transfer_banks if self.fp8_transfer_banks is not None else
                                             (self.home_fp8_weights, self.replica_fp8_weights))
            if staging is not None:
                # The staged copy replaces the *send* side only; the receive side
                # is still the real replica bank (r88 crashed here: the staged
                # list is one bank per weight tensor, not a (home, replica) pair).
                home_weights = staging
            fp8_requests, fp8_copied = fp8_weight_transfer_ops(None,
                                                               update.transfers,
                                                               self.rank,
                                                               self.home,
                                                               self.metadata,
                                                               self.fp8_transfer_storage,
                                                               home_weights=home_weights,
                                                               replica_weights=replica_weights,
                                                               process_group=p2p_group,
                                                               home_weights_by_transfer=staging_batches)
            requests.extend(fp8_requests)
            copied += fp8_copied
            ops_per_edge = 2 * len(replica_weights)
        elif self.fp8_weights is not None and self.fp8_weight_p2p:
            fp8_requests, fp8_copied = fp8_weight_transfer_ops(self.fp8_weights, update.transfers, self.rank, self.home, self.metadata,
                                                               self.fp8_transfer_storage)
            requests.extend(fp8_requests)
            copied += fp8_copied
        else:
            for destination, slot, expert in update.transfers:
                owner, home_slot = divmod(expert, self.home)
                for weight in self.weights:
                    if self.rank == owner:
                        requests.append(dist.P2POp(dist.isend, weight[home_slot], destination, self.metadata))
                    elif self.rank == destination:
                        requests.append(dist.P2POp(dist.irecv, weight[slot], owner, self.metadata))
                if self.rank == destination:
                    updated_slots.append(slot)
                    copied += 3 * self.hidden * self.intermediate * 2
        if (getattr(self, "normal_cross_server_trace", False) and getattr(self, "_cross_publish_local_transfers", None) is not None
                and getattr(self, "_cross_publish_trace_budget", 3) > 0):
            self._cross_publish_trace_budget = getattr(self, "_cross_publish_trace_budget", 3) - 1
            print("SGLANG_CROSS_SERVER_OPS " + json.dumps(
                dict(rank=self.rank,
                     layer=getattr(self, "diagnostic_layer", None),
                     transfers=len(update.transfers),
                     requests=len(requests),
                     copied=copied,
                     packed=bool(getattr(self, "packed_replica_transfer", False)),
                     home_bank=self.home_fp8_weights is not None,
                     replica_bank=self.replica_fp8_weights is not None,
                     storage=self.fp8_transfer_storage is not None,
                     banks=self.fp8_transfer_banks is not None,
                     p2p=bool(getattr(self, "fp8_weight_p2p", False)))),
                  flush=True)
        try:
            # MCCL batch_isend_irecv is collective over the whole process
            # group.  Replica rounds are sparse, so ranks that are neither an
            # owner nor a destination still enter with mirrored dummy P2P.
            # This keeps one batch/round and avoids the payload cross-wiring
            # seen with sparse participation on the MUSA backend.
            # A rank with no admitted transfer this round does not enter the
            # batch at all: `update.transfers` is the global admitted list, so
            # every rank that does enter holds the same endpoints and the dummy
            # mirroring below is symmetric.  Padding an empty round toward a
            # guessed partner broke that symmetry - .79 received 315 copies while
            # .83 received none and then faulted (addendum 122).
            if requests or cross_batch:
                direct_cross_p2p = (cross_batch and os.environ.get("PROBEEP_CROSS_SERVER_DIRECT_P2P", "0") == "1")
                if direct_cross_p2p:
                    # A sparse migration has real endpoints only on the
                    # owners and destinations.  MCCL's batched P2P API is a
                    # process-group collective and waits for bystanders to
                    # submit mirrored dummy edges; that ordering contends
                    # with DeepEP's next collective.  The validated direct
                    # protocol posts the same P2POp payloads with isend/irecv
                    # on participating ranks and lets bystanders stay out.
                    self._cross_publish_batch_ops = len(requests)
                    work = [request.op(request.tensor, request.peer, group=request.group) for request in requests]
                    if defer_wait:
                        self.pending_requests.extend(work)
                    else:
                        for request in work:
                            request.wait()
                elif cross_batch:
                    if migration_batch and binding is not None:
                        # The official binding fixes bank geometry on every
                        # rank, including bystanders. The publish already has
                        # the same global transfer list on all ranks; re-gathering
                        # its P2P arity adds a collective and device readback.
                        edges = mirrored_batch_dummy_edges(update.transfers, self.world, self.home, ops_per_edge)
                    else:
                        sends = sum(request.op == dist.isend for request in requests)
                        recvs = len(requests) - sends
                        counts = torch.tensor([sends, recvs], dtype=torch.int64, device=self.device)
                        gathered = torch.zeros((int(self.world), 2), dtype=torch.int64, device=self.device)
                        dist.all_gather_into_tensor(gathered, counts, group=p2p_group)
                        rows = gathered.tolist()
                        real_sends = [int(row[0]) for row in rows]
                        real_recvs = [int(row[1]) for row in rows]
                        cap = max(real_sends + real_recvs + [1])
                        edges = padded_batch_edges(real_sends, real_recvs, cap)
                    if edges:
                        pool = max(count for _, _, count in edges)
                        dummies = getattr(self, "_cross_p2p_dummy", None)
                        if dummies is None or len(dummies) < pool:
                            dummies = [torch.zeros((1, ), dtype=torch.uint8, device=self.device) for _ in range(pool)]
                            self._cross_p2p_dummy = dummies
                        for source, destination, count in edges:
                            if source == self.rank:
                                requests.extend(dist.P2POp(dist.isend, dummies[index], destination, p2p_group) for index in range(count))
                            if destination == self.rank:
                                requests.extend(dist.P2POp(dist.irecv, dummies[index], source, p2p_group) for index in range(count))
                    # Final arity of the mirrored batch: every rank must post
                    # the same number, so it is traced next to PUBLISH_END.
                    self._cross_publish_batch_ops = len(requests)
                    work = dist.batch_isend_irecv(requests)
                else:
                    work = dist.batch_isend_irecv(requests)
                if not direct_cross_p2p:
                    if defer_wait:
                        self.pending_requests.extend(work)
                    else:
                        for request in work:
                            request.wait()
                        if migration_batch:
                            # Work.wait does not cover MCCL's internal progress
                            # stream. Enter DeepEP only after every device stream
                            # is quiescent or its CPU dispatch watchdog fires.
                            torch.musa.synchronize()
            elif defer_wait:
                self.pending_requests = []
            if received:
                from .musa_ffn import unpack_fp8_weight_transfers
                unpack_fp8_weight_transfers(received)
            if self.fp8_transfer_storage is not None:
                copy_fp8_transfer_slots(
                    self.fp8_weights,
                    self.fp8_transfer_storage,
                    (slot for destination, slot, _ in update.transfers if destination == self.rank),
                    to_bank=False,
                    include_packed=False,
                )
        except RuntimeError:
            self.cache.invalidate()
            raise
        if (self.fp8_weights is not None and copied and not self.fp8_weight_p2p):
            if quantize_expert_weight_slots is None:
                quantize_expert_weights(self.weights, self.fp8_weights)
            else:
                quantize_expert_weight_slots(self.weights, self.fp8_weights, updated_slots)
            self.fp8_refreshes += 1
        return copied

    @staticmethod
    def _normal_timing_event():
        try:
            return torch.musa.Event(enable_timing=True)
        except (TypeError, RuntimeError):
            return torch.musa.Event()

    def _normal_event_reset(self):
        if self.normal_event_timeline_enabled:
            self.normal_event_seq += 1
            self._normal_events = {"seq": self.normal_event_seq, "layer": getattr(self, "diagnostic_layer", None)}

    def _normal_event_mark(self, name, stream=None):
        if not self.normal_event_timeline_enabled or self._normal_events is None:
            return
        event = self._normal_timing_event()
        if stream is None:
            stream = torch.musa.current_stream(self.device)
        event.record(stream)
        self._normal_events[name] = event

    @staticmethod
    def _normal_event_elapsed(events, start, end):
        first, second = events.get(start), events.get(end)
        if first is None or second is None:
            return None
        try:
            value = float(first.elapsed_time(second))
        except (AttributeError, RuntimeError, TypeError):
            return None
        return value if value == value and value not in (float("inf"), float("-inf")) else None

    def _normal_event_finish(self):
        if not self.normal_event_timeline_enabled or self._normal_events is None:
            return None
        events = self._normal_events
        for event in events.values():
            if hasattr(event, "synchronize"):
                with contextlib.suppress(AttributeError, RuntimeError):
                    event.synchronize()
        p2p_ms = self._normal_event_elapsed(events, "p2p_start", "p2p_done")
        dispatch_ms = self._normal_event_elapsed(events, "dispatch_start", "dispatch_done")
        ffn_ms = self._normal_event_elapsed(events, "ffn_start", "ffn_done")
        wait_ms = self._normal_event_elapsed(events, "wait_start", "wait_done")
        first_use_ms = self._normal_event_elapsed(events, "p2p_start", "first_use")
        dispatch_start_from_p2p = self._normal_event_elapsed(events, "p2p_start", "dispatch_start")
        dispatch_done_from_p2p = self._normal_event_elapsed(events, "p2p_start", "dispatch_done")
        late = False
        hidden_ms = 0.0
        overlap_success = False
        if (p2p_ms is not None and dispatch_start_from_p2p is not None and dispatch_done_from_p2p is not None):
            overlap_start = min(p2p_ms, max(0.0, dispatch_start_from_p2p))
            overlap_end = min(p2p_ms, max(0.0, dispatch_done_from_p2p))
            hidden_ms = max(0.0, overlap_end - overlap_start)
            overlap_success = hidden_ms > 0.0
            late = p2p_ms > max(0.0, dispatch_done_from_p2p)
        elif p2p_ms is not None and first_use_ms is not None:
            overlap_success = 0.0 < first_use_ms < p2p_ms
            hidden_ms = first_use_ms if overlap_success else 0.0
            late = first_use_ms >= p2p_ms
        record = dict(seq=events.get("seq"),
                      layer=events.get("layer"),
                      p2p_start="p2p_start" in events,
                      p2p_done="p2p_done" in events,
                      dispatch_start="dispatch_start" in events,
                      dispatch_done="dispatch_done" in events,
                      ffn_start="ffn_start" in events,
                      first_use="first_use" in events,
                      ffn_done="ffn_done" in events,
                      p2p_ms=p2p_ms,
                      dispatch_ms=dispatch_ms,
                      ffn_ms=ffn_ms,
                      wait_ms=wait_ms,
                      hidden_ms=hidden_ms,
                      late=late,
                      overlap_success=overlap_success)
        self.normal_event_records.append(record)
        if self.normal_event_trace:
            print("PROBEEP_NORMAL_EVENT_TIMELINE " + json.dumps(record), flush=True)
        self._normal_events = None
        return record

    def reset_hotpath_counters(self):
        self.dynamic_plan_calls = 0
        self.static_plan_calls = 0
        self.replica_gpu_to_host_reads = 0
        self.placement_reuse_calls = 0
        self.native_normal_calls = 0
        self.balanced_compute_calls = 0
        self.normal_gate_calls = 0
        self.normal_gate_bypass_calls = 0
        self.normal_gate_hot_calls = 0
        self.normal_gate_batch_decision_calls = 0
        self.normal_gate_batch_reuse_calls = 0
        self.normal_prepare_input_overlap_calls = 0
        self.normal_gate_batch_reuse_safe = False
        self.normal_gate_last_decision = None
        self.normal_gate_last_load_ratio = None
        self.normal_gate_last_expert_ratio = None
        self.normal_gate_last_hot_share = None
        self.normal_gate_last_tokens_per_rank = None
        self.normal_gate_last_share_min_used = None
        # Seeded and reset per round: `getattr(..., None)` in the record builder
        # kept these safe from AttributeError, but a batch without a gate then
        # reported the *previous* batch's price as its own.
        self.normal_gate_last_predicted_gain_ms = None
        self.normal_gate_last_fixed_ms = None
        # key_used and planner_ms were emitted under `getattr(..., None)` while
        # never being seeded, so they could only ever hold a stale value from an
        # earlier round: the same attribution bug the price fields had.
        self.normal_gate_last_key_used = None
        self.normal_gate_last_planner_ms = None
        self.normal_gate_last_share_min_raised = None
        self.normal_gate_last_share_min_vote = None
        self.normal_gate_last_predicted_gain_source = None
        self.normal_gate_last_hot_gate_table_sha256 = None
        self.normal_gate_last_overlap_routes = None
        self.normal_gate_last_gain_routes = None
        self.normal_gate_last_transfer_routes = None
        self.normal_gate_shared_plan_reuse_calls = 0
        self._normal_gate_histogram = None
        self._normal_counts_gate_no_migration = False
        self._normal_counts_gate_prefer_probeep = False
        for key in self.normal_stage_timings_ms:
            self.normal_stage_timings_ms[key] = 0.0
        for key in self.normal_stage_counters:
            self.normal_stage_counters[key] = 0

    def hotpath_counters(self):
        ns = getattr(self, "normal_route_ns", {})
        return {
            "normal_route_ns_owner":
            ns.get("owner", 0),
            "normal_route_ns_slots":
            ns.get("slots", 0),
            "normal_route_ns_cached":
            ns.get("cached", 0),
            "normal_route_ns_map":
            ns.get("map", 0),
            "dynamic_plan_calls":
            self.dynamic_plan_calls,
            "static_plan_calls":
            self.static_plan_calls,
            "replica_gpu_to_host_reads":
            self.replica_gpu_to_host_reads,
            "static_plan_count":
            len(self.static_plans),
            "placement_reuse_calls":
            self.placement_reuse_calls,
            "native_normal_calls":
            self.native_normal_calls,
            "balanced_compute_calls":
            self.balanced_compute_calls,
            "normal_gate_calls":
            self.normal_gate_calls,
            "normal_gate_bypass_calls":
            self.normal_gate_bypass_calls,
            "normal_gate_hot_calls":
            self.normal_gate_hot_calls,
            "normal_gate_batch_decision_calls":
            self.normal_gate_batch_decision_calls,
            "normal_gate_batch_reuse_calls":
            self.normal_gate_batch_reuse_calls,
            "normal_prepare_input_overlap_calls":
            self.normal_prepare_input_overlap_calls,
            "normal_gate_batch_reuse_safe":
            self.normal_gate_batch_reuse_safe,
            "normal_gate_last_decision":
            self.normal_gate_last_decision,
            "normal_gate_last_load_ratio":
            self.normal_gate_last_load_ratio,
            "normal_gate_last_expert_ratio":
            self.normal_gate_last_expert_ratio,
            "normal_gate_last_overlap_routes":
            self.normal_gate_last_overlap_routes,
            "normal_gate_last_gain_routes":
            self.normal_gate_last_gain_routes,
            "normal_gate_last_transfer_routes":
            self.normal_gate_last_transfer_routes,
            "normal_gate_last_hot_share":
            getattr(self, "normal_gate_last_hot_share", None),
            "normal_gate_last_tokens_per_rank":
            getattr(self, "normal_gate_last_tokens_per_rank", None),
            "normal_gate_last_share_min_used":
            getattr(self, "normal_gate_last_share_min_used", None),
            # What the tighten-only vote decided and the threshold it raised:
            # without these the record shows a bypass but not its cause, and a
            # cell where the planner stopped being entered after eight batches
            # reads exactly like a cell where the gate never fired.
            "normal_gate_last_share_min_raised":
            getattr(self, "normal_gate_last_share_min_raised", None),
            "normal_gate_last_share_min_vote":
            getattr(self, "normal_gate_last_share_min_vote", None),
            # Provenance of the price above: a route-histogram bound is not a
            # realized net, and DEF-0001 is precisely about the difference.
            "normal_gate_last_predicted_gain_source":
            getattr(self, "normal_gate_last_predicted_gain_source", None),
            # Which revision of the calibrated surface produced that
            # threshold.  Without it a cell cannot be shown to have run on
            # the intended profile: two revisions can share model_key and
            # measured_at while bucketing on different token units.
            "normal_gate_last_hot_gate_table_sha256":
            getattr(self, "normal_gate_last_hot_gate_table_sha256", None),
            # Priced inputs behind the admission decision; getattr defaults
            # them to None so an older runtime still reports honestly.
            "normal_gate_last_predicted_gain_ms":
            getattr(self, "normal_gate_last_predicted_gain_ms", None),
            "normal_gate_last_fixed_ms":
            getattr(self, "normal_gate_last_fixed_ms", None),
            # Submit-to-decision interval for the gate that priced this
            # layer: the last per-round field the review asks for.
            "normal_gate_last_planner_ms":
            getattr(self, "normal_gate_last_planner_ms", None),
            # Which profile key served the threshold: the strict key when the
            # table has one for this model and card, the shape key otherwise.
            "normal_gate_last_key_used":
            getattr(self, "normal_gate_last_key_used", None),
            "normal_gate_shared_plan_reuse_calls":
            self.normal_gate_shared_plan_reuse_calls,
            "normal_gate_model":
            self.normal_gate_model,
            "normal_no_migration_fast_exit":
            self.normal_no_migration_fast_exit,
            "normal_stage_counters":
            dict(self.normal_stage_counters),
            "normal_stage_timings_ms":
            dict(self.normal_stage_timings_ms),
            "normal_layer_wall_ms":
            round(self.normal_layer_wall_ms, 3),
            "normal_layer_wall_calls":
            self.normal_layer_wall_calls,
            # Same defect as the prefetch timeline (fix 0138): the list is
            # append-only, so copying all of it into every per-layer record
            # makes the record grow with the number of executed layers.  The
            # count and a bounded tail carry the information; the full list
            # is behind an explicit request.
            "normal_event_record_count":
            len(self.normal_event_records),
            "normal_event_records": (list(self.normal_event_records)
                                     if os.environ.get("PROBEEP_NORMAL_EVENT_AUDIT_FULL") == "1" else list(self.normal_event_records[-8:])),
            "last_execution_mode":
            self.last_execution_mode
        }

    def _normal_plan_timing(self, **fields):
        """One line per layer with where the plan's host time went.

        Off by default: this is a diagnosis instrument, not a fast path.  The
        numbers it prints are what decides which part of `plan()` to vectorise,
        instead of guessing from a wall clock.

        The switch file can also turn it on (`plan_timing`), because the
        scheduler processes do not inherit the launcher environment: an A/B run
        that flipped the planner mode per cell could otherwise never see the
        planner's own milliseconds.  The answer comes from the same mtime-cached
        switch the plan mode reads, so the enabled path adds no syscall.
        """
        if (os.environ.get('PROBEEP_PLAN_TIMING', '0') != '1') and (str(cross_plan_switch().get('plan_timing') or '0') != '1'):
            return
        payload = {}
        for key, value in fields.items():
            # `segments` is a per-stage dict; everything else is milliseconds.
            if isinstance(value, dict):
                payload[key] = {name: round(float(millis), 3) for name, millis in value.items()}
            else:
                payload[key] = round(float(value), 3)
        print(
            "SGLANG_NORMAL_PLAN_TIMING " + json.dumps(
                dict(
                    rank=self.rank,
                    layer=getattr(self, "diagnostic_layer", None),
                    # A device-to-host readback drains the stream, so its count is what
                    # separates "the decision is cheaper" from "the decision moved".
                    readbacks=getattr(self, "replica_gpu_to_host_reads", -1),
                    mode=self._cross_server_plan_mode(),
                    **payload),
                sort_keys=True),
            flush=True)

    def _normal_stage_timing(self, stage, started):
        """Record host enqueue wall time only when explicitly audited.

        The normal path stays free of timing calls by default.  These values
        describe Python/control-plane enqueue time, not device kernel time;
        enabling the audit is therefore safe for mechanism diagnosis but not
        a performance benchmark setting.
        """
        if os.environ.get("PROBEEP_NORMAL_STAGE_TIMING", "0") == "1":
            self.normal_stage_timings_ms[stage] += (time.perf_counter() - started) * 1000.0

    def _normal_copy_price_events_start(self):
        """Capture CPU control only; this window never proves copy landing."""
        context = getattr(self, "_normal_frame_context", None)
        if not getattr(self, "_normal_copy_price_enabled", True) or context is None:
            return None
        phase = "reuse" if getattr(self, "_normal_plan_cache_hit", False) else "plan"
        deferred = (self.uses_cross_server_now() and os.environ.get("PROBEEP_CROSS_SERVER_ASYNC", "0") == "1"
                    and getattr(self, "gpu_replica_cache", None) is None and getattr(self, "normal_prefetch_cache", None) is None)
        began = getattr(self, "_normal_plan_started_ns", None)
        return dict(context=context, phase=phase, deferred=deferred, started_ns=time.perf_counter_ns() if began is None else began)

    def _normal_copy_price_events_finish(self, window, copied):
        if window is None:
            return
        report = getattr(self, "normal_admission_report", None)
        if window["deferred"] or report is not None and report.get("new_transfers") == 0:
            elapsed = (time.perf_counter_ns() - window["started_ns"]) / 1e6
            self._normal_frame_observations().observe_control((window["context"], window["phase"]), elapsed)

    def _normal_observe_landed_copy(self, state, completed):
        """Record an actual retired data-plane frame once, never its enqueue."""
        if (state.get("copy_cost_observed", False) or state.get("posting_complete") is not True
                or state.get("works_confirmed") is not True):
            return
        state["copy_cost_observed"] = True
        context = state.get("copy_cost_context")
        began = state.get("copy_cost_started_at")
        if context is None or began is None:
            return
        copied = sum(item[3] for item in completed)
        if copied > 0:
            # Work and its completion event were both observed before this
            # call. This includes real staging/communication/retirement cost,
            # not a claim of pure GPU or NIC bandwidth time.
            elapsed = (time.monotonic() - began) * 1000.0
            self._normal_accept_copy_cost(context, state.get("copy_cost_plane"), copied, elapsed)

    def _cross_publish_cost_plane(self, transfers):
        ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
        planes = {
            "cross" if int(destination) // ranks_per_server != (int(expert) // self.home) // ranks_per_server else "intra"
            for destination, _slot, expert in transfers
        }
        # One elapsed frame cannot identify two different physical link prices.
        return next(iter(planes)) if len(planes) == 1 else None

    def _normal_accept_copy_cost(self, context, plane, copied, elapsed):
        if context is None or plane not in ("intra", "cross"):
            return
        observations = self._normal_frame_observations()
        if not observations.observe_copy((context, plane), copied, elapsed):
            return
        frame_ms = observations.copy_ms((context, plane), copied)
        if (frame_ms is None or os.environ.get("PROBEEP_NORMAL_COPY_PRICE", "1") != "1"):
            return
        bank_bytes = self._normal_bank_bytes()
        copies = float(copied) / bank_bytes if bank_bytes else 0.0
        entry = self._normal_copy_price_store().get(plane)
        previous = entry["price_ms"] if entry is not None and entry["context"] == context else None
        price = hot_gate_endogenous.copy_price_ms(frame_ms, copies, previous=previous)
        if price is not None:
            self._normal_copy_price_store()[plane] = dict(context=context, price_ms=price, copies=copies)

    def _normal_bank_bytes(self):
        """Bytes one expert bank occupies in the transfer layout."""
        cached = getattr(self, "_normal_bank_bytes_cached", None)
        if cached:
            return cached
        banks = getattr(self, "fp8_transfer_banks", None)
        if not banks:
            return 0
        home = max(1, int(getattr(self, "home", 1) or 1))
        total = 0
        for weights, scales in banks[0]:
            total += (int(weights.numel()) // home * int(weights.element_size()))
            total += int(scales.numel()) // home * int(scales.element_size())
        self._normal_bank_bytes_cached = total
        return total

    def _normal_frame_observations(self):
        observations = getattr(self, "_normal_frame_costs", None)
        if observations is None:
            observations = QualifiedFrameCosts(window=int(os.environ.get("PROBEEP_GAIN_FLOOR_WINDOW", "32")),
                                               min_samples=int(os.environ.get("PROBEEP_GAIN_FLOOR_MIN_SAMPLES", "8")))
            self._normal_frame_costs = observations
        return observations

    def _cross_server_enabled_now(self):
        """Whether the cross-server path is armed for the current layer.

        The banks and the cache are sized once from the construction-time
        capability, so this can only narrow it: the arm itself is re-read from
        the switch file, which is the single surface that changes within a run.
        Every rank reads the same file, so the publish gate stays collective-
        uniform.
        """
        if not getattr(self, "normal_cross_server_enabled", False):
            return False
        # The benchmark's no-admit arm is a true single-variable control: it
        # must stay on the ordinary ProbeEP executor while forbidding replica
        # admission.  Leaving the cross capability armed here made the
        # no-admit arm enter an empty cross-server publish collective after its
        # FFN consumer, which could deadlock the first timed A cell even though
        # no bytes were supposed to move.  Read the control-plane state at the
        # same layer boundary as the migration switch so all ranks select the
        # same data plane and collective sequence.
        try:
            from . import benchmark_toggle
            if benchmark_toggle.admission_disabled():
                return False
        except (ImportError, RuntimeError):
            pass
        return cross_server_migration_switch() == "1"

    def uses_cross_server_now(self):
        """Whether this layer owns the cross-server data plane.

        A bounded `PROBEEP_NORMAL_LAYER_LIMIT` probe reserves later layers for
        the same-node IPC/prefetch plane.  The layer ordinal is collective-
        uniform, so every rank selects the same plane for the same layer.
        """
        return cross_server_layer_enabled(self._cross_server_enabled_now(), getattr(self, "normal_moe_layer_index", 0))

    def _cross_server_plan_mode(self):
        """Select cross-server planning mode: `device` (Method 2), `async_lag1` (Method 1), or `python`."""
        return cross_server_plan_mode()

    def _ensure_lag1_cross_planner(self):
        lag1 = getattr(self, "_lag1_cross_planner", None)
        if lag1 is None:
            lag1 = AsyncLag1CrossPlanner(self.world, self.home, self.slots, self.device)
            self._lag1_cross_planner = lag1
        return lag1

    def _cross_ready_mask_device(self, replica_expert):
        """Match placement against completed expert/version stamps on device."""
        replica_slots = max(0, int(self.slots) - int(self.home))
        ready = getattr(self, "_cross_ready_slots", None)
        published = getattr(self, "_cross_ready_experts", {})
        version = getattr(getattr(self, "cache", None), "weight_version", None)
        key = (frozenset(ready or ()), tuple(sorted(published.items())), version)
        if getattr(self, "_cross_ready_mask_key", None) != key:
            experts = torch.full((int(self.world), replica_slots), -1, dtype=torch.int32, device="cpu")
            for destination, slot in ready or ():
                index = int(slot) - int(self.home)
                stamp = published.get((destination, slot))
                if (0 <= destination < self.world and 0 <= index < replica_slots and stamp is not None and stamp[1] == version):
                    experts[destination, index] = int(stamp[0])
            self._cross_ready_expert_tensor = experts.to(device=self.device)
            self._cross_ready_mask_tensor = (experts >= 0).to(device=self.device)
            self._cross_ready_mask_key = key
        return (self._cross_ready_mask_tensor & (replica_expert == self._cross_ready_expert_tensor))

    def _cross_admitted_mask_device(self):
        """Cached boolean tensor `[world, experts]` on `self.device`, or None."""
        admitted = getattr(self, "_normal_cross_admitted", None)
        if admitted is None:
            return None
        key = frozenset(admitted)
        if (getattr(self, "_cross_admitted_mask_key", None) == key and getattr(self, "_cross_admitted_mask_tensor", None) is not None):
            return self._cross_admitted_mask_tensor
        experts = max(1, int(self.world) * int(self.home))
        mask = torch.zeros((int(self.world), experts), dtype=torch.bool, device="cpu")
        for dest, exp in key:
            if 0 <= int(dest) < int(self.world) and 0 <= int(exp) < experts:
                mask[int(dest), int(exp)] = True
        tensor = mask.to(device=self.device)
        self._cross_admitted_mask_key = key
        self._cross_admitted_mask_tensor = tensor
        return tensor

    def _cross_admit_from_device(self, placed_t):
        """Price cross-rack rows when `PROBEEP_CROSS_SERVER_PRICE=1`."""
        rows = placed_t.cpu().tolist()
        self._cross_admit_replicas_host = tuple(tuple(row) for row in rows)
        return self._normal_cross_admit(rows)

    def _normal_cross_assigned(self, requested, demand=None):
        """Token demand per cross replica slot, from the all-gathered counts.

        The kernel's slot counts only describe its own assignment, so every
        python-placed cross row would price as "0 tokens".  The demand is the
        number of tokens this destination routed to that expert, which the
        counts already hold.
        """
        home = int(self.home)
        slots = int(self.slots)
        world = int(self.world)
        # The caller may already have taken the host snapshot for the priced
        # cross decision.  Reusing it is important: reading the device matrix
        # twice (once for the per-destination assignment and once for the
        # owner-load vector) serializes the migration control path.
        if demand is None:
            demand = self.counts.cpu().tolist()
        assigned = [[0] * slots for _ in range(world)]
        filled = 0
        for destination, row in enumerate(requested):
            for index, expert in enumerate(row):
                if expert is None or int(expert) < 0:
                    continue
                expert = int(expert)
                slot = home + index
                if slot >= slots or destination >= world:
                    continue
                count = demand[destination][expert] if (destination < len(demand) and expert < len(demand[destination])) else 0
                if count > 0:
                    assigned[destination][slot] = int(count)
                    filled += 1
        return assigned, filled

    def _derive_cross_server_requests(self, requested, demand):
        """Optionally add a cross-server replica row for live routed demand."""
        self._cross_derived_demand = {}
        if os.environ.get("PROBEEP_CROSS_SERVER_DERIVE_PLACEMENT", "0") != "1":
            return requested
        ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
        if ranks_per_server <= 0:
            return requested
        if demand is None:
            raise ValueError("cross placement requires current planner demand")
        replica_slots = max(0, int(self.slots) - int(self.home))
        # `replica_expert` is stored as replica-only rows, while admission
        # indexes the corresponding assigned counts at `home + slot`.  Keep
        # that representation here; padding to the full slot count shifts the
        # derived expert to slot 16 and later indexes assigned[32].
        rows = []
        for row in requested:
            values = list(row)
            if len(values) >= int(self.slots):
                values = values[int(self.home):int(self.home) + replica_slots]
            values = values[:replica_slots]
            values.extend([-1] * max(0, replica_slots - len(values)))
            rows.append(values)
        self._cross_derived_demand = {}
        derived = []
        for destination, row in enumerate(rows[:int(self.world)]):
            server = destination // ranks_per_server
            candidates = []
            if destination < len(demand):
                for expert, count in enumerate(demand[destination]):
                    if int(count) <= 0:
                        continue
                    owner_server = (int(expert) // int(self.home)) // ranks_per_server
                    if owner_server != server:
                        candidates.append((int(count), int(expert)))
            if not candidates:
                continue
            candidates.sort(key=lambda item: (-item[0], item[1]))
            existing = set()
            for index in range(len(row)):
                value = row[index]
                if value is None or int(value) < 0:
                    continue
                value = int(value)
                if value in existing:
                    row[index] = -1
                else:
                    existing.add(value)
            choice = next((expert for _count, expert in candidates if expert not in existing), None)
            empty = next((index for index in range(len(row)) if int(row[index]) < 0), None)
            if choice is None or empty is None:
                continue
            row[empty] = choice
            demand_count = next((count for count, expert in candidates if expert == choice), 0)
            self._cross_derived_demand[(int(destination), int(choice))] = int(demand_count)
            derived.append((destination, int(self.home) + empty, choice, demand_count))
        if derived and getattr(self, "normal_cross_server_trace", False):
            print("SGLANG_CROSS_SERVER_DERIVED_PLACEMENT " + json.dumps(
                dict(rank=self.rank,
                     layer=getattr(self, "diagnostic_layer", None),
                     rows=len(derived),
                     pairs=[dict(destination=d, slot=s, expert=e, demand=n) for d, s, e, n in derived])),
                  flush=True)
        return rows

    def _normal_cross_admit(self, requested):
        """Price the cross-rack rows with the same selector as the intra gate.

        Returns the admitted `(destination, expert)` pairs, or None when this
        run has no price to price with.  Nothing here mutates the cache: the
        cross plane owns its own placement and route table.
        """
        if self.normal_admission is None or self.cache is None:
            # Say why, once per rank: a silent None here would look exactly like
            # "the gate priced everything out" in the log.
            if getattr(self, "normal_cross_server_trace", False) and self.rank == 0 \
                    and not getattr(self, "_normal_cross_admit_skip_reported", False):
                self._normal_cross_admit_skip_reported = True
                print("SGLANG_CROSS_SERVER_ADMIT_SKIP " + __import__("json").dumps(
                    dict(reason=("no_admission" if self.normal_admission is None else "no_cache"),
                         layer=getattr(self, "diagnostic_layer", None))),
                      flush=True)
            return None
        # Take one host snapshot for the whole admission decision.  The
        # assignment and the selector must see the same counts, and deriving
        # owner loads below from this snapshot avoids a second device reduction
        # plus host synchronization on every priced cross layer.
        demand = self.counts.cpu().tolist()
        assigned, filled = self._normal_cross_assigned(requested, demand)
        if filled <= 0:
            if getattr(self, "normal_cross_server_trace", False) and self.rank == 0 \
                    and not getattr(self, "_normal_cross_admit_skip_reported", False):
                self._normal_cross_admit_skip_reported = True
                print("SGLANG_CROSS_SERVER_ADMIT_SKIP " + __import__("json").dumps(
                    dict(reason="no_demand",
                         layer=getattr(self, "diagnostic_layer", None),
                         rows=[sum(1 for value in row if int(value) > 0) for row in requested][:4],
                         count_max=max((max(row) for row in demand), default=0))),
                      flush=True)
            return None
        from .expert_migration import admit_normal_replicas
        # `expert_counts` is the owner-load vector the selector checks against
        # its own per-rank sums: one entry per expert, not the per-destination
        # count matrix.  Passing the matrix raised "expert counts must match
        # owner loads" on the first priced layer (r168).
        owner_counts = [sum(int(row[expert]) for row in demand) for expert in range(int(self.world) * int(self.home))]
        # One gate for both links: `cross_only=False` prices the same-server
        # rows with `transfer_ms_local` and the remote rows with `transfer_ms`
        # inside one ranked selection, so the two planes cannot disagree about
        # which replica is worth its bytes.  Pricing only the remote rows left
        # every same-server row unpriced and therefore unrouted.
        _, report = admit_normal_replicas(self.cache,
                                          list(requested),
                                          assigned,
                                          owner_counts,
                                          getattr(self.cache, "weight_version", None),
                                          self._normal_admission_costs(),
                                          alignment=self.normal_alignment,
                                          cross_only=False,
                                          apply=False)
        pairs = {tuple(int(value) for value in item) for item in (report.get("admitted_pairs") or ())}
        ranks_per_server_gate = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
        split = dict(intra=0, cross=0)
        for destination, expert in pairs:
            if (int(expert) // int(self.home)) // ranks_per_server_gate == \
                    int(destination) // ranks_per_server_gate:
                split["intra"] += 1
            else:
                split["cross"] += 1
        self._normal_cross_admit_report = (dict(report, filled=filled) if report else None)
        if getattr(self, "normal_cross_server_trace", False) and self.rank == 0:
            print("SGLANG_CROSS_SERVER_ADMIT " + __import__("json").dumps(
                dict(layer=getattr(self, "diagnostic_layer", None),
                     filled=filled,
                     admitted=len(pairs),
                     admitted_intra=split["intra"],
                     admitted_cross=split["cross"],
                     candidates=(report or {}).get("candidate_count"),
                     net_gain_ms=(report or {}).get("predicted_net_gain_ms"),
                     min_gain_ms=(self.normal_admission or {}).get("min_gain_ms"),
                     floor_ms=(self._normal_admission_costs() or {}).get("min_gain_ms"))),
                  flush=True)
        return pairs

    def _normal_admission_costs(self):
        """This batch's price: the profile's terms with an endogenous floor.

        The floor is the only term the shipped profile could not know; the rest
        is already measured on this pair.  A cold start therefore charges
        exactly the profile floor, and a warm pair charges the spread it can
        actually resolve - one rule for intra-node and cross-rack alike.
        """
        costs = self.normal_admission
        if not costs:
            return costs
        adjusted = dict(costs)
        # The frozen world-16 profile predates the two-server field.  Keep the
        # selector's local/remote link split explicit whenever the cross plane
        # is active; otherwise ``select_critical_migrations`` defaults to the
        # whole EP world and prices a remote copy as an intra-node copy.
        if (getattr(self, "_normal_cross_server_active", False) and "ranks_per_node" not in adjusted):
            adjusted["ranks_per_node"] = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, self.world))))
        try:
            horizon = max(1, int(costs.get("horizon", 1) or 1))
        except (TypeError, ValueError):
            horizon = 1
        if (horizon <= 1 and "PROBEEP_NORMAL_ADMISSION_HORIZON" not in os.environ):
            reuses = float(getattr(self, "placement_reuse_calls", 0) or 0)
            plans = float(max(0, int(getattr(self, "eager_forward_count", 0) or 0) - int(getattr(self, "placement_reuse_calls", 0) or 0)))
            horizon = hot_gate_endogenous.reuse_horizon(reuses, plans)
            if horizon > 1:
                adjusted["horizon"] = horizon
        # Only completed copies from this demand class feed its noise floor.
        observations = self._normal_frame_observations()
        context = getattr(self, "_normal_frame_context", None)
        shipped = float(costs.get("min_gain_ms", 0.0) or 0.0)
        floor = max(observations.floor_ms((context, plane), fallback=shipped) for plane in ("intra", "cross"))
        counters = getattr(self, "normal_stage_counters", {})
        rounds = int(counters.get("plan_cache_consensus", 0))
        hits = int(counters.get("layout_cache_hit", 0))
        expected_replans = (max(1, math.ceil(1 + (horizon - 1) * max(0, rounds - hits) / rounds)) if rounds else horizon)
        plan_control = observations.control_ms((context, "plan"), 0.0, repetitions=expected_replans)
        expected_reuses = horizon - expected_replans
        reuse_control = (observations.control_ms((context, "reuse"), 0.0, repetitions=expected_reuses) if expected_reuses else 0.0)
        # Keep the calibrated total until every used phase has enough samples;
        # a warm hit still pays its real control work over the reuse horizon.
        control = (plan_control + reuse_control if plan_control > 0 and
                   (not expected_reuses or reuse_control > 0) else float(costs.get("control_ms", 0.0)))
        if control > float(costs.get("control_ms", 0.0)):
            adjusted["control_ms"] = control
        if floor > shipped:
            if os.environ.get("PROBEEP_NORMAL_GATE_TRACE", "0") == "1":
                print("SGLANG_NORMAL_GATE_FLOOR " + __import__("json").dumps(
                    dict(rank=self.rank,
                         layer=getattr(self, "diagnostic_layer", None),
                         shipped_ms=shipped,
                         floor_ms=floor,
                         source="qualified_copy_frames")),
                      flush=True)
            adjusted["min_gain_ms"] = floor
        return adjusted if adjusted != costs else costs

    def _normal_copy_plane(self):
        """Which link the next copy will use, as the price key.

        The same-node peer copy and the EP-group publish are different links and
        do not cost the same: on the 2p1d pair the fabric calibration measures
        1.015 ms for one 24 MiB bank across the link while a same-node window
        samples ~0.44 ms.  One scalar shared by both planes charged the cross
        plane with the cheapest local sample the machine had ever taken, which
        is how a 6511-route break-even came out for a 9171-route link.
        """
        return ("cross" if getattr(self, "_normal_cross_server_active", False) else "intra")

    def _normal_copy_price_store(self):
        store = getattr(self, "_normal_copy_cost_by_plane", None)
        if store is None:
            store = {"intra": None, "cross": None}
            self._normal_copy_cost_by_plane = store
        return store

    def _normal_gate_copy_price(self, plane=None):
        """Measured per-copy price of the plane this rank is about to use.

        `None` is not "free": the caller then prices the surface's own link
        term, which for the cross plane is the measured 1.015 ms calibration
        rather than a same-node sample.
        """
        if plane is None:
            plane = self._normal_copy_plane()
        entry = self._normal_copy_price_store().get(plane)
        context = getattr(self, "_normal_frame_context", None)
        return (entry["price_ms"] if entry is not None and context is not None and entry["context"] == context else None)

    def _normal_gate_copies(self, plane=None):
        if plane is None:
            plane = self._normal_copy_plane()
        entry = self._normal_copy_price_store().get(plane)
        context = getattr(self, "_normal_frame_context", None)
        return (entry["copies"] if entry is not None and context is not None and entry["context"] == context else 0.0)

    def _normal_measured_copy_price(self):
        """Return only completed physical-copy prices for this transport."""
        if os.environ.get("PROBEEP_NORMAL_COPY_PRICE", "1") != "1":
            return None
        return self._normal_gate_copy_price()

    def _normal_counts_cheap_gate(self):
        """Return true when the global count layout has no priced positive move.

        ``counts`` is already the globally gathered layout used by ProbeEP's
        planner. The shared admission policy prices credible critical-path
        relief with the selector's current transfer, control and minimum-gain
        costs; both gates must qualify the same demand before planning it.
        """
        self._normal_counts_gate_prefer_probeep = False
        if (not self.normal_counts_gate_enabled or self.normal_admission is None or self.planner is None
                or self.replica_policy == "owner_only"):
            return False
        counts_source = getattr(self, "_normal_counts_host", None)
        if counts_source is None:
            counts_source = getattr(self, "_local_price_counts", None)
        if counts_source is None:
            counts_source = (self.counts.detach().cpu() if os.environ.get("PROBEEP_NORMAL_COUNTS_CPU") == "1" else self.counts)
        # Price the same global demand and credible relief as the layout gate.
        # Owner excess alone can cover the copy price while the two available
        # replica slots cannot remove enough expert work to recover that cost.
        alignment = float(max(1, int(getattr(self, "normal_alignment", 1) or 1)))
        scheme = (os.environ.get("PROBEEP_ADMISSION_SCHEME", "endogenous") or "endogenous").strip().lower()
        try:
            overlap_factor = float(os.environ.get("PROBEEP_MOONEP_OVERLAP_FACTOR", str(hot_gate_endogenous.DEFAULT_OVERLAP_FACTOR)))
        except ValueError:
            overlap_factor = float(hot_gate_endogenous.DEFAULT_OVERLAP_FACTOR)
        costs = admission_policy.Costs.from_surface(self._normal_admission_costs(), plane=self._normal_copy_plane())
        require_priced = os.environ.get("PROBEEP_ADMISSION_PRICING", "1") != "0"
        warm = getattr(counts_source, '_probeep_warm_measurement', None)
        if (getattr(self, '_local_admit_agreed', False) and warm is not None and counts_source is self._local_price_counts
                and not self.normal_cross_server_enabled and warm[:5] == (id(self), self.cache.generation, alignment, self.home, self.slots)
                and admission_policy.gate_has_ready_replicas(self)):
            # With ready replicas, this decision is purely structural. Metrics
            # below still price the measured relief against this layer's costs.
            decision = warm[5]
        else:
            decision = admission_policy.decide(admission_policy.measure(counts_source.to(torch.float32).sum(dim=0),
                                                                        world=int(self.world),
                                                                        home=int(self.home),
                                                                        alignment=alignment,
                                                                        replica_slots=int(getattr(self, "slots", self.home))),
                                               costs=costs,
                                               min_tiles=1.0,
                                               require_priced=require_priced,
                                               has_ready_replicas=admission_policy.gate_has_ready_replicas(self),
                                               scheme=scheme,
                                               overlap_factor=overlap_factor)
        ms_per_route = costs.ms_per_route
        fixed_ms = costs.fixed_ms
        tile_gain = decision.tile_gain_routes
        # Expert-level concentration is the migration candidate.  Owner-only
        # spread without a hot expert still belongs on the cheaper no-planner
        # path.
        positive = decision.admit
        # The admit flag has to mean the same thing on every rank before any of
        # them enters the planner: a rank that plans while its peers take the
        # bypass path deadlocks the EP group on the planner all-gather.  The
        # inputs are already all-gathered counts, but the cost surface each rank
        # prices them with is local, so the *decision* is reduced too: admit if
        # any rank admits (everyone plans together), bypass only if every rank
        # agrees to bypass.
        if (dist.is_available() and dist.is_initialized() and getattr(self, "metadata", None) is not None):

            def _flag(value):
                # `decide()` returns tensors on the priced paths and plain bools
                # on the cheap ones; both carry the same meaning here.
                return bool(value.item()) if hasattr(value, "item") else bool(value)

            admit_flag = _flag(decision.admit)
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None and not getattr(self, "_local_admit_agreed", False):
                counters["gate_decision_all_reduce"] = (counters.get("gate_decision_all_reduce", 0) + 1)
            control = getattr(self, "reuse_metadata", None)
            # Keep the existing collective sequence, even if a caller has
            # supplied a completed host snapshot for local arithmetic.
            local_cpu_group = (not self.normal_cross_server_enabled and self.world == 8 and self.world * self.home == 256)
            if getattr(self, "_local_admit_agreed", False):
                if not admit_flag:
                    raise RuntimeError("current-layer admission proof differs from inner gate")
                admit_count, bypass_count = self.world, 0
            elif control is not None and (local_cpu_group or counts_source.device.type == "cpu"):
                # The same existing CPU group already certifies plan reuse.
                # One sum gives both counts, without a device flag round trip.
                flags = self._normal_plan_cache_vote
                flags.fill_(int(admit_flag))
                dist.all_reduce(flags, op=dist.ReduceOp.SUM, group=control)
                admit_count = int(flags.item())
                bypass_count = self.world - admit_count
            else:
                flags = torch.tensor([int(admit_flag), int(not admit_flag)], dtype=torch.int32, device=self.device)
                dist.all_reduce(flags, op=dist.ReduceOp.SUM, group=self.metadata)
                admit_count = int(flags[0].item())
                bypass_count = int(flags[1].item())
            if admit_count > 0:
                positive = True
                self.normal_gate_symmetric_admit = int(getattr(self, "normal_gate_symmetric_admit", 0)) + 1
            self._normal_gate_symmetric_bypass_all = (bypass_count >= int(getattr(self, "world", 1)))
            if bypass_count < int(getattr(self, "world", 1)):
                # At least one rank wants to keep planning, so nobody may skip.
                self.normal_gate_symmetric_plan = int(getattr(self, "normal_gate_symmetric_plan", 0)) + 1
        horizon = costs.horizon
        tile_gain_routes = float(tile_gain.item())
        gain_ms = float(decision.credible_routes.item()) * ms_per_route * horizon
        gate_bypass = not bool(positive.item() if hasattr(positive, "item") else positive)
        # The audit has to carry the quantities the threshold was a function of,
        # not just its outcome.  Without them a cell can only be explained with a
        # proxy, and the break-even surface in the admission profile cannot be
        # checked against what the gate actually saw.  `share_min_used` is the
        # bucket value the table returned, and `hot_share`/`tokens_per_rank` are
        # the collective inputs that selected that bucket.
        self._normal_counts_gate_metrics = dict(
            gain_ms=gain_ms,
            fixed_ms=fixed_ms,
            horizon=horizon,
            tile_gain_routes=tile_gain_routes,
            ms_per_route=ms_per_route,
            bypass=gate_bypass,
            tokens_per_rank=self._normal_gate_tokens_per_rank(),
            hot_share=self._normal_gate_hot_share(),
            share_min_used=self._normal_gate_share_min_used(),
            # The admission's own price for the same batch.  Recording it beside
            # the gate's estimate is what makes a mismatch visible: a bucket
            # whose gate gain is large and whose realized net gain is zero is
            # paying the planner for a decision it keeps refusing to make.
            realized_net_ms=None,  # No timed comparison at this boundary.
            admission_predicted_net_ms=getattr(self, "normal_gate_last_predicted_net_ms", None),
            realized_admitted=getattr(self, "normal_gate_last_admitted_count", None),
        )
        if gate_bypass:
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None:
                counters["counts_gate_gain_bound_bypass"] = (counters.get("counts_gate_gain_bound_bypass", 0) + 1)
            positive = False
        # A hot decision already needs one host-visible value.  Piggyback the
        # exact current global counts on that transfer so plan() can reuse only
        # this layer's matching placement without a second host sync.
        positive_value = bool(positive.item() if hasattr(positive, "item") else positive)
        # This is a transaction-local view. The layout cache owns a separate
        # persistent certificate; a second device clone is never consumed.
        self._normal_gate_counts_tensor = counts_source
        # Signature of the inputs the gate just saw.  Every rank derives it from
        # the same all-gathered decision, so equal signatures mean the layout
        # cannot have changed - which is what lets plan() skip its own counts
        # all-gather for this layer (addendum 147).
        # Coarse on purpose: `hot_share` moves by ~1e-3 every layer with the
        # live load, so a fine-grained value never matches and every layer falls
        # back to the device comparison this signature exists to avoid.  The
        # decision, a one-decimal share bucket and the batch's token count are
        # what decides whether the layout can be reused; a false hit costs one
        # stale placement, never a wrong result.
        gate_metrics = self._normal_counts_gate_metrics or {}
        tokens = getattr(self, "tokens", None)
        hot_share = gate_metrics.get("hot_share")
        tokens_per_rank = gate_metrics.get("tokens_per_rank")
        try:
            tokens = int(tokens) if tokens is not None else None
        except (TypeError, ValueError):
            tokens = None
        try:
            hot_share = round(float(hot_share), 1) if hot_share is not None else None
        except (TypeError, ValueError):
            hot_share = None
        try:
            tokens_per_rank = (int(round(float(tokens_per_rank))) if tokens_per_rank is not None else None)
        except (TypeError, ValueError):
            tokens_per_rank = None
        self._normal_gate_counts_key = (tokens, hot_share, tokens_per_rank, bool(positive_value))
        # Controlled skew is an experiment recipe, not a planner override.
        # A no-gain owner-only spread still has to take the cheaper path.
        if _runtime_fake_skew_percent() > 0 and positive_value:
            counters = getattr(self, "normal_stage_counters", None)
            if counters is not None:
                counters["counts_gate"] += 1
                counters["counts_gate_hot_path"] += 1
            return False
        counters = getattr(self, "normal_stage_counters", None)
        if counters is not None:
            counters["counts_gate"] += 1
        # P0 has only two pass-level paths: a positive migration candidate
        # enters ProbeEP planning; every no-benefit/low-geometry result returns
        # to the official DeepEP executor.  Do not select the ProbeEP balanced
        # data plane merely because its measured kernel slope is lower: that
        # still constructs the wrapper and pays its control-plane tax.
        if positive_value:
            if counters is not None:
                counters["counts_gate_hot_path"] += 1
            return False
        if counters is not None:
            counters["counts_gate_fast_path"] += 1
        return True

    def _normal_gate_tokens_per_rank(self):
        """Collective tokens per rank the gate bucketed on, or None."""
        value = getattr(self, "normal_gate_last_tokens_per_rank", None)
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _normal_gate_hot_share(self):
        """Measured hot share this batch, or None when it was not computed."""
        value = getattr(self, "normal_gate_last_hot_share", None)
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _normal_gate_share_min_used(self):
        """share_min the gate table returned for this batch, or None."""
        try:
            from .sglang_prefill import _LAST_GATE_BUCKET
        except Exception:
            return None
        # The bucket record carries both the answer and the bucket that gave it;
        # the key record only remembers which model_key answered.
        value = _LAST_GATE_BUCKET.get("share_min")
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _normal_imbalance_gate(self, *, batch_decision=None, batch_signature=None, histogram=None):
        """Return true when native normal dispatch can bypass ProbeEP planning.

        The gate checks owner-rank load and individual-expert load. A single
        hot expert can be hidden by an otherwise even owner total, while a
        balanced fake flow has only finite-sample variance at both levels. The
        histogram is retained for a hot decision so a rejected gate does not
        repeat the collective in plan().
        """
        if os.environ.get("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC") == "1":
            self._cross_async_diagnostic("gate_enter", batch_decision=batch_decision, batch_signature=batch_signature)
        if (not self.normal_imbalance_gate or self.planner is None or self.ffn_mode != "fp8" or self.replica_policy == "owner_only"):
            self.normal_gate_last_decision = None
            return False
        self.normal_gate_calls += 1
        if batch_decision is not None:
            if histogram is not None and not batch_decision:
                # The wrapper-level gate already built this layout histogram
                # before runtime construction. Preserve it for plan() so a
                # hot first layer does not launch a duplicate histogram.
                self._normal_gate_histogram = histogram
                self._normal_gate_planner_topk = self._planner_topk()
                self._normal_gate_ordinal_refresh = True
            # The first layer in a prefill batch performs the compact global
            # decision. Later layers reuse that result instead of launching a
            # histogram, collective, and device-to-host scalar conversion.
            # This is an optimization hint only: false sends the layer through
            # the existing planner, while true selects the official executor.
            self.normal_gate_batch_reuse_calls += 1
            # The wrapper only supplies a cached decision after the first
            # layer's rank-consistency check succeeded. Keep that fact on
            # every per-layer runtime so traces/counters reflect the actual
            # batch reuse contract instead of looking unsafe on later layers.
            self.normal_gate_batch_reuse_safe = batch_signature is not None
            balanced = bool(batch_decision)
            self.normal_gate_last_decision = balanced
            if balanced:
                # The wrapper agreed this decision across the EP group. Local
                # cached placement must not change which collective comes next.
                # The caller resolves current logical IDs through home slots;
                # invalidate cached routing before a later hot batch replans.
                self._normal_cross_server_active = False
                self._normal_cross_server_active_slots = 0
                self._normal_cross_has_choices = False
                self._normal_layout_cache_valid = False
                self._normal_route_cache_valid = False
                self._active_execution_routes = None
                self.normal_gate_bypass_calls += 1
            else:
                self.normal_gate_hot_calls += 1
            return balanced
        # Without an explicit layout decision, an existing virtual placement
        # still forces the planner path.  This branch is kept after the
        # batch-decision fast path so the batch hint is recorded consistently.
        if (self.normal_placement is not None or self._active_execution_routes is not None):
            self.normal_gate_last_decision = None
            return False
        self.normal_gate_batch_decision_calls += 1
        planner_topk = self._planner_topk()
        planner_histogram = histogram is None
        if histogram is None:
            histogram = self.planner.histogram(planner_topk)
        counters = getattr(self, "normal_stage_counters", None)
        if counters is not None:
            counters["histogram"] = counters.get("histogram", 0) + 1
        # A global expert matrix is only needed by the hot planner. For the
        # balanced fast path, each rank can estimate its local owner/expert
        # excess and then exchange one decision bit. This keeps the gate on
        # the layout's existing histogram stream without adding a 256-element
        # collective to every normal forward.
        local_counts = histogram.to(torch.float32)
        owner_loads = local_counts.view(self.world, self.home).sum(dim=1)
        mean_load = owner_loads.mean().clamp_min(1.0)
        max_load = owner_loads.max()
        expert_counts = local_counts
        mean_expert = expert_counts.mean().clamp_min(1.0)
        max_expert = expert_counts.max()
        if counters is not None:
            counters["metadata_owner_all_reduce"] = counters.get("metadata_owner_all_reduce", 0) + 1
        self._normal_gate_counts_ready = False
        self._normal_gate_histogram = histogram
        self._normal_gate_planner_topk = planner_topk
        # planner.histogram() also builds ordinal scratch. A histogram handed
        # in by the wrapper gate does not, so the planner can choose the
        # ordinal-only refresh in plan().
        self._normal_gate_ordinal_ready = planner_histogram
        alignment = int(getattr(self, "normal_alignment", 128))
        counters = getattr(self, "normal_stage_counters", None)
        if counters is not None:
            counters["gate_gain_estimate"] = counters.get("gate_gain_estimate", 0) + 1
        total_routes = local_counts.sum()
        overlap_routes = (total_routes - max_load).clamp_min(0)
        tile = float(max(1, int(alignment)))
        padded_owner = torch.ceil(owner_loads / tile) * tile
        padded_expert = torch.ceil(expert_counts / tile) * tile
        active = expert_counts > 0
        active_min = torch.where(active, padded_expert, padded_expert.max()).min()
        owner_spread = padded_owner.max() - padded_owner.min()
        expert_spread = padded_expert.max() - active_min
        positive_candidate = (owner_spread > 0) | (expert_spread > 0)
        enough_overlap = overlap_routes >= tile
        # This only decides whether exact per-expert admission is needed. It
        # never estimates migration count or substitutes for its cost model.
        bypass_t = (~positive_candidate) | (~enough_overlap)
        # All ranks must take the same branch before the official collective.
        # Fold a batch identity and token-shape check into the same reduction.
        # A layer-id heuristic alone is unsafe with DP scheduling: ranks can
        # enter different prefill batches at the same layer and then reuse a
        # decision across mismatched collectives. The first layer therefore
        # reuses only when every rank reports the same local batch sequence.
        # Token count remains diagnostic; the third payload carries the
        # all-rank overlap-route sum used by the tile-granularity gate.
        batch_id = int(batch_signature) if batch_signature is not None else -1
        token_count = int(self.tokens)
        decision = torch.stack((
            bypass_t.to(torch.int64),
            torch.tensor(token_count, device=self.device, dtype=torch.int64),
            overlap_routes.to(torch.int64),
            torch.tensor(batch_id, device=self.device, dtype=torch.int64),
            torch.tensor(batch_id * batch_id, device=self.device, dtype=torch.int64),
        ))
        decision_work = dist.all_reduce(decision, op=dist.ReduceOp.SUM, group=self.metadata, async_op=True)
        decision_work.wait()
        world = int(self.world)
        # Read the compact reduction once.  Calling ``item()`` for each field
        # makes MUSA insert one host synchronization per scalar even though
        # all five values are produced by the same collective.
        decision_values = [int(value) for value in decision.tolist()]
        overlap_sum = decision_values[2]
        overlap_threshold = max(1, int(alignment)) * world
        balanced = (decision_values[0] == world or overlap_sum < overlap_threshold)
        batch_sum = decision_values[3]
        batch_sum_sq = decision_values[4]
        same_batch = (batch_id >= 0 and batch_sum_sq * world == batch_sum * batch_sum)
        self.normal_gate_batch_reuse_safe = bool(same_batch)
        self.normal_gate_last_decision = balanced
        if getattr(self, "normal_gate_trace", False):
            gain_routes = torch.minimum((max_load - owner_loads.mean()).clamp_min(0), (max_expert - active_min).clamp_min(0))
            transfer_routes = torch.tensor(
                (float(self.normal_admission["transfer_ms"]) /
                 float(self.normal_admission["ms_per_route"]) if self.normal_admission is not None else 0.0),
                device=self.device,
            )
            metrics = torch.stack((
                max_load / mean_load,
                max_expert / mean_expert,
                overlap_routes,
                gain_routes,
                transfer_routes,
            )).tolist()
            (load_ratio, expert_ratio, overlap_value, gain_value, transfer_value) = metrics
            self.normal_gate_last_load_ratio = float(load_ratio)
            self.normal_gate_last_expert_ratio = float(expert_ratio)
            self.normal_gate_last_overlap_routes = float(overlap_value)
            self.normal_gate_last_gain_routes = float(gain_value)
            self.normal_gate_last_transfer_routes = float(transfer_value)
            # Calibration inputs: the share the gate compared, the per-rank
            # route count it should have segmented on, and the threshold it
            # applied.  Without these the table can only be fitted on proxies.
            self.normal_gate_last_hot_share = float(expert_ratio)
            try:
                counts = self.counts
                tokens_total = float(counts.sum().item())
                self.normal_gate_last_tokens_per_rank = int(tokens_total // max(1, int(getattr(self, "world", 1))))
            except Exception:
                self.normal_gate_last_tokens_per_rank = None
            # The gate already published the threshold it actually applied;
            # only fall back to the environment default when it did not, so the
            # audit never reports a value the decision did not use.
            if self.normal_gate_last_share_min_used is None:
                try:
                    self.normal_gate_last_share_min_used = float(os.environ.get("PROBEEP_NORMAL_HOT_MIN_SHARE", "128"))
                except ValueError:
                    self.normal_gate_last_share_min_used = None
        else:
            self.normal_gate_last_load_ratio = None
            self.normal_gate_last_expert_ratio = None
            self.normal_gate_last_overlap_routes = None
            self.normal_gate_last_gain_routes = None
            self.normal_gate_last_transfer_routes = None
            self.normal_gate_last_hot_share = None
            self.normal_gate_last_tokens_per_rank = None
            self.normal_gate_last_share_min_used = None
            self.normal_gate_last_predicted_gain_ms = None
            self.normal_gate_last_fixed_ms = None
            self.normal_gate_last_key_used = None
            self.normal_gate_last_planner_ms = None
            self.normal_gate_last_share_min_raised = None
            self.normal_gate_last_share_min_vote = None
            self.normal_gate_last_predicted_gain_source = None
        if (getattr(self, "normal_gate_trace", False) and self.rank == 0 and self.normal_gate_calls <= 2):
            print("PROBEEP_NORMAL_GATE " + json.dumps(
                dict(calls=self.normal_gate_calls,
                     model=getattr(self, "normal_gate_model", "layout_gain"),
                     load_ratio=self.normal_gate_last_load_ratio,
                     expert_ratio=self.normal_gate_last_expert_ratio,
                     overlap_routes=self.normal_gate_last_overlap_routes,
                     gain_routes=self.normal_gate_last_gain_routes,
                     transfer_routes=self.normal_gate_last_transfer_routes,
                     balanced=balanced)),
                  flush=True)
        if not balanced:
            # Only a hot decision needs the planner's per-rank count matrix.
            # This collective is deliberately deferred until plan(), so a
            # balanced native call returns after the compact reduction above.
            self._normal_gate_counts_ready = False
        if balanced:
            self.normal_gate_bypass_calls += 1
            if counters is not None:
                counters["gate_fast_path"] = counters.get("gate_fast_path", 0) + 1
            return True
        self.normal_gate_hot_calls += 1
        return False

    def prepare_dispatch(self):
        self._ensure_normal_route_map()
        self.execution_routes = self.route_map[self.routed]
        self.prepared_dispatch = prepare_masked_roundtrip(self.buffer,
                                                          self.source[:self.chunk_tokens],
                                                          self.execution_routes[:self.chunk_tokens],
                                                          self.chunk_tokens,
                                                          self.slots * self.world,
                                                          fp8=True)

    def prepare_ffn_input(self):
        packed, counts, handle, _ = self.prepared_dispatch
        self.prepared_dispatch = packed, counts, handle, dequantize_dispatch(packed, counts, self.masked_dequant)

    def compute(self):
        self._ensure_normal_route_map()
        if self.combined is None:
            if torch.musa.is_current_stream_capturing():
                raise RuntimeError("warm up combined scratch before graph capture")
            self.combined = torch.empty_like(self.source)
        routes = (self.execution_routes if self.dispatch_graph is not None else self.selected
                  if self.owner_direct_alias else self._active_execution_routes if self._active_execution_routes is not None else
                  (self.route_map[self.routed] if self.cache is not None else self.routed))
        combined = self.combined
        for begin in range(0, self.tokens, self.chunk_tokens):
            end = begin + self.chunk_tokens
            if self.ffn_mode == "fp8":
                combined[begin:end].copy_(
                    normal_fp8_roundtrip(
                        self.buffer,
                        self.source[begin:end],
                        routes[begin:end],
                        self.gates[begin:end],
                        self.fp8_weights,
                        world_size=self.world,
                        slots=self.slots,
                        activation=self.activation,
                        home_weights=self.home_fp8_weights,
                        replica_weights=self.replica_fp8_weights,
                        home_slots=self.home,
                        packed_home_w13=self.packed_home_w13,
                    ))
                continue
            if begin == 0 and self.dispatch_graph is not None:
                expected_m = (self.world * self.chunk_tokens * routes.size(1) + self.slots * self.world - 1) // (self.slots * self.world)
                combined[begin:end].copy_(
                    finish_masked_roundtrip(self.buffer,
                                            self.prepared_dispatch,
                                            routes[begin:end],
                                            self.gates[begin:end],
                                            self.weights,
                                            self.gate,
                                            self.up,
                                            self.down,
                                            expected_m,
                                            activation=self.activation))
                continue
            combined[begin:end].copy_(
                masked_roundtrip(self.buffer,
                                 self.source[begin:end],
                                 routes[begin:end],
                                 self.gates[begin:end],
                                 self.weights,
                                 self.gate,
                                 self.up,
                                 self.down,
                                 self.chunk_tokens,
                                 self.world,
                                 self.activation,
                                 self.fp8_weights,
                                 dequantize_operator=self.masked_dequant))
        return combined

    def capture(self, activations, indices, gates, *, weight_version, plan_key=None):
        if plan_key is not None and (self.overlap_weights or self.migration_budget is not None or self.replan_interval > 1):
            raise ValueError("guarded migration requires dynamic route buffers")
        if self.data_graph is not None:
            raise RuntimeError("expert graphs already captured")
        self.stage(activations, indices, gates)
        for _ in range(3):
            self.plan(plan_key)
            static = self.static_plans.get(plan_key) if plan_key is not None else None
            self._active_static_plan_key = plan_key
            self.sync_weights(weight_version, static.replicas_host if static else None)
            if os.environ.get("PROBEEP_NORMAL_SYNC_AFTER_MIGRATION") == "1":
                self.stream.synchronize()
            expected = self.compute()
        torch.musa.synchronize(self.device)
        expected = expected.clone()
        self.data_graph = torch.musa.MUSAGraph()
        if plan_key is not None:
            self.plan_graph = torch.musa.MUSAGraph()
            self._captured_plan_key = plan_key
            with torch.musa.graph(self.plan_graph, stream=self.stream, capture_error_mode="relaxed"):
                # A fixed plan only copies immutable route tensors. Dynamic
                # planner kernels and collectives are not capture-safe.
                self.plan(plan_key)
        else:
            # Dynamic planning stays outside capture; the data graph consumes
            # the route buffers produced by the eager planner.
            self.plan_graph = None
        if self.overlap_weights:
            self.dispatch_graph = torch.musa.MUSAGraph()
            with torch.musa.graph(self.dispatch_graph, stream=self.stream, capture_error_mode="relaxed"):
                self.prepare_dispatch()
            self.dequant_graph = torch.musa.MUSAGraph()
            with torch.musa.graph(self.dequant_graph, stream=self.stream, capture_error_mode="relaxed"):
                self.prepare_ffn_input()
        with torch.musa.graph(self.data_graph, stream=self.stream, capture_error_mode="relaxed"):
            self.output = self.compute()
        output, _ = self.forward(activations, indices, gates, weight_version=weight_version, plan_key=plan_key)
        torch.musa.synchronize(self.device)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)

    def forward(self, *args, **kwargs):
        if getattr(self, "_normal_host_writer_failed", False):
            raise RuntimeError("failed host replica writer cannot re-enter")
        samples_path = diagnostic_samples_path()
        started = (time.perf_counter() if diagnostic_wall_timing() or samples_path else None)
        sampled = None
        if started is not None and samples_path:
            sampled = self._layer_wall_sampler()
            before = dict(self.normal_stage_timings_ms)
        try:
            return self._forward_impl(*args, **kwargs)
        finally:
            if started is not None:
                elapsed = time.perf_counter() - started
                self.normal_layer_wall_ms += elapsed * 1000.0
                self.normal_layer_wall_calls += 1
                self._normal_wall_since_print_ms = (getattr(self, "_normal_wall_since_print_ms", 0.0) + elapsed)
                self._normal_wall_since_print_n = (getattr(self, "_normal_wall_since_print_n", 0) + 1)
                if sampled is not None:
                    record = layer_wall_record(seq=self.normal_layer_wall_calls,
                                               mode=getattr(self, "last_execution_mode", "?"),
                                               wall_ms=elapsed * 1000.0,
                                               before=before,
                                               after=dict(self.normal_stage_timings_ms))
                    # One file per node holds eight ranks; the rank keeps the
                    # samples separable after collection.
                    record["rank"] = getattr(self, "rank", -1)
                    sampled.add(record)

    def _layer_wall_sampler(self):
        """One sampler per runtime; the env check stays off the layer itself."""
        sampler = getattr(self, "_layer_wall_sampler_cache", None)
        path = diagnostic_samples_path()
        if sampler is not None and getattr(sampler, "path", None) == type(sampler.path)(path):
            return sampler
        sampler = LayerWallSampler(path)
        self._layer_wall_sampler_cache = sampler
        return sampler

    def _forward_impl(self,
                      activations,
                      indices,
                      gates,
                      *,
                      weight_version,
                      plan_key=None,
                      migration_estimate=None,
                      native_forward=None,
                      collect_migration_bytes=True,
                      prepare_input=None,
                      normal_gate_decision=None,
                      normal_gate_batch_signature=None,
                      normal_gate_histogram=None,
                      normal_gate_counts=None,
                      normal_gate_shared_plan=None,
                      normal_gate_counts_handoff=None,
                      normal_gate_no_migration=False,
                      normal_reuse_certificate=None,
                      normal_reuse_batch_id=None,
                      normal_reuse_layer_id=None):
        self._incoming_local_counts = None
        self._incoming_vote_proof = (False, False)
        self._local_price_counts = None
        self._normal_root_proposal_hit = False
        self._normal_counts_host_handoff_used = False
        self._normal_gate_counts_mirror_epoch = None
        if normal_gate_counts_handoff is not None and (type(normal_gate_counts_handoff) is not CountsHostHandoff
                                                       or normal_gate_counts is None):
            raise ValueError("normal counts handoff requires its certified device counts")
        certificate_reuse = None
        if normal_reuse_certificate is not None:
            if (native_forward is None or self.data_graph is not None or self.ffn_mode != "fp8" or plan_key is not None
                    or prepare_input is not None or normal_gate_decision is not False
                    or getattr(self, "normal_prefetch_cache", None) is not None):
                raise ValueError("batch reuse certificate requires eager hot native execution")
            if (activations.ndim != 2 or indices.ndim != 2 or gates.shape != indices.shape or indices.shape[0] != activations.shape[0]):
                raise ValueError("batch reuse certificate input shape is invalid")
            certificate_reuse = normal_reuse_certificate.consume(self,
                                                                 batch_id=normal_reuse_batch_id,
                                                                 layer_id=normal_reuse_layer_id,
                                                                 weight_version=weight_version,
                                                                 input_shape=(activations.shape[0], activations.shape[1], indices.shape[1]))
        getattr(self, "_normal_event_reset", lambda: None)()
        prefetch_cache = getattr(self, "normal_prefetch_cache", None)
        if prefetch_cache is not None:
            reuse_validation = (self.replan_interval != 1 and os.environ.get("PROBEEP_NORMAL_ALLOW_PREFETCH_REUSE", "0") == "1")
            if (native_forward is None or self.data_graph is not None or self.ffn_mode != "fp8"
                    or (self.replan_interval != 1 and not reuse_validation) or plan_key is not None or normal_gate_no_migration
                    or self.normal_admission is None or normal_gate_decision is True):
                raise ValueError("prefetch requires fresh eager per-layer counts and a hot gate decision")
        if prepare_input is not None and (native_forward is None or self.data_graph is not None or self.replan_interval != 1):
            raise ValueError("overlapped input preparation requires fresh eager native execution")
        if self.normal_admission is not None and (native_forward is None or self.data_graph is not None):
            raise ValueError("cost-admitted normal routes require the eager native executor")
        if self.data_graph is None:
            if self.ffn_mode != "fp8" or plan_key is not None:
                raise RuntimeError("capture expert graphs before BF16 forward")
            # A priced wrapper gate has already produced the globally agreed
            # layout counts for this exact batch.  Mark that handoff as
            # authoritative so plan() does not run its second per-layer
            # admission vote.  The vote is only a fallback for callers that
            # enter the runtime without the wrapper gate.
            # A hot wrapper decision is only a layout candidate.  When it
            # hands the already-gathered counts to the runtime, let the
            # priced counts gate recheck the actual credible relief before
            # entering the planner.  The wrapper's optimistic share bound was
            # observed to admit batches whose planner returned zero transfers;
            # treating that bound as authoritative paid the full ProbeEP
            # control plane while still running the official executor.
            # Balanced decisions and batch-reuse decisions retain their
            # authoritative fast path because they carry no fresh counts.
            self._normal_gate_decision_authoritative = ((normal_gate_counts is not None and normal_gate_decision is not False)
                                                        or (normal_gate_counts is None and normal_gate_decision is False
                                                            and normal_gate_batch_signature is not None))
            # The normal FP8 path is deliberately eager: DeepEP's normal
            # dispatch/combine collectives are not captured here, while the
            # MATE FFN consumes their received FP8 layout directly.
            stage_started = time.perf_counter()
            self.stage(activations, indices, gates, borrow_inputs=native_forward is not None)
            # Time the input staging too: everything the layer does before the
            # executor was invisible to the stage counters, and that is where the
            # remaining gap against DeepEP has to be, since the executor call
            # itself is the same `native_forward` both arms use (addendum 152).
            getattr(self, "_normal_stage_timing", lambda *_: None)("input_stage", stage_started)
            # Native normal dispatch already has the original expert layout.
            # For balanced traffic, running ProbeEP's planner, admission and
            # cache control plane only to discover that no migration is useful
            # is pure overhead. The gate pays one histogram and compact
            # expert-count all-reduce, then delegates to the official DeepEP
            # executor without entering ProbeEP's metadata/cache plane.
            # When the wrapper supplied a hot layout histogram while the
            # runtime imbalance gate is disabled (the prefetch configuration),
            # retain it for plan().  Otherwise the planner would launch the
            # same global histogram/all-gather input a second time even though
            # the batch gate already produced the exact local expert counts.
            # The planner may still refresh its separate ordinal scratch below.
            if (normal_gate_histogram is not None and normal_gate_decision is False and not self.normal_imbalance_gate
                    and self.planner is not None):
                expected_histogram = (self.counts.shape[1], )
                if (tuple(normal_gate_histogram.shape) != expected_histogram or normal_gate_histogram.dtype != self.counts.dtype
                        or normal_gate_histogram.device != self.counts.device):
                    raise ValueError("cached normal gate histogram shape/device mismatch")
                self._normal_gate_histogram = normal_gate_histogram
                self._normal_gate_planner_topk = self._planner_topk()
                self._normal_gate_ordinal_refresh = True
                # The wrapper gate uses a fixed-size scatter histogram and
                # therefore has not populated the planner ordinal scratch.
                self._normal_gate_ordinal_ready = False
            gate = getattr(self, "_normal_imbalance_gate", None)
            if native_forward is not None and gate is not None and gate(
                    batch_decision=normal_gate_decision, batch_signature=normal_gate_batch_signature, histogram=normal_gate_histogram):
                self._normal_gate_counts_ready = False
                self._normal_gate_histogram = None
                self._normal_gate_planner_topk = None
                self._normal_gate_ordinal_ready = False
                self.eager_forward_count += 1
                self.placement_age = 1
                self.native_normal_calls += 1
                self.last_execution_mode = "official_normal_imbalance_gate"
                # note (Codex): The native executor includes replica slots even
                # when bypassing planning; global expert IDs are not slot IDs.
                self._normal_no_migration = True
                # Everything between input staging and the executor call: the
                # hot branch is 3.1 ms per layer while its gate (0.17), planner
                # (0.19) and executor cannot both explain it (addendum 159).
                getattr(self, "_normal_stage_timing", lambda *_: None)("pre_dispatch", stage_started)
                dispatch_started = __import__("time").perf_counter()
                try:
                    output = native_forward(self.source, self.normal_route_ids(), self.gates)
                finally:
                    getattr(self, "_normal_stage_timing", lambda *_: None)("dispatch", dispatch_started)
                return output, 0
            if (normal_gate_counts is not None and self.planner is not None):
                # The first layer already completed the metadata all-gather.
                # Reuse its global count matrix for this layout instead of
                # launching another histogram/all-gather on every layer.  This
                # applies to both a hot decision (the planner needs the
                # counts) and a no-migration decision (the official executor
                # may consume them if the caller does not return early).
                if (tuple(normal_gate_counts.shape) != tuple(self.counts.shape) or normal_gate_counts.dtype != self.counts.dtype
                        or normal_gate_counts.device != self.counts.device):
                    raise ValueError("cached normal layout counts shape/device mismatch")
                if normal_gate_counts_handoff is not None:
                    owner = self.cross_readiness_metadata
                    if owner is None or normal_gate_counts_handoff.source is not normal_gate_counts:
                        raise ValueError("normal counts handoff does not match its producer")
                    epoch = 0 if owner.counts_epoch is None else owner.counts_epoch + 1
                    owner.import_counts_handoff(normal_gate_counts_handoff, self.counts, epoch=epoch)
                    self._normal_gate_counts_mirror_epoch = epoch
                    self._normal_counts_host_handoff_used = True
                else:
                    self.counts.copy_(normal_gate_counts)
                    self._incoming_local_counts = getattr(normal_gate_counts, "_probeep_local_snapshot", None)
                    self._incoming_vote_proof = getattr(normal_gate_counts, "_local_vote_proof", (False, False))
                self._normal_gate_counts_ready = True
                proof = getattr(normal_gate_counts, '_gate_ordinal', None)
                if proof is not None:
                    del normal_gate_counts._gate_ordinal
                    self._normal_gate_planner_topk, self._normal_gate_ordinal_ready = self.consume_gate_topk(proof, indices)
                else:
                    self._normal_gate_planner_topk = self._planner_topk()
                    self._normal_gate_ordinal_ready = False
                self._normal_gate_ordinal_refresh = not self._normal_gate_ordinal_ready
                if prepare_input is not None:
                    # There is no outstanding collective to overlap here, but
                    # the official executor still needs dispatch_a prepared
                    # before native_forward consumes the packed input.
                    prepare_input(self.source, self.selected, self.gates)
                    prepare_input = None
            # Reuse without a replan interval.  When the gate has already
            # established that this layout admits no migration, the placement
            # cannot change, so the per-layer plan() and sync_weights() do work
            # whose only possible effect is to produce the placement that is
            # already installed.  Measured cost of that work: planner 2.84 ms and
            # migration 2.11 ms per layer execution, 47 layers per pass, i.e.
            # ~233 ms of a 2100 ms pass paid for nothing.  The reuse path still
            # recomputes routes for the current tokens against the installed
            # placement, so a batch with different routes is still routed
            # correctly; only the placement decision is skipped.
            # Per batch, from the gate's own verdict for this batch: a
            # persisted flag would be wrong the moment a later batch does admit.
            no_admission_reuse = (os.environ.get("PROBEEP_NORMAL_REUSE_ON_NO_ADMISSION") == "1"
                                  and (normal_gate_no_migration or getattr(self, "_normal_counts_gate_no_migration", False))
                                  and self.eager_forward_count > 0)
            local_reuse = ((self.replan_interval > 1 and self.eager_forward_count > 0 and self.placement_age < self.replan_interval)
                           or no_admission_reuse) and (self.planner is not None and self.cache is not None and self.placement_generation
                                                       == self.cache.generation and self.placement_version == weight_version)
            # DP ranks can receive different token shapes. They must make one
            # collective-path decision before any rank enters cached routing;
            # otherwise one rank can enter the planner all-gather while another
            # skips it and deadlocks the EP group.
            if certificate_reuse is not None:
                if certificate_reuse and not local_reuse:
                    raise RuntimeError("batch reuse eligibility changed after its vote")
                reuse = certificate_reuse
            elif ((self.replan_interval > 1 or no_admission_reuse) and self.planner is not None and self.cache is not None):
                if (os.environ.get("PROBEEP_DP_FORCE_MAX_LEN", "0") == "1" and os.environ.get("PROBEEP_NORMAL_REUSE_ALIGNED", "1") == "1"):
                    # MAX_LEN makes every DP/EP rank execute the same token
                    # geometry and the planner publishes one global placement.
                    # All ranks therefore derive the same reuse predicate from
                    # local state; a per-layer MIN all-reduce plus host readback
                    # only serializes the hot path.
                    reuse = local_reuse
                else:
                    control_group = getattr(self, "reuse_metadata", None)
                    if control_group is not None:
                        reuse_vote = self._reuse_cpu_vote
                        reuse_vote.fill_(int(local_reuse))
                    else:
                        reuse_vote = torch.tensor(int(local_reuse), dtype=torch.int32, device=self.device)
                    dist.all_reduce(reuse_vote, op=dist.ReduceOp.MIN, group=control_group if control_group is not None else self.metadata)
                    reuse = bool(reuse_vote.item())
            else:
                reuse = False
            if reuse:
                # Recompute routes for the current token batch against the
                # last placement. This removes the repeated global histogram,
                # planner decision, and GPU-to-host replica readback while
                # preserving correctness for changed token routes.
                planner_topk = self._planner_topk()
                shared_route_state = getattr(self, "_normal_gate_shared_route_state", None)
                if getattr(self, "_normal_cross_server_active", False):
                    self._route_resident_cross_layout(planner_topk)
                elif shared_route_state is not None:
                    self.planner.route_cached_state(planner_topk, self.rank, self.planner_routed, shared_route_state, histogram_ready=False)
                    self.routed.copy_(self.planner_routed[:self.tokens])
                else:
                    self.planner.route_cached(planner_topk, self.rank, self.planner_routed)
                    self.routed.copy_(self.planner_routed[:self.tokens])
                self.placement_reuse_calls += 1
                copied = 0
            else:
                planner_started = __import__("time").perf_counter()
                if prepare_input is None:
                    plan_options = {"native_only": native_forward is not None}
                    if normal_gate_shared_plan is not None:
                        plan_options["shared_plan"] = normal_gate_shared_plan
                    self.plan(**plan_options)
                else:
                    self.normal_prepare_input_overlap_calls = (getattr(self, "normal_prepare_input_overlap_calls", 0) + 1)
                    plan_options = {"native_only": True, "prepare_input": prepare_input}
                    if normal_gate_shared_plan is not None:
                        plan_options["shared_plan"] = normal_gate_shared_plan
                    self.plan(**plan_options)
                getattr(self, "_normal_stage_timing", lambda *_: None)("planner", planner_started)
                if (getattr(self, "_normal_counts_gate_no_migration", False) and native_forward is not None
                        and self.normal_placement is None and self._active_execution_routes is None):
                    # The cheap count gate has already established that no
                    # priced positive migration exists.  The official normal
                    # executor can consume immutable home slots directly;
                    # do not enter sync_weights/cache/IPC or prefetch.
                    self._normal_no_migration = True
                    self.eager_forward_count += 1
                    self.placement_age = 1
                    self.native_normal_calls += 1
                    self.last_execution_mode = "official_normal_counts_gate"
                    # Everything between input staging and the executor call: the
                    # hot branch is 3.1 ms per layer while its gate (0.17), planner
                    # (0.19) and executor cannot both explain it (addendum 159).
                    getattr(self, "_normal_stage_timing", lambda *_: None)("pre_dispatch", stage_started)
                    dispatch_started = __import__("time").perf_counter()
                    try:
                        output = native_forward(self.source, self.normal_route_ids(), self.gates)
                    finally:
                        getattr(self, "_normal_stage_timing", lambda *_: None)("dispatch", dispatch_started)
                    return output, 0
                # Once the first layer has proved that the hot layout did not
                # admit a replica, all later runtimes can use their immutable
                # home-slot namespace.  Their weight banks are independent,
                # so this skips only the control-plane transaction; it never
                # shares cache or route-map storage across layers.
                if (normal_gate_no_migration and native_forward is not None and self.normal_placement is not None):
                    self._normal_no_migration = True
                    copied = 0
                    counters = getattr(self, "normal_stage_counters", None)
                    if counters is not None:
                        counters["no_migration_fast_exit"] += 1
                else:
                    migration_started = __import__("time").perf_counter()
                    copy_events = self._normal_copy_price_events_start()
                    sync_kwargs = dict(migration_estimate=migration_estimate, collect_migration_bytes=collect_migration_bytes)
                    if getattr(self, "_normal_cross_server_active", False):
                        # The planner of this layer already holds the placement
                        # as host rows; reading `self.replicas` back would drain
                        # the stream for a fact this rank just produced.
                        cross_host = getattr(self, "_cross_plan_replicas_host", None)
                        if cross_host is not None:
                            sync_kwargs["replicas_host"] = cross_host
                    copied = self.sync_weights(weight_version, **sync_kwargs)
                    self._normal_copy_price_events_finish(copy_events, copied)
                    if (copied and os.environ.get("PROBEEP_NORMAL_WAIT_REPLICA_COPY") == "1"):
                        self.gpu_replica_cache.ready.synchronize()
                    if (copied and os.environ.get("PROBEEP_NORMAL_SYNC_BEFORE_FFN") == "1"):
                        torch.musa.synchronize()
                    if (copied and os.environ.get("PROBEEP_NORMAL_SYNC_AFTER_MIGRATION") == "1"):
                        self.stream.synchronize()
                    getattr(self, "_normal_stage_timing", lambda *_: None)("migration", migration_started)
                if self.cache is not None:
                    self.placement_generation = self.cache.generation
                self.placement_version = weight_version
            # Refresh the owner after planning and synchronization so this
            # invocation finishes the bank before the next layer enters it.
            prefetch_cache = getattr(self, "normal_prefetch_cache", prefetch_cache)
            if getattr(self, "_normal_cross_server_active", False):
                if (prefetch_cache is not None and getattr(prefetch_cache, "consumer_active", False)):
                    # plan() still uses the prefetch cache's fused counts
                    # collective.  A cross-server layout bypasses its local
                    # consumer, so explicitly close that diagnostic bank before
                    # the next request can collect counts into it.
                    prefetch_cache.finish_consumption()
                prefetch_cache = None
            self.eager_forward_count += 1
            self.placement_age = self.placement_age + 1 if reuse else 1
            if native_forward is not None:
                self.native_normal_calls += 1
                report = getattr(self, "normal_admission_report", None) or {}
                admitted = int(report.get("admitted_count", 0) or 0)
                replicas_active = (bool(getattr(self, "_normal_cross_has_choices", False)) if getattr(
                    self, "_normal_cross_server_active", False) else admitted > 0)
                self.last_execution_mode = ("official_normal_replica_slots" if replicas_active else "official_normal_virtual_slots")
                prefetch_consumer = (prefetch_cache is not None and getattr(prefetch_cache, "consumer_active", False))
                if prefetch_consumer:
                    try:
                        if self.normal_prefetch_submit is not None:
                            self.normal_prefetch_submit()
                        # The native executor owns dispatch+FFN as one opaque
                        # call. Record its consumer boundary, but do not add a
                        # wait here: a late prefetch must fall back to home
                        # weights rather than racing an in-flight pull.
                        getattr(prefetch_cache, "mark_consumer_start", lambda: None)()
                        # Everything between input staging and the executor
                        # call: the hot branch is 3.1 ms per layer while its
                        # gate (0.17) and planner (0.19) cannot explain it
                        # (addendum 159).
                        getattr(self, "_normal_stage_timing", lambda *_: None)("pre_dispatch", stage_started)
                        dispatch_started = __import__("time").perf_counter()
                        output = native_forward(self.source, self.normal_route_ids(), self.gates)
                        getattr(prefetch_cache, "mark_consumer_end", lambda: None)()
                        getattr(self, "_normal_stage_timing", lambda *_: None)("dispatch", dispatch_started)
                    finally:
                        if getattr(prefetch_cache, "consumer_active", False):
                            prefetch_cache.finish_consumption()
                    prefetch_cache.observe(self.replicas, self.normal_placement["slot_count"], self.counts)
                    self.last_execution_mode = "official_normal_prefetched_slots"
                    return output, copied
                # Everything between input staging and the executor call: the
                # hot branch is 3.1 ms per layer while its gate (0.17), planner
                # (0.19) and executor cannot both explain it (addendum 159).
                getattr(self, "_normal_stage_timing", lambda *_: None)("pre_dispatch", stage_started)
                dispatch_started = __import__("time").perf_counter()
                getattr(self, "_normal_stage_timing", lambda *_: None)("pre_dispatch", stage_started)
                dispatch_started = __import__("time").perf_counter()
                try:
                    output = native_forward(self.source, self.normal_route_ids(), self.gates)
                finally:
                    getattr(self, "_normal_stage_timing", lambda *_: None)("dispatch", dispatch_started)
                return output, copied
            self.balanced_compute_calls += 1
            self.last_execution_mode = "probeep_balanced"
            return self.compute(), copied
        static = self.static_plans[plan_key] if plan_key is not None else None
        if static is not None and plan_key != self._captured_plan_key:
            raise ValueError("forward plan_key differs from the captured static plan")
        self.stage(activations, indices, gates)
        self.staged.record(self.stream)
        reuse = (static is None and self.replan_interval > 1 and self.placement_age < self.replan_interval
                 and self.placement_generation == self.cache.generation and self.placement_version == weight_version)
        if reuse:
            self.planner.route_cached(self.selected, self.rank, self.routed)
            self.placement_reuse_calls += 1
        elif static is None:
            self.plan()
        else:
            self.plan_graph.replay()
            self.static_plan_calls += 1
        self._active_static_plan_key = plan_key
        if reuse:
            copied = 0
            self.pending_update = None
        elif migration_estimate is None:
            copied = self.sync_weights(weight_version, static.replicas_host if static else None)
            if (copied and os.environ.get("PROBEEP_NORMAL_WAIT_REPLICA_COPY") == "1"):
                self.gpu_replica_cache.ready.synchronize()
            if (copied and os.environ.get("PROBEEP_NORMAL_SYNC_BEFORE_FFN") == "1"):
                torch.musa.synchronize()
            if (copied and os.environ.get("PROBEEP_NORMAL_SYNC_AFTER_MIGRATION") == "1"):
                self.stream.synchronize()
        else:
            copied = self.sync_weights(weight_version, static.replicas_host if static else None, migration_estimate=migration_estimate)
            if (copied and os.environ.get("PROBEEP_NORMAL_WAIT_REPLICA_COPY") == "1"):
                self.gpu_replica_cache.ready.synchronize()
            if (copied and os.environ.get("PROBEEP_NORMAL_SYNC_BEFORE_FFN") == "1"):
                torch.musa.synchronize()
            if (copied and os.environ.get("PROBEEP_NORMAL_SYNC_AFTER_MIGRATION") == "1"):
                self.stream.synchronize()
        if self.dispatch_graph is not None:
            self.dispatch_graph.replay()
            if self.pending_update is None or not self.pending_update.transfers:
                self.dequant_graph.replay()
                self.data_graph.replay()
                if self.replan_interval > 1:
                    self.placement_age = self.placement_age + 1 if reuse else 1
                    self.placement_generation = self.cache.generation
                    self.placement_version = weight_version
                return self.output, copied
            # Serialize RDMA dispatch with weight P2P; overlap only the local
            # dequantization to avoid contention between communication engines.
            # This dependency also protects slots read by the previous graph.
            self.weight_stream.wait_stream(self.stream)
            with torch.musa.stream(self.weight_stream):
                self.transfer_weights(self.pending_update, defer_wait=True)
            self.pending_update = None
            self.dequant_graph.replay()
            # Submit independent compute before Work.wait(), which some MCCL
            # configurations implement as a host-blocking wait.
            with torch.musa.stream(self.weight_stream):
                try:
                    for request in self.pending_requests:
                        request.wait()
                except RuntimeError:
                    self.cache.invalidate()
                    raise
                self.weights_ready.record(self.weight_stream)
            # Keep this wait outside capture: torch-musa has no external Event
            # capture flag, so a captured wait may bind only the initial record.
            self.stream.wait_event(self.weights_ready)
        self.data_graph.replay()
        if self.replan_interval > 1:
            self.placement_age = self.placement_age + 1 if reuse else 1
            self.placement_generation = self.cache.generation
            self.placement_version = weight_version
        return self.output, copied


class BalancedMusaExpertRuntime:
    """Use ProbeEP's native balanced binding, including asynchronous Weight W/C."""

    def __init__(self, plane, weights, *, tokens, chunk_tokens, topk=8):
        self.plane = plane
        self.weights = weights
        self.device = weights[0].device
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.hidden = weights[0].shape[-1]
        self.intermediate = weights[0].shape[-2]
        self.local_experts = weights[0].shape[0]
        self.tokens = tokens
        self.chunk_tokens = chunk_tokens
        self.topk = topk
        if (weights[1].shape != weights[0].shape or weights[2].shape != (self.local_experts, self.hidden, self.intermediate)):
            raise ValueError("expert weights must be gate/up [E,I,H] and down [E,H,I]")
        self.buffer = plane.buffer
        self.dispatch_config = plane.buffer.get_balanced_dispatch_config()
        self.combine_config = plane.buffer.get_balanced_combine_config()
        self.gate = torch.zeros((self.local_experts + 16, 2 * chunk_tokens, self.intermediate), dtype=torch.bfloat16, device=self.device)
        self.up = torch.zeros_like(self.gate)
        self.down = torch.zeros((self.local_experts + 16, 2 * chunk_tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
        self.plans = {}
        self.handles = {}
        self.static_routes = {}
        self.static_route_weights = {}
        self.static_x = {}
        self.static_scales = {}
        self.counters = {"dispatch": 0, "weight_stage": 0, "weight_commit": 0, "combine": 0}
        self.debug = os.environ.get("PROBEEP_RUNTIME_DEBUG", "0") == "1"
        # The native binding owns a banked IPC pool. Register home and replica
        # slices from that pool rather than passing a flat [slots, ...] tensor
        # as both arguments.
        self.buffer.configure_balanced()
        views = self.buffer.get_balanced_expert_pool_views()
        self.expert_pool = views[:3]
        self.use_pool_weights = os.environ.get("PROBEEP_NATIVE_SKIP_HOME_COPY", "0") != "1"
        slots = self.local_experts + 16
        self.ffn_weights = tuple(torch.zeros(
            (slots, *weight.shape[1:]),
            dtype=weight.dtype,
            device=weight.device,
        ) for weight in weights)
        for source, target in zip(weights, self.ffn_weights):
            target[:self.local_experts].copy_(source)
        home_shards = [view[:, :self.local_experts] for view in views[:3]]
        replica_shards = [view[:, self.local_experts:] for view in views[:3]]
        pool_sources = (
            weights[0].transpose(-1, -2),
            weights[1].transpose(-1, -2),
            weights[2].transpose(-1, -2),
        )
        for source, target in zip(pool_sources, home_shards):
            if source.shape != tuple(target.shape[1:]):
                raise ValueError(f"home weights do not match native pool shape: "
                                 f"{tuple(source.shape)} vs {tuple(target.shape[1:])}")
            if self.use_pool_weights:
                packed_source = source.contiguous()
                target[0].copy_(packed_source)
                target[1].copy_(packed_source)
                del packed_source
        self.buffer.register_balanced_expert_pools(home_shards, replica_shards, [], [])

    def prepare_static_plans(self, routes):
        for layer_id, microbatch, indices in routes:
            self.static_routes[(layer_id, microbatch)] = indices

    def _dispatch(self, x, indices, gates, key):
        block = x[:self.chunk_tokens]
        route = indices[:self.chunk_tokens]
        route_weights = gates[:self.chunk_tokens].float()
        fp8 = block.float().unflatten(-1, (-1, 128))
        scales = fp8.abs().amax(-1).clamp_min(1e-4).div(448).log2().ceil().exp2()
        x_fp8 = (fp8 / scales.unsqueeze(-1)).to(torch.float8_e4m3fn).flatten(-2)
        x_scales = scales.float()
        (exec_x, exec_scales), exec_weights, counts, handle, event = self.buffer.balanced_dispatch(
            (x_fp8, x_scales), route, route_weights, self.dispatch_config, None, True, 1, True)
        if self.debug:
            print(f"rank={self.rank} DISPATCH_END", flush=True)
        self.counters["dispatch"] += 1
        stage = self.buffer.balanced_weight_stage(handle, event, True)
        if self.debug:
            print(f"rank={self.rank} WEIGHT_STAGE_END", flush=True)
        self.counters["weight_stage"] += 1
        commit = self.buffer.balanced_weight_commit(handle, stage, True)
        if self.debug:
            print(f"rank={self.rank} WEIGHT_COMMIT_END", flush=True)
        self.counters["weight_commit"] += 1
        # The commit event only protects the expert-weight bank.  Dispatch has
        # already produced exec_x/exec_scales, so dequantization is independent
        # of the weight transfer and can execute while the native Weight->C
        # operation is in flight.  Wait immediately before grouped FFN, where
        # the bank is first consumed, instead of serializing the whole tail.
        values = (exec_x.float().unflatten(-1, (-1, 128)) * exec_scales.float().unsqueeze(-1)).flatten(-2).bfloat16()
        commit.current_stream_wait()
        from .musa_ffn import masked_ffn
        expert_weights = self.ffn_weights
        if self.debug:
            print(f"rank={self.rank} FFN_BEGIN", flush=True)
        slot_begin = handle.slot_begin[self.buffer.rank]
        capacity = self.gate.size(1)
        max_count = int(counts.max().item())
        if max_count > capacity:
            raise RuntimeError(f"native grouped FFN capacity exceeded: {max_count} > {capacity}")
        grouped = torch.zeros(
            (self.local_experts + 16, capacity, self.hidden),
            dtype=values.dtype,
            device=values.device,
        )
        for slot in range(self.local_experts + 16):
            count = int(counts[slot].item())
            if count:
                begin = int(slot_begin[slot].item())
                grouped[slot, :count].copy_(values[begin:begin + count])
        output_grouped = masked_ffn(grouped, expert_weights, counts, self.gate, self.up, self.down,
                                    (2 * self.chunk_tokens * self.topk + 256 - 1) // 256)
        output = torch.zeros_like(values)
        for slot in range(self.local_experts + 16):
            count = int(counts[slot].item())
            if count:
                begin = int(slot_begin[slot].item())
                output[begin:begin + count].copy_(output_grouped[slot, :count])
        if self.debug:
            print(f"rank={self.rank} FFN_END", flush=True)
        combined, event = self.buffer.balanced_combine(output, handle, self.combine_config, commit, True, True)
        if self.debug:
            print(f"rank={self.rank} COMBINE_END", flush=True)
        self.counters["combine"] += 1
        return combined, event

    def capture(self, activations, indices, gates, *, weight_version=0, plan_key=None):
        self.forward(activations, indices, gates, plan_key=plan_key)

    def forward(self, activations, indices, gates, *, plan_key=None, weight_version=0):
        outputs = []
        last_event = None
        for begin in range(0, self.tokens, self.chunk_tokens):
            output, last_event = self._dispatch(activations[begin:begin + self.chunk_tokens], indices[begin:begin + self.chunk_tokens],
                                                gates[begin:begin + self.chunk_tokens], plan_key)
            outputs.append(output)
        if last_event is not None:
            last_event.current_stream_wait()
        return torch.cat(outputs, dim=0), 0

    def reset_hotpath_counters(self):
        for key in self.counters:
            self.counters[key] = 0

    def hotpath_counters(self):
        return {
            **self.counters, "static_plan_count": len(self.static_routes),
            "dynamic_plan_calls": 0,
            "static_plan_calls": len(self.static_routes),
            "replica_gpu_to_host_reads": 0
        }
