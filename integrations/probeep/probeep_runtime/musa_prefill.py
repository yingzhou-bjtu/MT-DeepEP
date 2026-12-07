"""Normal DeepEP dispatch and compact MATE FFN for the full prefill chain."""
import math
import statistics
import time

import torch
import torch.distributed as dist

from .compact_ffn import CompactFFN
from .expert_migration import select_critical_migrations
from .prefill_metadata import read_planner_metadata
from .replica_cache import ReplicaCache


def route_cost_per_global_route(delta_ms, added_tokens, topk, world):
    """Convert normal-plane timing growth to the selector's per-route price.

    ``select_critical_migrations`` receives expert counts after the EP
    all-gather.  A candidate's ``rows`` is therefore a *global* number of
    token assignments, while the timing probe measures one rank's
    dispatch/combine critical path.  Normalize by all assignments added to
    the EP group (tokens x TopK x ranks), rather than by tokens x ranks.  A
    missing or non-positive delta remains zero and is intentionally rejected
    by the asynchronous prefetch cache until a real positive measurement is
    available.
    """
    values = (delta_ms, added_tokens, topk, world)
    if any(not isinstance(value, (int, float)) for value in values):
        raise TypeError("route-cost inputs must be numeric")
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("route-cost inputs must be finite")
    if added_tokens <= 0 or topk <= 0 or world <= 0 or delta_ms < 0:
        raise ValueError("route-cost inputs must be positive except delta_ms")
    return float(delta_ms) / (float(added_tokens) * float(topk) * float(world))


def transfer_ops(transfers, weights, rank, group, home=16):
    ops = []
    for destination, slot, expert in transfers:
        owner, home_slot = divmod(expert, home)
        for weight in weights:
            if rank == owner:
                ops.append(dist.P2POp(dist.isend, weight[home_slot], destination, group))
            elif rank == destination:
                ops.append(dist.P2POp(dist.irecv, weight[slot], owner, group))
    return dist.batch_isend_irecv(ops) if ops else []


class HighThroughputExpertRuntime:
    """Serialized calls on the construction stream; outputs are borrowed.

    Home-weight updates must use that stream and advance weight_version.
    Communication follows the official dynamic API; only local FFN is captured.
    """

    def __init__(self,
                 buffer,
                 weights,
                 metadata_group,
                 *,
                 tokens,
                 experts=256,
                 topk=8,
                 planner_extension=None,
                 kernels=None,
                 split_graph=True,
                 defer_routes=False):
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.home = experts // self.world
        self.slots, intermediate, hidden = weights[0].shape
        self.optimized = kernels is not None
        if (experts % self.world or tokens <= 0 or hidden <= 0 or hidden % 128 or intermediate <= 0 or intermediate % 128
                or not 0 < topk <= experts or (planner_extension is None and self.slots != self.home)
                or (planner_extension is not None and self.slots != self.home + 16)):
            raise ValueError("unsupported compact prefill layout")
        if planner_extension is not None and planner_extension.get_balanced_world_size() != self.world:
            raise ValueError("planner topology differs from process group")
        if (len(weights) != 3 or weights[1].shape != weights[0].shape or weights[2].shape != (self.slots, hidden, intermediate)
                or any(w.dtype != torch.bfloat16 or w.device != weights[0].device or not w.is_contiguous() for w in weights)):
            raise ValueError("expected contiguous BF16 gate/up/down weights")
        self.buffer, self.weights, self.metadata = buffer, weights, metadata_group
        self.home_weights = [weight[:self.home] for weight in weights]
        self.dispatch_slots = self.home
        self.hidden, self.intermediate = hidden, intermediate
        self.kernels, self.split_graph = kernels, split_graph
        self.stream = torch.musa.current_stream()
        self.weight_stream = torch.musa.Stream()
        self.staged = torch.musa.Event()
        self.device = weights[0].device
        self.source = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=self.device)
        self.selected = torch.empty((tokens, topk), dtype=torch.int64, device=self.device)
        self.gates = torch.empty((tokens, topk), dtype=torch.float32, device=self.device)
        self.routed = self.selected
        self.planner = planner_extension.CountsPlanner(self.selected) if planner_extension else None
        self.planner_extension = planner_extension
        self.defer_routes = defer_routes
        if defer_routes and (self.planner is None or not hasattr(self.planner, "plan_counts")):
            raise ValueError("deferred routing requires a CountsPlanner with plan_counts")
        self.counts = torch.empty((self.world, experts), dtype=torch.int32, device=self.device)
        self.replicas = None
        self.cache = ReplicaCache(self.world, self.home, 16) if self.planner else None
        self.static_plans = {}
        self.ffn = None
        self.ffn_by_slots = {}
        self.execution_layout = None
        self.owner_execution_layout = None
        self.owner_dispatch_layout = None
        self.calibration = None
        self.dispatch_config = buffer.get_dispatch_config(self.world)
        self.combine_config = buffer.get_combine_config(self.world)
        self.reset_hotpath_counters()

    def resize_tokens(self, tokens):
        if tokens <= 0:
            raise ValueError("normal prefill requires a nonempty local token batch")
        if tokens == self.source.size(0):
            return
        topk = self.selected.size(1)
        selected = torch.empty((tokens, topk), dtype=torch.int64, device=self.device)
        planner = self.planner_extension.CountsPlanner(selected) if self.planner_extension else None
        self.source = torch.empty((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
        self.selected = selected
        self.gates = torch.empty((tokens, topk), dtype=torch.float32, device=self.device)
        self.planner, self.routed = planner, selected

    def reset_hotpath_counters(self):
        self.dynamic_plan_calls = 0
        self.replica_gpu_to_host_reads = 0
        self.count_gpu_to_host_reads = 0
        self.ffn_rebuilds = 0
        self.ffn_reuses = 0
        self.transfers = 0

    def hotpath_counters(self):
        return dict(dynamic_plan_calls=self.dynamic_plan_calls,
                    static_plan_calls=0,
                    replica_gpu_to_host_reads=self.replica_gpu_to_host_reads,
                    count_gpu_to_host_reads=self.count_gpu_to_host_reads,
                    fp8_refreshes=0,
                    ffn_rebuilds=self.ffn_rebuilds,
                    ffn_reuses=self.ffn_reuses,
                    expert_transfers=self.transfers)

    def observe(self):
        self.owner_dispatch_layout = self.buffer.get_dispatch_layout(self.selected, self.world * self.home, async_finish=True)
        _, _, histogram, _, ready = self.owner_dispatch_layout
        ready.current_stream_wait()
        dist.all_gather_into_tensor(self.counts.view(-1), histogram, group=self.metadata)
        self.dynamic_plan_calls += 1
        self.count_gpu_to_host_reads += 1
        return self.counts.cpu().sum(0).tolist()

    def plan(self):
        self.planner.histogram(self.selected)
        placement = self.planner.plan(self.selected, self.counts, self.rank)
        self.replicas = placement["replica_expert"]
        return placement

    def calibrate(self):
        routes, topk = 512 * self.home, self.selected.size(1)
        rows = (routes + topk - 1) // topk
        received = torch.zeros((rows, self.hidden), dtype=torch.bfloat16, device=self.device)
        indices = torch.full((rows, topk), -1, dtype=torch.int64, device=self.device)
        indices.view(-1)[:routes] = torch.arange(self.home, device=self.device).repeat_interleave(512)
        gates = torch.full((rows, topk), 1 / topk, dtype=torch.float32, device=self.device)
        rebuild_times = []
        for iteration in range(4):
            build_start = time.perf_counter()
            sample = CompactFFN([512] * self.home + [0] * 16,
                                rows,
                                self.weights,
                                self.stream,
                                self.kernels.reduce_padded_bf16 if self.optimized else None,
                                self.kernels.pack_indexed_bf16 if self.optimized else None,
                                direct_input=self.optimized,
                                reuse_warmup_output=self.optimized,
                                prepared_capture=self.optimized,
                                split_graph=self.optimized and self.split_graph,
                                hidden=self.hidden,
                                intermediate=self.intermediate)
            sample(received, indices, gates)
            torch.musa.synchronize()
            if iteration:
                rebuild_times.append((time.perf_counter() - build_start) * 1000)
            if iteration < 3:
                del sample
        begin, end = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        begin.record()
        for _ in range(3):
            sample(received, indices, gates)
        end.record()
        end.synchronize()
        slope = begin.elapsed_time(end) / (3 * routes)
        del sample, received, indices, gates
        rebuild_ms = statistics.median(rebuild_times)
        peer = tuple((owner ^ 1, self.home, owner * self.home) for owner in range(self.world))
        timings = []
        for iteration in range(4):
            torch.musa.synchronize()
            dist.barrier()
            start = time.perf_counter()
            for work in transfer_ops(peer, self.weights, self.rank, self.metadata, self.home):
                work.wait()
            torch.musa.synchronize()
            if iteration:
                timings.append((time.perf_counter() - start) * 1000)
        gathered = [None] * self.world
        dist.all_gather_object(gathered, (slope, statistics.median(timings), max(timings) - min(timings), rebuild_ms))
        self.calibration = dict(ms_per_route=max(x[0] for x in gathered),
                                transfer_ms=max(x[1] for x in gathered),
                                min_gain_ms=max(x[2] for x in gathered),
                                rebuild_ms=max(x[3] for x in gathered),
                                control_ms=0.)
        # Price token traffic on the official plane, not latency-dominated weight P2P.
        topk = self.selected.size(1)
        token_times = []
        for tokens in (1024, 4096):
            source = torch.zeros((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            indices = ((torch.arange(tokens, device=self.device)[:, None] % self.world) * self.home +
                       torch.arange(topk, device=self.device)[None, :]) % (self.world * self.home)
            gates = torch.full((tokens, topk), 1 / topk, dtype=torch.float32, device=self.device)
            timings = []
            for iteration in range(6):
                start = time.perf_counter()
                per_rank, per_rdma, per_expert, in_rank, ready = self.buffer.get_dispatch_layout(indices,
                                                                                                 self.world * self.home,
                                                                                                 async_finish=True)
                received, _, _, _, handle, ready = self.buffer.dispatch(source,
                                                                        topk_idx=indices,
                                                                        topk_weights=gates,
                                                                        num_tokens_per_rank=per_rank,
                                                                        num_tokens_per_rdma_rank=per_rdma,
                                                                        num_tokens_per_expert=per_expert,
                                                                        is_token_in_rank=in_rank,
                                                                        config=self.dispatch_config,
                                                                        previous_event=ready,
                                                                        async_finish=True,
                                                                        allocate_on_comm_stream=True)
                ready.current_stream_wait()
                _, _, ready = self.buffer.combine(received, handle, config=self.combine_config, async_finish=True)
                ready.current_stream_wait()
                torch.musa.synchronize()
                if iteration >= 2:
                    timings.append((time.perf_counter() - start) * 1000)
            token_times.append(statistics.median(timings))
        dist.all_gather_object(gathered, token_times)
        route_delta_ms = max(max(0., large - small) for small, large in gathered)
        added_tokens = 4096 - 1024
        self.calibration["route_ms"] = route_cost_per_global_route(route_delta_ms, added_tokens, topk, self.world)
        self.calibration["route_measurement"] = dict(
            scope="official_normal_dispatch_combine",
            delta_ms=route_delta_ms,
            added_tokens=added_tokens,
            topk=topk,
            world=self.world,
            global_route_rows=added_tokens * topk * self.world,
            per_global_route_ms=self.calibration["route_ms"],
            positive_delta=route_delta_ms > 0,
        )
        self.calibration["token_plane_ms"] = [list(row) for row in gathered]
        del source, indices, gates, received
        self.selected.copy_(torch.arange(self.selected.size(1), device=self.device).expand_as(self.selected))
        timings = []
        for iteration in range(4):
            start = time.perf_counter()
            self.prepare_placement(0, force_plan=True)
            torch.musa.synchronize()
            if iteration:
                timings.append((time.perf_counter() - start) * 1000)
        dist.all_gather_object(gathered, statistics.median(timings))
        self.calibration["control_ms"] = max(gathered)
        self.reset_hotpath_counters()

    def prepare_placement(self, weight_version, *, force_plan=False):
        observed = self.observe()
        loads = [sum(observed[r * self.home:(r + 1) * self.home]) for r in range(self.world)]
        padded = [sum((n + 127) // 128 * 128 for n in observed[r * self.home:(r + 1) * self.home]) for r in range(self.world)]
        gain_bound = (max(padded) - sum(padded) / self.world) * self.calibration["ms_per_route"]
        no_balanced_graph = self.execution_layout is None or all(slots == self.home for slots, _ in self.execution_layout)
        reason = "compute_gain_bound"
        if (not force_plan and no_balanced_graph
                and (self.cache.weight_version != weight_version or not any(e >= 0 for row in self.cache.residents for e in row))):
            # Every nonempty plan pays at least one cold transfer. With no
            # balanced graph, its rebuild cost cannot be lower than owner's.
            cold_bound = max(padded) * self.calibration["ms_per_route"] - max(
                sum(padded) / self.world * self.calibration["ms_per_route"], self.calibration["transfer_ms"])
            if cold_bound < gain_bound:
                gain_bound, reason = cold_bound, "cold_transfer_gain_bound"
        if (not force_plan and no_balanced_graph and gain_bound <= self.calibration["control_ms"] + self.calibration["min_gain_ms"]):
            self.routed = self.selected
            self.dispatch_slots = self.home
            self.pending_execution_layout = [(self.home,
                                              tuple((e, (n + 127) // 128 * 128) for e, n in enumerate(observed)
                                                    if e // self.home == r and n)) for r in range(self.world)]
            self.pending_owner_layout = self.pending_execution_layout
            self.last_placement = dict(owner_loads=loads,
                                       requested=[[-1] * 16 for _ in loads],
                                       admitted=[[-1] * 16 for _ in loads],
                                       assigned=[observed[r * self.home:(r + 1) * self.home] + [0] * 16 for r in range(self.world)],
                                       admission=dict(reason=reason, predicted_gain_bound_ms=gain_bound, admitted_count=0),
                                       decisions=[],
                                       calibration=self.calibration.copy())
            return None
        if self.defer_routes:
            placement = self.planner.plan_counts(self.counts, self.rank)
            self.replicas = placement["replica_expert"]
        else:
            placement = self.plan()
        requested, assigned, loads, expert_counts = read_planner_metadata(placement,
                                                                          self.counts,
                                                                          self.home,
                                                                          include_expert_counts=True,
                                                                          observed_counts=observed)
        self.replica_gpu_to_host_reads += 1
        candidates = [(dst, expert, assigned[dst][self.home + slot], self.cache.weight_version == weight_version
                       and expert in self.cache.residents[dst]) for dst, row in enumerate(requested) for slot, expert in enumerate(row)
                      if expert >= 0]
        admitted, decisions, report = select_critical_migrations(loads,
                                                                 candidates,
                                                                 self.calibration["ms_per_route"],
                                                                 self.calibration["transfer_ms"],
                                                                 self.world * 16,
                                                                 home_experts=self.home,
                                                                 min_gain_ms=self.calibration["min_gain_ms"],
                                                                 expert_counts=expert_counts,
                                                                 control_ms=self.calibration["control_ms"],
                                                                 route_ms=self.calibration["route_ms"],
                                                                 rebuild_ms=self.calibration["rebuild_ms"],
                                                                 current_layout=self.execution_layout,
                                                                 owner_current_layout=self.owner_execution_layout)
        self.pending_execution_layout = report.pop("execution_layout", None)
        self.pending_owner_layout = report.pop("owner_layout", None)
        filtered = [[expert if (dst, expert) in admitted else -1 for expert in row] for dst, row in enumerate(requested)]
        self.last_placement = dict(owner_loads=loads,
                                   requested=requested,
                                   admitted=filtered,
                                   assigned=assigned,
                                   admission=report,
                                   decisions=decisions,
                                   calibration=self.calibration.copy())
        if not admitted:
            self.routed = self.selected
            self.dispatch_slots = self.home
            return None
        self.dispatch_slots = self.slots
        update = self.cache.prepare(filtered, weight_version)
        mapping = list(update.route_map)
        for dst, row in enumerate(requested):
            for slot, expert in enumerate(row):
                if expert >= 0 and (dst, expert) not in admitted:
                    mapping[dst * self.slots + self.home + slot] = expert // self.home * self.slots + expert % self.home
        if self.defer_routes:
            routes = torch.empty_like(self.selected)
            self.planner.route_cached(self.selected, self.rank, routes)
        else:
            routes = placement["exec_rank"].long() * self.slots + placement["exec_slot"].long()
        self.routed = torch.tensor(mapping, dtype=torch.int64, device=self.device)[routes]
        self.routed.masked_fill_(self.selected < 0, -1)
        return update

    def capture(self, activations, indices, gates, *, weight_version, plan_key=None):
        if plan_key is not None:
            raise ValueError("normal prefill requires dynamic routes")
        if self.cache is not None:
            self.calibrate()
        self.forward(activations, indices, gates, weight_version=weight_version)

    def forward(self, activations, indices, gates, *, weight_version, plan_key=None):
        if plan_key is not None:
            raise ValueError("normal prefill requires dynamic routes")
        if torch.musa.current_stream() != self.stream:
            raise RuntimeError("expert runtime called on a different stream")
        if activations.shape != self.source.shape or indices.shape != self.selected.shape or gates.shape != self.gates.shape:
            raise ValueError("prefill batch differs from allocated staging")
        if (activations.dtype != torch.bfloat16 or indices.dtype != torch.int64
                or any(t.device != self.device for t in (activations, indices, gates))):
            raise ValueError("prefill inputs must have BF16 activations and int64 routes on the weight device")
        self.source.copy_(activations)
        self.selected.copy_(indices)
        self.gates.copy_(gates)
        self.staged.record(self.stream)
        update, works, transfers = None, [], ()
        self.owner_dispatch_layout = None
        self.dispatch_slots = self.home
        if self.planner is not None:
            if self.calibration is None:
                raise RuntimeError("calibrate migration costs before forward")
            update = self.prepare_placement(weight_version)
            if update is not None:
                transfers = update.transfers
            if transfers:
                self.weight_stream.wait_stream(self.stream)
                with torch.musa.stream(self.weight_stream):
                    works = transfer_ops(transfers, self.weights, self.rank, self.metadata, self.home)
        else:
            self.routed = self.selected
        if self.routed is self.selected and self.owner_dispatch_layout is not None:
            per_rank, per_rdma, per_expert, in_rank, ready = self.owner_dispatch_layout
        else:
            per_rank, per_rdma, per_expert, in_rank, ready = self.buffer.get_dispatch_layout(self.routed,
                                                                                             self.world * self.dispatch_slots,
                                                                                             async_finish=True)
        received, indices, gates, counts, handle, ready = self.buffer.dispatch(self.source,
                                                                               topk_idx=self.routed,
                                                                               topk_weights=self.gates,
                                                                               num_tokens_per_rank=per_rank,
                                                                               num_tokens_per_rdma_rank=per_rdma,
                                                                               num_tokens_per_expert=per_expert,
                                                                               is_token_in_rank=in_rank,
                                                                               expert_alignment=1,
                                                                               config=self.dispatch_config,
                                                                               previous_event=ready,
                                                                               async_finish=True,
                                                                               allocate_on_comm_stream=True)
        ready.current_stream_wait()
        try:
            for work in works:
                work.wait()
        except RuntimeError:
            self.cache.invalidate()
            raise
        if update is not None:
            if transfers:
                self.stream.wait_stream(self.weight_stream)
            self.cache.commit(update)
        self.ffn = self.ffn_by_slots.get(self.dispatch_slots)
        reusable = self.ffn is not None and (self.ffn.try_update_counts(counts, received.size(0)) if self.optimized else
                                             self.ffn.counts == tuple(counts) and self.ffn.recv_rows == received.size(0))
        if not reusable:
            self.ffn = CompactFFN(counts,
                                  received.size(0),
                                  self.weights if self.dispatch_slots == self.slots else self.home_weights,
                                  self.stream,
                                  self.kernels.reduce_padded_bf16 if self.optimized else None,
                                  self.kernels.pack_indexed_bf16 if self.optimized else None,
                                  direct_input=self.optimized,
                                  reuse_warmup_output=self.optimized,
                                  prepared_capture=self.optimized,
                                  split_graph=self.optimized and self.split_graph,
                                  hidden=self.hidden,
                                  intermediate=self.intermediate)
            self.ffn_by_slots[self.dispatch_slots] = self.ffn
            self.ffn_rebuilds += 1
        else:
            self.ffn_reuses += 1
        reduced = self.ffn(received, indices, gates)
        output, _, ready = self.buffer.combine(reduced, handle, config=self.combine_config, async_finish=True)
        ready.current_stream_wait()
        self.transfers += len(transfers)
        if self.planner is not None:
            if self.dispatch_slots == self.slots:
                self.execution_layout = self.pending_execution_layout
            self.owner_execution_layout = self.pending_owner_layout
        expert_bytes = sum(weight[0].numel() * weight.element_size() for weight in self.weights)
        return output, len(transfers) * expert_bytes
