"""EP8 prefill: price persistent rank tails from completed DeepEP dispatches."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import time

import numpy as np
import torch
import torch.distributed as dist

from .replica_cache import ReplicaCache
from . import host_min

logger = logging.getLogger(__name__)
SAMPLE_ROWS = 128


@dataclass(frozen=True)
class Move:
    destination: int
    experts: tuple[int, ...]

    @property
    def source(self) -> int:
        return self.experts[0] // 32


@dataclass(frozen=True)
class Split:
    moves: tuple[Move, ...]
    credits: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        sources, destinations, experts = [], set(), set()
        credits = [0] * 8
        for move in self.moves:
            if not 0 < len(move.experts) <= 16 or len(set(move.experts)) != len(move.experts):
                raise ValueError("invalid replica group")
            if (not 0 <= move.source < 8 or not 0 <= move.destination < 8 or move.destination in destinations
                    or experts.intersection(move.experts) or any(e // 32 != move.source for e in move.experts)):
                raise ValueError("resident moves require unique destinations and distinct experts from one owner")
            sources.append(move.source)
            destinations.add(move.destination)
            experts.update(move.experts)
            credits[move.source] += len(move.experts)
            credits[move.destination] += len(move.experts)
            if sources.count(move.source) > 2 or credits[move.source] > 16:
                raise ValueError("resident source exceeds fanout or transfer budget")
        if not destinations.isdisjoint(sources):
            raise ValueError("a resident source cannot be a destination")
        if not sources:
            raise ValueError("empty resident split")
        object.__setattr__(self, "credits", tuple(credits))

    def request(self, replicas: int = 16) -> list[list[int]]:
        rows = [[-1] * replicas for _ in range(8)]
        for move in self.moves:
            if len(move.experts) > replicas:
                raise ValueError("resident split exceeds physical bank width")
            rows[move.destination][:len(move.experts)] = move.experts
        return rows


def route_table(cache: ReplicaCache, split: Split, generation: int) -> list[int]:
    if cache.generation != generation or cache.weight_version != 0:
        raise RuntimeError("stale resident placement")
    width = 32 + cache.replica_slots
    table = [i // 32 * width + i % 32 for i in range(256)]
    for move in split.moves:
        bank = cache.residents[move.destination]
        for expert in move.experts:
            if expert not in bank:
                raise RuntimeError("uncommitted resident expert")
            table[expert] = move.destination * width + 32 + bank.index(expert)
    return table


_OWNER_BITS = (np.arange(256)[:, None] >> np.arange(8)) & 1


def receiver_counts(ids: np.ndarray) -> np.ndarray:
    """One sampled token per receiving rank, even for several local experts."""
    masks = np.bitwise_or.reduce(1 << ((ids // 32) & 7), axis=1, where=ids >= 0)
    return np.bincount(masks, minlength=256) @ _OWNER_BITS


def movable_counts(ids: np.ndarray, src: int, dst: int, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Movable expert lanes and distinct deliveries for every disjoint prefix."""
    n = len(order)
    required = np.zeros(257, dtype=np.int32)
    required[src * 32:src * 32 + 32] = n + 1
    required[dst * 32:dst * 32 + 32] = n + 1
    required[order] = np.arange(1, n + 1)
    # The last required owner lane closes the group. A destination collision
    # or an unselected sibling prevents every prefix from closing it.
    lanes = required[ids]
    threshold = lanes.max(axis=1)
    token, lane = np.nonzero((lanes > 0) & (threshold[:, None] <= n))
    code = (threshold[token] - 1) * n + lanes[token, lane] - 1
    counts = np.bincount(code, minlength=n * n).reshape(n, n).cumsum(axis=0)
    deliveries = np.bincount(threshold, minlength=n + 2)[1:n + 1].cumsum()
    return counts, deliveries


class ResidentSplit:
    """One EP vote per root. History selects weights, never token routes."""

    def __init__(self, costs: dict, horizon: int, alignment: int, *, prefetch=False, replicas: int = 16):
        if replicas not in (6, 8, 12, 16):
            raise ValueError("resident EP8 banks require 6, 8, 12 or 16 replica slots")
        self.replicas = replicas
        self.width = 32 + replicas
        self.horizon = max(1, horizon)
        self.tile = alignment
        self.copy_ms = costs.get("transfer_ms_local", costs["transfer_ms"])
        self.row_ms = costs["ms_per_route"]
        self.margin = costs["min_gain_ms"]
        self.minimum = costs["balanced_execution"]["crossover_tokens"]
        self.history = {}
        self.active = {}
        self.plans = {}
        self.pending = {}
        self.published = {}
        self.sample = False
        self.remaining = {}
        self.followup = {}
        self.sample_layers = frozenset()
        self.staging = {}
        self.running = {}
        self.filled = {}
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ep8-fill") if prefetch else None
        self.writer_group = None
        self.stream = None
        self.learning = None
        self.discard_learning = False
        # Preserve the vote width. A negative policy tag cannot match the old
        # non-negative per-route price during a mixed-version restart.
        settings = (self.horizon, self.tile, self.copy_ms, self.row_ms, -4 if replicas == 6 else -3, self.margin, self.minimum, prefetch)
        bits = np.asarray(settings, dtype=np.float64).view(np.int64)
        self.settings = torch.from_numpy(np.stack((bits, ~bits), axis=1).reshape(-1))
        self.header = torch.empty(29, device="cpu", dtype=torch.int64)
        self.header_view = self.header.numpy()
        self.group = self.bucket = None
        self.generation = 0
        self.local = torch.empty((1, 63 * self.width), device="cpu", dtype=torch.int32)
        self.votes = torch.empty((8, self.local.numel()), device="cpu", dtype=torch.int32)
        self.rows = self.local.numpy().reshape(63, self.width)
        self.rows.fill(-1)
        self.device_ids = None
        self.ready = None
        self.complete = False
        self.registry = 0
        self.samples = torch.empty((8, 63, SAMPLE_ROWS, 8), dtype=torch.int32, device="cpu")

    def capture(self, layer: int, ids: torch.Tensor) -> None:
        if not self.sample:
            return
        if self.device_ids is None:
            self.device_ids = torch.zeros(self.samples.shape[1:], device=ids.device, dtype=torch.int32)
            self.host_ids = torch.empty_like(self.device_ids, device="cpu", pin_memory=ids.device.type != "cpu")
            if ids.device.type != "cpu":
                self.ready = torch.musa.Event()
        step = ids.shape[0] // SAMPLE_ROWS
        if step:
            offset = self.generation % step
            self.device_ids[layer].copy_(ids[offset::step][:SAMPLE_ROWS])
        else:
            self.device_ids[layer].fill_(-1)

    def observe(self, layer_id: int, counts: list[int]) -> None:
        if not self.sample:
            return
        width = self.width if layer_id in self.active else 32
        if isinstance(counts, (tuple, list)) and len(counts) == width and all(type(n) is int and 0 <= n < 2**31 for n in counts):
            self.rows[layer_id, :width] = counts
            self.rows[layer_id, width:] = 0

    def _prefix_work(self, rows, ids, frequencies, src, dst, order):
        lanes, deliveries = movable_counts(ids, src, dst, order)
        moved = lanes * rows[src, order % 32].astype(np.int64) // frequencies[order].clip(min=1)
        saved = (moved // self.tile).sum(axis=1) * self.tile
        added = ((moved + self.tile - 1) // self.tile).sum(axis=1) * self.tile
        return saved, added, deliveries

    def _proposal(self, rows, ids, previous, *, resident=False):
        loads = rows.sum(axis=1, dtype=np.int64)
        peak = loads.max()
        if (peak - loads.mean()) * self.row_ms <= self.margin or ids is None or ids.min() < -1 or ids.max() >= 256:
            return None
        frequencies = np.bincount(ids[ids >= 0], minlength=256)
        receivers = receiver_counts(ids)
        if self.replicas == 6:
            return self._compact(rows, ids, previous, resident, loads, frequencies, receivers)
        peak_receiver = receivers.max()
        ranks = np.argsort(-loads, kind="stable")
        pairs = [(int(ranks[i]), int(ranks[-1 - i])) for i in range(4)]
        if previous:
            pairs = [(m.source, m.destination) for m in previous.moves]
        # Enumerate possible global ceilings. At a fixed ceiling the cheapest
        # prefix for each disjoint pair is independent of every other pair.
        tails = np.full((len(pairs), self.replicas + 1), np.inf)
        prices = np.zeros_like(tails)
        orders = []
        for i, (src, dst) in enumerate(pairs):
            tails[i, 0] = max(loads[src], loads[dst])
            order = (np.array(previous.moves[i].experts) if previous else src * 32 +
                     np.argsort(-rows[src, :32], kind="stable")[:self.replicas])
            orders.append(order)
            if not resident and (loads[src] - loads[dst]) * self.row_ms <= self.margin:
                continue
            saved, added, deliveries = self._prefix_work(rows, ids, frequencies, src, dst, order)
            # Every closed group replaces one receiver. Pairs are disjoint, so
            # bounding each destination also bounds the whole map's receive peak.
            tail = np.maximum(loads[src] - saved, loads[dst] + added)
            tails[i, 1:len(order) + 1] = np.where(receivers[dst] + deliveries <= peak_receiver, tail, np.inf)
            prices[i, 1:len(order) + 1] = np.arange(1, len(order) + 1) * self.copy_ms / self.horizon
            if previous:
                tails[i, 1:len(order)] = np.inf
        fixed = max((loads[r] for r in ranks if all(r not in p for p in pairs)), default=0)
        if resident:
            # Reusing an already published map costs no copies. A subset
            # would be a different transaction, so price all pairs together.
            tail = max(fixed, max(tails[i, len(order)] for i, order in enumerate(orders)))
            return previous if (peak - tail) * self.row_ms > self.margin else None
        caps = np.unique(tails[np.isfinite(tails)].clip(min=fixed))
        cost = np.where(tails[None] <= caps[:, None, None], prices, np.inf)
        gain = (peak - caps) * self.row_ms - cost.min(axis=2).sum(axis=1)
        best = int(gain.argmax())
        if gain[best] <= self.margin:
            return None
        sizes = cost[best].argmin(axis=1)
        return Split(tuple(Move(dst, tuple(map(int, order[:n]))) for (_, dst), order, n in zip(pairs, orders, sizes) if n))

    def _compact(self, rows, ids, previous, resident, loads, frequencies, receivers):
        # Each receiver is exclusive. Two destinations can drain the same
        # source because a group spanning both expert sets stays at home.
        peak, limit = loads.max(), receivers.max()
        moves, used, sources, destinations = [], set(), [], set()
        best, plan = self.margin, None
        for i in range(len(previous.moves) if previous else 7):
            move = previous.moves[i] if previous else None
            src = move.source if move else int(loads.argmax())
            if src in destinations or sources.count(src) == 2:
                break
            if move:
                order = np.asarray(move.experts)
            else:
                ranked = src * 32 + np.argsort(-rows[src, :32], kind="stable")
                order = np.array([e for e in ranked if e not in used][:self.replicas])
            other = max(loads[r] for r in range(8) if r != src)
            choice = None
            for dst in [move.destination] if move else range(8):
                if dst == src or dst in sources or dst in destinations:
                    continue
                saved, added, deliveries = self._prefix_work(rows, ids, frequencies, src, dst, order)
                tail = np.maximum(loads[src] - saved, loads[dst] + added)
                for j in [len(order) - 1] if move else range(len(order)):
                    if receivers[dst] + deliveries[j] > limit:
                        break
                    n = j + 1
                    copy_cost = 0 if resident else (len(used) + n) * self.copy_ms / self.horizon
                    # Continue with the best local relief, but stop at the
                    # cheapest global peak. An exact hit needs the entire map.
                    option = (tail[j] * self.row_ms + copy_cost, n, dst, saved[j], added[j])
                    if choice is None or option < choice:
                        choice = option
                    gain = (peak - max(other, tail[j])) * self.row_ms - copy_cost
                    if gain > best and (not resident or i + 1 == len(previous.moves)):
                        best = gain
                        plan = (*moves, Move(dst, tuple(map(int, order[:n]))))
            if choice is None:
                break
            _, n, dst, saved, added = choice
            if not move and (not saved or loads[dst] + added >= loads[src]):
                break
            loads[src] -= saved
            loads[dst] += added
            sources.append(src)
            destinations.add(dst)
            move = Move(dst, tuple(map(int, order[:n])))
            moves.append(move)
            used.update(move.experts)
        return Split(plan) if plan else None

    def update(self, bucket: int, layer: int, rows: np.ndarray, active: Split | None, ids: np.ndarray | None) -> Split | None:
        return self._price(rows, active, ids, self.history, (bucket, layer), self.filled.get(layer))

    def _price(self, rows, active, ids, history, key, resident):
        previous = history.pop(key, None)
        if active is not None:
            loads = rows.sum(axis=1, dtype=np.int64)
            home = loads.copy()
            if ids is None or ids.min() < -1 or ids.max() >= 256:
                return None
            receivers = receiver_counts(ids)
            for move in active.moves:
                _, deliveries = movable_counts(ids, move.source, move.destination, np.asarray(move.experts))
                if receivers[move.destination] + deliveries[-1] > receivers.max():
                    return None
                copies = rows[move.destination, 32:]
                total = int(copies.sum())
                # Only experts present on both sides can lose a tile on
                # rejoin. Retained slots need not follow the request order.
                local = rows[move.source, np.asarray(move.experts) % 32]
                split_count = min(np.count_nonzero(local), np.count_nonzero(copies))
                home[move.source] += total - split_count * self.tile
                home[move.destination] -= total
            if (home.max() - loads.max()) * self.row_ms > self.margin:
                return active
            return None
        # Reprice the exact resident graph before proposing an eviction.
        # A subset still requires a different map and is not an exact hit.
        if resident is not None and self._proposal(rows, ids, resident, resident=True) == resident:
            return resident
        proposal = self._proposal(rows, ids, previous)
        if previous is not None:
            return proposal
        if proposal:
            history[key] = proposal
        return None

    def begin(self, layers: tuple, group: dist.ProcessGroup, generation: int, batch: int, tokens: int, *, dp_rows=None) -> None:
        if self.group is None:
            # The private Gloo group uses WORLD order for both votes and IPC.
            if self.writer is not None and (dist.get_world_size() != 8 or dist.get_process_group_ranks(group) != list(range(8))):
                raise RuntimeError("EP8 resident writer requires an ordered eight-rank world")
            host_min.submit(self.settings, group).wait()
            if not torch.equal(self.settings[::2], ~self.settings[1::2]):
                raise RuntimeError("EP8 resident policy differs across ranks")
        registry = sum(1 << i for i in layers) if layers and tuple(sorted(set(layers))) == layers and all(0 <= i < 63
                                                                                                          for i in layers) else 0
        self.started = time.monotonic_ns()
        valid = int(self.group is group and generation == self.generation + 1 and self.registry == registry
                    and (not self.sample or self.complete))
        state = valid * (1 + int(self.sample))
        self.header_view[:10] = generation, -generation, batch, -batch, registry, -registry, tokens, -tokens, state, -state
        self.header_view[10] = self._progress()
        # Rounded totals can coincide even when ranks disagree on the last real row.
        counts = self.header_view[11:27].reshape(8, 2)
        counts[:, 0] = -1
        if dp_rows:
            counts[:len(dp_rows), 0] = dp_rows
        np.negative(counts[:, 0], out=counts[:, 1])
        self.header_view[-2:] = self.replicas, -self.replicas
        host_min.submit(self.header, group).wait()
        if self.header_view[-2] != -self.header_view[-1]:
            raise RuntimeError("EP8 replica bank width differs across ranks")
        self._collect(int(self.header_view[10]))
        h = self.header_view[:10]
        same = registry and batch >= 0 and (h[::2] == -h[1::2]).all()
        if not same or not valid:
            if self.complete and self.ready is not None:
                self.ready.synchronize()
            self.discard_learning = self.learning is not None
            self.history.clear()
            self.plans.clear()
            self.pending.clear()
            self.remaining.clear()
            self.followup.clear()
        elif self.sample:
            # Only a unanimous completed sample may enqueue collectives.
            # Reuse the writer's FIFO and group, never the foreground group.
            if self.writer is None:
                self._accept(self._learn(group, self.sample_layers, self.bucket, self.active, self.history, self.filled, self.generation))
            else:
                if self.writer_group is None:
                    self.writer_group = dist.new_group(backend="gloo")
                self.learning = self.writer.submit(self._learn, self.writer_group, self.sample_layers, self.bucket, self.active.copy(),
                                                   self.history.copy(), self.filled.copy(), self.generation)
        self.complete = False
        self.generation, self.group, self.registry = generation, group, registry
        self.work_agreed = bool(same and counts[0, 0] >= 0 and (counts[:, 0] == -counts[:, 1]).all())
        work = (sum(dp_rows) + 7) // 8 if self.work_agreed else tokens
        self.work = work
        self.bucket = (work - 1).bit_length() if same and work >= self.minimum else None
        self._activate()
        self.active = self.plans.get(self.bucket, {})
        self.sample = (self.learning is None and self.bucket is not None and not self.pending.get(self.bucket)
                       and not self.remaining.get(self.bucket))
        self.sample_layers = self.followup.get(self.bucket, frozenset(layers)) if self.sample else frozenset()
        if self.sample:
            self.rows.fill(-1)
        elif self.remaining.get(self.bucket):
            self.remaining[self.bucket] -= 1
        self.after = time.monotonic_ns()

    def finish(self):
        if self.sample:
            self.host_ids.copy_(self.device_ids, non_blocking=True)
            if self.ready is not None:
                self.ready.record()
            self.complete = True
        if dist.get_rank(self.group) == 0:
            logger.info("SGLANG_EP8_RESIDENT_STEP epoch=%d bucket=%s sample=%d active=%d vote_us=%d host_us=%d work=%d", self.generation,
                        self.bucket, self.sample, len(self.active), (self.after - self.started) // 1000,
                        (time.monotonic_ns() - self.started) // 1000, self.work)

    @torch.inference_mode()
    def _learn(self, group, layers, bucket, active, history, filled, generation):
        if self.ready is not None:
            self.ready.synchronize()
        dist.all_gather_into_tensor(self.votes, self.local, group=group)
        dist.all_gather_into_tensor(self.samples.view(8, -1), self.host_ids.view(1, -1), group=group)
        observed = self.votes.numpy().reshape(8, 63, self.width)
        plans = {layer: split for layer, split in active.items() if layer not in layers}
        pending = {}
        ids = self.samples.numpy()
        for layer in sorted(layers):
            rows = observed[:, layer]
            if rows.min() < 0:
                history.pop((bucket, layer), None)
                continue
            key = bucket, layer
            confirming = key in history
            split = self._price(rows, active.get(layer), ids[:, layer].reshape(-1, 8), history, key, filled.get(layer))
            if confirming:
                # Defer a replacement proposal to the next audit instead of
                # starting an unbounded series of confirmations.
                history.pop(key, None)
            if split is not None:
                if layer in active:
                    plans[layer] = split
                else:
                    pending[layer] = split
        if dist.get_rank(group) == 0:
            peaks = []
            rank_peaks = []
            for layer in layers:
                loads = observed[:, layer].sum(axis=1)
                if observed[:, layer].min() < 0 or not loads.sum():
                    continue
                routes = ids[:, layer].reshape(-1)
                routes = routes[(routes >= 0) & (routes < 256)]
                if routes.size:
                    peaks.append(np.bincount(routes, minlength=256).max() * 256 / routes.size)
                    rank_peaks.append(loads.max() / loads.mean())
            if peaks:
                logger.info("SGLANG_EP8_ROUTE_SAMPLE epoch=%d layers=%d median_expert_peak_mean=%.3f median_rank_peak_mean=%.3f",
                            generation, len(peaks), np.median(peaks), np.median(rank_peaks))
            checked = active.keys() & layers
            if checked:
                moved = int(observed[:, list(checked), 32:].clip(min=0).sum())
                logger.info("SGLANG_EP8_RESIDENT_FEEDBACK epoch=%d layers=%d replica_padded=%d retained=%d", generation, len(checked),
                            moved, len(checked.intersection(plans)))
        return bucket, plans, pending, history

    def _accept(self, result):
        bucket, plans, pending, self.history = result
        # Only proposals and newly staged layers need another observation.
        followup = pending.keys() | {layer for group, layer in self.history if group == bucket}
        if followup:
            self.followup[bucket] = frozenset(followup)
        else:
            self.followup.pop(bucket, None)
            self.remaining[bucket] = self.horizon - 1
        self.plans[bucket] = plans
        self.pending[bucket] = pending

    def _activate(self) -> None:
        self.staging.clear()
        if self.running or self.learning is not None:
            return
        pending = self.pending.get(self.bucket)
        if not pending:
            # One unconfirmed prediction at most. Do not touch live banks,
            # even those currently serving a different token bucket.
            if self.writer is not None:
                for (bucket, layer), split in self.history.items():
                    if bucket == self.bucket and layer not in self.filled:
                        self.staging[layer] = split
                        break
            return
        # Limit IPC setup count and total pressure on each endpoint.
        budget = [16] * 8
        activated = 0
        for layer, split in tuple(pending.items()):
            hit = self.filled.get(layer) == split
            if not hit and any(n > b for n, b in zip(split.credits, budget)):
                # Keep blocked layers first in line for the next fresh budget.
                continue
            if self.writer is not None and not hit:
                # A single physical bank must be unreachable in *all* token
                # buckets while it is being rewritten by the private writer.
                for other, plans in self.plans.items():
                    plans.pop(layer, None)
                    if other != self.bucket:
                        self.pending[other].pop(layer, None)
                        self.history.pop((other, layer), None)
                self.staging[layer] = split
            else:
                if not hit:
                    for other in self.plans:
                        if other != self.bucket:
                            self.plans[other].pop(layer, None)
                            self.pending[other].pop(layer, None)
                            self.history.pop((other, layer), None)
                self.plans[self.bucket][layer] = pending.pop(layer)
                if hit:
                    continue
            budget = [b - n for b, n in zip(budget, split.credits)]
            activated += 1
            if activated == 4:
                break

    def _progress(self):
        ready = 1
        if self.learning is not None:
            if not self.learning.done():
                ready = 0
            elif self.learning.exception() is not None:
                return -1
        for future in self.running.values():
            if not future.done():
                ready = 0
            elif future.exception() is not None:
                return -1
        return ready

    def _collect(self, ready):
        if ready < 0:
            if self.learning is not None and self.learning.done():
                self.learning.result()
            for future in self.running.values():
                if future.done():
                    future.result()
            raise RuntimeError("EP8 background work failed on a peer")
        if ready:
            if self.learning is not None:
                result = self.learning.result()
                if not self.discard_learning:
                    self._accept(result)
                self.learning = None
                self.discard_learning = False
            for layer, future in self.running.items():
                runtime, split, generation = future.result()
                self.published[runtime] = split, generation
                self.filled[layer] = split
            self.running.clear()

    def submit(self, runtime):
        layer = runtime.diagnostic_layer
        if layer in self.running or runtime.normal_host_writer_group is None:
            raise RuntimeError("EP8 prefetch requires an idle host-owned bank")
        if layer in self.filled and self.pending[self.bucket].get(layer) != self.staging[layer]:
            raise RuntimeError("unconfirmed prediction cannot evict a resident bank")
        if self.writer_group is None:
            self.writer_group = dist.new_group(backend="gloo")
        if self.stream is None:
            self.stream = torch.musa.Stream(device=runtime.device)
        fence = torch.musa.Event()
        fence.record(runtime.stream)
        if runtime.rank == 0:
            logger.info("SGLANG_EP8_RESIDENT_FILL epoch=%d layer=%d speculative=%d", self.generation, layer, layer
                        not in self.pending.get(self.bucket, {}))
        self.running[layer] = self.writer.submit(self._fill, runtime, self.staging[layer], fence)

    @torch.inference_mode()
    def _fill(self, runtime, split, fence):
        # The private group isolates all IPC bootstrap and transaction votes
        # from foreground collectives. Only this worker waits for its stream.
        group = runtime.normal_host_writer_group
        with torch.musa.device(runtime.device), torch.musa.stream(self.stream):
            # CPU-side IPC retirement must follow the last consumer. The
            # foreground continues on the native path while this worker waits.
            fence.synchronize()
            runtime.resident_writer_group = runtime.normal_host_writer_group = self.writer_group
            try:
                generation = self._publish(runtime, split)
                self.stream.synchronize()
                return runtime, split, generation
            finally:
                runtime.normal_host_writer_group = group
                runtime.resident_writer_group = None

    def _publish(self, runtime, split):
        if runtime.normal_host_writer_group is None or getattr(runtime, "_normal_host_writer_failed", False):
            raise RuntimeError("resident split requires a healthy immutable host writer")
        if runtime.slots != self.width or runtime.cache.replica_slots != self.replicas:
            raise RuntimeError("resident policy and physical bank widths differ")
        requested = split.request(self.replicas)
        update = runtime.cache.prepare(requested, 0)
        started = time.monotonic_ns()
        runtime._apply_host_transaction(update, requested, 0, collect_migration_bytes=False)
        writer_us = (time.monotonic_ns() - started) // 1000
        generation = runtime.cache.generation
        if generation != update.generation + 1 and (update.transfers or generation != update.generation):
            raise RuntimeError("resident split transaction did not commit")
        table = route_table(runtime.cache, split, generation)
        runtime.resident_route_map = torch.tensor(table, dtype=torch.int64, pin_memory=True).to(runtime.device, non_blocking=True)
        if runtime.rank == 0:
            logger.info("SGLANG_EP8_RESIDENT_COMMIT layer=%d pairs=%d copies=%d writer_us=%d", runtime.diagnostic_layer, len(split.moves),
                        len(update.transfers), writer_us)
        return generation

    def execute(self, runtime, source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        layer = runtime.diagnostic_layer
        split = self.active[layer]
        if torch.musa.current_stream(runtime.device) != runtime.stream:
            raise RuntimeError("resident split requires the original normal stream")
        if runtime not in self.published or self.published[runtime][0] != split:
            if self.writer is not None:
                raise RuntimeError("EP8 foreground cannot migrate an unpublished split")
            self.published[runtime] = split, self._publish(runtime, split)
            self.filled[layer] = split
        if (runtime.cache.generation != self.published[runtime][1] or runtime.cache.weight_version != 0
                or runtime._normal_host_writer_failed or runtime.gpu_replica_cache is None):
            raise RuntimeError("resident split lost its committed weight bank")
        if runtime.tokens != ids.shape[0]:
            runtime.resize_tokens(ids.shape[0])
        if ids.shape != runtime.routed.shape or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("resident split requires integer Top8 routes")
        # Each disjoint pair has one destination. Resolve the current IDs
        # directly, reusing the normal executor's idle int64 scratch.
        selected = ids if ids.dtype == torch.int64 and ids.is_contiguous() else runtime.normal_routes.copy_(ids)
        runtime.planner_extension.resolve_normal_routes(selected, selected, runtime.resident_route_map, runtime.routed,
                                                        runtime.normal_route_invalid)
        runtime.planner_extension.guard_normal_route_groups(selected, runtime.routed, runtime.home, runtime.slots, runtime.world,
                                                            runtime.normal_group_ranks_per_server)
        executor = runtime.normal_executor
        executor.impl._probeep_resident_observer = (self, layer) if layer in self.sample_layers else None
        try:
            return executor(source, runtime.routed, weights)
        finally:
            executor.impl._probeep_resident_observer = None
