"""Greedy, per-expert admission with a measured pair-load cost model."""

import hashlib
import math
import pathlib
import statistics
import os
import json

from .hot_gate_endogenous import DEFAULT_HORIZON
from .native_admission import supports_normal_search
from .group_placement import price_group_placement
from .replica_cache import replica_transfer_rounds

_FAST_EMPTY_TRACE_EMITTED = False


def _trace_fast_empty_admission(*, candidate_count, world, horizon):
    """Emit one rank-local proof that the explicit owner-only arm was selected."""
    global _FAST_EMPTY_TRACE_EMITTED
    if (os.environ.get("PROBEEP_CROSS_SERVER_TRACE") != "1" or _FAST_EMPTY_TRACE_EMITTED):
        return
    _FAST_EMPTY_TRACE_EMITTED = True
    print("SGLANG_NORMAL_ADMISSION_FAST_EMPTY " + json.dumps(
        {
            "reason": "admit_disabled",
            "mode": "owner_only",
            "candidate_count": int(candidate_count),
            "world": int(world),
            "relief_horizon": int(horizon),
        },
        sort_keys=True),
          flush=True)


def validate_cross_replica_writer(weight_ipc, gpu_cache, prefetch_cache):
    """Cross publisher owns the bank; do not hide an already-built IPC writer."""
    if any(value is not None for value in (weight_ipc, gpu_cache, prefetch_cache)):
        raise RuntimeError("cross publisher bank already has an IPC/cache writer")


def validate_replica_write_plan(transfers, world, home, slots):
    """Snapshot one logical fill: exactly one expert per destination slot.

    Validate before IPC/P2P partitioning so two transport subsets cannot both
    claim the same target. Metadata must already be host integers; never read
    device scalars here. This is not a physical-storage alias registry.
    """
    if any(type(value) is not int or value < 1 for value in (world, home, slots)):
        raise ValueError("replica write geometry requires positive host integers")
    if slots < home:
        raise ValueError("replica slots cannot overlap home capacity")
    plan = tuple(transfers)
    targets = set()
    for entry in plan:
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            raise ValueError("replica write entry requires destination, slot, expert")
        destination, slot, expert = entry
        if any(type(value) is not int for value in entry):
            raise ValueError("replica write entries require host integers")
        if not (0 <= destination < world and home <= slot < slots and 0 <= expert < world * home):
            raise ValueError("replica write target or expert outside bank geometry")
        key = (destination, slot)
        if key in targets:
            raise ValueError("replica write plan has competing writers for one slot")
        targets.add(key)
    return tuple(tuple(entry) for entry in plan)


class MigrationGainLedger:
    """Every admitted migration has to show a measured gain, or admission stops.

    The planner's estimate is a prediction, and the finding that started this
    work was that the pair was full of predictions nobody checked.  The ledger
    therefore pairs the frame that demanded a fill with the next frame carrying
    the same demand and books `realized = before - after` per filled replica.  A
    window whose median realized gain is not positive closes admission: a
    migration that does not pay is a defect, not a result.
    """

    def __init__(self, *, window=16):
        if window < 1:
            raise ValueError("window must be positive")
        self.window = int(window)
        self._pending = {}  # demand signature -> (frame_ms, slots)
        self._gains = []  # realized ms per filled replica
        self._report_count = 0
        self._predicted = []  # planner estimates, when one is supplied

    @staticmethod
    def _key(signature):
        if signature is None:
            return None
        try:
            return tuple(tuple(row) for row in signature)
        except TypeError:
            return None

    def note_fill(self, *, signature, slots, frame_ms=None, predicted_ms=None):
        """Remember a fill so the next identical demand can be compared."""
        if slots is None or int(slots) <= 0:
            return
        key = self._key(signature)
        if key is None or frame_ms is None:
            return
        try:
            value = float(frame_ms)
        except (TypeError, ValueError):
            return
        if not math.isfinite(value) or value <= 0.0:
            return
        self._pending[key] = (value, int(slots))
        if predicted_ms is not None:
            self._predicted.append(float(predicted_ms))

    def note_frame(self, *, signature, frame_ms):
        """Book the realized gain of a fill once its demand repeats."""
        key = self._key(signature)
        if key is None or key not in self._pending:
            return None
        before, slots = self._pending.pop(key)
        try:
            after = float(frame_ms)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(after) or after <= 0.0:
            return None
        realized = (before - after) / max(1, slots)
        self._gains.append(realized)
        if len(self._gains) > self.window:
            del self._gains[:len(self._gains) - self.window]
        self._report()
        return realized

    @staticmethod
    def _median(values):
        # Lower median: a window that is half negative must not round up into a
        # positive verdict.
        ordered = sorted(values)
        return ordered[(len(ordered) - 1) // 2]

    def admits(self):
        """False once the measured gain of the window is not positive."""
        if not self._gains:
            return True
        return self._median(self._gains) > 0.0

    def _report(self):
        if not self._gains:
            return
        predicted = self._predicted[-1] if self._predicted else None
        print("[MIGRATION_GAIN] migrations=%d realized_ms=%.4f median_ms=%.4f "
              "predicted_ms=%s admit=%d" % (len(self._gains), self._gains[-1], self._median(
                  self._gains), "none" if predicted is None else "%.4f" % predicted, 1 if self.admits() else 0),
              flush=True)
        self._report_count += 1


def noise_floor_ms(samples, *, multiplier=2.0, minimum=1e-6):
    """The smallest difference this pair can resolve, from its own samples.

    A migration may only be admitted when its predicted relief beats the noise
    of the measurement that produced it; anything smaller is a coin flip.  The
    statistic is the median absolute deviation of the measured frame times, so
    it is machine, structure and scenario independent - no threshold table, no
    per-chip constant.  Two times the MAD is used because a single MAD is inside
    the spread of most frames.
    """
    values = [float(value) for value in samples if value is not None and math.isfinite(float(value)) and value > 0.0]
    if not values:
        return float(minimum)
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    # Median absolute deviation alone reads zero on quantized frames (more than
    # half the samples land on the same tick), which would silently disable the
    # floor.  The mean absolute deviation is the same quantity without that
    # failure mode, so the floor uses whichever is larger and stays a property
    # of the samples either way.
    spread = max(statistics.median(deviations), sum(deviations) / len(deviations))
    return max(float(multiplier) * spread, float(minimum))


class FittedNoiseGate:
    """A threshold that is nothing but the fitted noise of these measurements.

    Fed with one sample per measured frame, it answers the same question for an
    intra-node copy and a cross-rack copy: "is the predicted relief larger than
    what this pair can see?"  Until `min_samples` frames exist the honest answer
    is the profile's own floor, so a cold start behaves exactly like the shipped
    configuration.
    """

    def __init__(self, *, window=32, min_samples=8, multiplier=2.0, minimum=1e-6):
        self.window = max(2, int(window))
        self.min_samples = max(2, int(min_samples))
        self.multiplier = float(multiplier)
        self.minimum = float(minimum)
        self._samples = []

    def record_frame(self, frame_ms):
        try:
            value = float(frame_ms)
        except (TypeError, ValueError):
            return
        if not math.isfinite(value) or value <= 0.0:
            return
        self._samples.append(value)
        if len(self._samples) > self.window:
            del self._samples[:len(self._samples) - self.window]

    @property
    def ready(self):
        return len(self._samples) >= self.min_samples

    def floor_ms(self, fallback=0.0):
        if not self.ready:
            return float(fallback)
        return max(noise_floor_ms(self._samples, multiplier=self.multiplier, minimum=self.minimum), float(fallback))

    @property
    def median_ms(self):
        return statistics.median(self._samples) if self.ready else None

    def report(self):
        return {"samples": len(self._samples), "ready": self.ready, "floor_ms": self.floor_ms(), "window": self.window}


class NormalCostMeter:
    """Price a decision from the frames the pair actually ran.

    A shipped `control_ms`/`transfer_ms` pair is a calibration of one box: it is
    right where it was measured and silently wrong on the machine that pays it,
    which is how a 2p1d pair ended up charged world-8 numbers.  Every update the
    executor runs instead pays a fixed frame and a per-byte copy, so the meter
    fits `frame_ms = fixed + slope * bytes` on its own samples and only reports a
    price once the fit is identifiable.  Until then the honest answer is "no
    price", and admission refuses instead of admitting everything.

    The gain floor is the fit's own noise: a migration must beat twice the median
    absolute residual, because that is the smallest difference this pair can
    resolve.  Both numbers are therefore endogenous and machine independent.
    """

    def __init__(self, *, window=64, min_samples=8):
        if window < min_samples:
            raise ValueError("window must hold at least min_samples samples")
        self.window = int(window)
        self.min_samples = int(min_samples)
        self._samples = []  # (bytes, frame_ms)
        self._copies = []  # (bytes, copy_ms)
        self._refusals = {}  # reason -> count
        self._reported = set()

    def record_frame(self, *, copied_bytes, frame_ms):
        """Record one executor frame: the bytes it copied and its wall time."""
        try:
            copied = max(0, int(copied_bytes))
        except (TypeError, ValueError):
            return
        value = float(frame_ms)
        if not math.isfinite(value) or value <= 0.0:
            return
        self._samples.append((copied, value))
        if len(self._samples) > self.window:
            del self._samples[:len(self._samples) - self.window]

    def record_copy(self, *, copied_bytes, copy_ms):
        """Record one measured copy interval for the per-copy term."""
        try:
            copied = max(0, int(copied_bytes))
        except (TypeError, ValueError):
            return
        value = float(copy_ms)
        if not math.isfinite(value) or value <= 0.0:
            return
        self._copies.append((copied, value))
        if len(self._copies) > self.window:
            del self._copies[:len(self._copies) - self.window]

    @staticmethod
    def _fit(samples):
        """Least squares `y = a + b*x`; None when the slope is unidentified."""
        if len(samples) < 2:
            return None
        sizes = {size for size, _ in samples}
        if len(sizes) < 2:
            # Every sample copied the same amount: the fixed term and the slope
            # are the same number, so any split of them would be invented.
            return None
        mean_x = sum(size for size, _ in samples) / len(samples)
        mean_y = sum(value for _, value in samples) / len(samples)
        denominator = sum((size - mean_x)**2 for size, _ in samples)
        if denominator <= 0.0:
            return None
        slope = sum((size - mean_x) * (value - mean_y) for size, value in samples) / denominator
        if not math.isfinite(slope) or slope < 0.0:
            # More bytes cannot make a frame cheaper: a negative slope means the
            # window mixed two different frames, so the measurement is a defect.
            return None
        fixed = mean_y - slope * mean_x
        residuals = [abs(value - (fixed + slope * size)) for size, value in samples]
        residuals.sort()
        noise = residuals[len(residuals) // 2]
        return fixed, slope, noise

    def refuse(self, reason):
        """Count a refusal; the first occurrence of each reason is reported."""
        self._refusals[reason] = self._refusals.get(reason, 0) + 1
        if reason not in self._reported:
            self._reported.add(reason)
            print("[ADMISSION_METER_REFUSED] %s samples=%d copies=%d" % (reason, len(self._samples), len(self._copies)), flush=True)
        return None

    def costs(self, *, payload_bytes, route_ms=0.0, ms_per_route=0.0):
        """Return admission costs derived from measurements, or None.

        `None` means "no identifiable price yet"; callers must treat that as a
        refusal, never as "admit everything".
        """
        if len(self._samples) < self.min_samples:
            return self.refuse("samples")
        fitted = self._fit(self._samples)
        if fitted is None:
            return self.refuse("frame_fit")
        fixed, slope, noise = fitted
        try:
            payload = float(payload_bytes)
        except (TypeError, ValueError):
            return self.refuse("payload")
        if payload <= 0.0:
            return self.refuse("payload")
        per_copy = slope * payload
        # The per-copy term is measured directly when the pair has run a fan-out;
        # the fitted slope is the fallback because it is the same quantity.
        copy_marginal = per_copy
        if len(self._copies) >= 2:
            copy_fit = self._fit(self._copies)
            if copy_fit is not None:
                copy_marginal = copy_fit[1] * payload
        return {
            "transfer_ms": per_copy,
            "transfer_ms_local": per_copy,
            "control_ms": fixed,
            "route_ms": float(route_ms),
            "ms_per_route": float(ms_per_route),
            "min_gain_ms": max(2.0 * noise, 1e-6),
            "copy_marginal_ms": copy_marginal,
            "samples": len(self._samples),
            "copy_samples": len(self._copies),
            "source": "measured",
            "noise_ms": noise,
        }


def cross_server_migration_switch(value=None):
    """The run-level cross-server switch, from the live file first.

    This deployment's scheduler processes inherit a filtered environment: on the
    r135 launch the scheduler's own `environ` carried only two of the six
    `PROBEEP_CROSS_SERVER_*` names, so `PROBEEP_CROSS_SERVER_MIGRATION=1` never
    reached `cross_server_enabled()` and every "cross-server" cell was measuring
    the official path (addendum 164).  The switch file does reach them, so it is
    the authoritative source and the env stays the launch-time fallback.
    """
    if value is None:
        switch = cross_plan_switch()
        if "migration" in switch:
            value = str(switch.get("migration"))
        else:
            value = os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION", "0")
    return "1" if str(value).strip().lower() in ("1", "true", "yes", "on") else "0"


def cross_server_enabled(ffn_mode, has_planner, migration_env):
    """Whether this run may place replicas on the other machine.

    This is a *run-level* property: every rank of the EP group must answer the
    same, because the publish collective is entered from this flag.  It is
    therefore derived from immutable run inputs only (the FFN mode, whether the
    planner exists, and the operator switch), and never from per-batch state.
    """
    return (str(ffn_mode) == "fp8" and bool(has_planner) and str(migration_env) == "1")


def plan_cross_replicas(rows, counts, home, replica_slots, ranks_per_server, limit=None):
    """Place cross-rack replicas in python instead of the compiled planner.

    `plan_cross_server` faults whenever the placement really contains a
    cross-rack replica, and it cannot be reproduced outside a live EP group
    (addendum 132).  The placement it produced is simple enough to write here:
    for every destination rank, fill its free replica slots with the hottest
    experts that live on the *other* machine, which is exactly the traffic a
    starved rank is waiting for.

    `rows[destination][slot]` is an expert id or -1, `counts[rank][expert]` is
    this batch's route count.  The result is a new row table with the same shape;
    nothing else in the runtime changes, because the route table, the admission
    and the publisher all already read `replica_expert`.
    """
    world = len(rows)
    experts = len(counts[0]) if counts else 0
    if world == 0 or experts == 0:
        return [list(row) for row in rows]
    home = int(home)
    ranks_per_server = max(1, int(ranks_per_server))
    limit = 0 if limit is None else int(limit)
    total = [0] * experts
    for rank in range(world):
        row = counts[rank]
        for expert in range(experts):
            total[expert] += int(row[expert])
    # Hottest first, ties by expert id so every rank derives the same order.
    order = sorted((expert for expert in range(experts) if total[expert] > 0), key=lambda expert: (-total[expert], expert))
    result = [list(row) for row in rows]
    added = 0
    for destination in range(world):
        row = result[destination]
        for slot in range(min(int(replica_slots), len(row))):
            if row[slot] >= 0:
                continue
            if limit and added >= limit:
                return result
            destination_server = destination // ranks_per_server
            pick = -1
            for expert in order:
                if (expert // home) // ranks_per_server == destination_server:
                    continue  # already local to this machine
                if expert in row:
                    continue  # this destination already has a copy
                pick = expert
                break
            if pick < 0:
                break
            row[slot] = pick
            added += 1
    return result


def choice_table_rows(experts, home, slots, world, pairs, *, max_choices=None):
    """The routing choice table as one flat list plus its width.

    `experts` is `world * home` and row `expert` lists the physical slots that
    hold that expert: the owner slot first, then every replica that is ready and
    admitted, ordered by the `pairs` the caller supplies.  Returning a flat list
    is what makes the runtime upload the table in one device copy instead of the
    256 per-expert tensor assignments it used to perform inside `plan()` (2.4 ms
    of a ~10 ms layer, addendum 145).
    """
    home, slots, world = int(home), int(slots), int(world)
    if max_choices is not None and max_choices < 1:
        raise ValueError("choice table must include the owner")
    total = max(1, world * home)
    rows = [[(index // home) * slots + (index % home)] for index in range(total)]
    for destination, replica_index, expert in pairs:
        destination = int(destination)
        expert = int(expert)
        if expert < 0 or expert >= total:
            continue
        slot = home + int(replica_index)
        if slot >= slots or (max_choices is not None and len(rows[expert]) >= max_choices):
            continue
        rows[expert].append(destination * slots + slot)
    width = max(len(row) for row in rows) if max_choices is None else max_choices
    flat = []
    for row in rows:
        flat.extend(row)
        flat.extend([-1] * (width - len(row)))
    return flat, width


def plan_cross_replicas_device(replica_expert, counts, home, replica_slots, ranks_per_server, limit=None):
    """Device-resident cross-rack replica placement (Method 2).

    Produces bit-identical output to `plan_cross_replicas` without calling
    `.cpu().tolist()` on `replica_expert` or `counts`.  Every destination rank
    fills its free replica slots (`< 0`) with the hottest remote-server experts
    (tie-broken by ascending expert id) that are not already in that row.
    """
    import torch

    if replica_expert.numel() == 0 or counts.numel() == 0:
        return replica_expert.clone(), 0
    device = replica_expert.device
    dtype = replica_expert.dtype
    world, row_slots = int(replica_expert.shape[0]), int(replica_expert.shape[1])
    experts = int(counts.shape[1])
    home = int(home)
    use_slots = min(int(replica_slots), row_slots)
    ranks_per_server = max(1, int(ranks_per_server))
    limit_val = 0 if limit is None else int(limit)
    if use_slots <= 0:
        return replica_expert.clone(), 0

    total = counts.to(torch.int32).sum(dim=0)
    expert_ids = torch.arange(experts, device=device, dtype=torch.int32)
    # Sort descending by total load, tie-breaking by ascending expert id.
    sort_key = (-total) * (experts + 1) + expert_ids
    order = torch.argsort(sort_key).to(torch.int32)
    valid_order_mask = total[order] > 0
    order_servers = (order // home) // ranks_per_server  # [E]

    dest_ranks = torch.arange(world, device=device, dtype=torch.int32).unsqueeze(1)
    dest_servers = dest_ranks // ranks_per_server  # [W, 1]

    # Remote experts per destination in sorted order: [W, E]
    remote_mask = (order_servers.unsqueeze(0) != dest_servers) & valid_order_mask.unsqueeze(0)
    existing = replica_expert.to(torch.int32)  # [W, S]
    already_present = (order.unsqueeze(0).unsqueeze(2) == existing.unsqueeze(1)).any(dim=2)
    candidate_mask = remote_mask & (~already_present)  # [W, E]

    # Free slots per destination in [0, use_slots): [W, use_slots]
    sub = replica_expert[:, :use_slots]
    free_mask = sub < 0  # [W, use_slots]
    free_counts = free_mask.sum(dim=1)  # [W]

    # Rank candidates 0, 1, 2, ... within each destination row using scatter (no 3D tensor)
    cand_rank = candidate_mask.to(torch.int32).cumsum(dim=1) - 1  # [W, E]
    cand_avail = candidate_mask.sum(dim=1)  # [W]

    fills_per_dest = torch.minimum(free_counts, cand_avail)  # [W]
    if limit_val > 0:
        cum_before = fills_per_dest.cumsum(dim=0) - fills_per_dest
        allowed_per_dest = (limit_val - cum_before).clamp(min=0)
        fills_per_dest = torch.minimum(fills_per_dest, allowed_per_dest)

    free_ord = free_mask.to(torch.int64).cumsum(dim=1) - 1  # [W, use_slots]
    will_fill = free_mask & (free_ord < fills_per_dest.unsqueeze(1))

    # Scatter valid candidates with rank < use_slots into [W, use_slots + 1]
    keep_cand = candidate_mask & (cand_rank < use_slots)
    target_col = torch.where(keep_cand, cand_rank, torch.full_like(cand_rank, use_slots)).to(torch.int64)
    picked_buf = torch.full((world, use_slots + 1), -1, dtype=dtype, device=device)
    picked_buf.scatter_(1, target_col, order.to(dtype).unsqueeze(0).expand(world, experts))

    safe_ord = free_ord.clamp(min=0, max=max(0, use_slots - 1))
    chosen = picked_buf[:, :use_slots].gather(1, safe_ord)
    new_sub = torch.where(will_fill, chosen, sub)

    if use_slots == row_slots:
        result = new_sub
    else:
        result = replica_expert.clone()
        result[:, :use_slots] = new_sub

    res_i32 = result.to(torch.int32)
    valid_res = res_i32 >= 0
    res_servers = (res_i32.clamp_min(0) // home) // ranks_per_server
    cross_mask = valid_res & (res_servers != dest_servers)
    requested_cross_t = cross_mask.sum()
    return result, requested_cross_t


def choice_table_device(placed,
                        home,
                        slots,
                        world,
                        ranks_per_server,
                        ready_mask=None,
                        admitted_mask=None,
                        max_choices=None,
                        include_intra=False):
    """Build `[experts, max_choices]` choice table on device (Method 2).

    Matches `choice_table_rows` bit-for-bit: column 0 is the owner slot
    `(expert // home) * slots + (expert % home)`, followed by ready and admitted
    replica slots `destination * slots + home + replica_index` in
    lexicographical `(destination, replica_index)` order, padded with `-1`.
    When `max_choices` is provided (e.g. `1 + world`), pads to that fixed width
    without any device-to-host `.item()` sync.
    """
    import torch

    device = placed.device
    home, slots, world = int(home), int(slots), int(world)
    ranks_per_server = max(1, int(ranks_per_server))
    experts = max(1, world * home)
    replica_slots = int(placed.shape[1]) if placed.ndim == 2 else 0

    expert_ids = torch.arange(experts, device=device, dtype=torch.int32)
    owners = ((expert_ids // home) * slots + (expert_ids % home)).unsqueeze(1)  # [E, 1]
    if replica_slots <= 0 or placed.numel() == 0 or ready_mask is None:
        return owners, torch.ones((experts, ), dtype=torch.int64, device=device)

    placed_i32 = placed.to(torch.int32)  # [W, R]
    dest_ranks = torch.arange(world, device=device, dtype=torch.int32).unsqueeze(1)  # [W, 1]
    rep_idx = torch.arange(replica_slots, device=device, dtype=torch.int32).unsqueeze(0)  # [1, R]
    slot_ids = dest_ranks * slots + (home + rep_idx)  # [W, R]

    exp_owner = placed_i32.clamp_min(0) // home
    valid = (placed_i32 >= 0) & (placed_i32 < experts) & ((home + rep_idx) < slots) & (dest_ranks != exp_owner)
    dest_server = dest_ranks // ranks_per_server
    exp_server = exp_owner // ranks_per_server
    link_ok = valid if include_intra else (valid & (dest_server != exp_server))
    is_cross = link_ok & ready_mask.to(device=device, dtype=torch.bool)

    if admitted_mask is not None:
        safe_exp = placed_i32.clamp(min=0, max=experts - 1).to(torch.int64)
        adm = admitted_mask.to(device=device, dtype=torch.bool)[dest_ranks.to(torch.int64).expand_as(safe_exp), safe_exp]
        is_cross = is_cross & adm

    # Flatten in (destination, replica_index) order: length P = W * R
    P = world * replica_slots
    flat_exp = placed_i32.reshape(-1)  # [P]
    flat_slot = slot_ids.reshape(-1)  # [P]
    flat_valid = is_cross.reshape(-1)  # [P]

    # Match each expert E against the P candidate slots: [E, P]
    e_grid = expert_ids.unsqueeze(1)  # [E, 1]
    matches = flat_valid.unsqueeze(0) & (flat_exp.unsqueeze(0) == e_grid)  # [E, P]
    counts_per_exp = matches.sum(dim=1)  # [E]

    # Scatter matched slots into fixed width cap = min(P, world) (no 3D tensor)
    cap = min(P, world) if max_choices is None else max(1, int(max_choices) - 1)
    ord_in_exp = matches.to(torch.int64).cumsum(dim=1) - 1  # [E, P]
    keep = matches & (ord_in_exp < cap)
    target_col = torch.where(keep, ord_in_exp, torch.full_like(ord_in_exp, cap))
    extra_buf = torch.full((experts, cap + 1), -1, dtype=torch.int32, device=device)
    extra_buf.scatter_(1, target_col, flat_slot.unsqueeze(0).expand(experts, P))

    if max_choices is not None:
        table = torch.cat([owners, extra_buf[:, :cap]], dim=1)
        route_counts = (counts_per_exp.clamp(max=cap) + 1).to(torch.int64)
        return table, route_counts

    max_extra = int(counts_per_exp.max().item())
    if max_extra <= 0:
        return owners, torch.ones((experts, ), dtype=torch.int64, device=device)

    table = torch.cat([owners, extra_buf[:, :max_extra]], dim=1)
    route_counts = (counts_per_exp + 1).to(torch.int64)
    return table, route_counts


class AsyncLag1CrossPlanner:
    """EPLB-style lag-1 non-blocking asynchronous cross-server planner (Method 1).

    Decouples cross-server observation/planning from the current layer's critical
    path:
    - Enqueues an asynchronous D2H copy of `counts` and `replica_expert` into
      pinned host buffers on a dedicated side stream and records a completion event.
    - Never calls `.synchronize()` or blocking `.cpu().tolist()` on the hot stream;
      polls `event.query()` non-blockingly on subsequent invocations.
    - While the side-stream copy is in flight, immediately returns the latest
      committed choice table (or the owner-only table on cold start).
    """

    def __init__(self, world, home, slots, device):
        import torch

        self.world = int(world)
        self.home = int(home)
        self.slots = int(slots)
        self.experts = max(1, self.world * self.home)
        self.replica_slots = max(0, self.slots - self.home)
        self.device = device
        self._pin = hasattr(device, "type") and device.type != "cpu"
        self.pinned_counts = None
        self.pinned_rows = None
        self.pinned_table = None
        self.pinned_placed = None
        self.side_stream = None
        self.copy_event = None
        self.pending = False
        self.committed_placed = None
        # The committed placement as a host table.  The commit already
        # materialized it to decide the choice table, so the layer's cache
        # transaction can consume this instead of reading the device table back
        # (one stream drain per MoE layer).  `None` until the first commit.
        self.committed_placed_list = None
        self.committed_choice_table = None
        self.committed_route_counts = None
        self.committed_requested_cross = 0
        self.generations = 0
        self.polls = 0
        self.reuses = 0

        expert_ids = torch.arange(self.experts, device=device, dtype=torch.int32)
        self.owner_table = ((expert_ids // self.home) * self.slots + (expert_ids % self.home)).unsqueeze(1)
        self.owner_counts = torch.ones((self.experts, ), dtype=torch.int64, device=device)

    def _ensure_buffers(self, counts, replica_expert):
        import torch

        if self.pinned_counts is None or self.pinned_counts.shape != counts.shape:
            self.pinned_counts = torch.empty(counts.shape, dtype=counts.dtype, device="cpu", pin_memory=self._pin)
        if self.pinned_rows is None or self.pinned_rows.shape != replica_expert.shape:
            self.pinned_rows = torch.empty(replica_expert.shape, dtype=replica_expert.dtype, device="cpu", pin_memory=self._pin)
            self.pinned_placed = torch.empty(replica_expert.shape, dtype=replica_expert.dtype, device="cpu", pin_memory=self._pin)
        if self._pin and self.side_stream is None and hasattr(torch, "musa"):
            self.side_stream = torch.musa.Stream(device=self.device)
            self.copy_event = torch.musa.Event()

    def poll_and_commit(self, ranks_per_server, limit, slot_ready_fn, admitted_now):
        """Non-blockingly poll the in-flight pinned D2H copy and commit if ready."""
        import torch

        if not self.pending:
            return False
        self.polls += 1
        if self.copy_event is not None and not self.copy_event.query():
            return False
        self.pending = False
        rows = self.pinned_rows.tolist()
        counts_list = self.pinned_counts.tolist()
        placed = plan_cross_replicas(rows, counts_list, self.home, self.replica_slots, ranks_per_server, limit)
        requested_cross = sum(expert >= 0 and (expert // self.home) // ranks_per_server != destination // ranks_per_server
                              for destination, row in enumerate(placed) for expert in row)
        pairs = []
        for destination, row in enumerate(placed):
            for replica_index, expert in enumerate(row):
                if expert is None or int(expert) < 0:
                    continue
                expert = int(expert)
                if expert // self.home == int(destination):
                    continue
                if slot_ready_fn is not None and not slot_ready_fn(destination, self.home + replica_index, expert=expert):
                    continue
                if admitted_now is not None and (int(destination), expert) not in admitted_now:
                    continue
                pairs.append((int(destination), replica_index, expert))
        flat, max_choices = choice_table_rows(self.experts, self.home, self.slots, self.world, pairs)
        if self.side_stream is not None:
            if (self.pinned_table is None or self.pinned_table.shape != (self.experts, max_choices)):
                self.pinned_table = torch.empty((self.experts, max_choices), dtype=torch.int32, device="cpu", pin_memory=True)
            self.pinned_table.view(-1).copy_(torch.tensor(flat, dtype=torch.int32))
            self.pinned_placed.copy_(torch.tensor(placed, dtype=self.pinned_rows.dtype))
            with torch.musa.stream(self.side_stream):
                choice_table = torch.empty((self.experts, max_choices), dtype=torch.int32, device=self.device)
                choice_table.copy_(self.pinned_table, non_blocking=True)
                placed_dev = torch.empty_like(self.committed_placed) if (
                    self.committed_placed is not None and self.committed_placed.shape == self.pinned_placed.shape) else torch.empty(
                        self.pinned_placed.shape, dtype=self.pinned_rows.dtype, device=self.device)
                placed_dev.copy_(self.pinned_placed, non_blocking=True)
                route_counts = (choice_table >= 0).sum(dim=1)
        else:
            choice_table = torch.tensor(flat, dtype=torch.int32, device=self.device).view(self.experts, max_choices)
            placed_dev = torch.tensor(placed, dtype=self.pinned_rows.dtype, device=self.device)
            route_counts = (choice_table >= 0).sum(dim=1)
        self.committed_placed = placed_dev
        self.committed_placed_list = tuple(tuple(row) for row in placed)
        self.committed_choice_table = choice_table
        self.committed_route_counts = route_counts
        self.committed_requested_cross = int(requested_cross)
        self.generations += 1
        return True

    def enqueue(self, counts, replica_expert, main_stream=None):
        """Stage a non-blocking D2H snapshot when no snapshot is currently pending."""
        import torch

        if self.pending:
            return False
        self._ensure_buffers(counts, replica_expert)
        if self.side_stream is not None and main_stream is not None:
            self.side_stream.wait_stream(main_stream)
            with torch.musa.stream(self.side_stream):
                self.pinned_counts.copy_(counts, non_blocking=True)
                self.pinned_rows.copy_(replica_expert, non_blocking=True)
                self.copy_event.record(self.side_stream)
        else:
            self.pinned_counts.copy_(counts, non_blocking=True)
            self.pinned_rows.copy_(replica_expert, non_blocking=True)
            if self.copy_event is not None:
                self.copy_event.record()
        self.pending = True
        return True

    def active_state(self, fallback_replica_expert):
        """Return `(replica_expert, choice_table, route_counts, requested_cross)`."""
        if self.committed_choice_table is None:
            return (fallback_replica_expert, self.owner_table, self.owner_counts, 0)
        self.reuses += 1
        return (self.committed_placed, self.committed_choice_table, self.committed_route_counts, self.committed_requested_cross)


def cross_server_layer_limit():
    """How many MoE layers of a forward pass may carry cross-server replicas.

    A probe does not need all 45 layers to prove a mechanism: publishing on the
    first `PROBEEP_NORMAL_LAYER_LIMIT` layers exercises the whole path in a
    couple of minutes, and the remaining layers run at baseline speed.  Zero
    means no limit, which is what every measurement run uses.
    """
    try:
        return max(0, int(os.environ.get("PROBEEP_NORMAL_LAYER_LIMIT", "0") or 0))
    except (TypeError, ValueError):
        return 0


def cross_server_layer_enabled(enabled, layer_index, limit=None):
    """Whether this MoE layer may place and publish cross-server replicas.

    The decision is a pure function of the layer ordinal, which every rank counts
    identically, so a limited probe stays collective-uniform: the same layers
    publish on both machines and the other layers fall back to owner placement.
    """
    if not enabled:
        return False
    limit = cross_server_layer_limit() if limit is None else int(limit)
    if limit <= 0:
        return True
    return int(layer_index) < limit


def normal_moe_layer_ordinal(state, layer_id, batch_key=None):
    """Return one ordinal without mixing concurrently served batches.

    Runtime objects are cached per layer, while SGLang can interleave several
    request batches in one process. A single ``last_layer_id`` cursor can then
    reset another request's layer limit and split collective paths. Explicit
    batch identities get independent cursors; the legacy cursor remains for
    callers without an identity.
    """
    if not isinstance(state, dict):
        raise TypeError("layer ordinal state must be a dict")
    layer_id = int(layer_id)
    if batch_key is not None:
        try:
            hash(batch_key)
            key = batch_key
        except TypeError:
            key = repr(batch_key)
        batches = state.setdefault("batches", {})
        cursor = batches.setdefault(key, {})
        ordinal = normal_moe_layer_ordinal(cursor, layer_id)
        if len(batches) > 64:
            for stale in list(batches)[:-32]:
                batches.pop(stale, None)
        return ordinal
    # Without an explicit ForwardBatch identity, a shared last-layer cursor is
    # unsafe: interleaved batches can present a lower layer id and reset a
    # different batch to ordinal zero. Keep a stable process-local mapping for
    # the runtime layer objects instead. The first-seen order is the model's
    # normal forward order; repeated or interleaved visits reuse that ordinal.
    layers = state.setdefault("layers", {})
    if layer_id not in layers:
        layers[layer_id] = len(layers)
    return int(layers[layer_id])


def must_publish_cross_server(enabled, has_fp8_banks):
    """Whether this rank must enter the cross-server publish collective.

    The publish starts with `dist.all_reduce(expert_mask)` over the EP group, so
    every rank of the group has to enter it on the same layer.  Two rank-local
    tests have already broken that invariant in production: gating on the rank's
    own transfer list (a rank with an empty update skipped the collective) and
    gating on a flag derived from the plan (only the ranks that saw a cross slot
    entered, {0..7} and then {4..7}, while their peers blocked in `all_reduce`
    until the 300 s scheduler watchdog killed the job with exit -3).

    The only rank-uniform input is the run-level switch, so that is the gate.
    Whether a rank *has* bytes to publish is discovered inside the collective by
    the mask union, and an empty union publishes nothing (`experts` empty), so
    the price of the steady state is one small all_reduce per layer.
    """
    return bool(enabled) and bool(has_fp8_banks)


def module_names_for_patch(loaded_names, suffix="moe.ep_moe.layer"):
    """Every loaded module name that can own the MoE layer class.

    Two `sys.path` entries can both provide
    `sglang.srt.layers.moe.ep_moe.layer`, and a launch that patched one copy
    printed its install line while every request still took the official path
    (`probeep_return` stayed 0, the traceback showed `ep_moe/layer.py` from the
    other entry).  Patching by name over the loaded set fixes the copy the model
    actually instantiates, whichever one that is.
    """
    return sorted(name for name in loaded_names if name == suffix or name.endswith("." + suffix))


def install_patched_function(modules, name, original, replacement):
    """Rebind a module-level function that other modules imported by name.

    `mimo_v2` does `from ... import get_moe_impl_class`, so replacing the
    attribute on the defining module alone leaves every already-imported caller
    pointing at the original.  Only references that are *the same object* are
    rebound, so unrelated callables with the same name are never touched.
    Returns the module names that were rebound.
    """
    rebound = []
    for module_name, module in modules:
        if getattr(module, name, None) is original:
            setattr(module, name, replacement)
            rebound.append(module_name)
    return rebound


def modules_needing_patch(modules, attribute, method, owner_name="DeepEPMoE"):
    """Modules whose owner still carries a different implementation.

    Patching once is not enough: the model can import its own copy of the MoE
    layer after the adapter installs, and a launch then serves the official path
    while printing the install line (`probeep_return` stayed 0, `PREFILL_INIT` 0).
    Re-scanning for "is the attribute still not ours" makes the install
    self-healing instead of order-dependent.
    """
    return [
        name for name, module in modules if getattr(getattr(module, owner_name, None), attribute, None) is not None
        and getattr(getattr(module, owner_name), attribute) is not method
    ]


def install_patched_method(modules, attribute, method, owner_name="DeepEPMoE"):
    """Set `attribute` on `owner_name` in every module that carries it.

    Returns the names that were patched; an empty list means the adapter is not
    installed anywhere and the launch must not proceed quietly.
    """
    patched = []
    for name, module in modules:
        owner = getattr(module, owner_name, None)
        if owner is not None and hasattr(owner, attribute):
            setattr(owner, attribute, method)
            patched.append(name)
    return patched


def forced_cross_server_price(weight_bytes, max_seeds, force):
    """Operator override for a deterministic cross-server cell.

    The seed planner refuses a seed when its predicted marginal gain does not pay
    for moving that expert's weights, so the admission outcome varies with the
    batch and a cell cannot be used as a measurement ("pass" says nothing, a hang
    cannot be reproduced).  `PROBEEP_CROSS_SERVER_FORCE=n` keeps the planner
    honest about capacity (slots and byte headroom are still enforced inside the
    kernel) while pricing the weight transfer eight times cheaper and raising the
    seed cap to `n`, so the same cell always exercises the same path.
    """
    force = int(force)
    if force <= 0:
        return int(weight_bytes), int(max_seeds)
    return max(1, int(weight_bytes) // 8), max(int(max_seeds), min(force, 32))


def publish_expert_set(transfers):
    """The expert union a rank can derive from its own transfer list.

    `update.transfers` is the *global* admitted list - the planner builds it
    from all-gathered expert counts, so every rank that runs the layer holds the
    same entries.  Deriving the union locally therefore removes the mask
    ``all_reduce`` from the publish, and a round with no admitted cross transfer
    then enters no collective at all.  That matters because the skew-100
    deadlock was a rank skipping one such empty round while the other fifteen
    blocked in the mask reduction (addendum 111): "nothing to send" must never
    require agreement.
    """
    return sorted({int(expert) for _, _, expert in transfers})


CROSS_PLAN_SWITCH_PATH = os.environ.get("PROBEEP_CROSS_PLAN_SWITCH")
_cross_plan_switch_cache = {"key": None, "value": {}}


def cross_plan_switch():
    """The live A/B switch: `{cross_plan_mode, symmetric_latch, ...}` from one file.

    Every rank reads this once per MoE layer, so it has to cost no more than a
    `stat`: an unconditional `read_text` per layer would put its own syscall
    inside the window the switch exists to measure.  A missing or malformed file
    is an empty switch, which keeps every caller on its env/compiled default
    instead of turning a typo into a crash mid-prefill.
    """
    if not CROSS_PLAN_SWITCH_PATH:
        return {}
    try:
        status = os.stat(CROSS_PLAN_SWITCH_PATH)
    except OSError:
        return {}
    key = (status.st_mtime_ns, status.st_size)
    if _cross_plan_switch_cache["key"] == key:
        return _cross_plan_switch_cache["value"]
    value = {}
    try:
        text = pathlib.Path(CROSS_PLAN_SWITCH_PATH).read_text(encoding="utf-8").strip()
        if text.startswith("{"):
            parsed = json.loads(text)
            value = parsed if isinstance(parsed, dict) else {}
        elif text:
            value = {"cross_plan_mode": text}
    except Exception:
        value = {}
    _cross_plan_switch_cache["key"] = key
    _cross_plan_switch_cache["value"] = value
    return value


def cross_server_plan_mode():
    mode = str(cross_plan_switch().get("cross_plan_mode") or os.environ.get("PROBEEP_CROSS_SERVER_PLAN_MODE", "")
               or "device").strip().lower()
    if mode in ("device", "gpu", "method2"):
        return "device"
    if mode in ("async_lag1", "lag1", "async", "method1"):
        return "async_lag1"
    return "python"


def cross_server_collective_mode(value=None):
    """Whether cross-server publishing makes every layer a collective.

    The publish broadcasts each selected expert over the EP group, so a rank
    that returns to the official executor for one layer leaves the remaining
    ranks blocked in that broadcast - which is the skew-100 hang.  In this mode
    no rank may take a per-rank early return: every rank plans, every rank joins
    the publish, and only the local copy list differs.

    When `PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH=1` is set and no explicit `value`
    override is passed, rank-symmetric batch-level decisions (`same_batch`) are
    allowed to latch across layers because every rank in the EP group received
    the identical all-reduced verdict.
    """
    enabled_values = ("1", "true", "yes", "on")
    if value is not None:
        return str(value).strip().lower() in enabled_values
    # The live latch can suppress a collective, but cannot enable migration.
    # Avoid touching the per-run switch file on the ordinary local path: this
    # predicate is queried at every normal layer, while a disabled run can
    # never consume the file's cross-server fields.
    migration = os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION", "0")
    if migration.strip().lower() not in enabled_values:
        return False
    # The switch file wins over the latch environment only when migration is
    # armed. This preserves dynamic A/B changes without adding a syscall to
    # every balanced/intra-node layer.
    switch = cross_plan_switch()
    if "symmetric_latch" in switch:
        latch = str(switch.get("symmetric_latch")).strip().lower()
    else:
        latch = os.environ.get("PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH", "0")
    return latch not in enabled_values


def memory_fields(allocated_bytes, reserved_bytes, free_bytes):
    """Format a memory snapshot for the migration trace.

    The remaining burst OOM has only ~50 MiB of margin and no trace of which
    allocation needs it, so every migration stage reports the allocator state it
    started from.
    """

    def mb(value):
        if value is None:
            return None
        return round(float(value) / 2**20, 1)

    return dict(allocated_mb=mb(allocated_bytes), reserved_mb=mb(reserved_bytes), free_mb=mb(free_bytes))


def clamp_candidate_rows(rows, available):
    """Clamp one queued candidate to the owner load that is still unassigned.

    When a hotspot is split across several destinations the candidate list can
    ask for more routes than the owner has left.  Raising there fails the whole
    launch for a plan that merely needs to stop early; the clamped remainder is
    simply left on its owner, which is the reference semantics.
    """
    rows = int(rows)
    available = int(available)
    if available <= 0:
        return 0, rows > 0
    if rows > available:
        return available, True
    return rows, False


def shared_bank(cache, key, factory):
    """Return one buffer per key, creating it on first use.

    Replica slots are filled before a layer's FFN and read during that layer, so
    a single buffer per geometry serves every layer.  Allocating one per layer
    costs ~400 MB x 34 layers (~13 GB), which is exactly the gap that made the
    ProbeEP launch OOM at 0.78, 0.72 and 0.60 mem-fraction while the official
    path fit comfortably.
    """
    bank = cache.get(key)
    if bank is None:
        bank = factory()
        cache[key] = bank
    return bank


def fit_replica_slots(requested, bytes_per_slot, free_bytes, reserve_bytes):
    """Largest replica-slot count that still fits beside the native buffers.

    The replica bank is allocated *in addition* to DeepEP's own buffers, so the
    tightest rank runs out of memory while every other rank is fine and the
    surviving peers only report a gloo reset.  Clamping to the measured free
    memory turns that silent asymmetric death into a smaller, reported plane.
    Returns 0 when not even one replica fits.
    """
    requested = int(requested)
    if requested <= 0 or bytes_per_slot <= 0:
        return max(0, requested)
    available = int(free_bytes) - int(reserve_bytes)
    if available <= 0:
        return 0
    return max(0, min(requested, available // int(bytes_per_slot)))


def cross_slot_count(requested, home, ranks_per_server):
    """How many replica slots of a placement live on the other machine.

    `requested` is the plan's `replica_expert` table (one row per destination
    rank, -1 for an empty slot).  Used for reporting and for the plan-wide
    judgement; the *collective* is gated on the run-level switch instead, because
    a placement-derived flag is only visible on the ranks that planned.
    """
    count = 0
    for destination, row in enumerate(requested):
        for expert in row:
            if expert is None or int(expert) < 0:
                continue
            if (int(expert) // int(home)) // int(ranks_per_server) != (int(destination) // int(ranks_per_server)):
                count += 1
    return count


def may_create_ipc_plane(cross_server):
    """Whether this layer may build the same-node `ImmutableWeightIPC` object.

    `PROBEEP_MUSA_WEIGHT_IPC=1` used to create it on the first admitted layer of
    *every* run, including runs where the cross-server publisher owns the
    transport.  That constructor gathers peer descriptors with a gloo
    `all_gather_object` from inside the per-layer path; with the CPU planner and
    uneven updates one rank closes the pair and the scheduler dies with
    "Connection closed by peer" (-3).  One rank-uniform layer decision selects
    the plane, so a cross-owned layer must not construct it.
    """
    return not cross_server


# `moonep_plan.cu` writes the seed planner's verdict into a summary tensor.  The
# layout is `[donor_after?..., receiver_after?..., evaluations, <pad>,
# stop_reason, deferred_expert]` with two entries per server ahead of it, and the
# enum below is `SeedStopReason` in the same order.  Decoding it costs one host
# read of an 8-element tensor on a traced path, and it is the only way to know
# *why* a cross-server plan requested nothing - the case that shipped for months
# with `requested_cross: 0` and no explanation.
SEED_STOP_REASONS = (
    "balanced",
    "no_candidate",
    "no_marginal_gain",
    "endpoint_budget",
    "limit",
    "no_rank_gain",
    "remote_slot_capacity",
    "placement_failure",
)


def cross_server_stop_reason(summary, servers=2):
    """Name the seed planner's stop reason from its summary tensor."""
    rows = [int(value) for value in summary]
    index = 2 * int(servers) + 2
    if index >= len(rows):
        return "unknown(short)"
    value = rows[index]
    if 0 <= value < len(SEED_STOP_REASONS):
        return SEED_STOP_REASONS[value]
    return f"unknown({value})"


def cross_server_deferred_expert(summary, servers=2):
    """The expert the planner wanted but could not place, or -1."""
    rows = [int(value) for value in summary]
    index = 2 * int(servers) + 3
    if index >= len(rows):
        return -1
    return rows[index]


def cross_server_budget(bank_bytes, override_mb=None):
    """The per-rank bytes a cross-server publish may carry, and one payload.

    `PROBEEP_CROSS_SERVER_HEADROOM_MB` defaulted to 16 MB while one FP8 expert
    bank on this model is 25.17 MB, so the planner's capacity test could never
    carry a single bank and the cross-server plane was dead by default - the
    seeds were refused before any bytes moved.  The budget is only an admission
    number (a 16-element int tensor), never an allocation, so the honest default
    is derived from the bank this runtime actually loads: eight passengers.
    """
    bank = int(bank_bytes or 0)
    if bank <= 0:
        bank = 25_171_968
    if override_mb is not None and int(override_mb) > 0:
        return int(override_mb) * 1024 * 1024, bank
    return max(16 * 1024 * 1024, 8 * bank), bank


def amortize_admission_costs(costs):
    """Charge cold copy/control once across the replica reuse horizon.

    A 1P1D hotspot replica stays for the remaining MoE layers of the same
    request. Pricing transfer+control against a single layer's FFN relief
    prunes an 18-tile expert even when the batch-level copy is profitable.
    """
    if costs is None:
        return None
    try:
        horizon = max(1, int(costs.get("horizon", 1) or 1))
    except (TypeError, ValueError):
        horizon = 1
    if horizon == 1:
        return costs
    scaled = dict(costs)
    scaled["transfer_ms"] = float(costs["transfer_ms"]) / horizon
    scaled["control_ms"] = float(costs["control_ms"]) / horizon
    scaled["min_gain_ms"] = float(costs["min_gain_ms"]) / horizon
    scaled["horizon"] = horizon
    return scaled


def padded_load(bank, alignment):
    """Tile-rounded work for one rank's expert bank."""
    if not bank:
        return 0
    return sum((count + alignment - 1) // alignment * alignment for count in bank.values())


def relief_horizon_of(costs):
    """The reuse window the gate prices this shape over.

    One owner: the same default the admission gate uses
    (`hot_gate_endogenous.DEFAULT_HORIZON`), read from the same table, so the
    planner cannot price a plan at one layer while the gate that asked for it
    priced the relief at thirty-two.  That mismatch admitted a planner call per
    layer and then moved nothing, which is the overhead measured at skew 100.
    """
    try:
        horizon = int((costs or {}).get("horizon") or DEFAULT_HORIZON)
    except (TypeError, ValueError):
        return int(DEFAULT_HORIZON)
    return horizon if horizon >= 1 else int(DEFAULT_HORIZON)


def counts_digest(expert_counts):
    """Stable digest of a route-count vector, for deduplicating audit payloads."""
    hasher = hashlib.sha256()
    for value in expert_counts:
        hasher.update(int(value).to_bytes(8, "little", signed=True))
    return hasher.hexdigest()


def admit_normal_replicas(cache,
                          requested,
                          assigned,
                          expert_counts,
                          weight_version,
                          costs,
                          *,
                          alignment=128,
                          fast_empty=False,
                          cross_only=False,
                          apply=True,
                          resident_fn=None,
                          native_search=None,
                          group_context=None,
                          group_search=None,
                          online_local=False):
    """Price this batch only; reuse weight residency, never stale token demand."""
    if group_context is not None and cross_only:
        raise ValueError("group admission prices the complete executable placement")
    world, home = cache.world_size, cache.home_experts
    if (len(assigned) != world or any(len(row) != home + cache.replica_slots for row in assigned)):
        raise ValueError("normal admission slot count shape mismatch")
    loads = [sum(expert_counts[r * home:(r + 1) * home]) for r in range(world)]
    # Planner waterfill already split a hot expert across dest ranks.  Price
    # those assigned replica rows, not the expert's entire home occupancy;
    # otherwise one 4568-route expert is copied whole to every dest.
    # `cross_only` prices just the replicas that live on the other machine, so
    # the cross-rack plane can use the same selector (and the same endogenous
    # floor) as the intra-node gate instead of bypassing it.  `apply=False`
    # makes the call a pure price: no cache transaction, no generation bump.
    ranks_per_server_gate = int(costs.get("ranks_per_node") or max(1, world // 2) or 1)
    candidates = []
    # A derived cross placement may overlap a planner-provided replica row.
    # Canonicalise by (destination, expert) instead of aborting the whole
    # batch: the selector prices one physical replica per expert, and keeping
    # the larger observed demand is the conservative choice for the hotspot.
    seen = {}
    for dst, row in enumerate(requested):
        for slot, expert in enumerate(row):
            if expert < 0 or expert // home == dst:
                continue
            if cross_only and ((int(expert) // home) // ranks_per_server_gate == dst // ranks_per_server_gate):
                continue
            if dst >= len(assigned) or home + slot >= len(assigned[dst]):
                # A malformed/legacy placement row must not take down the
                # scheduler.  The owner path remains valid; simply omit the
                # out-of-range replica from this admission round.
                continue
            rows = int(assigned[dst][home + slot])
            if group_context is not None:
                # Python-added slots have no native assignment yet. Enumerate
                # current demand and residency; the group search recomputes
                # every execution share after each atomic trial.
                rows = int(expert_counts[expert])
            if rows <= 0:
                continue
            resident = (cache.weight_version == weight_version and expert in cache.residents[dst])
            # Logical residency is insufficient for an asynchronous cross
            # publish: a prior plan may have committed the resident table while
            # its bytes are still pending (or were never posted after a zero
            # admission).  Let the runtime supply the physical-ready predicate
            # for that plane; intra-node callers retain the cache-only behavior.
            if resident and resident_fn is not None:
                physical_slot = home + cache.residents[dst].index(expert)
                resident = bool(resident_fn(int(dst), int(physical_slot), int(expert)))
            key = (dst, expert)
            previous = seen.get(key)
            if previous is None:
                seen[key] = len(candidates)
                candidates.append((dst, expert, rows, resident))
            elif rows > candidates[previous][2]:
                candidates[previous] = (dst, expert, rows, resident)
    # The measured cost table is used undivided: the copy really costs what the
    # link measured, and only the relief is amortised.  Dividing the cost by the
    # reuse horizon (what the device selectors below still do) hid the serial
    # fan-out of a cross-machine plan: sixteen rounds priced as one.
    horizon = relief_horizon_of(costs)
    admit_disabled = os.environ.get("PROBEEP_NORMAL_ADMIT_DISABLE") == "1"
    try:
        from . import benchmark_toggle
        admit_disabled = admit_disabled or benchmark_toggle.admission_disabled()
    except (ImportError, RuntimeError):
        pass
    if admit_disabled and fast_empty:
        # The no-admit arm is an owner-only control.  Do not run the complete
        # candidate search merely to discard its result below: on a large
        # routed batch that search is a measurable part of the control path,
        # and it can also touch the same cost/route state that the control arm
        # is meant to leave untouched.  Preserve the audit schema so callers
        # and offline reports can distinguish an explicit zero-admission
        # decision from a missing planner result.
        transfer_ms_local = costs.get("transfer_ms_local", costs["transfer_ms"])
        ranks_per_node = int(costs.get("ranks_per_node") or max(1, world // 2) or 1)
        report = dict(
            candidate_count=len(candidates),
            evaluated_prefixes=0,
            admitted_count=0,
            new_transfers=0,
            predicted_owner_ms=float(max(loads) * costs["ms_per_route"] if loads else 0.0),
            predicted_net_gain_ms=0.0,
            control_ms=float(costs["control_ms"]),
            route_ms=float(costs["route_ms"]),
            rebuild_ms=0.0,
            transfer_mode="none",
            transfer_ms=float(costs["transfer_ms"]),
            transfer_ms_local=float(transfer_ms_local),
            ranks_per_node=ranks_per_node,
            copy_marginal_ms=costs.get("copy_marginal_ms"),
            pruned_by_compute_bound=True,
            cost_model="padded" if expert_counts is not None else "linear",
            execution_layout=None,
            owner_layout=None,
            min_gain_ms=float(costs["min_gain_ms"]),
            candidates=[[int(dst), int(expert), int(rows), bool(resident)] for dst, expert, rows, resident in candidates],
            loads=[int(value) for value in loads],
            owner_loads_before=[int(value) for value in loads],
            initial_completion_ms=float(max(loads) * costs["ms_per_route"] if loads else 0.0),
            best_gain_ms=0.0,
            alignment_rows=int(alignment),
            tile_relief_ms=0.0,
            mean_bound_ms=0.0,
            relief_horizon=int(horizon),
            admit_disabled=True,
            plan_counts_sha256=counts_digest(expert_counts),
            # No admission is possible on this path, so the configured pair
            # cap cannot affect the report and need not be read here.
            cross_limit=0,
            cross_admitted=0,
            cross_transfers=0,
            transfer_rounds=0,
            admitted_pairs=[],
        )
        _trace_fast_empty_admission(candidate_count=len(candidates), world=world, horizon=horizon)
        if os.environ.get("PROBEEP_NORMAL_AUDIT_PLAN_INPUTS") == "1":
            report["plan_expert_counts"] = [int(value) for value in expert_counts]
        return None, report
    limit = int(os.environ.get("PROBEEP_NORMAL_CROSS_LIMIT", "0") or "0")
    if group_context is not None:
        source_counts = group_context["source_counts"]
        if [sum(row[e] for row in source_counts) for e in range(world * home)] != list(expert_counts):
            raise ValueError("group admission counts differ from current planner metadata")
        admitted, decisions, report = price_group_placement(requested,
                                                            candidates,
                                                            group_context,
                                                            costs,
                                                            home=home,
                                                            replica_slots=cache.replica_slots,
                                                            alignment=alignment,
                                                            horizon=horizon,
                                                            max_admissions=limit if limit > 0 else None,
                                                            search=group_search)
    else:
        # The current layer still builds candidates from its own residency
        # and resolves the winning pairs in its own cache below.
        price = getattr(native_search, "price_local", None)
        if price is None or resident_fn is not None or os.environ.get("PROBEEP_PLAN_TRACE") == "1":
            from functools import partial
            quote = partial(select_critical_migrations, native_search=native_search)
        else:
            from functools import partial
            quote = partial(price, select_critical_migrations)
        # Online serving has no commitment from the next request. Charge the
        # entire copy to this batch; ready candidates already have zero copy
        # cost in the selector. Never reuse a previous batch's token layout.
        if online_local:
            horizon = 1

        def price_pairs(pairs):
            return quote(
                loads,
                pairs,
                costs["ms_per_route"],
                costs["transfer_ms"],
                world * cache.replica_slots,
                home_experts=home,
                expert_counts=expert_counts,
                min_gain_ms=costs["min_gain_ms"],
                control_ms=costs["control_ms"],
                route_ms=costs["route_ms"],
                replica_slots=cache.replica_slots,
                transfer_mode="disjoint_rounds",
                alignment=alignment,
                relief_horizon=horizon,
                # A single-link profile uses the measured link for both paths.
                transfer_ms_local=costs.get("transfer_ms_local"),
                ranks_per_node=costs.get("ranks_per_node"),
                copy_marginal_ms=costs.get("copy_marginal_ms"),
                max_admissions=limit if limit > 0 else None)

        admitted, decisions, report = price_pairs(candidates)
        if online_local and report["new_transfers"] and any(c[3] for c in candidates):
            # A greedy prefix may mix cold and warm moves. Price the realizable
            # no-copy alternative independently, before mutating the cache.
            ready = price_pairs([c for c in candidates if c[3]])
            if ready[0] and ready[2]["predicted_net_gain_ms"] >= report["predicted_net_gain_ms"] - 1e-9:
                admitted, decisions, report = ready
    if report is not None:
        # The audit has to be able to say whether the diagnostics switch was in
        # force.  Without this field the arm-driven switch looked like it had
        # fired - the planner still reported seven admitted experts - while a
        # cell comparing two nominally different ProbeEP arms actually ran the
        # same configuration twice and quoted the difference as a gain.
        report["admit_disabled"] = admit_disabled
    if admit_disabled:
        # Diagnostics: keep the planner's route virtualisation but never move
        # weights, so a placement fault can be separated from a route fault.
        admitted, decisions = [], []
    # The selector prices the capped schedule itself. Truncating a profitable
    # joint plan afterward can leave a prefix with no critical-path relief.
    # Record what the decision was priced from, so a recorded run can be
    # replayed offline instead of re-derived from a synthetic shape.  The digest
    # is always cheap; the counts themselves are opt-in because they are the one
    # large field in an otherwise small audit line.
    report["plan_counts_sha256"] = counts_digest(expert_counts)
    if os.environ.get("PROBEEP_NORMAL_AUDIT_PLAN_INPUTS") == "1":
        report["plan_expert_counts"] = [int(value) for value in expert_counts]
    report["horizon"] = horizon
    report.pop("execution_layout")
    report.pop("owner_layout")
    report = dict(**report, decisions=decisions, admitted_pairs=sorted((int(d), int(e)) for d, e in admitted))
    # A zero-admission layout is resolved directly to immutable home slots by
    # the native runtime. Avoid constructing a filtered route map and a cache
    # transaction when the caller explicitly opted into that fast exit.
    if fast_empty and not admitted:
        report["transfer_rounds"] = 0
        return None, report
    if not apply:
        # Price only: the caller owns the placement and the route table, so the
        # cache must not be touched.  The admitted pairs are the whole answer.
        return None, dict(report, transfer_rounds=0, cross_limit=None)
    update = cache.prepare_admitted(requested, admitted, weight_version, resident_fn=resident_fn)
    # The cap has to be visible next to the plan it shaped: without these three
    # numbers a cell cannot tell "the env never reached the process" from "the
    # truncation was undone by the plan builder" (addendum 127).
    ranks_per_server = int(costs.get("ranks_per_node") or (world // 2) or 1)
    cross_transfers = sum(1 for destination, _slot, expert in update.transfers
                          if int(destination) // ranks_per_server != (int(expert) // home) // ranks_per_server)
    return update, dict(**report,
                        cross_limit=limit,
                        cross_admitted=len(admitted),
                        cross_transfers=cross_transfers,
                        transfer_rounds=len(replica_transfer_rounds(update.transfers, home)))


def select_migrations(loads, candidates, ms_per_route, transfer_ms, max_transfers):
    """Reprice after each admission; candidates are (dst, expert, rows, resident).

    The benefit is the reduction of the affected pair's critical path, not a
    guarantee about the whole distributed pipeline. No future reuse is assumed.
    """
    loads = list(loads)
    remaining = [tuple(item) for item in candidates]
    selected, decisions = set(), []
    while remaining:
        best = None
        for destination, expert, rows, resident in remaining:
            owner = expert // 16
            if owner == destination or rows <= 0 or (not resident and max_transfers <= 0):
                continue
            before = max(loads[owner], loads[destination])
            after = max(loads[owner] - rows, loads[destination] + rows)
            net = (before - after) * ms_per_route - (0 if resident else transfer_ms)
            candidate = (net, -destination, -expert, rows, resident)
            if best is None or candidate > best:
                best = candidate
        if best is None or best[0] <= 0:
            break
        net, destination, expert, rows, resident = best
        destination, expert = -destination, -expert
        loads[expert // 16] -= rows
        loads[destination] += rows
        selected.add((destination, expert))
        decisions.append(dict(destination=destination, expert=expert, rows=rows, resident=resident, estimated_net_ms=net))
        max_transfers -= not resident
        remaining = [item for item in remaining if item[:2] != (destination, expert)]
    return selected, decisions


def select_critical_migrations(loads,
                               candidates,
                               ms_per_route,
                               transfer_ms,
                               max_transfers,
                               *,
                               home_experts=16,
                               min_gain_ms=0.0,
                               expert_counts=None,
                               alignment=128,
                               control_ms=0.0,
                               route_ms=0.0,
                               rebuild_ms=0.0,
                               current_layout=None,
                               owner_current_layout=None,
                               replica_slots=16,
                               transfer_mode="endpoint",
                               prefetch_windows_ms=None,
                               relief_horizon=1,
                               transfer_ms_local=None,
                               ranks_per_node=None,
                               copy_marginal_ms=None,
                               max_admissions=None,
                               native_search=None):
    """Choose the best prefix of a greedy critical-path schedule.

    Charge each cold copy at both endpoints, conservatively without overlap.
    Lexicographic rank completion times allow tied bottlenecks to be relieved
    together. Retain only a prefix that improves the global maximum; local
    improvements alone do not justify more migrations.

    Optional prefetch windows require cold copies to fit at both endpoints.
    Such copies are priced as hidden, with positive per-expert pair relief and
    a positive global prefix still required. Windows must be measured by the
    caller; a prediction miss must fall back without blocking in the executor.
    """
    if (ms_per_route <= 0 or min(transfer_ms, min_gain_ms, control_ms, route_ms, rebuild_ms) < 0 or max_transfers < 0 or alignment <= 0
            or relief_horizon < 1 or (copy_marginal_ms is not None and copy_marginal_ms < 0)
            or (max_admissions is not None and max_admissions < 0)):
        raise ValueError("invalid migration cost or budget")
    # Two links, two measured costs.  A copy that stays inside a node moves over
    # the shared GPU interconnect; a copy that crosses the node boundary pays
    # the RDMA link.  Charging both at the cross-machine number over-prices the
    # cheap move and under-admits it, which is what a single `transfer_ms` did.
    # A shape that declares no boundary (one node) has one link, so the default
    # local cost equals the remote one and the old uniform pricing is exactly
    # what the two-link table reproduces.
    if transfer_ms_local is None:
        transfer_ms_local = transfer_ms
    if ranks_per_node is None:
        ranks_per_node = len(loads)
    if transfer_ms_local < 0 or ranks_per_node < 1:
        raise ValueError("invalid link cost or node shape")

    def copy_ms(owner, destination):
        if owner // ranks_per_node != destination // ranks_per_node:
            return transfer_ms
        return transfer_ms_local

    def additional_copy_ms(link_ms):
        """What the next copy of one plan costs, when it overlaps the previous ones.

        The executor issues every admitted copy of an update on the consumer
        stream, so copies are neither free after the first (round partitions
        priced them that way) nor strictly serial.  The measured window gives the
        answer: one 24 MiB copy adds 0.657 ms and a second one adds 0.123 ms.  A
        plan's first copy pays its link and every later copy pays the measured
        marginal, capped by the link price so a shape without the measurement
        reproduces strict serialisation.
        """
        if copy_marginal_ms is None:
            return link_ms
        return min(link_ms, float(copy_marginal_ms))

    # A plan's transfer cost is paid once but its relief recurs on every layer
    # that reuses the plan.  Pricing relief at one layer while the gate prices it
    # over the reuse horizon is what makes small batches look unprofitable: one
    # cold copy costs ~1.0 ms and relieves only ~0.9 ms of a single layer's
    # critical path, so nothing is ever admitted, while the same move amortised
    # over the measured reuse count pays for itself many times over.  The
    # ordering search is unaffected - it ranks by the same monotone load metric -
    # so only the gain that is compared with the floor carries the horizon.
    #
    # The relief is per layer and the copy is one-off, so they cannot be folded
    # into one tuple and scaled: `work_relief * horizon - plan_delay` prices the
    # relief over the window the gate uses and charges the transfer once.  At
    # horizon 1 that is exactly the previous `initial - before[0]`.
    horizon = int(relief_horizon)
    if transfer_mode not in ("endpoint", "disjoint_rounds"):
        raise ValueError("unknown transfer schedule")
    if (prefetch_windows_ms is not None) and (transfer_mode != 'endpoint' or rebuild_ms or len(prefetch_windows_ms) != len(loads) or any(
        (not math.isfinite(v) or v < 0 for v in prefetch_windows_ms))):
        raise ValueError("prefetch requires finite endpoint windows and no graph rebuild")
    # Normalise: candidate removal compares item[:2] against a (destination,
    # expert) tuple, so a list-typed candidate is never removed, is re-priced
    # after every acceptance, and eventually trips the owner-load guard.
    candidates = [tuple(item) for item in candidates]
    loads = list(loads)
    # Keep the caller's loads: the padded ones are what the search prices, but
    # only the pair (raw, padded) shows how much of the critical path is tile
    # padding rather than real routes, which is what decides small batches.
    loads_before = list(loads)
    slot_counts = None
    if expert_counts is not None:
        if (len(expert_counts) != len(loads) * home_experts or any(n < 0 for n in expert_counts)
                or [sum(expert_counts[r * home_experts:(r + 1) * home_experts]) for r in range(len(loads))] != loads):
            raise ValueError("expert counts must match owner loads")
        slot_counts = [{r * home_experts + e: expert_counts[r * home_experts + e] for e in range(home_experts)} for r in range(len(loads))]
        loads = [sum((n + alignment - 1) // alignment * alignment for n in bank.values()) for bank in slot_counts]

    def bank_layout(bank, slots):
        return (slots, tuple((e, (n + alignment - 1) // alignment * alignment) for e, n in sorted(bank.items()) if n))

    def layout(banks, slots):
        return [bank_layout(bank, slots) for bank in banks]

    owner_layout = layout(slot_counts, home_experts) if slot_counts is not None else None

    def completion_times(work, waiting, proposed_layout, previous_layout):
        if proposed_layout is None:
            return tuple(sorted((n * ms_per_route + q for n, q in zip(work, waiting)), reverse=True))
        return tuple(
            sorted((n * ms_per_route + q + (rebuild_ms if previous_layout is None or previous_layout[r] != proposed_layout[r] else 0.)
                    for r, (n, q) in enumerate(zip(work, waiting))),
                   reverse=True))

    pending = [tuple(item) for item in candidates]
    # What the accepted plan's copies cost together.  The planner used to hold
    # endpoint-disjoint rounds here and charge each round its slowest copy, which
    # priced a sixteen-copy fan-out as one copy because a round's members were
    # assumed free.  The executor overlaps copies partially, so the cost is the
    # first link plus the measured marginal for each further copy.
    plan_copy_ms = 0.0
    cold_copies = 0
    queued = [0.0] * len(loads)
    copy_queue = [0.0] * len(loads)
    server_copy_queue = [0.0] * ((len(loads) + ranks_per_node - 1) // ranks_per_node)
    server_copy_counts = [0] * len(server_copy_queue)

    def next_copy_finish(owner, destination, link_ms):
        servers = {owner // ranks_per_node, destination // ranks_per_node}
        price = (additional_copy_ms(link_ms) if all(server_copy_counts[s] for s in servers) else link_ms)
        return max(copy_queue[owner], copy_queue[destination], *(server_copy_queue[s] for s in servers)) + price

    before = completion_times(loads, queued, owner_layout, owner_current_layout)
    initial = before[0]
    search_before = completion_times(loads, queued, None, None)
    path, best_path = [], []
    best_gain = min_gain_ms + control_ms
    changed = set()
    best_layout = owner_layout
    best_slots = None
    # Splitting experts cannot reduce total padded work below the home layout.
    # This prunes only the search; current-count observation and normal I/O stay.
    # Mean padded work is a world-wide bound.  A concentrated expert hotspot
    # can still drop whole DeepGEMM tiles from the owner's critical path even
    # when that mean bound sits slightly below transfer+control.  Keep the
    # search whenever a single expert occupies more than one tile of excess.
    alignment_rows = max(1, int(alignment))
    max_expert_rows = 0
    if slot_counts is not None:
        max_expert_rows = max((max(bank.values()) if bank else 0) for bank in slot_counts)
    tile_relief_ms = max(0, max_expert_rows // alignment_rows) * alignment_rows * ms_per_route
    mean_bound = initial - sum(loads) / len(loads) * ms_per_route
    # The bounds are per-layer relief and the floor is a one-off cost, so both
    # are compared over the same reuse window the acceptance uses.
    pruned = (transfer_mode == "disjoint_rounds" and rebuild_ms == 0 and horizon * mean_bound <= best_gain
              and horizon * tile_relief_ms <= best_gain)
    # Removing r rows can release at most ceil(r / alignment) whole tiles.
    # Add only positive per-candidate gains: this overestimates every subset,
    # even when negative moves would be prerequisites for a profitable prefix.
    # Each cold copy costs at least its marginal link price (including the
    # first, whose full link price is no smaller). Hidden prefetch and layout
    # rebuild savings have different bounds and stay on the existing search.
    profit_upper_bound = None
    profit_pruned = False
    if (slot_counts is not None and transfer_mode == "disjoint_rounds" and prefetch_windows_ms is None and rebuild_ms == 0):
        optimistic_gains = []
        for destination, expert, rows, resident in candidates:
            owner = expert // home_experts
            if owner == destination or rows <= 0 or (not resident and max_transfers == 0):
                continue
            rows, _ = clamp_candidate_rows(rows, slot_counts[owner].get(expert, 0))
            padded_relief = ((rows + alignment - 1) // alignment) * alignment
            copy_lower_bound = (0.0 if resident else additional_copy_ms(copy_ms(owner, destination)))
            optimistic_gains.append(max(0.0, horizon * padded_relief * ms_per_route - copy_lower_bound))
        if max_admissions is not None:
            optimistic_gains = sorted(optimistic_gains, reverse=True)[:max_admissions]
        profit_upper_bound = sum(optimistic_gains) - control_ms
        profit_pruned = profit_upper_bound <= min_gain_ms + 1e-9
    if pruned or profit_pruned:
        pending = []
    execution_layout = (layout(slot_counts, home_experts + replica_slots) if slot_counts is not None and rebuild_ms and pending else None)
    use_native_search = (native_search is not None and os.environ.get("PROBEEP_PLAN_TRACE", "0") != "1" and supports_normal_search(
        expert_counts,
        home_experts=home_experts,
        alignment=alignment,
        transfer_mode=transfer_mode,
        rebuild_ms=rebuild_ms,
        prefetch_windows_ms=prefetch_windows_ms,
        costs=(ms_per_route, route_ms, transfer_ms, transfer_ms_local, control_ms, copy_marginal_ms),
        max_transfers=max_transfers,
        max_admissions=max_admissions))
    if use_native_search and pending and (max_admissions is None or len(path) < max_admissions):
        search = native_search(
            dict(loads=loads,
                 queued=queued,
                 slot_counts=slot_counts,
                 pending=pending,
                 copy_queue=copy_queue,
                 server_copy_queue=server_copy_queue,
                 server_copy_counts=server_copy_counts,
                 search_before=search_before,
                 rank_completion=[n * ms_per_route + q for n, q in zip(loads, queued)],
                 home_experts=home_experts,
                 ranks_per_node=ranks_per_node,
                 alignment=alignment,
                 horizon=horizon,
                 max_transfers=max_transfers,
                 ms_per_route=ms_per_route,
                 route_ms=route_ms,
                 transfer_ms=transfer_ms,
                 transfer_ms_local=transfer_ms_local,
                 control_ms=control_ms,
                 plan_copy_ms=plan_copy_ms,
                 copy_marginal_ms=copy_marginal_ms,
                 initial=initial,
                 best_gain=best_gain,
                 max_admissions=max_admissions))
        loads, path = search["loads"], search["path"]
        best_path = path[:search["best_length"]]
        best_gain, best_slots = search["best_gain"], search["best_slots"]
        pending = []
    while pending and (max_admissions is None or len(path) < max_admissions):
        best = None
        # Candidate trials change only these two endpoints. Preserve the exact
        # arithmetic while reusing every unaffected rank's completion time.
        rank_completion = [n * ms_per_route + q for n, q in zip(loads, queued)]
        for destination, expert, rows, resident in pending:
            owner = expert // home_experts
            if owner == destination or rows <= 0 or (not resident and max_transfers == 0):
                continue
            available = slot_counts[owner].get(expert, 0) if slot_counts is not None else loads[owner]
            rows, clamped = clamp_candidate_rows(rows, available)
            if clamped and os.environ.get("PROBEEP_PLAN_TRACE", "0") == "1":
                print("SGLANG_PROBEEP_PLAN_CLAMP " +
                      json.dumps(dict(owner=owner, expert=expert, destination=destination, available=available)),
                      flush=True)
            if rows <= 0:
                continue
            cost = 0.0 if resident else copy_ms(owner, destination)
            if prefetch_windows_ms is not None and not resident:
                copy_finish = max(copy_queue[owner], copy_queue[destination]) + cost
                if any(copy_finish + control_ms > prefetch_windows_ms[r] for r in (owner, destination)):
                    continue
            next_loads, next_queued = loads.copy(), queued.copy()
            next_slots = None
            if slot_counts is not None:
                # Replace the affected expert's padded contribution exactly.
                # Rounding the moved rows themselves loses tile-boundary
                # information; every other expert's contribution is unchanged.
                for rank in (owner, destination):
                    old_rows = slot_counts[rank].get(expert, 0)
                    new_rows = old_rows + (-rows if rank == owner else rows)
                    next_loads[rank] += ((new_rows + alignment - 1) // alignment - (old_rows + alignment - 1) // alignment) * alignment
            else:
                next_loads[owner] -= rows
                next_loads[destination] += rows
            for rank in (owner, destination):
                next_queued[rank] += rows * route_ms
                if slot_counts is None and rank not in changed:
                    next_queued[rank] += rebuild_ms
            pair_gain = (max(loads[r] * ms_per_route + queued[r]
                             for r in (owner, destination)) - max(next_loads[r] * ms_per_route + next_queued[r]
                                                                  for r in (owner, destination)) - control_ms)
            # ``pair_gain`` is the marginal benefit of this one move.  The
            # minimum gain applies to the accepted joint prefix below; using
            # it here would reject every multi-expert prefix whose individual
            # moves are small but whose cumulative critical-path relief is
            # positive.
            if prefetch_windows_ms is not None and pair_gain <= 1e-9:
                continue
            if transfer_mode == "endpoint" and prefetch_windows_ms is None:
                next_queued[owner] += cost
                next_queued[destination] += cost
            next_layout = None
            # Endpoint mode charges the copy in the queue below; a round-based
            # schedule charges it as a plan-wide delay, so it starts at zero.
            plan_delay = (plan_copy_ms if transfer_mode == "disjoint_rounds" else 0.0)
            if execution_layout is not None:
                next_slots = slot_counts.copy()
                for rank in (owner, destination):
                    next_slots[rank] = slot_counts[rank].copy()
                next_slots[owner][expert] -= rows
                next_slots[destination][expert] = next_slots[destination].get(expert, 0) + rows
                next_layout = execution_layout.copy()
                for rank in (owner, destination):
                    next_layout[rank] = bank_layout(next_slots[rank], home_experts + replica_slots)
            next_completion = rank_completion.copy()
            for rank in (owner, destination):
                next_completion[rank] = next_loads[rank] * ms_per_route + next_queued[rank]
            search_completion = tuple(sorted(next_completion, reverse=True))
            completion = (completion_times(next_loads, next_queued, next_layout, current_layout) if rebuild_ms else search_completion)
            if transfer_mode == "disjoint_rounds":
                # Serialize shared fabric traffic inside each server. Local
                # copies on different servers have independent producers;
                # charging their sum invents a global serialization dependency.
                if not resident:
                    plan_delay = max(plan_delay, next_copy_finish(owner, destination, cost))
                completion = tuple(t + plan_delay for t in completion)
            key = (completion, not resident, destination, expert)
            # A shared graph setup may only pay off after several migrations.
            # A symmetric two-server hotspot can need complementary moves:
            # the first remote copy only ties the current critical path, while
            # the second copy removes the other tied owner.  Rejecting that
            # equal intermediate prefix made cross-server admission return zero
            # even though the joint prefix was profitable over the reuse
            # horizon.  Permit equal prefixes only for the disjoint-rounds
            # normal planner with a real reuse horizon; a strictly worse
            # intermediate layout is still rejected.
            search_improves = search_completion < search_before
            if (not search_improves and transfer_mode == "disjoint_rounds" and horizon > 1):
                search_improves = search_completion <= search_before
            if search_improves and (best is None or key < best[0]):
                if slot_counts is not None and next_slots is None:
                    # Materialize bank state only for a new best candidate;
                    # rejected scores consume the scalar load delta above.
                    next_slots = slot_counts.copy()
                    for rank in (owner, destination):
                        next_slots[rank] = slot_counts[rank].copy()
                    next_slots[owner][expert] -= rows
                    next_slots[destination][expert] = next_slots[destination].get(expert, 0) + rows
                best = (key, destination, expert, rows, resident, next_loads, next_queued, next_slots, next_layout, pair_gain, plan_delay)
        if best is None:
            break
        (key, destination, expert, rows, resident, loads, queued, slot_counts, next_layout, pair_gain, plan_delay) = best
        if not resident:
            owner = expert // home_experts
            link_ms = copy_ms(owner, destination)
            copy_finish = (next_copy_finish(owner, destination, link_ms)
                           if transfer_mode == "disjoint_rounds" else max(copy_queue[owner], copy_queue[destination]) + link_ms)
            copy_queue[owner] = copy_queue[destination] = copy_finish
            if transfer_mode == "disjoint_rounds":
                plan_copy_ms = plan_delay
                for server in {owner // ranks_per_node, destination // ranks_per_node}:
                    server_copy_queue[server] = copy_finish
                    server_copy_counts[server] += 1
            cold_copies += 1
        execution_layout = next_layout
        changed.update((expert // home_experts, destination))
        before = key[0]
        search_before = completion_times(loads, queued, None, None)
        initial - before[0]
        # The relief recurs on every layer the plan is reused for; the copy is
        # paid once.  Compare the amortised relief with the one-off floor, which
        # is the same inequality the admission gate applies.
        work_relief = initial - (before[0] - plan_delay)
        horizon_gain = horizon * work_relief - plan_delay
        path.append(
            dict(destination=destination,
                 expert=expert,
                 rows=rows,
                 resident=resident,
                 estimated_plan_delay_ms=plan_delay,
                 estimated_global_gain_ms=horizon_gain,
                 estimated_transfer_ms=(0.0 if resident else copy_ms(expert // home_experts, destination))))
        if prefetch_windows_ms is not None:
            path[-1]["benefit_budget_ms"] = pair_gain
            path[-1]["copy_finish_ms"] = max(copy_queue[r] for r in (expert // home_experts, destination))
        if horizon_gain > best_gain + 1e-9:
            best_gain, best_path = horizon_gain, path.copy()
            best_layout = next_layout
            best_slots = slot_counts
        max_transfers -= not resident
        pending = [item for item in pending if item[:2] != (destination, expert)]
    selected = {(item["destination"], item["expert"]) for item in best_path}
    if best_slots is not None:
        best_layout = layout(best_slots, home_experts + replica_slots)
    # Record the inputs and the bounds that produced the verdict.  A zero
    # admission is otherwise unexplainable after the fact: the audit showed
    # "candidate_count 7, admitted_count 0" for a cell where the gate had priced
    # a +7 ms gain, and nothing in the record could say whether the chain, the
    # floor, or the pruning rejected it.
    report = dict(candidate_count=len(candidates),
                  evaluated_prefixes=len(path),
                  admitted_count=len(best_path),
                  new_transfers=sum(not item["resident"] for item in best_path),
                  predicted_owner_ms=initial,
                  predicted_net_gain_ms=best_gain - control_ms if best_path else 0.0,
                  control_ms=control_ms,
                  route_ms=route_ms,
                  rebuild_ms=rebuild_ms,
                  transfer_mode=transfer_mode,
                  transfer_ms=float(transfer_ms),
                  transfer_ms_local=float(transfer_ms_local),
                  ranks_per_node=int(ranks_per_node),
                  copy_marginal_ms=(None if copy_marginal_ms is None else float(copy_marginal_ms)),
                  pruned_by_compute_bound=pruned,
                  pruned_by_profit_bound=profit_pruned,
                  profit_upper_bound_ms=profit_upper_bound,
                  cost_model="padded" if expert_counts is not None else "linear",
                  execution_layout=best_layout,
                  owner_layout=owner_layout,
                  min_gain_ms=min_gain_ms,
                  candidates=[[int(dst), int(expert), int(rows), bool(resident)] for dst, expert, rows, resident in candidates],
                  loads=[int(value) for value in loads],
                  owner_loads_before=[int(value) for value in loads_before],
                  initial_completion_ms=float(initial),
                  best_gain_ms=float(best_gain),
                  alignment_rows=int(alignment_rows),
                  tile_relief_ms=float(tile_relief_ms),
                  mean_bound_ms=float(mean_bound),
                  relief_horizon=int(horizon))
    if prefetch_windows_ms is not None:
        report["prefetch_windows_ms"] = list(prefetch_windows_ms)
    return selected, best_path, report


def publish_plan_from_residents(residents, home_experts, world_size=None):
    """Every replica transfer implied by the *committed* cache residents.

    `update.transfers` only exists on the ranks that ran an admission for the
    layer, so a rank whose gate skipped the layer contributed an empty list while
    its peers posted sends for the same expert.  The unmatched p2p then stalled
    the data plane until DeepEP's dispatch watchdog fired (addendum 119).

    The committed residents are a property of the cache generation, which every
    rank holds, so this plan is identical everywhere and can drive the publish
    without any per-layer agreement: a rank posts the entries that name it and
    skips the rest, and the walk order is the same on all of them.
    """
    residents = [list(row) for row in residents]
    world = len(residents) if world_size is None else int(world_size)
    plan = []
    for destination in range(world):
        for index, expert in enumerate(residents[destination]):
            expert = int(expert)
            if expert < 0:
                continue
            owner = expert // int(home_experts)
            if owner == destination:
                # A rank that owns the expert already has it resident.
                continue
            plan.append((destination, int(home_experts) + index, expert))
    return tuple(sorted(plan, key=lambda item: (item[2], item[0])))


def padded_batch_edges(real_sends, real_recvs, cap):
    """Dummy edges that raise every rank to `cap` sends and `cap` receives.

    MCCL's batch is collective: every rank has to enter it, and a rank whose
    deficit is zero still needs a partner.  The in-node helper pairs bystanders
    with ``index ^ 1``, which breaks on an odd bystander count and leaves a
    single leftover rank with nobody at all - that rank then skipped the batch
    while its peers blocked inside it, and the data plane waited until the
    dispatch watchdog fired (addendum 123/124/126).

    Every rank's deficit is expanded into units and matched against the receivers
    with a cyclic shift, so all deficits are covered by construction, the orphan
    is spliced between two edges, and no op is self-addressed.  Returns
    ``[(src, dst, count)]``.
    """
    world = len(real_sends)
    if len(real_recvs) != world:
        raise ValueError("send and receive vectors must match")
    cap = int(cap)
    senders = [rank for rank in range(world) for _ in range(cap - int(real_sends[rank]))]
    receivers = [rank for rank in range(world) for _ in range(cap - int(real_recvs[rank]))]
    if len(senders) != len(receivers):
        raise ValueError("unbalanced batch: {} sends vs {} receives".format(len(senders), len(receivers)))
    total = len(senders)
    if not total:
        return []
    for shift in range(1, total):
        plan: dict = {}
        for index, source in enumerate(senders):
            destination = receivers[(index + shift) % total]
            if destination == source:
                plan = {}
                break
            plan[(source, destination)] = plan.get((source, destination), 0) + 1
        if plan:
            return sorted((source, destination, count) for (source, destination), count in plan.items())
    return []


def mirrored_batch_dummy_edges(transfers, world, home_experts, ops_per_edge):
    """Dummy edges derived from the replica transfers themselves."""
    world = int(world)
    home_experts = int(home_experts)
    ops_per_edge = int(ops_per_edge)
    real_sends = [0] * world
    real_recvs = [0] * world
    for destination, _slot, expert in transfers:
        owner = int(expert) // home_experts
        destination = int(destination)
        if owner == destination:
            continue
        real_sends[owner] += ops_per_edge
        real_recvs[destination] += ops_per_edge
    cap = max([0] + real_sends + real_recvs)
    return padded_batch_edges(real_sends, real_recvs, cap)
