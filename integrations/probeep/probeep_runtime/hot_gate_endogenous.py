"""Endogenous break-even for the normal-layout hot gate.

The gate has to answer one question per prefill batch: is it worth entering the
migration planner at all?  A threshold table answers it with a share number that
was measured somewhere else - at some batch size, on some cost surface, for some
model - and then applies it to every batch.  This module answers the same
question with the two quantities that decide it, both derived from the batch in
hand:

    routes a migration could credibly remove  >  fixed cost / cost per route

The cost side is the measured admission cost surface (per-route cost, transfer
and control terms, reuse horizon); the relief side is the batch's own histogram.
Neither side is a tuned constant, so the crossing point follows the shape instead
of being recollected for every shape.

Credible relief is the *minimum* over the two endpoints, not the maximum.  A
migration pays only when the busiest owner sheds work **and** there is actionable
expert excess to move into a replica slot; taking the maximum prices relief the
executing layout already removed, which is how a shape that the planner never
profited from stayed certified as profitable.

The module deliberately depends on torch only: it must be testable offline,
without the serving stack, because the failure it replaces was invisible in
exactly the offline arithmetic.
"""

from __future__ import annotations

import math

import torch

# Batches a placed replica is assumed to be reused for.  This used to be 32, an
# unmeasured constant: it multiplied the relief of one batch by 32 while costing
# the copy once, so the gate admitted 13-expert plans on a workload that batches
# eight requests into about two prefill calls.  Measured on that cell the plan
# cost 5.7 s of a 9.9 s workload.  The honest default is one: a replica pays for
# itself within the batch that asked for it, and any larger horizon has to be
# observed (see `reuse_horizon`).
DEFAULT_HORIZON = 1.0
DEFAULT_OVERLAP_FACTOR = 0.85


def reuse_horizon(reuses: float, plans: float, *, floor: int = 1, ceiling: int = 32) -> int:
    """Observed reuse of a placed plan, as the horizon to price the next one.

    `reuses` counts plan invocations that found the replica already resident and
    `plans` counts plans that were placed.  Their ratio is the only honest
    amortisation factor a run can offer: a replica that never outlives its own
    batch is worth one batch of relief, not thirty-two.

    The ceiling only exists because a long-lived resident plan genuinely can be
    reused many times; it must never be reached by the default, which is why the
    default horizon is 1 and not a constant that pretends to know.
    """
    if plans is None or float(plans) <= 0.0:
        return int(floor)
    if reuses is None or float(reuses) <= 0.0:
        return int(floor)
    observed = float(reuses) / float(plans)
    return max(int(floor), min(int(ceiling), int(round(observed))))


def copy_price_ms(observed_ms: float,
                  copies: float,
                  *,
                  previous: float | None = None,
                  alpha: float = 0.5,
                  floor: float = 0.0,
                  ceiling: float = 1024.0) -> float | None:
    """What one bank copy costs on the machine that will do the copying.

    The fabric preflight times a single bank with the link to itself, so the 2p1d
    surface prices a 24 MB same-node copy at 0.657 ms.  A layer that pulls ten
    banks records ~76 ms of migration, and the 752 audit rows of the loss-making
    probeep run price a copy at a median 7.62 ms - 11.6x the table.  Pricing the
    isolated number is what admitted plans that cost ten times what the gate
    charged, so the price has to come from the copies that actually run.

    `observed_ms` is a device-measured migration window and `copies` how many
    banks it moved; their ratio is one sample of the true per-copy price.  The
    estimate is an exponential average when a previous value exists, and a
    broken sample (non-finite, non-positive, or no copies) leaves the previous
    value untouched rather than poisoning the price with a zero.
    """
    if copies is None or not math.isfinite(float(copies)) or float(copies) <= 0.0:
        return None if previous is None else float(previous)
    if observed_ms is None or not math.isfinite(float(observed_ms)):
        return None if previous is None else float(previous)
    sample = float(observed_ms) / float(copies)
    if sample <= 0.0:
        return None if previous is None else float(previous)
    sample = max(float(floor), min(float(ceiling), sample))
    # A ceiling that clamps the sample must not be able to make the price
    # cheaper than the measurement: clamp after the average as well.
    if previous is None or not math.isfinite(float(previous)):
        return sample
    weight = min(1.0, max(0.0, float(alpha)))
    blended = (1.0 - weight) * float(previous) + weight * sample
    return max(float(floor), min(float(ceiling), blended))


def padded_routes(excess: torch.Tensor, alignment: float) -> torch.Tensor:
    """Round a route excess up to whole tiles; migration moves tiles, not routes."""
    tile = float(max(1.0, float(alignment)))
    return torch.ceil(excess / tile) * tile


def break_even_routes(*, ms_per_route: float, fixed_ms: float, horizon: float = DEFAULT_HORIZON) -> float:
    """Routes whose relief pays for one migration decision, or inf if cost-free.

    `ms_per_route` must be positive: a zero-slope cost surface cannot answer
    "is this worth it", and returning 0 would silently admit every batch.
    """
    per_route_ms = float(ms_per_route) * float(max(1.0, float(horizon)))
    if per_route_ms <= 0.0:
        return float("inf")
    return float(fixed_ms) / per_route_ms


def credible_relief_routes(histogram: torch.Tensor, *, world: int, home: int, alignment: float, replica_slots: int) -> torch.Tensor:
    """Routes a migration could remove while improving both endpoints."""
    counts = histogram.to(torch.float32).reshape(-1)
    if counts.numel() != int(world) * int(home):
        raise ValueError(f"histogram has {counts.numel()} experts, expected {world}x{home}")
    owner_loads = counts.view(int(world), int(home)).sum(dim=1)
    owner_excess = (owner_loads.max() - owner_loads.mean()).clamp_min(0)
    # Floor, not ceil: the owner must shed whole tiles that are already above
    # its share, otherwise a batch just below a tile boundary looks migratable.
    tile = float(max(1.0, float(alignment)))
    owner_actionable = torch.floor(owner_excess / tile) * tile
    mean_expert = counts.mean().clamp_min(1.0)
    budget = min(max(0, int(replica_slots) - int(home)), int(home))
    if budget <= 0:
        return counts.new_zeros(())
    excess = (counts - mean_expert).clamp_min(0)
    return credible_from_excess(excess, owner_actionable, tile, world, home, budget)


def credible_from_excess(excess, owner_actionable, tile, world, home, budget):
    """Price the actionable, per-owner top-k using this layer's measured excess."""
    positive = padded_routes(excess, tile)
    per_rank = torch.topk(positive.view(int(world), int(home)), k=budget, dim=1, largest=True).values.sum(dim=1)
    return torch.minimum(owner_actionable, per_rank.max())


def _server_loads(per_rank: torch.Tensor, *, world: int, ranks_per_server: int) -> torch.Tensor:
    """Group rank loads into servers; a bogus grouping degrades to one server."""
    ranks = int(world)
    per_server = int(ranks_per_server or 0)
    if per_server <= 0 or per_server > ranks or ranks % per_server != 0:
        # Unknown topology: fall back to rank granularity rather than to a
        # single fabricated server, which would report a zero gap for every
        # batch and silently disable the gate.
        return per_rank
    return per_rank.view(ranks // per_server, per_server).sum(dim=1)


def overlap_slack_routes(histogram: torch.Tensor, *, world: int, home: int, alignment: float) -> torch.Tensor:
    """MoonEP-style compute overlap slack: padded work on the average owner rank.

    When expert weight pulls execute on a dedicated transfer stream concurrently
    with the rank's resident expert GEMMs, non-bottleneck resident compute
    absorbs up to `owner_mean` routes of transfer latency before the transfer
    extends the critical path.
    """
    counts = histogram.to(torch.float32).reshape(-1)
    if counts.numel() != int(world) * int(home):
        raise ValueError(f"histogram has {counts.numel()} experts, expected {world}x{home}")
    tile = float(max(1.0, float(alignment)))
    owner_loads = counts.view(int(world), int(home)).sum(dim=1)
    owner_mean = owner_loads.mean().clamp_min(0.0)
    return torch.floor(owner_mean / tile) * tile


def moonep_break_even_routes(*,
                             ms_per_route: float,
                             fixed_ms: float,
                             link_transfer_ms: float,
                             overlap_routes: float | torch.Tensor,
                             overlap_factor: float = 0.85,
                             horizon: float = DEFAULT_HORIZON) -> float | torch.Tensor:
    """MoonEP-style break-even routes after subtracting compute-overlap slack.

    Net transfer cost is `max(0, fixed_ms - min(link_transfer_ms, overlap_ms))`,
    where `overlap_ms = overlap_factor * overlap_routes * ms_per_route`.  Control
    and routing overhead (`fixed_ms - link_transfer_ms`) is never hidden by
    compute overlap, so balanced batches still face a positive break-even floor.
    """
    per_route_ms = float(ms_per_route) * float(max(1.0, float(horizon)))
    if per_route_ms <= 0.0:
        return float("inf")
    factor = min(1.0, max(0.0, float(overlap_factor)))
    link_cap = max(0.0, min(float(fixed_ms), float(link_transfer_ms)))
    if isinstance(overlap_routes, torch.Tensor):
        overlap_ms = (overlap_routes.to(torch.float32).clamp_min(0.0) * float(ms_per_route) * factor).clamp_max(link_cap)
        net_fixed = (float(fixed_ms) - overlap_ms).clamp_min(0.0)
        return net_fixed / per_route_ms
    overlap_ms = min(link_cap, max(0.0, float(overlap_routes)) * float(ms_per_route) * factor)
    net_fixed = max(0.0, float(fixed_ms) - overlap_ms)
    return net_fixed / per_route_ms
