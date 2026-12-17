"""The single owner of the normal-prefill admission decision.

Two gates ask this question about the same batch: the first-layer layout gate in
`sglang_prefill`, and the per-call counts gate in `musa_experts`.  They used to
answer it with two different formulas in two modules, so a batch could be
admitted by one and refused by the other, and no recorded cell could say which
formula decided.  `decide()` is now the only place that turns a histogram into
"enter the planner".

The rule is a priced comparison, not a tuned share:

    routes a migration could credibly remove  >  fixed cost / cost per route

Credible relief is the minimum over the two endpoints (the busy owner sheds work
*and* there is expert excess a replica slot can absorb).  `share_min` from the
calibration surface does not compete with that inequality: it is the same
comparison expressed as a ratio, measured once for a shape, and it is used only
when the surface carries that shape.

Everything here stays a device tensor.  The decision runs on the prefill critical
path, where a host read is a synchronisation and, under graph capture, an error;
scalars are materialised only by `Decision.diagnostics()`, which an audit calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import hot_gate_endogenous, normal_admission
import contextlib

DEFAULT_HORIZON = int(hot_gate_endogenous.DEFAULT_HORIZON)

COST_TERMS = ("ms_per_route", "transfer_ms", "control_ms", "route_ms", "min_gain_ms")


def gate_costs(profile, world, home, runtime=None):
    """The flat cost table the layout gate prices a batch with.

    Two shapes can answer this - the costs the install step already selected
    (`runtime.normal_admission`) and a surface chosen by geometry - and they do
    not have the same shape on the page: one is flat, the other nests `costs`.
    Reading the surface as if it were flat is how a healthy cold start died on
    its first request with `KeyError: 'ms_per_route'`.
    """
    selected = getattr(runtime, "normal_admission", None)
    if isinstance(selected, dict) and "ms_per_route" in selected:
        flat = {term: selected[term] for term in COST_TERMS}
        horizon = selected.get("horizon")
        balanced = selected.get("balanced_execution")
    else:
        surface = normal_admission.surface_for_world(profile, world, home)
        flat = {term: surface["costs"][term] for term in COST_TERMS}
        horizon = surface.get("horizon", surface["costs"].get("horizon"))
        balanced = surface.get("balanced_execution")
    # The same-node transfer term travels with the surface: the gate must price
    # the link the cache can use, and the planner already does.
    local = None
    if isinstance(selected, dict):
        local = selected.get("transfer_ms_local")
    else:
        local = surface["costs"].get("transfer_ms_local")
    if local is not None:
        with contextlib.suppress(TypeError, ValueError):
            flat["transfer_ms_local"] = float(local)
    source_costs = (selected if isinstance(selected, dict) and "ms_per_route" in selected else surface["costs"])
    if source_costs.get("copy_marginal_ms") is not None:
        flat["copy_marginal_ms"] = float(source_costs["copy_marginal_ms"])
    if horizon is not None:
        flat["horizon"] = int(horizon)
    if balanced is not None:
        flat["balanced_execution"] = dict(balanced)
    return flat


def gate_has_resident_replicas(runtime) -> bool:
    """Whether this layer has committed immutable replica residents.

    This reads the cache's global host table only. Logical residency can stop a
    cold-only bypass from being latched, but cannot authorize replica reads.
    """
    cache = getattr(runtime, "cache", None)
    version = getattr(cache, "weight_version", None)
    generation = getattr(cache, "generation", None)
    if (type(version) is not int or version != 0 or type(generation) is not int or generation < 1):
        return False
    return any(type(expert) is int and expert >= 0 for row in getattr(cache, "residents", ()) for expert in row)


def gate_has_ready_replicas(runtime, *, expert_demand=None) -> bool:
    """Whether a committed layer replica can enter current-count selection.

    Cross-capable layers require an expert/version stamp for a physical slot;
    the logical cache commit alone can precede its asynchronous writer. The
    synchronous intra-node path commits after copying, so its drained resident
    table is sufficient. No device state is read by this gate.
    """
    if not gate_has_resident_replicas(runtime):
        return False
    cache = runtime.cache
    if (getattr(runtime, "placement_version", None) != 0 or getattr(runtime, "placement_generation", None) != cache.generation
            or getattr(runtime, "normal_weight_pending_update", None) is not None or getattr(runtime, "normal_weight_pending_requests", ())
            or getattr(runtime, "_cross_pending_batches", ())):
        return False

    def demanded(expert):
        return (expert_demand is None or 0 <= expert < len(expert_demand) and expert_demand[expert] > 0)

    if not getattr(runtime, "normal_cross_server_enabled", False):
        return any(type(expert) is int and expert >= 0 and demanded(expert) for row in cache.residents for expert in row)
    ready = getattr(runtime, "_cross_ready_slots", ())
    stamps = getattr(runtime, "_cross_ready_experts", {})
    global_stamps = getattr(runtime, "_cross_global_ready_experts", {})
    home = runtime.home
    if type(home) is not int or home < 1:
        return False
    return any(
        type(expert) is int and expert >= 0 and demanded(expert) and (
            (getattr(runtime, "cross_readiness_metadata", None) is None and (destination, home + slot) in ready and stamps.get(
                (destination, home + slot)) == (expert, 0)) or global_stamps.get((destination, home + slot)) == (expert, 0))
        for destination, row in enumerate(cache.residents) for slot, expert in enumerate(row))


def cold_group_profit_bound(counts, costs, *, home, replicas, ranks_per_server, alignment, remote_mask):
    """Upper bound for native one-owner-per-server group splits and Python fills.

    The caller must certify the native group-split capability and empty replica
    state. Other native layouts return an ineligible device flag. Every local
    candidate moves at most ceil(global expert rows / ranks_per_server); every
    Python cross candidate uses its destination's current demand. Summing only
    positive per-copy contributions overestimates every feasible selector prefix.
    """
    world, experts = counts.shape
    if (world % ranks_per_server or experts != world * home or replicas < 1 or alignment < 1 or remote_mask.shape != counts.shape):
        raise ValueError("invalid cold group bound geometry")
    total = counts.sum(0, dtype=torch.int64)
    active = (total > 0).view(world, home).sum(1)
    eligible = ((active <= replicas).all() & ((active > 0).view(-1, ranks_per_server).sum(1) <= 1).all() & (total.max() <= (1 << 24)))

    def padded(rows):
        # One extra tile makes float32 rounding conservative; this is only an
        # impossibility veto, so a loose bound costs planning, never a win.
        return (torch.ceil(rows / alignment) + 1) * alignment

    horizon = int(costs.get("horizon", 1))
    factor = horizon * float(costs["ms_per_route"])
    remote_price = float(costs["transfer_ms"])
    local_price = float(costs.get("transfer_ms_local", remote_price))
    marginal = costs.get("copy_marginal_ms")
    if marginal is not None:
        remote_price = min(remote_price, float(marginal))
        local_price = min(local_price, float(marginal))
    # A priced native group may use fewer destinations than all local GPUs.
    # Two targets maximize any one replica's share; this upper bound must not
    # veto a profitable coarse split based on the old eight-way proposal.
    local_rows = torch.ceil(total.float() / min(2, ranks_per_server))
    local_gain = (padded(local_rows) * factor - local_price).clamp_min(0).sum()
    remote_rows = counts.float() * remote_mask
    remote_gain = (padded(remote_rows) * factor - remote_price).clamp_min(0).sum()
    upper = ((ranks_per_server - 1) * local_gain + remote_gain - float(costs["control_ms"]))
    return eligible, upper


RULE_CANDIDATE = "candidate"
RULE_PRICED = "priced"
RULE_CALIBRATED = "calibrated"

# A migration moves whole DeepGEMM tiles, so "is there work worth moving" is a
# tile question.  A full occupied tile of excess is the physical threshold; the
# priced comparison is the safety net above it.
DEFAULT_MIN_TILES = 1.0


@dataclass(frozen=True)
class Costs:
    """The measured admission cost surface, resolved to one shape."""

    ms_per_route: float
    transfer_ms: float
    control_ms: float
    route_ms: float
    min_gain_ms: float
    horizon: int = DEFAULT_HORIZON
    transfer_ms_local: float | None = None
    # A plan that moves ten banks pays ten copies, and each copy costs what the
    # machine actually charges under the concurrency it runs at.  Both terms
    # default to the isolated single-copy arithmetic so every existing surface
    # keeps its pinned numbers.
    copies: float = 1.0
    copy_price_ms: float | None = None
    # Which link this decision will move bytes over.  The surface carries one
    # measured term per plane, and they are not close: on the 2p1d pair a
    # same-node copy is 0.657 ms and the cross-rack link is 1.019 ms.  Pricing a
    # cross move with the same-node term is what turned an 8180-route break-even
    # into 6511 on the c1 hotspot cell.
    plane: str = "intra"

    @property
    def link_transfer_ms(self) -> float:
        """The transfer term for the link this decision will actually use.

        A same-node decision is right to prefer `transfer_ms_local`: charging it
        the inter-node term over-priced every possible move by 0.36 ms on the
        2p1d surface.  A cross-rack decision is the mirror image - the local term
        names a link it cannot use - so the plane selects the term instead of the
        surface deciding for both.
        """
        if str(self.plane).lower() == "cross":
            return float(self.transfer_ms)
        local = self.transfer_ms_local
        if local is None:
            return float(self.transfer_ms)
        local = float(local)
        # A non-finite or non-positive local term is a broken measurement, not a
        # free link: price the uniform term rather than a NaN decision.
        if not math.isfinite(local) or local <= 0.0:
            return float(self.transfer_ms)
        return local

    @property
    def copy_price(self) -> float:
        """Per-bank milliseconds: the measured cost when the runtime has one.

        `link_transfer_ms` is the isolated calibration.  A runtime that has timed
        its own migrations replaces it with the measured per-copy price, which on
        2p1d is 9-12x higher because a layer pulls many banks at once.
        """
        measured = self.copy_price_ms
        if measured is None:
            return self.link_transfer_ms
        try:
            measured = float(measured)
        except (TypeError, ValueError):
            return self.link_transfer_ms
        if not math.isfinite(measured) or measured <= 0.0:
            return self.link_transfer_ms
        return measured

    @property
    def fixed_ms(self) -> float:
        """Every fixed term the runtime prices before a decision."""
        try:
            copies = float(self.copies)
        except (TypeError, ValueError):
            copies = 1.0
        if not math.isfinite(copies) or copies < 1.0:
            copies = 1.0
        return (self.copy_price * copies + float(self.control_ms) + float(self.route_ms) + float(self.min_gain_ms))

    @property
    def break_even_routes(self) -> float:
        return hot_gate_endogenous.break_even_routes(ms_per_route=self.ms_per_route, fixed_ms=self.fixed_ms, horizon=self.horizon)

    @classmethod
    def from_surface(cls, surface: dict, *, plane: str = "intra") -> Costs:
        """Build from a profile surface; the caller owns shape selection.

        `plane` is the link this decision will move bytes over: the surface holds
        one measured term per plane and `link_transfer_ms` picks between them.
        """
        missing = [key for key in ("ms_per_route", "transfer_ms", "control_ms", "route_ms", "min_gain_ms") if key not in surface]
        if missing:
            raise ValueError(f"admission surface is missing {missing}")
        try:
            horizon = int(surface.get("horizon", DEFAULT_HORIZON) or DEFAULT_HORIZON)
        except (TypeError, ValueError):
            horizon = DEFAULT_HORIZON
        local = surface.get("transfer_ms_local")
        try:
            local = None if local is None else float(local)
        except (TypeError, ValueError):
            local = None
        copies = surface.get("copies", 1.0)
        try:
            copies = max(1.0, float(copies))
        except (TypeError, ValueError):
            copies = 1.0
        copy_price = surface.get("copy_price_ms")
        try:
            copy_price = None if copy_price is None else float(copy_price)
        except (TypeError, ValueError):
            copy_price = None
        return cls(ms_per_route=float(surface["ms_per_route"]),
                   transfer_ms=float(surface["transfer_ms"]),
                   control_ms=float(surface["control_ms"]),
                   route_ms=float(surface["route_ms"]),
                   min_gain_ms=float(surface["min_gain_ms"]),
                   horizon=max(1, horizon),
                   transfer_ms_local=local,
                   copies=copies,
                   copy_price_ms=copy_price,
                   plane=str(plane).lower())


@dataclass(frozen=True)
class Measured:
    """What one batch's histogram says, before any policy is applied."""

    relief_routes: torch.Tensor  # optimistic: owner excess or expert excess
    tile_gain_routes: torch.Tensor  # the same relief, rounded down to tiles
    credible_routes: torch.Tensor  # relief that improves both endpoints
    max_expert: torch.Tensor
    mean_expert: torch.Tensor
    share: torch.Tensor  # max_expert / mean_expert, dimensionless
    alignment: float
    overlap_routes: torch.Tensor | None = None


@dataclass(frozen=True)
class Decision:
    """The one answer both gates consume, with the evidence that produced it."""

    rule: str
    admit: torch.Tensor
    candidate: torch.Tensor
    bypass: torch.Tensor
    relief_routes: torch.Tensor
    tile_gain_routes: torch.Tensor
    credible_routes: torch.Tensor
    gain_ms: torch.Tensor
    fixed_ms: float
    break_even_routes: float
    share: torch.Tensor
    share_min: float | None
    min_tile_routes: float

    def diagnostics(self) -> dict:
        """Host scalars for an audit record; not for the serving path."""
        return {
            "rule": self.rule,
            "admit": bool(self.admit),
            "candidate": bool(self.candidate),
            "bypass": bool(self.bypass),
            "relief_routes": float(self.relief_routes),
            "tile_gain_routes": float(self.tile_gain_routes),
            "credible_routes": float(self.credible_routes),
            "gain_ms": float(self.gain_ms),
            "fixed_ms": float(self.fixed_ms),
            "break_even_routes": float(self.break_even_routes),
            "share": float(self.share),
            "share_min": None if self.share_min is None else float(self.share_min),
            "min_tile_routes": float(self.min_tile_routes),
        }


def measure(histogram: torch.Tensor, *, world: int, home: int, alignment: float, replica_slots: int) -> Measured:
    """Reduce one layer's histogram to the quantities the decision needs."""
    counts = histogram.to(torch.float32).reshape(-1)
    if counts.numel() != int(world) * int(home):
        raise ValueError(f"histogram has {counts.numel()} experts, expected {world}x{home}")
    tile = float(max(1.0, float(alignment)))
    owner_loads = counts.view(int(world), int(home)).sum(dim=1)
    owner_mean = owner_loads.mean()
    owner_excess = (owner_loads.max() - owner_mean).clamp_min(0)
    mean_expert = counts.mean().clamp_min(1.0)
    max_expert = counts.max()
    budget = min(max(0, int(replica_slots) - int(home)), int(home))
    owner_actionable = torch.floor(owner_excess / tile) * tile
    if budget > 0:
        excess = (counts - mean_expert).clamp_min(0)
        credible_routes = hot_gate_endogenous.credible_from_excess(excess, owner_actionable, tile, world, home, budget)
        expert_relief = torch.topk(excess, k=budget, largest=True).values.sum()
    else:
        expert_relief = counts.new_zeros(())
        credible_routes = counts.new_zeros(())
    relief_routes = torch.maximum(owner_excess, expert_relief)
    tile_gain_routes = torch.maximum(
        owner_actionable,
        torch.floor((max_expert - mean_expert).clamp_min(0) / tile) * tile,
    )
    overlap_routes = torch.floor(owner_mean.clamp_min(0.0) / tile) * tile
    return Measured(
        relief_routes=relief_routes,
        tile_gain_routes=tile_gain_routes,
        credible_routes=credible_routes,
        max_expert=max_expert,
        mean_expert=mean_expert,
        share=(max_expert / mean_expert).clamp_min(0.0),
        alignment=tile,
        overlap_routes=overlap_routes,
    )


def prefer_balanced_data_plane(balanced: dict | None, *, tokens_per_rank: float) -> bool:
    """Whether the ProbeEP data plane is cheaper than the official one.

    This is a different question from migration admission - a balanced batch
    needs no planner - but it was priced twice, once per gate, with the same two
    linear forms.  One owner so a preferred/official decision cannot differ
    between the batch's first layer and its later calls.
    """
    if not isinstance(balanced, dict):
        return False
    preferred = balanced.get("preferred")
    if preferred not in (None, "official", "probeep"):
        raise ValueError("invalid balanced execution preference")
    if preferred is not None:
        return preferred == "probeep"
    official_ms = (float(balanced["official_fixed_ms"]) + float(balanced["official_ms_per_token"]) * float(tokens_per_rank))
    probeep_ms = (float(balanced["probeep_fixed_ms"]) + float(balanced["probeep_ms_per_token"]) * float(tokens_per_rank))
    return probeep_ms < official_ms


def rule_for(calibrated: bool) -> str:
    """Which comparison this shape has evidence for."""
    return RULE_CALIBRATED if calibrated else RULE_PRICED


def decide(measured: Measured,
           *,
           costs: Costs,
           share_min: float | None = None,
           min_tiles: float = DEFAULT_MIN_TILES,
           require_priced: bool = True,
           scheme: str = "endogenous",
           overlap_factor: float = 0.85,
           has_ready_replicas: bool = False) -> Decision:
    """The single admission decision.

    `share_min` is the calibrated threshold for this shape when the surface
    carries one.  Without it the batch is priced against its own break-even,
    which is what keeps an unmeasured shape from inheriting a number that was
    measured somewhere else.

    `scheme` selects the break-even model:
    - `"endogenous"` (default): user's endogenous credible-relief vs reuse-horizon
      & measured copy-price break-even (`costs.break_even_routes`).
    - `"moonep"`: MoonEP overlap-slack break-even where resident compute overlap
      reduces the link transfer portion (`moonep_break_even_routes`).
    """
    min_tile_routes = float(max(1.0, float(min_tiles))) * float(measured.alignment)
    candidate = (measured.tile_gain_routes >= min_tile_routes) & (measured.max_expert > measured.mean_expert)
    gain_ms = (measured.tile_gain_routes * float(costs.ms_per_route) * float(costs.horizon))
    if str(scheme).lower() == "moonep" and measured.overlap_routes is not None:
        be_tensor = hot_gate_endogenous.moonep_break_even_routes(
            ms_per_route=costs.ms_per_route,
            fixed_ms=costs.fixed_ms,
            link_transfer_ms=costs.copy_price * max(1.0, float(costs.copies)),
            overlap_routes=measured.overlap_routes,
            overlap_factor=overlap_factor,
            horizon=costs.horizon,
        )
        priced = measured.credible_routes > be_tensor
        break_even = float(be_tensor) if not isinstance(be_tensor, torch.Tensor) else float(be_tensor.item())
    else:
        break_even = costs.break_even_routes
        priced = measured.credible_routes > break_even
    # A ready replica has already paid its copy. The cold-copy break-even
    # cannot veto its current demand; the final selector still prices the
    # actual resident layout, routing cost and unchanged minimum-gain floor.
    if has_ready_replicas or not require_priced:
        admit = candidate
        rule = RULE_CANDIDATE
    elif share_min is None:
        admit = candidate & priced
        rule = RULE_PRICED
    else:
        admit = candidate & (measured.share >= float(share_min)) & priced
        rule = RULE_CALIBRATED
    return Decision(
        rule=rule,
        admit=admit,
        candidate=candidate,
        bypass=candidate & (gain_ms < float(costs.fixed_ms)),
        relief_routes=measured.relief_routes,
        tile_gain_routes=measured.tile_gain_routes,
        credible_routes=measured.credible_routes,
        gain_ms=gain_ms,
        fixed_ms=costs.fixed_ms,
        break_even_routes=break_even,
        share=measured.share,
        share_min=None if share_min is None else float(share_min),
        min_tile_routes=min_tile_routes,
    )
