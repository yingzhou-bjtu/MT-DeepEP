"""Deterministic controllable-skew routing for SGLang's fake EP mode."""

from __future__ import annotations

import json
import os

import torch

_LEVELS = {
    "balanced": 0,
    "mild": 25,
    "moderate": 50,
    "hot": 75,
    "extreme": 100,
}
_active_skew_percent = 0
_rank_budget_tensors = {}
_physical_route_patterns = {}
_router_patterns = {}
_applied_skews = set()


def parse_skew(value: str) -> int:
    key = value.lower()
    try:
        result = _LEVELS[key] if key in _LEVELS else int(value)
    except ValueError as exc:
        raise ValueError("PROBEEP_FAKE_SKEW must be 0..100 or "
                         "balanced/mild/moderate/hot/extreme") from exc
    if not 0 <= result <= 100:
        raise ValueError("PROBEEP_FAKE_SKEW must be between 0 and 100")
    return result


def current_skew() -> int:
    return _active_skew_percent


def set_active_skew(value: int | str) -> int:
    global _active_skew_percent
    percent = parse_skew(str(value))
    changed = percent != _active_skew_percent
    _active_skew_percent = percent
    for tensor, ep_size, num_physical_experts in tuple(_rank_budget_tensors.values()):
        local_physical = max(1, (num_physical_experts + ep_size - 1) // ep_size)
        owner_count = (num_physical_experts + local_physical - 1) // local_physical
        tensor.fill_(owner_rank_budget(owner_count, percent))
        if tensor.device.type == "musa":
            torch.musa.synchronize(tensor.device)
        elif tensor.device.type == "cuda":
            torch.cuda.synchronize(tensor.device)
    if changed:
        print(f"SGLANG_FAKE_SKEW_CONTROL={percent}", flush=True)
    return percent


def owner_rank_budget(ep_size: int, skew_percent: int) -> int:
    """Map the named skew levels to 16/8/4/2/1 active EP owners at EP16."""
    if ep_size <= 0:
        raise ValueError("ep_size must be positive")
    return min(
        ep_size,
        max(1, round(ep_size * (2**(-skew_percent / 25)))),
    )


def expert_budget_per_owner(local_physical: int, skew_percent: int) -> int:
    """Keep a shrinking in-owner expert pool so hotspot is expert-level.

    Owner-rank skew alone leaves each local expert with one route and the
    planner correctly reports no migration gain.  Hotspot traffic must
    reuse a few experts, not just a few ranks.
    """
    if local_physical <= 0:
        raise ValueError("local_physical must be positive")
    if skew_percent <= 0:
        return local_physical
    return min(
        local_physical,
        max(1, round(local_physical * (2**(-skew_percent / 12.5)))),
    )


def synthetic_physical_topk_ids(
    topk_ids: torch.Tensor,
    num_physical_experts: int,
    ep_size: int,
    skew_percent: int,
) -> torch.Tensor:
    """Build deterministic physical routes confined to an owner-rank budget."""
    if topk_ids.ndim != 2:
        raise ValueError("topk_ids must have shape [tokens, topk]")
    num_tokens, topk = topk_ids.shape
    if num_tokens == 0 or topk == 0:
        return topk_ids
    if topk > num_physical_experts:
        raise ValueError("topk exceeds the physical expert count")
    if num_physical_experts <= 0:
        raise ValueError("num_physical_experts must be positive")

    torch.arange(num_tokens, device=topk_ids.device, dtype=torch.int64)
    torch.arange(topk, device=topk_ids.device, dtype=torch.int64)

    local_physical = max(1, (num_physical_experts + ep_size - 1) // ep_size)
    owner_count = (num_physical_experts + local_physical - 1) // local_physical
    rank_budget = owner_rank_budget(owner_count, skew_percent)
    budget_tensor = torch.tensor([rank_budget], dtype=torch.int64, device=topk_ids.device)
    return _synthetic_physical_topk_ids_for_budget(
        topk_ids,
        num_physical_experts,
        ep_size,
        budget_tensor,
        skew_percent=skew_percent,
    )


def _synthetic_physical_topk_ids_for_budget(
    topk_ids: torch.Tensor,
    num_physical_experts: int,
    ep_size: int,
    rank_budget: torch.Tensor,
    skew_percent: int | None = None,
) -> torch.Tensor:
    if topk_ids.ndim != 2:
        raise ValueError("topk_ids must have shape [tokens, topk]")
    num_tokens, topk = topk_ids.shape
    if num_tokens == 0 or topk == 0:
        return topk_ids
    invalid = topk_ids < 0
    local_physical = max(1, (num_physical_experts + ep_size - 1) // ep_size)
    owner_count = (num_physical_experts + local_physical - 1) // local_physical
    if skew_percent is None:
        skew_percent = current_skew()
    skew_percent = int(skew_percent)
    if topk > num_physical_experts:
        raise ValueError("topk exceeds the physical expert count")
    active_owners = owner_rank_budget(owner_count, skew_percent)
    cross_spread = os.environ.get("PROBEEP_FAKE_SKEW_CROSS_SPREAD", "0") == "1"
    ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", "0") or 0)
    if (cross_spread and ranks_per_server > 0 and owner_count > ranks_per_server):
        # Keep a concentrated hot pool while forcing one owner on each of the
        # first two servers.  This is an explicit cross-server diagnostic; the
        # default fake-skew contract remains the original prefix of owners.
        active_owners = max(active_owners, 2)
    # A token must still execute topk distinct experts, even at extreme skew.
    active_owners = max(active_owners, (topk + local_physical - 1) // local_physical)
    cache_key = (
        topk_ids.device.type,
        topk_ids.device.index,
        num_tokens,
        topk,
        local_physical,
        num_physical_experts,
        skew_percent,
        cross_spread,
        ranks_per_server,
        topk_ids.dtype,
    )
    pattern = _physical_route_patterns.get(cache_key)
    if pattern is None:
        if cross_spread and ranks_per_server > 0:
            owner_order = [
                server * ranks_per_server + local for local in range(ranks_per_server)
                for server in range((owner_count + ranks_per_server - 1) // ranks_per_server)
                if server * ranks_per_server + local < owner_count
            ]
        else:
            owner_order = list(range(owner_count))
        # A partial final server can make the selected owner pool too small for
        # TopK. Add another owner rather than spilling a local index into its peer.
        while sum(min(local_physical, num_physical_experts - owner * local_physical) for owner in owner_order[:active_owners]) < topk:
            active_owners += 1
        owner_ids = owner_order[:active_owners]
        hot_local = max(
            expert_budget_per_owner(local_physical, skew_percent),
            (topk + active_owners - 1) // active_owners,
        )
        # The last owner may contain fewer physical experts than the others.
        while sum(min(hot_local, num_physical_experts - owner * local_physical) for owner in owner_ids) < topk:
            hot_local += 1
        # MUSA integer division/remainder can stall when the pattern is built
        # in the scheduler hot path after switching to a non-extreme skew.
        # The pattern depends only on shape and skew, so build it once on CPU
        # and retain one device copy per shape.
        rows = torch.arange(num_tokens, dtype=torch.int64)
        cols = torch.arange(topk, dtype=torch.int64)
        linear = rows[:, None] * topk + cols[None, :]
        pool = torch.tensor([
            owner * local_physical + local for local in range(hot_local)
            for owner in owner_ids if owner * local_physical + local < num_physical_experts
        ],
                            dtype=topk_ids.dtype)
        synthetic = pool[linear.remainder(pool.numel())]
        pattern = synthetic.to(
            device=topk_ids.device,
            dtype=topk_ids.dtype,
            non_blocking=True,
        )
        _physical_route_patterns[cache_key] = pattern
    return torch.where(invalid, topk_ids, pattern)


@torch._dynamo.disable
def _rank_budget_for_device(device, ep_size: int, num_physical_experts: int) -> torch.Tensor:
    key = (device.type, device.index)
    entry = _rank_budget_tensors.get(key)
    if entry is None:
        local_physical = max(1, (num_physical_experts + ep_size - 1) // ep_size)
        owner_count = (num_physical_experts + local_physical - 1) // local_physical
        budget = owner_rank_budget(owner_count, current_skew())
        entry = (
            torch.tensor([budget], dtype=torch.int64, device=device),
            ep_size,
            num_physical_experts,
        )
        _rank_budget_tensors[key] = entry
    elif (entry[1], entry[2]) != (ep_size, num_physical_experts):
        raise RuntimeError("fake skew EP/physical topology changed without rebuilding runtime")
    return entry[0]


def install() -> None:
    raw = os.environ.get("PROBEEP_FAKE_SKEW", "")
    if raw == "":
        return
    skew_percent = set_active_skew(raw)
    from sglang.srt.eplb import expert_location_dispatch as dispatch
    from sglang.srt.layers.moe import topk as topk_module
    try:
        from sglang.srt.layers.moe import hash_topk as hash_topk_module
    except ImportError:
        hash_topk_module = None
    from sglang.srt.runtime_context import get_parallel

    original = dispatch.topk_ids_logical_to_physical
    if getattr(original, "_probeep_fake_skew", False):
        return

    @torch._dynamo.disable
    def controlled_fake_routing(topk_ids: torch.Tensor, info, log2phy_prob=None):
        # The normal SGLang path can call this after logical routing metadata
        # has been created but before the optional partial map is populated.
        # The physical expert count is sufficient for deterministic synthetic
        # routing; requiring the optional map silently bypasses fake skew and
        # makes the admission gate observe a balanced workload.
        if info is not None:
            if info.ep_dispatch_algorithm != "fake":
                raise RuntimeError("controlled skew requires --ep-dispatch-algorithm fake")
            ep_size = int(get_parallel().moe_ep_size)
            num_physical_experts = int(info.num_physical_experts)
            rank_budget = _rank_budget_for_device(topk_ids.device, ep_size, num_physical_experts)
            result = _synthetic_physical_topk_ids_for_budget(
                topk_ids,
                num_physical_experts,
                ep_size,
                rank_budget,
                skew_percent=current_skew(),
            )
            marker = (str(topk_ids.device), current_skew(), num_physical_experts, int(topk_ids.shape[1]))
            if marker not in _applied_skews:
                _applied_skews.add(marker)
                print("SGLANG_FAKE_SKEW_APPLIED " + json.dumps(
                    dict(device=marker[0],
                         skew_percent=marker[1],
                         physical_experts=marker[2],
                         topk=marker[3],
                         tokens=int(topk_ids.shape[0]),
                         scope="controlled_physical_routes")),
                      flush=True)
            return result
        raise RuntimeError("controlled skew requires --ep-dispatch-algorithm fake")

    controlled_fake_routing._probeep_fake_skew = True

    def deterministic_fake_inputs(router_logits, correction_bias=None, info=None):
        if info is None or info.ep_dispatch_algorithm != "fake":
            raise RuntimeError("controlled skew requires --ep-dispatch-algorithm fake")
        expert_count = router_logits.shape[-1]
        key = (router_logits.device, router_logits.dtype, expert_count)
        pattern = _router_patterns.get(key)
        if pattern is None:
            pattern = torch.linspace(5.0, 10.0, expert_count, device=router_logits.device, dtype=router_logits.dtype)
            _router_patterns[key] = pattern
        router_logits.copy_(pattern.unsqueeze(0).expand_as(router_logits))
        if correction_bias is not None:
            correction_bias.zero_()
        return router_logits, correction_bias

    dispatch.topk_ids_logical_to_physical = controlled_fake_routing
    # topk.py imports this symbol by value, so patching only its defining
    # module leaves the real call site untouched.
    topk_module.topk_ids_logical_to_physical = controlled_fake_routing
    if hash_topk_module is not None:
        hash_topk_module.topk_ids_logical_to_physical = controlled_fake_routing
        if hasattr(hash_topk_module, "transform_select_experts_inputs"):
            hash_topk_module.transform_select_experts_inputs = (deterministic_fake_inputs)
    dispatch.transform_select_experts_inputs = deterministic_fake_inputs
    print(
        "SGLANG_FAKE_SKEW=" + str(skew_percent),
        flush=True,
    )


__all__ = [
    "current_skew",
    "expert_budget_per_owner",
    "install",
    "owner_rank_budget",
    "parse_skew",
    "set_active_skew",
    "synthetic_physical_topk_ids",
]
