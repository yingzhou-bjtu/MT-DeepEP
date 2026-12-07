"""Pure CPU reference for executable whole-owner replica admission.

The occupancy oracle is exact for controlled complete owner pools whose valid
rows form a prefix on each source. Equal expert marginals alone do not prove
that property for arbitrary model TopK rows. Callers own that input contract;
this module neither reads GPU state nor substitutes a generic routing oracle.
"""

import math

ROUTING_SCOPE = "controlled_complete_owner_pools"


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum or value > (1 << 52):
        raise ValueError(f"invalid {name}")
    return value


def _price(value, name):
    if (type(value) not in (int, float) or value < 0 or value > 1e100 or not math.isfinite(value)):
        raise ValueError(f"invalid {name}")
    return float(value)


def _normalise(state):
    if type(state) is not dict:
        raise ValueError("group admission requires a builtin state dictionary")
    counts = state["source_counts"]
    if type(counts) not in (list, tuple) or not counts:
        raise ValueError("source_counts requires nonempty source rows")
    world = len(counts)
    home = _integer(state["home_experts"], "home_experts", 1)
    replicas = _integer(state["replica_slots"], "replica_slots", 1)
    alignment = _integer(state["alignment"], "alignment", 1)
    ranks_per_node = _integer(state["ranks_per_node"], "ranks_per_node", 1)
    horizon = _integer(state["horizon"], "horizon", 1)
    budget = _integer(state["max_transfers"], "max_transfers")
    max_choices = _integer(state["max_choices"], "max_choices", 1)
    cross_budget = state["max_cross_transfers"]
    if cross_budget is not None:
        cross_budget = _integer(cross_budget, "max_cross_transfers")
    pair_budget = state["max_admissions"]
    if pair_budget is not None:
        pair_budget = _integer(pair_budget, "max_admissions")
    if (world > 64 or home > 64 or replicas > 64 or ranks_per_node > world or alignment > 4096 or max_choices > world + 1):
        raise ValueError("unsupported group admission geometry")
    if (type(state.get("routing_scope")) is not str or state["routing_scope"] != ROUTING_SCOPE):
        raise ValueError("group occupancy requires controlled complete owner pools")
    experts = world * home
    if any(type(row) not in (list, tuple) or len(row) != experts for row in counts):
        raise ValueError("source_counts geometry differs")
    counts = [[_integer(n, "source count") for n in row] for row in counts]
    if any(n > (1 << 31) for row in counts for n in row):
        raise ValueError("source count exceeds the supported integer range")
    totals = [sum(row[e] for row in counts) for e in range(experts)]
    pools = {owner: tuple(e for e in range(owner * home, (owner + 1) * home) if totals[e]) for owner in range(world)}
    pools = {owner: pool for owner, pool in pools.items() if pool}
    # This is necessary, but not a proof of row correlation. The explicit
    # controlled-pool scope above remains a caller-owned precondition.
    if any(len({row[e] for e in pool}) != 1 for pool in pools.values() for row in counts):
        raise ValueError("controlled owner pool expert marginals differ")
    if type(state["groups"]) not in (list, tuple) or type(state["resident_pairs"]) not in (list, tuple):
        raise ValueError("groups and resident_pairs require builtin sequences")
    groups = []
    seen = set()
    for pair in state["groups"]:
        if type(pair) not in (list, tuple) or len(pair) != 2:
            raise ValueError("group must contain destination and owner")
        destination, owner = pair
        _integer(destination, "group destination")
        _integer(owner, "group owner")
        if destination >= world or owner >= world or (destination, owner) in seen:
            raise ValueError("invalid or duplicate group")
        seen.add((destination, owner))
        if (owner not in pools or destination == owner or destination in pools or len(pools[owner]) > replicas
                or len(pools) > 1 and destination // ranks_per_node != owner // ranks_per_node):
            continue
        groups.append((destination, owner))
    resident = set()
    for pair in state["resident_pairs"]:
        if type(pair) not in (list, tuple) or len(pair) != 2:
            raise ValueError("resident pair must contain destination and expert")
        destination, expert = pair
        _integer(destination, "resident destination")
        _integer(expert, "resident expert")
        if destination >= world or expert >= experts:
            raise ValueError("resident pair geometry differs")
        resident.add((destination, expert))
    prices = {
        name: _price(state[name], name)
        for name in (
            "ms_per_route",
            "route_ms",
            "transfer_ms",
            "control_ms",
            "min_gain_ms",
        )
    }
    if prices["ms_per_route"] <= 0:
        raise ValueError("ms_per_route must be positive")
    local = state["transfer_ms_local"]
    prices["transfer_ms_local"] = (prices["transfer_ms"] if local is None else _price(local, "transfer_ms_local"))
    marginal = state["copy_marginal_ms"]
    prices["copy_marginal_ms"] = (None if marginal is None else _price(marginal, "copy_marginal_ms"))
    return (
        counts,
        pools,
        groups,
        resident,
        home,
        replicas,
        alignment,
        ranks_per_node,
        horizon,
        budget,
        max_choices,
        cross_budget,
        pair_budget,
        prices,
    )


def _occupancy(source_counts, pools, selected, alignment, row_ms, route_ms):
    world, experts = len(source_counts), len(source_counts[0])
    counts = [[0] * experts for _ in range(world)]
    moved = [0] * world
    for owner, pool in pools.items():
        choices = [owner] + sorted(destination for destination, group_owner in selected if group_owner == owner)
        width = len(choices)
        for source, row in enumerate(source_counts):
            offset = (owner + source) % width
            for expert in pool:
                quotient, remainder = divmod(row[expert], width)
                for index, destination in enumerate(choices):
                    rows = quotient + int((index - offset) % width < remainder)
                    counts[destination][expert] += rows
                    if destination != owner:
                        moved[owner] += rows
                        moved[destination] += rows
    loads = [sum((n + alignment - 1) // alignment * alignment for n in row) for row in counts]
    queued = [n * route_ms for n in moved]
    completion = [n * row_ms + q for n, q in zip(loads, queued)]
    if any(not math.isfinite(value) for value in queued + completion):
        raise ValueError("nonfinite group occupancy cost")
    return counts, loads, queued, tuple(sorted(completion, reverse=True))


def _copy_group(
    destination,
    owner,
    pool,
    resident,
    rank_queue,
    server_queue,
    server_counts,
    delay,
    ranks_per_node,
    prices,
):
    rank_queue, server_queue, server_counts = (
        rank_queue.copy(),
        server_queue.copy(),
        server_counts.copy(),
    )
    cold = []
    servers = sorted({owner // ranks_per_node, destination // ranks_per_node})
    link_ms = prices["transfer_ms"] if len(servers) > 1 else prices["transfer_ms_local"]
    for expert in pool:
        if (destination, expert) in resident:
            continue
        marginal = prices["copy_marginal_ms"]
        price = (min(link_ms, marginal) if marginal is not None and all(server_counts[server] for server in servers) else link_ms)
        finish = (max(
            rank_queue[owner],
            rank_queue[destination],
            *(server_queue[server] for server in servers),
        ) + price)
        if not math.isfinite(finish):
            raise ValueError("nonfinite group copy cost")
        rank_queue[owner] = rank_queue[destination] = finish
        for server in servers:
            server_queue[server] = finish
            server_counts[server] += 1
        delay = max(delay, finish)
        cold.append(expert)
    return rank_queue, server_queue, server_counts, delay, cold


def run_group_admission(state):
    """Search atomic owner groups, keeping only a profitable complete prefix.

    `groups` contains proposed (destination, owner) pairs. A pair means the
    entire currently active expert pool of that owner, never a partial mask.
    `resident_pairs` certifies individually ready copies, not logical residents.
    The return's execution counts and queues describe the best accepted prefix;
    `path` also retains later trial winners for an exact search audit.
    """
    (
        source_counts,
        pools,
        pending,
        resident,
        _home,
        _replicas,
        alignment,
        ranks_per_node,
        horizon,
        budget,
        max_choices,
        cross_budget,
        pair_budget,
        prices,
    ) = _normalise(state)
    eligible_count = len(pending)
    world = len(source_counts)
    selected, path = [], []
    occupancy = _occupancy(
        source_counts,
        pools,
        selected,
        alignment,
        prices["ms_per_route"],
        prices["route_ms"],
    )
    initial = occupancy[3][0]
    before = occupancy[3]
    rank_queue = [0.0] * world
    server_queue = [0.0] * ((world + ranks_per_node - 1) // ranks_per_node)
    server_counts = [0] * len(server_queue)
    delay, cold_total, cross_total = 0.0, 0, 0
    best_gain = prices["min_gain_ms"] + prices["control_ms"]
    best_selected, best_length = [], 0
    best_queues = (
        rank_queue.copy(),
        server_queue.copy(),
        server_counts.copy(),
        0.0,
        0,
        0,
    )
    evaluations = 0
    while pending:
        winner = None
        occupied = {destination for destination, _ in selected}
        selected_pairs = sum(len(pools[owner]) for _, owner in selected)
        for destination, owner in pending:
            if (destination in occupied or 1 + sum(group_owner == owner for _, group_owner in selected) >= max_choices
                    or pair_budget is not None and selected_pairs + len(pools[owner]) > pair_budget):
                continue
            next_copy = _copy_group(
                destination,
                owner,
                pools[owner],
                resident,
                rank_queue,
                server_queue,
                server_counts,
                delay,
                ranks_per_node,
                prices,
            )
            crosses = destination // ranks_per_node != owner // ranks_per_node
            next_cross = len(next_copy[4]) if crosses else 0
            if (cold_total + len(next_copy[4]) > budget or cross_budget is not None and cross_total + next_cross > cross_budget):
                continue
            trial = selected + [(destination, owner)]
            after = _occupancy(
                source_counts,
                pools,
                trial,
                alignment,
                prices["ms_per_route"],
                prices["route_ms"],
            )
            evaluations += 1
            improves = after[3] < before or horizon > 1 and after[3] == before
            if not improves:
                continue
            key = (
                tuple(value + next_copy[3] for value in after[3]),
                len(next_copy[4]),
                destination,
                owner,
            )
            if winner is None or key < winner[0]:
                winner = key, destination, owner, after, next_copy
        if winner is None:
            break
        _, destination, owner, occupancy, next_copy = winner
        rank_queue, server_queue, server_counts, delay, cold = next_copy
        cold_total += len(cold)
        if destination // ranks_per_node != owner // ranks_per_node:
            cross_total += len(cold)
        selected.append((destination, owner))
        before = occupancy[3]
        gain = horizon * (initial - before[0]) - delay
        if not math.isfinite(gain):
            raise ValueError("nonfinite group prefix gain")
        path.append({
            "destination": destination,
            "owner": owner,
            "experts": list(pools[owner]),
            "cold_experts": cold,
            "work_max_ms": before[0],
            "estimated_plan_delay_ms": delay,
            "estimated_global_gain_ms": gain,
        })
        if gain > best_gain + 1e-9:
            best_gain, best_length = gain, len(path)
            best_selected = selected.copy()
            best_queues = (
                rank_queue.copy(),
                server_queue.copy(),
                server_counts.copy(),
                delay,
                cold_total,
                cross_total,
            )
        pending = [pair for pair in pending if pair != (destination, owner)]
    counts, loads, route_queues, completion = _occupancy(
        source_counts,
        pools,
        best_selected,
        alignment,
        prices["ms_per_route"],
        prices["route_ms"],
    )
    rank_queue, server_queue, server_counts, delay, cold_total, cross_total = (best_queues)
    pairs = sorted((destination, expert) for destination, owner in best_selected for expert in pools[owner])
    return {
        "scope": ROUTING_SCOPE,
        "selected_groups": [list(pair) for pair in best_selected],
        "admitted_pairs": [list(pair) for pair in pairs],
        "path": path,
        "best_length": best_length,
        "execution_counts": counts,
        "loads": loads,
        "route_queues": route_queues,
        "copy_queues": rank_queue,
        "server_copy_queues": server_queue,
        "server_copy_counts": server_counts,
        "plan_copy_ms": delay,
        "best_gain_ms": best_gain if best_length else 0.0,
        "report": {
            "candidate_count":
            len(state["groups"]),
            "eligible_group_count":
            eligible_count,
            "evaluated_prefixes":
            len(path),
            "candidate_evaluations":
            evaluations,
            "admitted_groups":
            best_length,
            "admitted_count":
            len(pairs),
            "new_transfers":
            cold_total,
            "new_cross_transfers":
            cross_total,
            "max_cross_transfers":
            cross_budget,
            "max_transfers":
            budget,
            "max_choices":
            max_choices,
            "max_admissions":
            pair_budget,
            "initial_completion_ms":
            initial,
            "completion_ms":
            completion[0],
            "predicted_net_gain_ms":
            best_gain - prices["control_ms"] if best_length else 0.0,
            "control_ms":
            prices["control_ms"],
            "min_gain_ms":
            prices["min_gain_ms"],
            "horizon":
            horizon,
            "routing_scope":
            ROUTING_SCOPE,
            "limitations": [
                "source count marginals do not attest arbitrary TopK row correlation",
                "cross budget charges nonresident experts even if a posted address could be reused",
            ],
        },
    }
