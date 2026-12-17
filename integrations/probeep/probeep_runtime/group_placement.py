"""Translate current, complete TopK pools into executable admission groups."""


def masked_group_impossible(host_counts, source_rows, topk, replica_slots, ranks_per_server):
    """A missing route rules out the selector's dense, distinct TopK proof.

    Read only the current gather's existing CPU mirror. An unknown source is
    not a veto; heterogeneous valid lengths and truly empty sources are legal.
    """
    if source_rows is None:
        return False
    if host_counts.device.type != "cpu" or source_rows.device.type != "cpu":
        raise ValueError("group proof requires the completed host counts")
    if tuple(source_rows.shape) != (host_counts.shape[0], ) or topk <= 0:
        raise ValueError("invalid group proof geometry")
    if not (0 < ranks_per_server < host_counts.shape[0] and topk < replica_slots):
        return False
    totals = host_counts.numpy().sum(axis=0)
    # With exactly this active pool, unique native local candidates cannot
    # fill the replica bank. The Python proposer has room to place a remote
    # expert on the other server, so this is the group selector's domain.
    return (int((totals > 0).sum()) == topk and int(totals.sum()) < int(source_rows.numpy().sum()) * topk)


def locality_runs(rows, destinations, ranks_per_node, rank):
    """Transport the RR column totals with minimum cross-node token traffic."""
    owner, width = destinations[0], len(destinations)
    demand = [0] * width
    for src, n in enumerate(rows):
        q, r = divmod(n, width)
        for j in range(width):
            demand[j] += q + int((j - owner - src) % width < r)
    supply = list(rows)
    runs = []
    for phase in range(3):  # self, same node, other node
        for src in range(len(rows)):
            for j, dst in enumerate(destinations):
                if not supply[src]:
                    break
                distance = 0 if src == dst else 1 if src // ranks_per_node == dst // ranks_per_node else 2
                if phase != distance or not demand[j]:
                    continue
                n = min(supply[src], demand[j])
                supply[src] -= n
                demand[j] -= n
                if src == rank:
                    runs.append((j, n))
    return runs


def owner_locality_offsets(active, topk, rows, home, width, ranks_per_node, rank):
    """Map each row to a table column for each *whole* disjoint owner group."""
    if len(active) != topk:
        return {}
    groups = {}
    for expert, choices in active.items():
        owner = expert // home
        destinations = (owner, *choices[:width - 1])
        if groups.setdefault(owner, destinations) != destinations:
            return {}
    used = set()
    columns = {}
    for owner, destinations in groups.items():
        if (len(set(destinations)) != len(destinations) or used.intersection(destinations)
                or len(groups) > 1 and any(d // ranks_per_node != owner // ranks_per_node for d in destinations)):
            return {}
        used.update(destinations)
        columns[owner] = [j for j, n in locality_runs(rows, destinations, ranks_per_node, rank) for _ in range(n)]
    return columns


def complete_pool_groups(requested, source_counts, source_rows, *, home, topk):
    """Prove dense pool rows using actual row counts and distinct TopK entries.

    The routing API owns distinct experts per row. With exactly TopK globally
    active experts, observing every expert once per source row proves that all
    those experts occur in every row. Equal marginal counts alone are weaker.
    No device tensors or historical counts may enter this boundary.
    """
    world = len(requested)
    experts = world * home
    if (type(source_counts) not in (list, tuple) or len(source_counts) != world or any(
            type(row) not in (list, tuple) or len(row) != experts or any(type(n) is not int or n < 0 for n in row)
            for row in source_counts)):
        raise ValueError("group source count geometry differs")
    if (type(source_rows) not in (list, tuple) or len(source_rows) != world or any(type(n) is not int or n < 0 for n in source_rows)):
        return [], "source_row_certificate_missing"
    if type(topk) is not int or topk < 1:
        raise ValueError("group admission requires positive TopK")
    active = [e for e in range(experts) if any(row[e] for row in source_counts)]
    if len(active) != topk:
        return [], "topk_pool_not_complete"
    if any(row[e] != rows for row, rows in zip(source_counts, source_rows) for e in active):
        return [], "source_rows_not_dense_complete_pool"
    pools = {}
    for expert in active:
        pools.setdefault(expert // home, set()).add(expert)
    groups = []
    for destination, row in enumerate(requested):
        present = {expert for expert in row if expert >= 0}
        for owner, pool in sorted(pools.items()):
            if destination != owner and pool <= present:
                groups.append([destination, owner])
    return groups, "dense_distinct_topk_complete_pool"


def price_group_placement(
    requested,
    candidates,
    context,
    costs,
    *,
    home,
    replica_slots,
    alignment,
    horizon,
    max_admissions,
    search,
):
    """Call the required native group search and retain the public audit schema."""
    counts = context["source_counts"]
    world = len(requested)
    groups, proof = complete_pool_groups(requested, counts, context.get("source_rows"), home=home, topk=context["topk"])
    totals = [sum(row[e] for row in counts) for e in range(world * home)]
    owner_raw = [sum(totals[r * home:(r + 1) * home]) for r in range(world)]
    owner_padded = [sum(((n + alignment - 1) // alignment) * alignment for n in totals[r * home:(r + 1) * home]) for r in range(world)]
    initial = max(owner_padded, default=0) * costs["ms_per_route"]
    report = {
        "candidate_count": len(candidates),
        "evaluated_prefixes": 0,
        "admitted_count": 0,
        "new_transfers": 0,
        "predicted_owner_ms": initial,
        "predicted_net_gain_ms": 0.0,
        "control_ms": costs["control_ms"],
        "route_ms": costs["route_ms"],
        "rebuild_ms": 0.0,
        "transfer_mode": "disjoint_rounds",
        "transfer_ms": costs["transfer_ms"],
        "transfer_ms_local": costs.get("transfer_ms_local", costs["transfer_ms"]),
        "ranks_per_node": costs.get("ranks_per_node") or max(1, world // 2),
        "copy_marginal_ms": costs.get("copy_marginal_ms"),
        "min_gain_ms": costs["min_gain_ms"],
        "candidates": [list(item) for item in candidates],
        "loads": owner_padded,
        "owner_loads_before": owner_raw,
        "initial_completion_ms": initial,
        "best_gain_ms": 0.0,
        "alignment_rows": alignment,
        "relief_horizon": horizon,
        "tile_relief_ms": 0.0,
        "mean_bound_ms": 0.0,
        "pruned_by_compute_bound": False,
        "cost_model": "padded",
        "execution_layout": None,
        "owner_layout": None,
        "admission_unit": "complete_owner_group",
        "candidate_rows_scope": "global_current_expert_demand_not_execution_rows",
        "row_geometry_proof": proof,
        "proposed_groups": groups,
        "admitted_groups": 0,
        "max_cross_transfers": context["max_cross_transfers"],
    }
    if proof != "dense_distinct_topk_complete_pool" or not groups:
        report["owner_fallback_reason"] = (proof if proof != "dense_distinct_topk_complete_pool" else "no_complete_proposed_group")
        return set(), [], report
    if search is None:
        raise RuntimeError("group admission requires planner CPU group search ABI 1; rebuild the planner")
    state = dict(
        source_counts=counts,
        groups=groups,
        resident_pairs=[[d, e] for d, e, _rows, resident in candidates if resident],
        home_experts=home,
        replica_slots=replica_slots,
        alignment=alignment,
        ranks_per_node=int(report["ranks_per_node"]),
        horizon=horizon,
        max_transfers=world * replica_slots,
        max_admissions=max_admissions,
        max_cross_transfers=context["max_cross_transfers"],
        max_choices=context["max_choices"],
        routing_scope="controlled_complete_owner_pools",
        **{name: costs[name]
           for name in (
               "ms_per_route",
               "route_ms",
               "transfer_ms",
               "control_ms",
               "min_gain_ms",
           )},
        transfer_ms_local=costs.get("transfer_ms_local"),
        copy_marginal_ms=costs.get("copy_marginal_ms"),
    )
    state.update(roundtrip_row_bytes=context.get("roundtrip_row_bytes", 0), weight_payload_bytes=context.get("weight_payload_bytes", 0))
    result = search(state)
    selected = {tuple(pair) for pair in result["admitted_pairs"]}
    decisions = []
    for step in result["path"][:result["best_length"]]:
        for expert in step["experts"]:
            decisions.append({
                "destination": step["destination"],
                "expert": expert,
                "rows": result["execution_counts"][step["destination"]][expert],
                "resident": expert not in step["cold_experts"],
                "estimated_plan_delay_ms": step["estimated_plan_delay_ms"],
                "estimated_global_gain_ms": step["estimated_global_gain_ms"],
            })
    report.update(result["report"])
    report.update(
        candidate_count=len(candidates),
        group_candidate_count=result["report"]["candidate_count"],
        evaluated_group_prefixes=result["report"]["evaluated_prefixes"],
        loads=result["loads"],
        best_gain_ms=result["best_gain_ms"],
        group_path=result["path"],
        selected_groups=result["selected_groups"],
        execution_counts=result["execution_counts"],
        plan_copy_ms=result["plan_copy_ms"],
        route_queues=result["route_queues"],
    )
    return selected, decisions, report
