"""Refine a complete, single-owner plan; all prices remain the native selector's."""
from functools import lru_cache


def remote_rows(supply, ordered_rows, destinations, per_node):
    delta = list(supply)
    for rank, rows in zip(destinations, ordered_rows):
        delta[rank // per_node] -= rows
    return sum(n for n in delta if n > 0)


@lru_cache(maxsize=8)
def with_locality_exchange(native):

    def search(state):
        original = native(state)
        row_bytes = state.get('roundtrip_row_bytes', 0)
        expert_bytes = state.get('weight_payload_bytes', 0)
        if type(row_bytes) is not int or type(expert_bytes) is not int or min(row_bytes, expert_bytes) <= 0:
            return original
        picked = original['selected_groups']
        per_node = state['ranks_per_node']
        world = len(state['source_counts'])
        if not picked or world <= per_node:
            return original
        owner = picked[0][1]
        proposals = state['groups']
        if any(o != owner for _, o in proposals):
            return original
        selected = sorted(d for d, _ in picked)
        if not original['report']['new_transfers'] and not any(d // per_node != owner // per_node for d, _ in state['resident_pairs']):
            return original
        # The runtime calls group search only after dense distinct TopK is proved.
        # An active owner without a proposed group must still suppress this shortcut.
        e0 = original['admitted_pairs'][0][1]
        if any(
                any(row[:owner * state['home_experts']]) or any(row[(owner + 1) * state['home_experts']:])
                for row in state['source_counts']):
            return original
        pool = {e for d, e in original['admitted_pairs'] if d == selected[0]}
        ready = set(map(tuple, state['resident_pairs']))
        max_cross = state['max_cross_transfers']
        horizon = state['horizon']
        supply = [0] * ((world + per_node - 1) // per_node)
        for rank, counts in enumerate(state['source_counts']):
            supply[rank // per_node] += counts[e0]
        original_dests = [owner, *selected]
        quotas = [original['execution_counts'][d][e0] for d in original_dests]
        old_rows = remote_rows(supply, quotas, original_dests, per_node)
        if not old_rows:
            return original
        # Replace at most one local destination. Never evict a warm group for
        # a more expensive cold one. Do not make snapshots of weights/readiness.
        old_cross = original['report']['new_cross_transfers']
        max_net_bytes = 0
        best = None
        for new, _ in proposals:
            if new in original_dests or new // per_node == owner // per_node:
                continue
            cold = sum((new, e) not in ready for e in pool)
            if max_cross is not None and old_cross + cold > max_cross:
                continue
            for old in selected:
                if old // per_node != owner // per_node or cold > sum((old, e) not in ready for e in pool):
                    continue
                dests = sorted((set(selected) - {old}) | {new})
                saved = old_rows - remote_rows(supply, quotas, [owner, *dests], per_node)
                net_bytes = horizon * saved * row_bytes - cold * expert_bytes
                if saved > 0 and net_bytes > max_net_bytes:
                    max_net_bytes, best = net_bytes, (dests, saved, cold)
        if best is None:
            return original
        dests, saved, cold = best
        alternative = native(dict(state, groups=[[d, owner] for d in dests]))
        if (sorted(d for d, _ in alternative['selected_groups']) != dests or alternative['best_gain_ms'] < original['best_gain_ms']
                or alternative['plan_copy_ms'] > original['plan_copy_ms']
                or alternative['report']['new_transfers'] > original['report']['new_transfers']
                or [alternative['execution_counts'][d][e0] for d in [owner, *dests]] != quotas):
            return original
        alternative['report']['locality_exchange'] = dict(saved_token_rows_per_use=saved,
                                                          additional_cross_experts=cold,
                                                          projected_net_bytes=max_net_bytes,
                                                          baseline_gain_ms=original['best_gain_ms'])
        return alternative

    return search
