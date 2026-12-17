from collections import namedtuple
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .replica_cache import ReplicaCache
from .resident_split import Move, ResidentSplit, Split, movable_counts, receiver_counts, route_table
from .sglang_prefill import _NormalRootForward


def idle_batch():
    return SimpleNamespace(original_global_num_tokens_cpu=[0, 15],
                           global_num_tokens_cpu=[16, 16],
                           forward_mode=SimpleNamespace(is_extend=lambda: True),
                           num_token_non_padded_cpu=15,
                           dp_padding_mode=SimpleNamespace(is_max_len=lambda: True),
                           _original_forward_mode=SimpleNamespace(is_idle=lambda: True),
                           _original_batch_size=0)


def topk_batch():
    topk = namedtuple("TopK", "topk_ids topk_weights router_logits")
    return topk(torch.arange(32, dtype=torch.int32).view(4, 8), torch.ones(4, 8), None)


def test_only_fabricated_origin_is_masked_and_only_for_current_root():
    batch = idle_batch()
    topk = topk_batch()
    for rank in range(8):
        root = _NormalRootForward(batch)
        assert root.resident_rows(topk, rank, (rank // 4, rank % 4, 4)) == [0, 15]
        if rank < 4:
            assert root.idle_topk.topk_ids.shape == topk.topk_ids.shape
            assert root.idle_topk.topk_ids.dtype == topk.topk_ids.dtype
            assert (root.idle_topk.topk_ids == -1).all() and not root.idle_topk.topk_weights.any()
        else:
            assert root.idle_topk is None
    batch.original_global_num_tokens_cpu = [15, 15]
    root = _NormalRootForward(batch)
    assert root.resident_rows(topk, 0, (0, 0, 4)) == [15, 15] and root.idle_topk is None
    assert torch.equal(topk.topk_ids, topk_batch().topk_ids) and topk.topk_weights.all()


@pytest.mark.parametrize("change", [
    dict(_original_batch_size=1),
    dict(_original_forward_mode=None),
    dict(_original_forward_mode=SimpleNamespace(is_idle=lambda: False)),
    dict(spec_info=object()),
    dict(global_num_tokens_cpu=[0, 16]),
    dict(original_global_num_tokens_cpu=None),
    dict(original_global_num_tokens_cpu=[0, 0]),
    dict(original_global_num_tokens_cpu=[0, 17]),
    dict(dp_padding_mode=SimpleNamespace(is_max_len=lambda: False)),
])
def test_uncertain_idle_origin_keeps_original_topk(change):
    batch = idle_batch()
    vars(batch).update(change)
    root = _NormalRootForward(batch)
    assert root.resident_rows(topk_batch(), 0, (0, 0, 4)) is None and root.idle_topk is None


@pytest.mark.parametrize("count", [1, 4, 5, 7, 8, 12, 13, 15, 16])
def test_contiguous_tp_masks_only_padding(count):
    batch = idle_batch()
    batch.original_global_num_tokens_cpu = [16, count]
    batch.num_token_non_padded_cpu = count
    for rank in range(4, 8):
        root = _NormalRootForward(batch)
        assert root.resident_rows(topk_batch(), rank, (1, rank % 4, 4)) == [16, count]
        for _ in range(2):
            topk = root.resident_topk(topk_batch())
            valid = max(0, min(4, count - (rank - 4) * 4))
            assert torch.equal(topk.topk_ids[:valid], topk_batch().topk_ids[:valid])
            assert (topk.topk_ids[valid:] == -1).all()
            assert topk.topk_weights[:valid].all()


@pytest.mark.parametrize("layout", [None, (1, 1, 4), (0, 0, 2)])
def test_unverified_tp_layout_is_untouched(layout):
    root = _NormalRootForward(idle_batch())
    assert root.resident_rows(topk_batch(), 0, layout) is None
    assert torch.equal(root.resident_topk(topk_batch()).topk_ids, topk_batch().topk_ids)


def test_real_row_vote_uses_unpadded_work_only_on_agreement(monkeypatch):
    owner = policy()
    group = SimpleNamespace(disagree=False)

    def vote(header, group):
        if group.disagree:
            header[11] -= 1
        return SimpleNamespace(wait=lambda: True)

    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", vote)
    owner.begin((1, ), group, 1, 1, 2048, dp_rows=[7200, 0])
    assert not owner.sample and owner.bucket is None
    group.disagree = True
    owner.begin((1, ), group, 2, 2, 2048, dp_rows=[7200, 0])
    assert owner.sample and owner.bucket == 11


@pytest.mark.parametrize("other", [[16, 13], [15, 16], None])
def test_same_rounded_work_cannot_authorize_a_tail_mask(monkeypatch, other):
    peer = policy()
    group = object()
    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", lambda header, group: SimpleNamespace(wait=lambda: True))
    peer.begin((1, ), group, 1, 1, 4, dp_rows=other)
    owner = policy()

    def vote(header, group):
        if header is owner.header:
            torch.minimum(header, peer.header, out=header)
        return SimpleNamespace(wait=lambda: True)

    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", vote)
    owner.begin((1, ), group, 1, 1, 4, dp_rows=[16, 15])
    assert not owner.work_agreed and owner.work == 4


def test_completed_and_unsampled_peers_do_not_gather(monkeypatch):
    owner = policy()
    group = object()
    owner.group, owner.registry = group, 2
    owner.sample = owner.complete = True

    def vote(header, group):
        header[8] = 1
        return SimpleNamespace(wait=lambda: True)

    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", vote)
    owner.begin((1, ), group, 1, 1, 2048)
    assert not owner.sample and not owner.active


@pytest.mark.parametrize("legacy", [False, True])
def test_different_policies_rejected_before_sampling(monkeypatch, legacy):
    owner = policy()
    other = policy(horizon=owner.horizon if legacy else 8)
    if legacy:
        price = np.float64(0.00001).view(np.int64)
        other.settings[8:10] = torch.tensor([price, ~price])

    def vote(header, group):
        torch.minimum(header, other.settings, out=header)
        return SimpleNamespace(wait=lambda: True)

    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", vote)
    with pytest.raises(RuntimeError, match="policy differs"):
        owner.begin((1, ), object(), 1, 1, 2048)


def policy(replicas=16, horizon=4):
    return ResidentSplit(dict(ms_per_route=0.001,
                              transfer_ms=1,
                              route_ms=0.00001,
                              min_gain_ms=0.5,
                              balanced_execution=dict(crossover_tokens=1024)),
                         horizon,
                         256,
                         replicas=replicas)


def demand():
    rows = np.full((8, 48), 0, dtype=np.int64)
    rows[:, :32] = 768
    rows[3, 4] = 24064
    rows[5, :32] = 512
    return rows


def sample():
    ids = np.full((128, 8), -1, dtype=np.int32)
    ids[:, 0] = 100
    ids[::2, 1] = 160
    return ids


def test_prefix_counts_require_complete_owner_and_free_destination():
    ids = np.array([[1, 2, 64], [2, 32, -1], [1, 3, -1], [1, -1, -1]])
    counts, deliveries = movable_counts(ids, 0, 1, np.array([1, 2, 3]))
    np.testing.assert_array_equal(counts, [[1, 0, 0], [2, 1, 0], [3, 1, 1]])
    np.testing.assert_array_equal(deliveries, [1, 2, 3])
    np.testing.assert_array_equal(receiver_counts(ids), [4, 1, 1, 0, 0, 0, 0, 0])


def test_receiver_counts_match_guarded_token_sets():
    rng = np.random.default_rng(17)
    ids = rng.integers(0, 256, size=(128, 8), dtype=np.int32)
    ids[::7] = -1
    ids[1::9, 0] = -1
    order = rng.permutation(32)[:16] + 224
    receivers = receiver_counts(ids)
    lanes, deliveries = movable_counts(ids, 7, 0, order)
    for n in range(1, len(order) + 1):
        selected = set(order[:n])
        counts = np.zeros(8, dtype=np.int64)
        moved = np.zeros(256, dtype=np.int64)
        for token in ids:
            ranks = {int(idx) // 32 for idx in token if idx >= 0}
            source = token[token >= 224]
            if 0 not in ranks and 7 in ranks and selected.issuperset(source):
                ranks.remove(7)
                ranks.add(0)
                np.add.at(moved, source, 1)
            for rank in ranks:
                counts[rank] += 1
        expected = receivers.copy()
        expected[0] += deliveries[n - 1]
        expected[7] -= deliveries[n - 1]
        np.testing.assert_array_equal(expected, counts)
        np.testing.assert_array_equal(lanes[n - 1], moved[order])


def test_receiver_peak_rechecked_before_reusing_map():
    owner = policy()
    rows = demand()
    ids = sample()
    ids[::2, 0] = -1
    # Disjoint token sets give both ranks half the tokens. Moving the hot
    # expert would double the receiver peak despite a lower GEMM peak.
    for _ in range(2):
        assert owner.update(12, 1, rows, None, ids) is None
    split = Split((Move(5, (100, )), ))
    rows[3, 4] -= 6144
    rows[5, 32] = 6144
    assert owner.update(12, 1, rows, split, sample()) == split
    assert owner.update(12, 1, rows, split, ids) is None
    assert owner.update(12, 1, rows, split, None) is None


def test_only_split_experts_can_save_a_padding_tile_on_rejoin():
    owner = policy()
    split = Split((Move(5, (100, 101)), ))
    ids = sample()
    ids[:, 1] = 101
    rows = demand()
    rows[3, 4:6] = 0
    rows[3, 0] += 4096
    rows[5, [33, 38]] = [256, 512]
    assert owner.update(12, 1, rows, split, ids) == split
    rows[3, 4:6] = 256
    assert owner.update(12, 1, rows, split, ids) is None


def test_exact_resident_hit_has_no_transfer_price_but_still_needs_relief():
    owner = policy()
    owner.copy_ms = 100
    graph = Split((Move(5, (100, )), ))
    assert owner.update(12, 1, demand(), None, sample()) is None
    assert not owner.history
    owner.filled[1] = graph
    assert owner.update(12, 1, demand(), None, sample()) == graph
    assert owner.update(12, 1, demand()[::-1], None, sample()) is None
    ids = sample()
    ids[::2, 0] = -1
    assert owner.update(12, 1, demand(), None, ids) is None


def test_tied_slowest_ranks_must_be_priced_together():
    owner = policy()
    rows = demand()
    rows[0] = rows[3]
    rows[6] = rows[5]
    ids = sample()
    ids[:, 2] = 4
    ids[::2, 3] = 192
    assert owner.update(12, 1, rows, None, ids) is None
    plan = owner.update(12, 1, rows, None, ids)
    assert len(plan.moves) == 2
    assert {m.experts for m in plan.moves} == {(4, ), (100, )}
    assert {m.destination for m in plan.moves} == {5, 6}
    cache = ReplicaCache(8, 32, 16)
    cache.commit(cache.prepare(plan.request(), 0))
    table = route_table(cache, plan, 1)
    for move in plan.moves:
        expert, = move.experts
        assert table[expert] == move.destination * 48 + 32
        rows[expert // 32, expert % 32] -= 6144
        rows[move.destination, 32] = 6144
    assert owner.update(12, 1, rows, plan, ids) == plan
    rows[0, 4] += 6144
    rows[table[4] // 48, 32] = 0
    assert owner.update(12, 1, rows, plan, ids) is None


def test_guard_veto_even_when_marginals_are_hot():
    owner = policy()
    ids = sample()
    ids[:, 1] = 160
    for _ in range(3):
        assert owner.update(12, 1, demand(), None, ids) is None


def test_shared_banks_have_one_owner_and_bounded_writes():
    owner = policy()
    owner.bucket = 12
    first = Split((Move(5, tuple(range(16))), Move(6, tuple(range(32, 48)))))
    second = Split((Move(7, (1, )), ))
    owner.plans = {11: {1: second, 2: second}, 12: {}}
    owner.pending = {11: {}, 12: {1: first, 2: second}}
    owner._activate()
    assert owner.plans == {11: {2: second}, 12: {1: first}}
    assert owner.pending[12] == {2: second}
    owner._activate()
    assert owner.plans == {11: {}, 12: {1: first, 2: second}}
    assert not owner.pending[12]


def test_no_chains_or_duplicate_destinations():
    with pytest.raises(ValueError):
        Split((Move(1, (0, )), Move(2, (32, ))))
    with pytest.raises(ValueError):
        Split((Move(2, (0, )), Move(2, (32, ))))
    with pytest.raises(ValueError):
        Split((Move(2, (0, 32)), ))


def test_blocked_layer_keeps_priority_without_stalling_free_endpoints():
    owner = policy()
    owner.bucket = 12
    full = Split((Move(5, tuple(range(16))), ))
    blocked = Split((Move(6, (0, )), Move(3, (32, ))))
    independent = Split((Move(7, (64, )), ))
    owner.plans = {12: {}}
    owner.pending = {12: {1: full, 2: blocked, 3: independent, 4: independent, 5: independent, 6: independent}}
    owner._activate()
    assert list(owner.plans[12]) == [1, 3, 4, 5]
    assert list(owner.pending[12]) == [2, 6]
    owner._activate()
    assert list(owner.plans[12]) == [1, 3, 4, 5, 2, 6]
    assert not owner.pending[12]


def test_confirmation_reprices_actual_cooccurrences():
    owner = policy()
    assert owner.update(12, 1, demand(), None, sample()) is None
    ids = sample()
    ids[:, 1] = 160
    assert owner.update(12, 1, demand(), None, ids) is None
    assert not owner.history


def test_prefetch_only_idle_banks_and_require_global_completion():
    owner = policy()
    owner.writer = object()
    owner.bucket = 12
    split = Split((Move(5, (100, )), ))
    owner.history = {(12, i): split for i in (1, 2, 3)}
    owner.filled[1] = split
    owner.plans = {11: {1: split}, 12: {}}
    owner.pending = {11: {}, 12: {}}
    owner._activate()
    assert owner.staging == {2: split}
    future = Future()
    owner.running[2] = future
    owner.pending[12] = {2: split}
    assert owner._progress() == 0
    runtime = object()
    future.set_result((runtime, split, 1))
    assert owner._progress() == 1
    owner._collect(0)
    owner._activate()
    assert not owner.plans[12] and not owner.staging and not owner.published
    owner._collect(1)
    owner._activate()
    assert owner.published[runtime] == (split, 1)
    assert owner.plans == {11: {1: split}, 12: {2: split}}


def test_wrong_prediction_never_changes_routes():
    owner = policy()
    owner.writer = object()
    owner.bucket = 12
    assert owner.update(12, 1, demand(), None, sample()) is None
    owner._activate()
    future = Future()
    future.set_result((object(), owner.staging[1], 1))
    owner.running[1] = future
    owner._collect(1)
    assert owner.update(12, 1, demand()[::-1], None, sample()) is None
    owner._activate()
    assert not owner.plans and not owner.staging and not owner.active


def test_failed_fill_is_terminal_before_publication():
    owner = policy()
    future = Future()
    owner.running[4] = future
    with pytest.raises(RuntimeError, match="peer"):
        owner._collect(-1)
    future.set_exception(ValueError("bad copy"))
    with pytest.raises(ValueError, match="bad copy"):
        owner._collect(owner._progress())
    assert not owner.published and not owner.filled


@pytest.mark.parametrize("world,ranks", [(16, list(range(8))), (8, list(reversed(range(8))))])
def test_private_writer_rejects_subgroups_and_reordered_peers(monkeypatch, world, ranks):
    owner = policy()
    owner.writer = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: ranks)
    with pytest.raises(RuntimeError, match="ordered eight-rank world"):
        owner.begin((1, ), object(), 1, 1, 2048)


def test_learning_never_blocks_or_reuses_an_inflight_sample(monkeypatch):
    owner = policy()
    group, private = object(), object()
    submitted = []
    job = Future()
    owner.writer = SimpleNamespace(submit=lambda fn, *args: submitted.append((fn, args)) or job)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: list(range(8)))
    monkeypatch.setattr(torch.distributed, "new_group", lambda backend: private)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 1)
    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", lambda fields, group: SimpleNamespace(wait=lambda: True))

    def gather(out, local, group):
        assert group is private
        if out is owner.votes:
            out.zero_()
            out.view(8, 63, 48)[:, 1].copy_(torch.from_numpy(demand()))
        else:
            out.copy_(local.expand_as(out))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    owner.begin((1, ), group, 1, 1, 2048)
    owner.capture(1, torch.from_numpy(sample()))
    owner.observe(1, [768] * 32)
    owner.finish()
    owner.begin((1, ), group, 2, 2, 256)
    assert len(submitted) == 1 and not owner.sample and not owner.active
    owner.begin((1, ), group, 3, 3, 2048)
    assert not owner.sample and not owner.active and owner.rows[1, 0] == 768
    fn, args = submitted[0]
    job.set_result(fn(*args))
    owner._collect(0)
    assert not owner.history and not owner.plans
    owner.begin((1, ), group, 4, 4, 2048)
    assert owner.sample and not owner.active
    assert owner.staging == {1: owner.history[11, 1]}


def test_unstable_confirmation_preserves_other_layers_and_stops(monkeypatch):
    owner = policy(horizon=8)
    graph = Split((Move(5, (100, )), ))
    changed = demand()
    changed[3, 4:6] = [0, 4096]
    ids = sample()
    ids[:, 0] = 101
    assert owner._proposal(changed, ids, None) == Split((Move(5, (101, )), ))

    def gather(out, local, group):
        if out is owner.votes:
            out.fill_(-1)
            out.view(8, 63, 48)[:, 2].copy_(torch.from_numpy(changed))
        else:
            out.copy_(local.expand_as(out))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", lambda fields, group: SimpleNamespace(wait=lambda: True))
    group = object()
    owner.begin((1, 2, 3), group, 0, 0, 256)
    owner.filled[1] = graph
    owner._accept((11, {1: graph}, {}, {(11, 2): graph}))
    owner.begin((1, 2, 3), group, 1, 1, 2048)
    assert owner.sample_layers == {2} and owner.active == {1: graph}
    owner.capture(2, torch.from_numpy(ids))
    owner.finish()
    for epoch in range(2, 9):
        owner.begin((1, 2, 3), group, epoch, epoch, 2048)
        assert not owner.sample and not owner.sample_layers and not owner.history
        assert owner.active == {1: graph}
    owner.begin((1, 2, 3), group, 9, 9, 2048)
    assert owner.sample_layers == {1, 2, 3}


def test_inflight_prediction_cannot_survive_disagreement(monkeypatch):
    owner = policy()
    owner.learning = Future()
    group = object()
    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", lambda fields, group: SimpleNamespace(wait=lambda: True))
    owner.begin((1, ), group, 1, 1, 2048)
    split = Split((Move(5, (100, )), ))
    owner.learning.set_result((11, {1: split}, {}, {(11, 1): split}))
    owner.begin((1, ), group, 2, 2, 2048)
    assert not owner.plans and not owner.active and not owner.history and owner.sample
    owner.learning = Future()
    owner.learning.set_exception(ValueError("gather failed"))
    with pytest.raises(ValueError, match="gather failed"):
        owner._collect(owner._progress())


def test_cross_bucket_hit_reuses_exact_graph_without_new_writer():
    owner = policy()
    owner.writer = object()
    owner.bucket = 12
    graph = owner._proposal(demand(), sample(), None)
    assert graph is not None
    owner.filled[1] = graph
    assert owner.update(12, 1, demand(), None, sample()) == graph
    owner.plans = {11: {1: graph}, 12: {}}
    owner.pending = {11: {}, 12: {1: graph}}
    owner._activate()
    assert owner.plans[11] == owner.plans[12] == {1: graph}
    assert not owner.staging


def test_replacement_excludes_every_bucket_until_global_readiness():
    owner = policy()
    owner.writer = object()
    old = Split((Move(5, (100, )), ))
    new = Split((Move(6, (100, )), ))
    owner.filled[1] = old
    owner.plans = {11: {1: old}, 12: {}}
    owner.pending = {11: {}, 12: {1: new}}
    owner.bucket = 12
    owner._activate()
    assert owner.staging == {1: new}
    assert owner.plans == {11: {}, 12: {}}
    future = Future()
    owner.running[1] = future
    owner.bucket = 11
    owner._activate()
    assert not owner.staging and not owner.plans[11]
    future.set_result((object(), new, 2))
    owner._collect(1)
    owner.bucket = 12
    owner._activate()
    assert owner.plans == {11: {}, 12: {1: new}}
    assert not owner.pending[12] and not owner.staging


def test_persistent_demand_and_effective_feedback():
    owner = policy()
    rows = demand()
    assert owner.update(12, 99, rows, None, sample()) is None
    assert owner.update(9, 99, rows, None, sample()) is None
    split = owner.update(12, 99, rows, None, sample())
    assert split == Split((Move(5, (100, )), ))
    rows[3, 4] -= 6144
    rows[5, 32] = 6144
    assert owner.update(12, 99, rows, split, sample()) == split
    assert owner.update(12, 99, demand(), split, sample()) is None
    assert owner.update(12, 99, demand(), None, sample()) is None
    assert owner.update(12, 99, np.zeros_like(rows), None, sample()) is None


def test_no_cold_admission_on_flat_or_transient_load():
    owner = policy()
    for rows in (demand(), demand()[::-1], np.zeros_like(demand()), np.ones_like(demand()) * 256):
        assert owner.update(12, 1, rows, None, sample()) is None
    owner = policy()
    owner.horizon = 1
    owner.copy_ms = 100
    for _ in range(3):
        assert owner.update(12, 1, demand(), None, sample()) is None


def test_committed_slots_only():
    cache = ReplicaCache(8, 32, 16)
    split = Split((Move(5, (100, 103)), ))
    update = cache.prepare(split.request(), 0)
    with pytest.raises(RuntimeError):
        route_table(cache, split, update.generation + 1)
    cache.commit(update)
    table = route_table(cache, split, cache.generation)
    assert table[100] == 5 * 48 + 32 and table[103] == 5 * 48 + 33
    assert all(table[i] == i // 32 * 48 + i % 32 for i in range(256) if i not in split.moves[0].experts)
    with pytest.raises(RuntimeError):
        route_table(cache, Split((Move(5, (99, )), )), cache.generation)
    with pytest.raises(RuntimeError):
        route_table(cache, split, cache.generation - 1)


@pytest.mark.parametrize("replicas", [6, 8, 12, 16])
def test_physical_bank_width(replicas):
    owner = policy(replicas)
    width = 32 + replicas
    cache = ReplicaCache(8, 32, replicas)
    split = Split((Move(7, tuple(range(replicas))), ))
    cache.commit(cache.prepare(split.request(replicas), 0))
    table = route_table(cache, split, cache.generation)
    assert table[:replicas] == list(range(8 * width - replicas, 8 * width))
    assert table[255] == 7 * width + 31
    owner.active[1] = split
    owner.sample = True
    owner.observe(1, list(range(width)))
    assert owner.rows[1].tolist() == list(range(width))
    rows = demand()[:, :width]
    assert owner.update(12, 1, rows, None, sample()) is None
    assert owner.update(12, 1, rows, None, sample()) == Split((Move(5, (100, )), ))


def test_compact_fanout_requires_confirmation_and_disjoint_token_groups():
    owner = policy(6, horizon=64)
    rows = np.zeros((8, 38), dtype=np.int64)
    rows[:, :32] = 256
    rows[0, :12] = 1792
    ids = np.full((120, 8), -1, dtype=np.int32)
    ids[:, 0] = np.arange(120) % 12
    assert owner.update(12, 1, rows, None, ids) is None
    split = owner.update(12, 1, rows, None, ids)
    assert split == Split((Move(1, (0, 1, 2, 3, 4)), Move(2, (5, ))))
    cache = ReplicaCache(8, 32, 6)
    cache.commit(cache.prepare([[-1] * 6 for _ in range(8)], 0))
    update = cache.prepare(split.request(6), 0)
    with pytest.raises(RuntimeError, match="uncommitted"):
        route_table(cache, split, cache.generation)
    cache.commit(update)
    assert route_table(cache, split, cache.generation)[:6] == [70, 71, 72, 73, 74, 108]
    owner.filled[1] = split
    owner.copy_ms = 1000
    assert owner.update(12, 1, rows, None, ids) == split
    # Both destinations would split the same owner's BF16 partial.
    ids[:, :2] = [0, 5]
    for move in split.moves:
        lanes, deliveries = movable_counts(ids, 0, move.destination, np.array(move.experts))
        assert not lanes.any() and not deliveries.any()
    assert owner.update(12, 1, rows, None, ids) is None


def test_fanout_debits_the_shared_source_once_per_expert():
    owner = policy(6)
    owner.bucket = 12
    first = Split((Move(1, tuple(range(6))), Move(2, tuple(range(6, 12)))))
    second = Split((Move(3, (12, 13, 14)), Move(4, (15, 16, 17))))
    owner.plans = {12: {}}
    owner.pending = {12: {1: first, 2: second}}
    owner._activate()
    assert owner.plans[12] == {1: first} and owner.pending[12] == {2: second}
    owner._activate()
    assert owner.plans[12] == {1: first, 2: second}
    with pytest.raises(ValueError, match="distinct experts"):
        Split((Move(1, (0, )), Move(2, (0, ))))
    with pytest.raises(ValueError, match="fanout"):
        Split((*first.moves, Move(3, (12, ))))
    with pytest.raises(ValueError, match="budget"):
        Split((Move(1, tuple(range(16))), Move(2, (16, ))))


def test_narrow_bank_rejects_overflow_and_rank_disagreement(monkeypatch):
    with pytest.raises(ValueError):
        Split((Move(7, tuple(range(9))), )).request(8)
    with pytest.raises(ValueError):
        policy(17)
    owner = policy(8)

    def vote(header, group):
        if header is owner.header:
            header[-1] = -16
        return SimpleNamespace(wait=lambda: True)

    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", vote)
    with pytest.raises(RuntimeError, match="width"):
        owner.begin((1, ), object(), 1, 1, 2048)


def test_direct_map_reuses_scratch_and_guards_current_groups(monkeypatch):
    owner = policy()
    split = Split((Move(5, (100, 103)), ))
    cache = ReplicaCache(8, 32, 16)
    cache.commit(cache.prepare(split.request(), 0))
    owner.active[1] = split
    stream = object()
    monkeypatch.setattr(torch, "musa", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    calls = []

    class Runtime:
        diagnostic_layer = 1
        home, slots, world, normal_group_ranks_per_server = 32, 48, 8, 8
        device = "cpu"
        _normal_host_writer_failed = False
        gpu_replica_cache = object()
        tokens = 0

        def resize_tokens(self, tokens):
            calls.append(tokens)
            self.tokens = tokens
            self.routed = torch.empty((tokens, 8), dtype=torch.int64)
            self.normal_routes = torch.empty_like(self.routed)
            self.normal_route_invalid = torch.empty(1, dtype=torch.int32)

        def resolve_normal_routes(self, selected, routed, table, output, scratch):
            assert selected is routed and selected.dtype == torch.int64 and selected.is_contiguous()
            assert scratch is self.normal_route_invalid and output is self.routed
            assert selected is self.normal_routes or selected is ids
            output.copy_(table[selected.clamp_min(0)].masked_fill(selected < 0, -1))

        def guard_normal_route_groups(self, selected, routed, *geometry):
            assert geometry == (32, 48, 8, 8)
            assert torch.equal(selected, ids)
            assert routed[0, :3].tolist() == [272, 273, -1]
            routed[0, :2] = torch.tensor([148, 151])

        def __call__(self, source, routed, weights):
            assert routed[0, :3].tolist() == [148, 151, -1]
            return routed.clone()

    runtime = Runtime()
    runtime.cache, runtime.stream = cache, stream
    runtime.normal_executor = runtime.planner_extension = runtime
    runtime.impl = SimpleNamespace()
    runtime.resident_route_map = torch.tensor(route_table(cache, split, cache.generation))
    owner.published[runtime] = split, cache.generation
    for n, dtype, stride in ((4, torch.int32, 1), (4, torch.int64, 2), (2, torch.int64, 1)):
        ids = torch.full((n, 8 * stride), -1, dtype=dtype)[:, ::stride]
        ids[0, :2] = torch.tensor([100, 103])
        ids[-1, 0] = n
        before = ids.clone()
        assert owner.execute(runtime, None, ids, None)[-1, 0] == n
        assert torch.equal(ids, before) and runtime.impl._probeep_resident_observer is None
    assert calls == [4, 2]
    with pytest.raises(ValueError, match="Top8"):
        owner.execute(runtime, None, ids[:, :1], None)
    owner.published[runtime] = split, cache.generation - 1
    with pytest.raises(RuntimeError, match="committed"):
        owner.execute(runtime, None, ids, None)


def test_rank_disagreement_and_partial_observations(monkeypatch):
    owner = policy()

    def gather(output, local, group):
        output.copy_(local.repeat(8, 1))

    def vote(header, group):
        if group.veto:
            header[0] -= 1
        return SimpleNamespace(wait=lambda: True)

    monkeypatch.setattr(torch.distributed, 'all_gather_into_tensor', gather)
    monkeypatch.setattr("probeep_runtime.resident_split.host_min.submit", vote)
    group = SimpleNamespace(veto=False)
    owner.begin((1, 2), group, 1, 1, 2048)
    owner.observe(1, [0] * 32)
    owner.observe(2, [-1] * 32)
    group.veto = True
    owner.begin((1, 2), group, 2, 2, 2048)
    assert not owner.active
    assert not owner.history
