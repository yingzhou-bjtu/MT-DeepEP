"""Real CPU collectives for cross-publish metadata, without device kernels."""
from datetime import timedelta
import json
from pathlib import Path
import sys
import time
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _roundtrip_hot_weights(value):
    """Two logical nodes on loopback, real P2P payloads and readiness gather."""
    from probeep_runtime.prefill_metadata import CrossReadinessMetadata
    from probeep_runtime.replica_cache import ReplicaCache

    value.topk, value.slots, value.tokens = 2, 4, 9
    value.cache = ReplicaCache(4, 2, 2)
    req = [[-1, -1], [0, 1], [0, 1], [-1, -1]]
    update = value.cache.prepare(req, 0)
    value._cross_publish_weight_version = 0
    value._normal_cross_server_active = True
    value._normal_cross_admitted = None
    q = torch.tensor([[2, 5], [7, 13]], dtype=torch.uint8) + value.rank * 10
    scale = torch.tensor([[.25], [.5]]) + value.rank
    replica_q, replica_scale = torch.zeros_like(q), torch.zeros_like(scale)
    value.home_fp8_weights = ((q, scale), )
    value.replica_fp8_weights = ((replica_q, replica_scale), )
    value.fp8_transfer_banks = value.fp8_transfer_storage = value.fp8_weights = None
    value.cross_readiness_metadata = CrossReadinessMetadata(4, 8, 2, 2, "cpu", value.rank)
    value.selected = torch.tensor([[0, 1], [1, 0], [0, 1]] * 3)
    value.routed = torch.empty_like(value.selected)
    value.normal_route_ns = dict(owner=0, slots=0)
    value._cross_global_ready_experts = {}
    assert value._publish_cross_server_pairs(update.transfers) > 0
    value.cache.commit(update)
    assert not value._route_resident_cross_layout(value.selected, committed_update=update)
    assert torch.equal(value.normal_route_ids(), value.selected)
    hist = torch.bincount(value.selected.flatten(), minlength=8).int()
    counts = torch.empty(4, 8, dtype=torch.int32)
    value._cross_global_ready_experts = value.cross_readiness_metadata.collect(hist,
                                                                               counts,
                                                                               value.metadata,
                                                                               runtime=value,
                                                                               source_rows=value.tokens)
    assert value._route_resident_cross_layout(value.selected)
    physical = value.normal_route_ids()
    assert set((physical // value.slots).unique().tolist()) == {0, 1, 2}
    # Every source contributes different inputs. Consumers read the actual
    # received banks; no source rank can manufacture a remote contribution.
    for source in range(4):
        routes = physical.clone()
        dist.broadcast(routes, src=source)
        dest, slot = routes // 4, routes % 4
        x = torch.arange(value.tokens * 2).reshape(value.tokens, 2) + 1 + source
        weights = torch.cat((q.float() * scale, replica_q.float() * replica_scale))
        gates = torch.tensor([.75, .25])
        partial = ((weights[slot] * x[:, None, :]).sum(-1) * gates * (dest == value.rank)).sum(-1)
        dist.all_reduce(partial)
        expected = torch.tensor([[.5, 1.25], [3.5, 6.5]])[value.selected]
        torch.testing.assert_close(partial, ((expected * x[:, None, :]).sum(-1) * gates).sum(-1), atol=0, rtol=0)
    assert value._publish_cross_server_pairs(update.transfers) == 0


def _publish_union_worker(rank, world, rendezvous, result_dir):
    progress = Path(result_dir, f"rank{rank}.progress")
    progress.write_text("worker_start")
    # Import the production control plane in a fresh CPU child. MATE's GPU
    # kernels are never called by this metadata probe.
    mate = types.ModuleType("mate")
    mate.deep_gemm = types.ModuleType("mate.deep_gemm")
    sys.modules.setdefault("mate", mate)
    from probeep_runtime.musa_experts import MusaExpertRuntime
    from probeep_runtime.replica_cache import ReplicaCache

    torch.set_num_threads(1)
    progress.write_text("gloo_init")
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=8))
    try:
        value = MusaExpertRuntime.__new__(MusaExpertRuntime)
        value.world, value.rank, value.home, value.slots = world, rank, 2, 3
        value.device, value.metadata = torch.device("cpu"), dist.group.WORLD
        cache = ReplicaCache(world, 2, 1)
        forward, reverse = (world - 1, 2, 0), (0, 2, (world - 1) * 2)
        plans = ((), (forward, ), (forward, ), (forward, reverse))
        results = []
        for epoch, expected in enumerate(plans):
            progress.write_text(f"gather:{epoch}")
            local = ((), (forward, ) if rank == 0 else (), (forward, ), (forward, ) if rank == 0 else ((reverse, ) if rank == world - 1 else
                                                                                                       ()))
            value._cross_publish_local_transfers = local[epoch]
            result = value._global_cross_transfers()
            assert result == expected
            requested = [[-1] for _ in range(world)]
            for destination, _slot, expert in result:
                requested[destination][0] = expert
            update = cache.prepare(requested, 0)
            owner_only, rewrites = cache.resolve_ready_routes(update, requested, max(1, world // 2), lambda _d, _s: False)
            assert rewrites == len(expected)
            ready, rewrites = cache.resolve_ready_routes(update, requested, max(1, world // 2), lambda _d, _s: True)
            assert ready is update and rewrites == 0
            for destination, _slot, expert in result:
                index = destination * 3 + 2
                assert owner_only.route_map[index] == (expert // 2) * 3 + expert % 2
                target, physical = divmod(ready.route_map[index], 3)
                assert target == destination and ready.residents[target][physical - 2] == expert
            cache.commit(update)
            assert not cache.prepare(requested, 0).transfers
            fallback, _ = cache.resolve_ready_routes(cache.prepare(requested, 0), requested, max(1, world // 2), lambda _d, _s: False)
            cache.commit(fallback)
            retry = cache.prepare(requested, 0)
            assert not retry.transfers and retry.route_map == ready.route_map
            results.append(dict(transfers=result, owner_routes=owner_only.route_map, ready_routes=ready.route_map))
        if world == 4:
            progress.write_text("quantized_weight_roundtrip")
            _roundtrip_hot_weights(value)
        Path(result_dir, f"rank{rank}.json").write_text(json.dumps(results))
        progress.write_text("destroy_group")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_real_gloo_publish_union_covers_empty_and_asymmetric_admissions(tmp_path, monkeypatch, world):
    if not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable in this Torch build")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "2")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_DIRECT_P2P", "1")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "0")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", "2")
    context = mp.start_processes(_publish_union_worker,
                                 args=(world, (tmp_path / "rendezvous").as_uri(), str(tmp_path)),
                                 nprocs=world,
                                 start_method="spawn",
                                 join=False)
    try:
        deadline = time.monotonic() + 20
        while not context.join(timeout=.1):
            if time.monotonic() >= deadline:
                stages = {path.name: path.read_text() for path in tmp_path.glob("*.progress")}
                pytest.fail(f"Gloo publish union stalled: {stages}")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
    records = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(world)]
    assert all(record == records[0] for record in records)
    assert len(records[0]) == 4
