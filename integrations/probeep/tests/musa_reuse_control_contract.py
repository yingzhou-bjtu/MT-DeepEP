"""Real two-process Gloo contract for the production host-only reuse decision.

Runs no GPU, model, weight transfer, or FFN kernel. The actual forward method is
AST-loaded; only data-plane callbacks are stubs so collective agreement is tested.
"""

import argparse
import ast
from datetime import timedelta
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if any(flag in sys.argv
       for flag in ("--metadata-bench-env", "--consumer-event-env", "--publish-work-env", "--publish-bank-env", "--publish-drain-env",
                    "--native-ffn-env", "--native-certificate-env", "--native-migration-pipeline-env", "--scheduler-bootstrap-env")):
    import torchada  # noqa: F401

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def retirement_contract(source, control, rank):
    from types import SimpleNamespace

    names = {"normal_retirement_required", "retire_normal_data_planes_at_batch_boundary"}
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    events = []
    fake_torch = SimpleNamespace(
        tensor=torch.tensor,
        int32=torch.int32,
        musa=SimpleNamespace(synchronize=lambda: events.append("sync"), empty_cache=lambda: events.append("empty")),
    )
    namespace = {"torch": fake_torch, "dist": dist}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "real-retirement-helper", "exec"),
        namespace,
    )
    original_reduce, original_barrier = dist.all_reduce, dist.barrier

    def reduce(value, *, op, group):
        assert value.device.type == "cpu" and op == dist.ReduceOp.MAX and group is control
        events.append("vote")
        original_reduce(value, op=op, group=group)

    def barrier(*, group):
        assert group is control
        events.append("barrier")
        original_barrier(group=group)

    def empty():
        return SimpleNamespace(
            weight_ipc=None,
            gpu_replica_cache=None,
            normal_prefetch_cache=None,
            data_graph=None,
            weight_stream=None,
            normal_weight_stream=None,
            normal_weight_pending_update=None,
            normal_weight_pending_requests=[],
            ffn_mode="fp8",
            normal_async_weight_transfer_enabled=False,
            normal_prepare_input_overlap=False,
            retire_normal_data_plane=lambda: False,
        )

    local = empty()
    if rank == 1:
        local.weight_ipc = object()

    def retire_local():
        if local.weight_ipc is None:
            return False
        events.append("retire")
        local.weight_ipc = None
        return True

    local.retire_normal_data_plane = retire_local
    cache_only = empty()
    if rank == 0:
        cache_only.gpu_replica_cache = object()
    graph = empty()
    if rank == 1:
        graph.data_graph = object()
    idle_cross = empty()
    idle_cross.normal_async_weight_transfer_enabled = True
    idle_cross.normal_cross_server_enabled = True
    idle_cross._normal_cross_server_active = True
    configured_cross = empty()
    configured_cross.normal_async_weight_transfer_enabled = True
    configured_cross.normal_cross_server_enabled = True
    configured_cross._normal_cross_server_active = False
    pending_cross = empty()
    pending_cross.normal_async_weight_transfer_enabled = True
    pending_cross.normal_cross_server_enabled = True
    pending_cross._normal_cross_server_active = True
    if rank == 1:
        pending_cross._cross_pending_batches = [object()]
    cases = [
        ("both_empty", {}, False),
        ("peer_only_ipc", {
            0: local
        }, True),
        ("released_empty", {
            0: local
        }, False),
        ("peer_cache_only", {
            0: cache_only
        }, True),
        ("peer_graph", {
            0: graph
        }, True),
        ("idle_cross_unused_local_async", {
            0: idle_cross
        }, False),
        ("configured_cross_unused_local_async", {
            0: configured_cross
        }, False),
        ("peer_pending_cross", {
            0: pending_cross
        }, True),
        (
            "unknown_capabilities",
            {
                0: SimpleNamespace(retire_normal_data_plane=lambda: False)
            } if rank == 0 else {},
            True,
        ),
    ]
    results = []
    dist.all_reduce, dist.barrier = reduce, barrier
    try:
        for name, states, full in cases:
            events.clear()
            retired = namespace["retire_normal_data_planes_at_batch_boundary"](states, control)
            expected = ["vote", "sync", "barrier"] if full else ["vote"]
            if name == "peer_only_ipc" and rank == 1:
                expected.append("retire")
            if full:
                expected.append("empty")
            assert events == expected, (rank, name, events)
            results.append({"case": name, "events": list(events), "retired": retired})
    finally:
        dist.all_reduce, dist.barrier = original_reduce, original_barrier
    return results


def layout_identity_contract(path, control, rank):
    from dataclasses import dataclass, field
    from types import SimpleNamespace
    from probeep_runtime.prefill_metadata import CountsHostHandoff

    source = path.with_name("sglang_prefill.py").read_text()
    names = {"_normal_layout_gate", "_NormalLayoutGateDecision", "_normal_gate_control_group"}
    nodes = [node for node in ast.parse(source).body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    validator = next(node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name == "validate_reuse_metadata_group")
    nodes.insert(0, validator)
    scope = {
        "torch": torch,
        "dist": dist,
        "os": os,
        "dataclass": dataclass,
        "field": field,
        "CountsHostHandoff": CountsHostHandoff,
        "official_path_trace": SimpleNamespace(collective_submitted=lambda name: None),
        "hot_gate_ema": SimpleNamespace(enabled=lambda: False),
        "_HOT_GATE_TABLE_SHA256": None,
        "_LAST_GATE_BUCKET": {},
        "_ep_cpu_group": lambda: control,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "actual-layout-minmax", "exec"), scope)
    results = []
    cases = [
        ("old_threshold", 759250125, False, False),
        ("observed_failed", 786002359, False, False),
        ("int64_max", (1 << 63) - 1, False, False),
        ("different_rank_id", (1 << 63) - 2, True, False),
        ("different_token_count", 1110003331, False, True),
        ("missing_identity", -1, False, False),
    ]
    for name, batch, mismatch, token_mismatch in cases:
        actual = batch + rank if mismatch else batch
        ids = torch.tensor([0] * 48 + [2] * (4 if token_mismatch and rank else 2)).view(-1, 1)
        gate = scope["_normal_layout_gate"](
            ids,
            SimpleNamespace(num_experts=4, group=control),
            batch_id=actual,
            alignment=1,
            intermediate=8,
            replica_slots=3,
        )
        bypass, same, _, _ = gate.resolve()
        assert gate.group is control and gate.values.device.type == "cpu"
        assert gate.values.dtype == torch.int64 and gate.values.numel() == 6
        assert same == (not mismatch and batch >= 0), (rank, name, same)
        assert gate.tokens_consistent == (not token_mismatch)
        assert bypass == (mismatch or token_mismatch or batch < 0)
        results.append({
            "case": name,
            "same_batch": same,
            "tokens_consistent": gate.tokens_consistent,
            "official": bypass,
        })
    return results


def worker(rank, init_file, output):
    dist.init_process_group(
        "gloo",
        init_method="file://" + init_file,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    control = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=30))
    path = Path(__file__).resolve().parents[1] / "probeep_runtime/musa_experts.py"
    source = path.read_text()
    tree = ast.parse(source)
    validation = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "validate_reuse_metadata_group")
    runtime_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MusaExpertRuntime")
    forward = next(node for node in runtime_cls.body if isinstance(node, ast.FunctionDef) and node.name == "_forward_impl")
    cls = ast.ClassDef(name="ReuseControlContract", bases=[], keywords=[], body=[forward], decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[validation, cls], type_ignores=[]))
    namespace = {"torch": torch, "dist": dist, "os": os, "time": time}
    exec(compile(module, str(path), "exec"), namespace)
    from types import SimpleNamespace

    value = namespace["ReuseControlContract"]()
    value.data_graph = None
    value.ffn_mode = "fp8"
    value.tokens = 2
    value.device = torch.device("cpu")
    value.metadata = dist.group.WORLD
    value.reuse_metadata = namespace["validate_reuse_metadata_group"](value.metadata, control)
    value._reuse_cpu_vote = torch.empty(1, dtype=torch.int32)
    value.replan_interval = 100
    value.eager_forward_count = 1
    value.placement_age = 1
    value.placement_reuse_calls = 0
    value.placement_generation = 1
    value.placement_version = 0
    value.cache = SimpleNamespace(generation=1)
    value.normal_admission = None
    value.normal_admission_report = None
    value.normal_placement = None
    value.native_normal_calls = 0
    value._normal_cross_server_active = False
    value._normal_event_reset = lambda: None
    value._normal_stage_timing = lambda *args: None
    value._normal_imbalance_gate = lambda **kwargs: False
    value._normal_copy_price_events_start = lambda: None
    value._normal_copy_price_events_finish = lambda *args: None
    value._planner_topk = lambda: value.selected
    value.planner_routed = torch.empty(2, 1, dtype=torch.int64)
    value.routed = torch.empty_like(value.planner_routed)
    calls = []

    def stage(activations, indices, gates, **kwargs):
        calls.append("stage")
        value.source, value.selected, value.gates = activations, indices, gates

    def cached(topk, source_rank, target):
        calls.append("cached")
        target.copy_(topk)

    value.stage = stage
    value.planner = SimpleNamespace(route_cached=cached)
    value.rank = rank
    value.plan = lambda **kwargs: calls.append("plan")
    value.sync_weights = lambda *args, **kwargs: calls.append("sync") or 0
    value.normal_route_ids = lambda: value.selected
    observed = []
    original = dist.all_reduce

    def vote(tensor, *, op, group):
        assert tensor is value._reuse_cpu_vote and tensor.device.type == "cpu"
        assert group is control and op == dist.ReduceOp.MIN
        original(tensor, op=op, group=group)
        observed.append(int(tensor))

    dist.all_reduce = vote
    outcomes = []
    for phase, invalid_local, expected in (
        ("all_ready", False, ["stage", "cached"]),
        ("one_rank_invalid", rank == 1, ["stage", "plan", "sync"]),
        ("all_ready_again", False, ["stage", "cached"]),
        ("both_invalid", True, ["stage", "plan", "sync"]),
    ):
        value.placement_generation = 2 if invalid_local else 1
        calls.clear()
        activations = torch.ones(2, 1)
        output_tensor, copied = value._forward_impl(
            activations,
            torch.tensor([[0], [1]]),
            torch.ones(2, 1),
            weight_version=0,
            native_forward=lambda data, routes, gates: data,
            normal_gate_decision=False,
        )
        assert calls == expected, (rank, phase, calls)
        assert copied == 0
        torch.testing.assert_close(output_tensor, activations)
        outcomes.append({"phase": phase, "calls": list(calls)})
    assert observed == [1, 0, 1, 0]
    dist.all_reduce = original
    retirement = retirement_contract(source, control, rank)
    layout_identity = layout_identity_contract(path, control, rank)
    metadata_input = torch.tensor([rank, rank + 1], dtype=torch.int64)
    metadata_rows = torch.empty((2, 2), dtype=torch.int64)
    dist.all_gather_into_tensor(metadata_rows.view(-1), metadata_input, group=control)
    assert metadata_rows.tolist() == [[0, 1], [1, 2]]
    Path(output, f"rank-{rank}.json").write_text(
        json.dumps({
            "rank": rank,
            "votes": observed,
            "outcomes": outcomes,
            "retirement": retirement,
            "layout_identity": layout_identity,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        }))
    dist.all_reduce = original
    dist.destroy_process_group(control)
    dist.destroy_process_group()


def control_vote_bench(output, layers=47, cycles=4, iterations=5):
    """Primitive-only prototype; no model, GPU, or lifecycle integration claim."""
    import statistics

    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    rank, world = dist.get_rank(), dist.get_world_size()
    buffer = torch.ones(layers, dtype=torch.int32)
    scalar_views = tuple(buffer[i:i + 1] for i in range(layers))

    def reduce(mode):
        if mode == "scalar":
            result = []
            for view in scalar_views:
                dist.all_reduce(view, op=dist.ReduceOp.MIN)
                result.append(int(view.item()))
            return result
        dist.all_reduce(buffer, op=dist.ReduceOp.MIN)
        return buffer.tolist()

    correctness = []
    for case in (
            "ready",
            "peer_last_layer_invalid",
            "peer_all_invalid",
            "different_layers_invalid",
    ):
        local = [1] * layers
        if case == "peer_last_layer_invalid" and rank == world - 1:
            local[-1] = 0
        if case == "peer_all_invalid" and rank == world - 1:
            local = [0] * layers
        if case == "different_layers_invalid":
            local[rank % layers] = 0
        results = []
        for mode in ("scalar", "vector"):
            buffer.copy_(torch.tensor(local, dtype=torch.int32))
            results.append(reduce(mode))
        assert results[0] == results[1], (rank, case)
        expected = [1] * layers
        if case == "peer_last_layer_invalid":
            expected[-1] = 0
        elif case == "peer_all_invalid":
            expected = [0] * layers
        elif case == "different_layers_invalid":
            for peer in range(world):
                expected[peer % layers] = 0
        assert results[0] == expected
        correctness.append({"case": case, "flags": expected})
    for _ in range(3):
        for mode in ("scalar", "vector"):
            buffer.fill_(1)
            assert reduce(mode) == [1] * layers
    records = []
    for cycle in range(cycles):
        for slot, mode in enumerate(("scalar", "vector", "vector", "scalar")):
            times = []
            for _ in range(iterations):
                buffer.fill_(1)
                dist.barrier()  # alignment only, outside both measured intervals
                started = time.perf_counter_ns()
                flags = reduce(mode)
                times.append((time.perf_counter_ns() - started) / 1e6)
                assert flags == [1] * layers
            records.append({"cycle": cycle, "slot": slot, "mode": mode, "times_ms": times})
            if rank == 0:
                print(
                    "CONTROL_BENCH_PROGRESS " + json.dumps({
                        "cycle": cycle,
                        "slot": slot,
                        "mode": mode
                    }),
                    flush=True,
                )
    gathered = [None] * world
    dist.all_gather_object(gathered, records)
    if rank == 0:
        critical = []
        for index, entry in enumerate(records):
            values = [max(peer[index]["times_ms"][i] for peer in gathered) for i in range(iterations)]
            critical.append({
                **{
                    k: v
                    for k, v in entry.items() if k != "times_ms"
                },
                "max_rank_times_ms": values,
                "median_ms": statistics.median(values),
            })
        summary = {}
        for mode in ("scalar", "vector"):
            values = [v for entry in critical if entry["mode"] == mode for v in entry["max_rank_times_ms"]]
            summary[mode] = {
                "median_max_rank_ms": statistics.median(values),
                "frames": len(values),
                "collectives_per_frame": layers if mode == "scalar" else 1,
            }
        result = {
            "scope": "real_gloo_vote_component_only_not_prefill_or_migration_speedup",
            "world": world,
            "layers": layers,
            "cycles": cycles,
            "iterations": iterations,
            "preallocated_both_arms": True,
            "barriers_outside_timing": True,
            "prototype_lifecycle": "immutable_eligibility_fixture_no_async_writer",
            "correctness": correctness,
            "summary": summary,
            "passes": critical,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        target = Path(output)
        with target.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print("CONTROL_BENCH_COMPLETE " + json.dumps(summary), flush=True)
    dist.destroy_process_group()


def publish_metadata_bench(output, padding_source, cycles=4, iterations=5):
    """Compare metadata transport only; no weight P2P, model or production patch."""
    import statistics
    import torch_musa  # noqa: F401

    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    group = dist.new_group(backend="mccl", timeout=timedelta(seconds=120))
    rank, world = dist.get_rank(), dist.get_world_size()
    tree = ast.parse(Path(padding_source).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "padded_batch_edges")
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "production-padding", "exec"), scope)
    pad = scope["padded_batch_edges"]
    cpu = torch.zeros(2, dtype=torch.int64)
    cpu_out = torch.empty((world, 2), dtype=torch.int64)
    device = torch.empty(2, dtype=torch.int64, device="musa")
    device_out = torch.empty((world, 2), dtype=torch.int64, device="musa")

    def run(mode):
        if mode == "device":
            device.copy_(cpu)
            dist.all_gather_into_tensor(device_out, device, group=group)
            rows = device_out.tolist()
        else:
            dist.all_gather_into_tensor(cpu_out.view(-1), cpu)
            rows = cpu_out.tolist()
        sends = [r[0] for r in rows]
        recvs = [r[1] for r in rows]
        cap = max(sends + recvs + [1])
        return rows, pad(sends, recvs, cap)

    cases = {
        "bystanders": [(0, world // 2, 4)],
        "many_owners": [(r, 0, 4) for r in range(world // 2, world)],
        "mixed_arity": [(0, world // 2, 4), (world // 2, 1, 6)],
        "empty": [],
    }
    correctness = []
    for name, edges in cases.items():
        sends, recvs = [0] * world, [0] * world
        for src, dst, count in edges:
            sends[src] += count
            recvs[dst] += count
        cpu.copy_(torch.tensor([sends[rank], recvs[rank]]))
        a, b = run("device"), run("host")
        assert a == b and a[0] == list(map(list, zip(sends, recvs)))
        totals_s, totals_r = sends.copy(), recvs.copy()
        for src, dst, count in a[1]:
            assert src != dst
            totals_s[src] += count
            totals_r[dst] += count
        cap = max(sends + recvs + [1])
        assert totals_s == totals_r == [cap] * world
        correctness.append({"case": name, "sends": sends, "recvs": recvs, "dummy_edges": a[1]})
    cpu[0], cpu[1] = (4, 0) if rank == 0 else ((0, 4) if rank == world // 2 else (0, 0))
    for _ in range(3):
        run("device")
        run("host")
    records = []
    for cycle in range(cycles):
        for slot, mode in enumerate(("device", "host", "host", "device")):
            times = []
            for _ in range(iterations):
                torch.musa.synchronize()
                dist.barrier()
                started = time.perf_counter_ns()
                run(mode)
                times.append((time.perf_counter_ns() - started) / 1e6)
            records.append({"cycle": cycle, "slot": slot, "mode": mode, "times_ms": times})
            if rank == 0:
                print(
                    "METADATA_BENCH_PROGRESS " + json.dumps({
                        "cycle": cycle,
                        "mode": mode
                    }),
                    flush=True,
                )
    gathered = [None] * world
    dist.all_gather_object(gathered, records)
    if rank == 0:
        passes = [{
            "cycle": e["cycle"],
            "mode": e["mode"],
            "times_ms": [max(p[i]["times_ms"][j] for p in gathered) for j in range(iterations)],
        } for i, e in enumerate(records)]
        summary = {
            mode: {
                "median_max_rank_ms": statistics.median([v for e in passes if e["mode"] == mode for v in e["times_ms"]])
            }
            for mode in ("device", "host")
        }
        result = {
            "scope": "publish_metadata_only_no_weight_copy_or_model",
            "world": world,
            "correctness": correctness,
            "summary": summary,
            "passes": passes,
            "padding_sha256": hashlib.sha256(ast.unparse(node).encode()).hexdigest(),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "preallocated": True,
            "boundary_sync_outside_both_arms": True,
        }
        with Path(output).open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print("METADATA_BENCH_COMPLETE " + json.dumps(summary), flush=True)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


def consumer_event_contract(cache_source, runtime_source, output, binding_source=None):
    """Real MUSA events; only IPC close and snapshot kernels are stubs."""
    from types import SimpleNamespace
    import torch_musa  # noqa: F401

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local)
    scope = {"torch": torch, "os": os}
    specifications = (
        (cache_source, "GPUReplicaPrefetchCache", {"ready_row", "finish_consumption", "_check_consumer_stream"}),
        (runtime_source, "MusaExpertRuntime", {"retire_normal_data_plane"}),
    )
    digests = {}
    for source, name, methods in specifications:
        text = Path(source).read_text()
        digests[name] = hashlib.sha256(text.encode()).hexdigest()
        original = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name)
        selected = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        assert {n.name for n in selected} == methods
        node = ast.ClassDef(name=name, bases=[], keywords=[], body=selected, decorator_list=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "actual-consumer-methods", "exec"), scope)
    cache = scope["GPUReplicaPrefetchCache"]()
    cache.residents = torch.zeros((1, 1), dtype=torch.int32, device=f"musa:{local}")
    cache.changed = cache.residents.clone()
    cache.ready_state = torch.zeros(3, dtype=torch.int32, device=cache.residents.device)
    cache.completed_blocks = None
    cache.ipc = SimpleNamespace(closed=False, rank=0)
    cache.consumer_active = False
    cache.consumer_done = torch.musa.Event()
    cache.consumer_done_pending = False
    cache._consumer_stream = None
    cache.pull_submitted = False
    cache._finish_timeline = lambda: None
    cache.kernels = SimpleNamespace(snapshot_replica_ready=lambda residents, state, out, rank, changed: out.copy_(residents[rank]))
    runtime = scope["MusaExpertRuntime"]()
    runtime.gpu_replica_cache = runtime.normal_prefetch_cache = cache
    runtime.weight_ipc = cache.ipc
    if binding_source is not None:
        from dataclasses import dataclass, field
        text = Path(binding_source).read_text()
        digests["NormalReplicaBankBinding"] = hashlib.sha256(text.encode()).hexdigest()
        names = {"NormalReplicaBankBinding", "bind_normal_replica_bank"}
        nodes = [n for n in ast.parse(text).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
        scope.update(dataclass=dataclass, field=field, __name__=__name__)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "actual-MUSA-bank-binding", "exec"), scope)
        banks = {
            "w13_weight": torch.zeros((4, 8, 4), device=cache.residents.device),
            "w13_scale": torch.ones((4, 4, 1), device=cache.residents.device),
            "w2_weight": torch.zeros((4, 4, 4), device=cache.residents.device),
            "w2_scale": torch.ones((4, 2, 1), device=cache.residents.device)
        }
        gate, up = banks["w13_weight"].chunk(2, dim=1)
        gs, us = banks["w13_scale"].chunk(2, dim=1)
        parts = ((gate, gs), (up, us), (banks["w2_weight"], banks["w2_scale"]))
        runtime.home_fp8_weights = tuple((w[:2], s[:2]) for w, s in parts)
        runtime.replica_fp8_weights = tuple((w[2:], s[2:]) for w, s in parts)
        transfers = ((banks["w13_weight"], banks["w13_scale"]), (banks["w2_weight"], banks["w2_scale"]))
        runtime.fp8_transfer_banks = (tuple((w[:2], s[:2]) for w, s in transfers), tuple((w[2:], s[2:]) for w, s in transfers))
        layer = SimpleNamespace()
        binding = scope["bind_normal_replica_bank"](layer, runtime, banks)
        cache.ipc.replica_weights = tuple(t for pair in runtime.fp8_transfer_banks[1] for t in pair)
        binding.attach_ipc(cache.ipc)
        cache.normal_bank_binding = binding
        assert layer._probeep_normal_bank_binding is runtime.normal_bank_binding is cache.normal_bank_binding
        saved = runtime.replica_fp8_weights
        runtime.replica_fp8_weights = ()
        try:
            cache.ready_row(torch.empty(1, dtype=torch.int32, device=cache.residents.device))
        except RuntimeError as error:
            assert "views changed" in str(error)
        else:
            raise AssertionError("swapped bank accepted by consumer")
        runtime.replica_fp8_weights = saved
        binding.check(runtime)
    calls = []
    cache.ipc.close = lambda **kw: calls.append(kw)
    stream, other = torch.musa.Stream(), torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    row = torch.empty(1, dtype=torch.int32, device=cache.residents.device)
    x = torch.ones((256, 256), device=cache.residents.device)
    stream.wait_stream(torch.musa.current_stream())
    event = cache.consumer_done
    pending_observations = 0
    for _iteration in range(16):
        with torch.musa.stream(stream):
            cache.ready_row(row)
            assert not runtime.retire_normal_data_plane()
            result = torch.mm(x, x)
        with torch.musa.stream(other):
            try:
                cache.finish_consumption()
            except RuntimeError as error:
                assert "owning stream" in str(error)
            else:
                raise AssertionError("cross-stream release accepted")
        assert cache.consumer_active
        with torch.musa.stream(stream):
            cache.finish_consumption()
        assert cache.consumer_done is event
        assert cache.consumer_done_pending and not cache.consumer_active
        # No claim that a small workload must still be pending on fast hardware.
        pending_observations += int(not event.query())
    event.synchronize()  # Explicit test drain, not in a production method.
    assert runtime.retire_normal_data_plane()
    assert calls == [{"synchronize": False, "collective": False}]
    assert runtime.gpu_replica_cache is None and runtime.normal_prefetch_cache is None
    torch.testing.assert_close(result, torch.full_like(result, 256.0))
    assert int(row.item()) == 0
    evidence = {
        "scope": "actual_MUSA_consumer_event_methods_not_FFN_or_real_IPC_or_AB",
        "local_rank": local,
        "iterations": 16,
        "source_sha256": digests,
        "fixed_event_reused": True,
        "formal_bank_binding_checked": binding_source is not None,
        "cross_stream_releases_rejected": 16,
        "active_consumer_retirements_blocked": 16,
        "observed_not_completed_queries": pending_observations,
        "close_after_event_drain": True
    }
    with Path(output + f".rank{local}.json").open("x") as f:
        json.dump(evidence, f, indent=2)
    print("CONSUMER_EVENT_CONTRACT_PASS " + json.dumps(evidence), flush=True)


def publish_work_contract(runtime_source, output):
    """Cross-node completion semantics only, not an expert-copy performance test."""
    import torch_musa  # noqa: F401

    local = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 16
    peer = rank + 8 if rank < 8 else rank - 8
    group = dist.new_group(backend="mccl", timeout=timedelta(seconds=60))
    source = Path(runtime_source).read_text()
    owner = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "MusaExpertRuntime")
    names = {"_drain_cross_server_publishes", "_reap_cross_server_publishes"}
    nodes = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in names]
    node = ast.ClassDef(name="ActualPublishMethods", bases=[], keywords=[], body=nodes, decorator_list=[])
    scope = {"torch": torch, "time": time, "json": json}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "actual-publish-completion", "exec"), scope)
    consumer = torch.musa.Stream()
    observations = []
    for iteration in range(8):
        mode = ("publish", "cancel_drain", "replace_bank")[iteration % 3]
        packed = torch.full((4096, ), (rank * 11 + iteration) % 251, dtype=torch.uint8, device=f"musa:{local}")
        scale = torch.full((32, ), rank + iteration / 16.0, device=packed.device)
        recv_packed, recv_scale = torch.zeros_like(packed), torch.zeros_like(scale)
        # Test setup only: buffers must be ready before the native communicator.
        torch.musa.current_stream().synchronize()
        dist.barrier()
        ops = [
            dist.P2POp(dist.isend, packed, peer, group),
            dist.P2POp(dist.irecv, recv_packed, peer, group),
            dist.P2POp(dist.isend, scale, peer, group),
            dist.P2POp(dist.irecv, recv_scale, peer, group)
        ]
        works = dist.batch_isend_irecv(ops)
        assert works
        value = scope["ActualPublishMethods"]()
        value.rank, value.home = rank, 16
        value.replica_fp8_weights = ((recv_packed.unsqueeze(0), recv_scale.unsqueeze(0)), )
        value._cross_ready_slots = set()
        value._cross_ready_experts = {}
        value._cross_publish_weight_version = 0
        value.normal_cross_server_trace = False
        value._cross_publish_payload_bytes = lambda slot, recv_packed=recv_packed, recv_scale=recv_scale: recv_packed.numel(
        ) + recv_scale.numel() * recv_scale.element_size()
        value._cross_server_publish_disabled = mode == "cancel_drain"
        state = {
            "works": works,
            "staging": [packed, scale],
            "weight_version": 0,
            "posting_complete": True,
            "destination_banks": value.replica_fp8_weights,
            "transfers": [(rank, 16, peer * 16)],
            "posted_at": None,
            "deadline": time.monotonic() + 20.0
        }
        value._cross_pending_batches = [state]
        if mode == "replace_bank":
            value.replica_fp8_weights = ((torch.full_like(recv_packed, 123).unsqueeze(0), torch.full_like(recv_scale, -3).unsqueeze(0)), )
            assert state["destination_banks"] is not value.replica_fp8_weights
        start = time.monotonic()
        retained_observations = 0
        while value._cross_pending_batches:
            if time.monotonic() - start > 15.0:
                raise RuntimeError("native Work did not reach query-complete without wait")
            value._reap_cross_server_publishes()
            if value._cross_pending_batches:
                assert value._cross_pending_batches[0] is state
                assert state["staging"][0] is packed
                assert not value._cross_ready_slots and not value._cross_ready_experts
                retained_observations += 1
                time.sleep(0.001)  # bounded non-busy progress poll, not performance timing
        assert all(work.is_completed() for work in works)
        if mode == "publish":
            assert value._cross_ready_experts == {(rank, 16): (peer * 16, 0)}
            assert value._cross_ready_slots == {(rank, 16)}
        else:
            assert not value._cross_ready_slots and not value._cross_ready_experts
        # Consume on an independent stream after host query-complete, WITHOUT
        # Work.wait(), a default-stream fence, or a comm->consumer wait_event.
        with torch.musa.stream(consumer):
            observed_packed, observed_scale = recv_packed.clone(), recv_scale.clone()
            read_done = torch.musa.Event()
            read_done.record(consumer)
        read_done.synchronize()  # completion of the independent test read only
        torch.testing.assert_close(observed_packed.cpu(),
                                   torch.full((4096, ), (peer * 11 + iteration) % 251, dtype=torch.uint8),
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(observed_scale.cpu(), torch.full((32, ), peer + iteration / 16.0), rtol=0, atol=0)
        if mode == "replace_bank":
            new_packed, new_scale = value.replica_fp8_weights[0]
            torch.testing.assert_close(new_packed.cpu(), torch.full((1, 4096), 123, dtype=torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(new_scale.cpu(), torch.full((1, 32), -3.0), rtol=0, atol=0)
        for work in works:
            work.wait()  # cleanup AFTER both visibility assertions, never proof
        dist.barrier()
        observations.append({
            "iteration": iteration,
            "mode": mode,
            "incomplete_retained_observations": retained_observations,
            "independent_stream_payload_errors": 0
        })
        if rank == 0:
            print("PUBLISH_WORK_PROGRESS " + json.dumps(observations[-1]), flush=True)
    evidence = {
        "scope": "MCCL_small_payload_query_complete_visibility_not_full_expert_or_model",
        "rank": rank,
        "peer": peer,
        "world": world,
        "iterations": observations,
        "payload_bytes": 4224,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "wait_before_validation": False,
        "independent_consumer_stream": True
    }
    with Path(output + f".rank{rank}.json").open("x") as f:
        json.dump(evidence, f, indent=2)
    print("PUBLISH_WORK_CONTRACT_PASS " + json.dumps({"rank": rank, "peer": peer, "iterations": len(observations)}), flush=True)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


def _observe_publication_drain(value, version, side=None, side_steps=0):
    """Measure the actual drain after healthy publication, then reuse its MCCL group."""
    states = list(value._cross_pending_batches)
    assert states and all(state.get("posting_complete") is True for state in states)
    works = [work for state in states for work in state["works"]]
    assert works, "mirrored publication requires actual MCCL completion handles"
    deadline = time.monotonic() + 15.
    while not (all(work.is_completed() for work in works)
               and all(state.get("completion_event") is None or state["completion_event"].query() for state in states)):
        if time.monotonic() > deadline:
            raise RuntimeError("publication did not become ready before side-work submission")
        time.sleep(.001)
    # is_completed() also returns true on MCCL errors. Check success before
    # submitting unrelated work, without removing or replacing the real ticket.
    with torch.musa.stream(value.stream):
        for work in works:
            if work.wait(timeout=timedelta(seconds=2)) is not True:
                raise RuntimeError("MCCL Work error check did not report success")
    metadata_input = torch.tensor([value.rank, version], dtype=torch.int64, device=value.device)
    metadata_output = torch.empty((value.world, 2), dtype=torch.int64, device=value.device)
    record = dict(version=version,
                  publication_ready_before_side=True,
                  work_error_check="wait_timeout_2s_after_query_before_side",
                  works=len(works),
                  work_types=sorted({type(work).__name__
                                     for work in works}),
                  completion_events=sum(state.get("completion_event") is not None for state in states),
                  work_errors=0,
                  side_steps=side_steps,
                  side_done_before_drain=None,
                  side_done_after_drain=None,
                  side_cleanup_complete=side is None)
    side_done, side_recorded = None, False
    try:
        if side is not None:
            assert 8 <= side_steps <= 256
            stream, source, target = side
            stream.wait_stream(value.stream)
            side_done = torch.musa.Event()
            with torch.musa.stream(stream):
                for _ in range(side_steps):
                    torch.mm(source, source, out=target)
                side_done.record(stream)
                side_recorded = True
            record["side_shape"] = list(source.shape)
            record["side_done_before_drain"] = bool(side_done.query())
            if record["side_done_before_drain"]:
                raise RuntimeError("bounded side work finished before drain; increase side steps")
        started = time.monotonic()
        record["published_bytes"] = value._wait_cross_server_publishes_before_collective()
        record["drain_ms"] = (time.monotonic() - started) * 1000.
        record["side_done_after_drain"] = None if side_done is None else bool(side_done.query())
        assert not value._cross_pending_batches, "drain left publication tickets pending"
        dist.all_gather_into_tensor(metadata_output.view(-1), metadata_input, group=value.metadata)
        expected = torch.tensor([[rank, version] for rank in range(value.world)], dtype=torch.int64)
        torch.testing.assert_close(metadata_output.cpu(), expected, rtol=0, atol=0)
        record["metadata_errors"] = 0
        record["metadata_group"] = "same_MCCL_group_as_publication"
    finally:
        if side_done is not None:
            if side_recorded:
                side_done.synchronize()  # Test cleanup after the measured boundary only.
            else:
                side[0].synchronize()  # An enqueue failure may precede event.record().
            record["side_cleanup_complete"] = True
    return record


def publish_bank_contract(candidate_root, output, *, drain_probe=False, side_steps=128):
    """Real FP8 publisher/transport with explicit admitted plan; no FFN or ROI."""
    from types import SimpleNamespace
    import torch_musa  # noqa: F401

    local = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local)
    root = Path(candidate_root).resolve()
    sys.path.insert(0, str(root))
    from probeep_runtime.musa_experts import MusaExpertRuntime
    from probeep_runtime.replica_cache import ReplicaCache
    from probeep_runtime.sglang_prefill import bind_normal_replica_bank, OfficialNormalExecutor
    import probeep_runtime.musa_experts as runtime_module

    assert Path(runtime_module.__file__).resolve().parent == root / "probeep_runtime"
    # Package overlay was applied on import. Set only explicit unit transport
    # scope afterward; this is not admission or a production performance arm.
    os.environ["PROBEEP_CROSS_SERVER_ASYNC"] = "1"
    os.environ["PROBEEP_CROSS_SERVER_OFF_FILE"] = ""
    os.environ["DEEPEP_RANKS_PER_SERVER"] = "8"
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 16
    metadata = dist.new_group(backend="mccl", timeout=timedelta(seconds=60))
    device = torch.device(f"musa:{local}")
    banks = {
        "w13_weight": torch.zeros((3, 256, 128), device=device).to(torch.float8_e4m3fn),
        "w13_scale": torch.zeros((3, 2, 1), device=device),
        "w2_weight": torch.zeros((3, 128, 128), device=device).to(torch.float8_e4m3fn),
        "w2_scale": torch.zeros((3, 1, 1), device=device)
    }
    gate, up = banks["w13_weight"].chunk(2, dim=1)
    gs, us = banks["w13_scale"].chunk(2, dim=1)
    parts = ((gate, gs), (up, us), (banks["w2_weight"], banks["w2_scale"]))
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.world, value.home, value.slots, value.rank = world, 2, 3, rank
    value.device, value.stream, value.metadata = device, torch.musa.current_stream(), metadata
    value.reuse_metadata = dist.group.WORLD
    value.home_fp8_weights = tuple((w[:2], s[:2]) for w, s in parts)
    value.replica_fp8_weights = tuple((w[2:], s[2:]) for w, s in parts)
    fused = ((banks["w13_weight"], banks["w13_scale"]), (banks["w2_weight"], banks["w2_scale"]))
    value.fp8_transfer_banks = (tuple((w[:2], s[:2]) for w, s in fused), tuple((w[2:], s[2:]) for w, s in fused))
    layer = SimpleNamespace(layer_id=1)
    binding = bind_normal_replica_bank(layer, value, banks)
    value.normal_executor = object()  # activate normal-bank target validation
    value.weight_ipc = value.gpu_replica_cache = value.normal_prefetch_cache = None
    value.fp8_transfer_storage = value.fp8_weights = None
    value.fp8_weight_p2p = True
    value.packed_replica_transfer = False
    value.pending_requests = []
    value._normal_cross_server_active = True
    value._normal_cross_admitted = None
    value.normal_cross_server_trace = False
    value.normal_event_timeline_enabled = False
    value.cache = ReplicaCache(world, 2, 1)
    plan = ((8, 2, 0), )
    value._global_cross_transfers = lambda: plan  # fixed input to lifecycle unit
    value.normal_weight_pending_update = None
    executor = OfficialNormalExecutor.__new__(OfficialNormalExecutor)
    executor.runtime, executor.bank_binding = value, binding
    executor.prepared_input = executor.input_workspace = None
    executor.topk_output = SimpleNamespace
    executor.gpu_replica_cache = None
    executor.quant_info = None
    executor.impl = SimpleNamespace(dispatch_a=lambda source, topk: (source, ),
                                    dispatch_b=lambda source: source,
                                    combine_a=lambda *parts: parts,
                                    combine_b=lambda result: result)

    class BankReadRunner:
        version = 0
        last_result = None

        def run(self, dispatch, quant):
            assert binding.access.get("reader") is not None
            try:
                value.transfer_weights(SimpleNamespace(transfers=()))
            except RuntimeError as error:
                assert "overlaps active" in str(error)
            else:
                raise AssertionError("formal FFN allowed reentrant write")
            self.last_result = sum(w[0].float().sum() + s[0].sum() for w, s in value.replica_fp8_weights)
            if self.version == 1:
                raise RuntimeError("unit runner failure after GPU bank read")
            return (self.last_result, )

    runner = BankReadRunner()
    executor.runner = runner
    value.normal_executor = executor
    cases, read_results = [], []
    drain_records, side = [], None
    if drain_probe:
        if not 8 <= side_steps <= 256:
            raise ValueError("publish drain side steps must be between 8 and 256")
        side_input = torch.full((4096, 4096), 1 / 4096., dtype=torch.bfloat16, device=device)
        side = (torch.musa.Stream(), side_input, torch.empty_like(side_input))
        side[0].wait_stream(value.stream)
        with torch.musa.stream(side[0]):
            torch.mm(side[1], side[1], out=side[2])
        side[0].synchronize()  # One bounded library warmup, outside drain measurements.
    for version in (0, 1, 2):
        for weight, scale in value.home_fp8_weights:
            weight.copy_(torch.full(weight.shape, rank + version + 1., device=device).to(weight.dtype))
            scale.fill_((rank + version + 1.) / 16.)
        requested = [[-1] for _ in range(world)]
        requested[8][0] = 0
        value.cache.commit(value.cache.prepare(requested, version))
        value.placement_generation = value.cache.generation
        value.placement_version = version
        value._cross_publish_weight_version = version
        if version == 0:
            value.stream.synchronize()  # first test input setup only
        dist.barrier()
        if drain_probe:
            # Keep the actual publisher's ticket for the drain observation even
            # when this small payload finishes before its immediate reap call.
            reap = value._reap_cross_server_publishes
            value._reap_cross_server_publishes = lambda: 0
            try:
                copied = value._publish_cross_server_pairs(plan)
            finally:
                value._reap_cross_server_publishes = reap
            observation = _observe_publication_drain(value, version, side if version else None, side_steps if version else 0)
            copied += observation["published_bytes"]
            drain_records.append(observation)
        else:
            copied = value._publish_cross_server_pairs(plan)
            deadline = time.monotonic() + 15.
            while value._cross_pending_batches:
                if time.monotonic() > deadline:
                    raise RuntimeError("native publisher lifecycle did not complete")
                copied += value._reap_cross_server_publishes()
                time.sleep(.001)
        binding.check(value)
        if rank == 8:
            assert value._cross_ready_experts == {(8, 2): (0, version)}
            assert copied == 49164
            for weight, scale in value.replica_fp8_weights:
                torch.testing.assert_close(weight[0].float(), torch.full(weight[0].shape, version + 1., device=device), rtol=0, atol=0)
                torch.testing.assert_close(scale[0], torch.full_like(scale[0], (version + 1.) / 16.), rtol=0, atol=0)
        else:
            assert not value._cross_ready_slots and not value._cross_ready_experts
            for weight, scale in value.replica_fp8_weights:
                torch.testing.assert_close(weight[0].float(), torch.zeros(weight[0].shape, device=device), rtol=0, atol=0)
                torch.testing.assert_close(scale[0], torch.zeros_like(scale[0]), rtol=0, atol=0)
        if drain_probe:
            checked_bytes = 0
            for weight, scale in value.replica_fp8_weights:
                expected_weight = torch.full(weight[0].shape, version + 1. if rank == 8 else 0., device=device).to(weight.dtype)
                expected_scale = torch.full_like(scale[0], (version + 1.) / 16. if rank == 8 else 0.)
                assert torch.equal(weight[0].contiguous().view(torch.uint8), expected_weight.view(torch.uint8)), "packed bank byte mismatch"
                assert torch.equal(scale[0].contiguous().view(torch.uint8), expected_scale.view(torch.uint8)), "scale bank byte mismatch"
                checked_bytes += (weight[0].numel() * weight.element_size() + scale[0].numel() * scale.element_size())
            observation.update(bank_byte_errors=0, bank_bytes_checked=checked_bytes)
            print("PUBLISH_DRAIN_OBSERVATION " + json.dumps(dict(rank=rank, **observation)), flush=True)
        value.tokens = 4
        value.selected = torch.arange(8, device=device).repeat(4, 1)
        if version % 2:
            value.selected = value.selected.flip(1).contiguous()
        value.routed = torch.empty_like(value.selected)
        choices = value._route_resident_cross_layout(value.selected)
        replica_routes = 0
        if rank == 8:
            assert choices
            replica_routes = int((value.routed[value.selected == 0] == 26).sum().item())
            assert replica_routes > 0
            logical = []
            for row in value.routed.cpu().tolist():
                logical.append([value.cache.residents[r // 3][0] if r % 3 == 2 else r // 3 * 2 + r % 3 for r in row])
            assert logical == value.selected.cpu().tolist()
        runner.version = version
        if version == 1:
            try:
                executor(torch.ones(1, device=device), value.selected, None)
            except RuntimeError as error:
                assert "unit runner failure" in str(error)
            else:
                raise AssertionError("injected runner failure was swallowed")
        else:
            executor(torch.ones(1, device=device), value.selected, None)
        assert binding.access.get("reader") is None
        assert binding.access.get("pending") is True
        read_results.append((version, runner.last_result))
        dist.barrier()  # host coordination only, not a last-consumer GPU fence
        cases.append({
            "version": version,
            "native_payload_bytes": copied,
            "replica_routes": replica_routes,
            "payload_errors": 0,
            "formal_consumer_closed": True,
            "injected_runner_failure": version == 1
        })
        if rank == 0:
            print("PUBLISH_BANK_PROGRESS " + json.dumps({"version": version}), flush=True)
    binding.access["done"].synchronize()  # final test drain, outside production hooks
    assert binding.consumer_complete(value)
    for version, checksum in read_results:
        expected = 49152 * (version + 1.) + 3 * (version + 1.) / 16. if rank == 8 else 0.
        torch.testing.assert_close(checksum.cpu(), torch.tensor(expected), rtol=0, atol=0)
    evidence = {
        "scope": "native_FP8_publisher_formal_consumer_lease_unit_not_FFN_or_AB",
        "rank": rank,
        "world": world,
        "cases": cases,
        "publisher_and_transfer_methods": "actual_candidate_module",
        "native_runtime_methods": True,
        "global_plan": "explicit_fixture_not_admission_or_planner_proof",
        "lifecycle_coordinator": "actual_shared_binding_formal_FFN_hooks",
        "runner": "GPU_checksum_stub_not_MATE_FFN",
        "runtime_sha256": hashlib.sha256(Path(runtime_module.__file__).read_bytes()).hexdigest()
    }
    if drain_probe:
        evidence.update(scope="native_publisher_drain_same_group_collective_and_payload_not_FFN_or_performance",
                        drain_observations=drain_records,
                        side_step_limit=256,
                        side_matrix_shape=[4096, 4096],
                        side_dtype="bfloat16",
                        side_warmup_gemms=1,
                        side_buffer_bytes=2 * 4096 * 4096 * 2,
                        torch_version=str(torch.__version__),
                        torch_musa_version=str(torch_musa.__version__),
                        transport_backend=str(dist.get_backend(metadata)),
                        drain_preserved_pending_side_work=all(row["side_done_after_drain"] is False for row in drain_records[1:]))
    with Path(output + f".rank{rank}.json").open("x") as f:
        json.dump(evidence, f, indent=2)
    marker = "PUBLISH_DRAIN_CONTRACT_PASS " if drain_probe else "PUBLISH_BANK_CONTRACT_PASS "
    print(marker +
          json.dumps({
              "rank": rank,
              "cases": len(cases),
              **({
                  "drain_preserved_pending_side_work": evidence["drain_preserved_pending_side_work"]
              } if drain_probe else {})
          }),
          flush=True)
    dist.destroy_process_group(metadata)
    dist.destroy_process_group()


def event_marker_bench(stream, banks=47):
    """Host submission cost only; both arms retain markers until device drain."""
    import statistics
    rank, world = dist.get_rank(), dist.get_world_size()
    fixed = [torch.musa.Event() for _ in range(banks)]
    for _ in range(3):
        for mode in ("fresh", "reuse"):
            markers = [torch.musa.Event() for _ in range(banks)] if mode == "fresh" else fixed
            for event in markers:
                event.record(stream)
            markers[-1].synchronize()
            assert all(event.query() for event in markers)
            del markers
    records = []
    for cycle in range(4):
        for slot, mode in enumerate(("fresh", "reuse", "reuse", "fresh")):
            times = []
            for _ in range(5):
                stream.synchronize()
                dist.barrier()  # outside both measured intervals
                started = time.perf_counter_ns()
                markers = [torch.musa.Event() for _ in range(banks)] if mode == "fresh" else fixed
                for event in markers:
                    event.record(stream)
                times.append((time.perf_counter_ns() - started) / 1e6)
                markers[-1].synchronize()  # test cleanup, outside host ROI
                assert all(event.query() for event in markers)
                del markers  # fresh destruction also outside ROI
            records.append({"cycle": cycle, "slot": slot, "mode": mode, "times_ms": times})
    gathered = [None] * world
    dist.all_gather_object(gathered, records)
    passes = []
    for i, record in enumerate(records):
        maximum = [max(peer[i]["times_ms"][j] for peer in gathered) for j in range(5)]
        passes.append({"cycle": record["cycle"], "mode": record["mode"], "max_rank_times_ms": maximum})
    summary = {
        mode: statistics.median([t for p in passes if p["mode"] == mode for t in p["max_rank_times_ms"]])
        for mode in ("fresh", "reuse")
    }
    result = {
        "scope": "event_creation_record_host_component_not_FFN_or_prefill_speedup",
        "bank_markers": banks,
        "distinct_events_in_both_arms": banks,
        "summary_median_max_rank_ms": summary,
        "passes": passes,
        "correctness": "all_markers_complete_after_drain_in_both_arms",
        "drain_and_destruction_outside_roi": True
    }
    if rank == 0:
        print("EVENT_MARKER_BENCH_COMPLETE " + json.dumps(summary), flush=True)
    return result


def native_layout_gate_mirror_contract(metadata, device, rank, world, failure_output=None):
    """Real 16-rank gate policy A/B; no expert weights, FFN or serving claim."""
    from collections import Counter
    from types import SimpleNamespace
    import statistics
    from torch.utils._python_dispatch import TorchDispatchMode
    from probeep_runtime import sglang_prefill as owner
    from probeep_runtime.replica_cache import ReplicaCache
    assert world == 16 and metadata.size() == 16
    assert not owner.hot_gate_ema.enabled(), "this probe isolates the frozen no-EMA policy regime"
    control = owner._normal_gate_control_group(metadata)
    assert dist.get_backend(control) == "gloo"
    assert dist.get_process_group_ranks(control) == list(range(16))
    source_path = Path(__file__).with_name("fixtures") / "layout_gate_gpu_reference_20261130.py"
    source_text = source_path.read_text()
    source_tree = ast.parse(source_text)
    original = next(node for node in source_tree.body if isinstance(node, ast.FunctionDef) and node.name == "_normal_layout_gate")
    declarations = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in source_tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    original_hash = hashlib.sha256(ast.get_source_segment(source_text, original).encode()).hexdigest()
    assert original_hash == declarations["REFERENCE_FUNCTION_SHA256"]
    original.name = "_normal_layout_gate_gpu_reference_20261130"
    namespace = dict(vars(owner))
    exec(compile(ast.Module(body=[original], type_ignores=[]), str(source_path), "exec"), namespace)
    functions = {"reference": namespace[original.name], "candidate": owner._normal_layout_gate}
    profile = json.loads(Path(os.environ["PROBEEP_NORMAL_ADMISSION_PROFILE"]).read_text())
    costs = dict(profile["surfaces"]["world16"]["costs"], horizon=4, ranks_per_node=8, owner_group_split=True, ranks_per_server=8)
    implementations = {name: SimpleNamespace(num_experts=256, group=metadata) for name in functions}

    def normalize(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [normalize(item) for item in value]
        return value

    def json_safe(value):
        if isinstance(value, dict):
            return {key if isinstance(key, str) else repr(key): json_safe(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [json_safe(item) for item in value]
        return value

    def field_differences(reference, candidate, path="root"):
        if reference == candidate:
            return []
        differences = []
        if isinstance(reference, dict) and isinstance(candidate, dict):
            for key in sorted(reference.keys() | candidate.keys(), key=repr):
                current = path + "[" + repr(key) + "]"
                if key not in reference or key not in candidate:
                    differences.append(
                        dict(path=current, reference=reference.get(key, "<MISSING>"), candidate=candidate.get(key, "<MISSING>")))
                else:
                    differences.extend(field_differences(reference[key], candidate[key], current))
        elif isinstance(reference, (list, tuple)) and isinstance(candidate, (list, tuple)):
            if len(reference) != len(candidate):
                differences.append(dict(path=path + ".length", reference=len(reference), candidate=len(candidate)))
            for index, (left, right) in enumerate(zip(reference, candidate)):
                differences.extend(field_differences(left, right, path + "[" + str(index) + "]"))
        else:
            difference = dict(path=path, reference=reference, candidate=candidate)
            if type(reference) is float:
                difference["reference_hex"] = reference.hex()
            if type(candidate) is float:
                difference["candidate_hex"] = candidate.hex()
            differences.append(difference)
        return differences

    class Submissions(TorchDispatchMode):

        def __init__(self):
            super().__init__()
            self.accelerator_ops, self.host_reads = Counter(), Counter()

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs

            def tensors(value):
                if isinstance(value, torch.Tensor):
                    return [value]
                if isinstance(value, (tuple, list)):
                    return [tensor for item in value for tensor in tensors(item)]
                if isinstance(value, dict):
                    return [tensor for item in value.values() for tensor in tensors(item)]
                return []

            accelerated = [tensor for tensor in tensors((args, kwargs)) if tensor.device.type in ("musa", "cuda")]
            name = str(function)
            if accelerated or getattr(kwargs.get("device"), "type", None) in ("musa", "cuda"):
                self.accelerator_ops[name] += 1
            if accelerated:
                if name.startswith("aten._local_scalar_dense"):
                    self.host_reads["scalar"] += 1
                elif name.startswith("aten.copy_") and args[0].device.type == "cpu":
                    self.host_reads["D2H_copy"] += 1
                elif name.startswith("aten._to_copy") and getattr(kwargs.get("device"), "type", None) == "cpu":
                    self.host_reads["D2H_to"] += 1
            return function(*args, **kwargs)

    cases = []
    for rows, alignment in ((127, 128), (227, 256), (453, 256)):
        for skew in ("balanced", "hot"):
            for warm in (False, True):
                case_id = len(cases)
                cpu_ids = ((torch.arange(rows * 8).reshape(rows, 8) + rank * 17) %
                           256 if skew == "balanced" else torch.tensor([0, 128, 1, 129, 2, 130, 3, 131]).repeat(rows, 1))
                ids = cpu_ids.to(device=device, dtype=torch.int64)
                runtimes = {}
                for name in functions:
                    cache = ReplicaCache(16, 16, 16)
                    if warm:
                        requested = [[-1] * 16 for _ in range(16)]
                        requested[1][:4], requested[9][:4] = list(range(4)), list(range(128, 132))
                        cache.commit(cache.prepare(requested, 0))
                    local = {(rank, 16 + index): (expert, 0) for index, expert in enumerate(cache.residents[rank]) if expert >= 0}
                    runtimes[name] = SimpleNamespace(rank=rank,
                                                     world=16,
                                                     home=16,
                                                     slots=32,
                                                     cache=cache,
                                                     placement_generation=cache.generation,
                                                     placement_version=cache.weight_version,
                                                     normal_cross_server_enabled=True,
                                                     _cross_ready_slots=set(local),
                                                     _cross_ready_experts=local,
                                                     _cross_global_ready_experts={},
                                                     _cross_pending_batches=[],
                                                     normal_weight_pending_update=None,
                                                     normal_weight_pending_requests=[])

                def run(name, alignment=alignment, case_id=case_id, ids=ids, runtimes=runtimes, warm=warm):
                    gate = functions[name](ids,
                                           implementations[name],
                                           batch_id=1000 + case_id,
                                           alignment=alignment,
                                           intermediate=2048,
                                           replica_slots=32,
                                           admission_costs=costs,
                                           cold_cache=not warm,
                                           runtime=runtimes[name])
                    resolved = gate.resolve()
                    return gate, resolved

                def record(result):
                    gate, resolved = result
                    return dict(values=normalize(gate.values),
                                balanced=resolved[0],
                                same_batch=resolved[1],
                                tokens_consistent=gate.tokens_consistent,
                                histogram=normalize(gate.histogram),
                                counts=normalize(gate.counts),
                                stats=normalize(gate.stats),
                                diagnostics=normalize(gate.diagnostics),
                                readiness=gate.cross_readiness)

                observed, submissions = {}, {}
                for name in ("reference", "candidate"):
                    audit = Submissions()
                    with audit:
                        result = run(name)
                    # Verification-only readbacks are deliberately outside the measured scope.
                    observed[name] = record(result)
                    submissions[name] = dict(accelerator_aten_ops=dict(audit.accelerator_ops),
                                             accelerator_aten_submissions=sum(audit.accelerator_ops.values()),
                                             accelerator_host_reads=dict(audit.host_reads),
                                             host_read_count=sum(audit.host_reads.values()),
                                             scope="TorchDispatch accelerator operator submissions, not profiler kernel counts")
                if observed["reference"] != observed["candidate"]:
                    failure_path = (Path(failure_output +
                                         f".layout-gate-failure.rank{rank}.case{case_id}.json") if failure_output is not None else None)
                    failure = dict(rank=rank,
                                   case=case_id,
                                   rows=rows,
                                   alignment=alignment,
                                   skew=skew,
                                   warm_policy_stamps=warm,
                                   reference=observed["reference"],
                                   candidate=observed["candidate"],
                                   differences=field_differences(observed["reference"], observed["candidate"]),
                                   reference_function_sha256=original_hash,
                                   candidate_source_sha256=hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest(),
                                   failure_output=None if failure_path is None else str(failure_path),
                                   encoding="non-string mapping keys use repr; tuple values are JSON arrays",
                                   scope="strict_layout_gate_equality_failure_not_precision_tolerance_relaxation")
                    failure = json_safe(failure)
                    if failure_path is not None:
                        with failure_path.open("x") as handle:
                            json.dump(failure, handle, indent=2)
                            handle.write("\n")
                    print("NATIVE_LAYOUT_GATE_MIRROR_MISMATCH " + json.dumps(failure), flush=True)
                assert observed["reference"] == observed["candidate"], \
                    "layout gate six-field payload, data plane or original diagnostics changed"
                times = {name: [] for name in functions}
                for _ in range(2):
                    for name in ("reference", "candidate", "candidate", "reference"):
                        started = time.perf_counter()
                        result = run(name)
                        times[name].append((time.perf_counter() - started) * 1000)
                        assert record(result) == observed[name]
                entry = dict(rank=rank,
                             case=case_id,
                             rows=rows,
                             alignment=alignment,
                             skew=skew,
                             warm_policy_stamps=warm,
                             values=observed["candidate"]["values"],
                             all_decision_stats_diagnostics_and_data_equal=True,
                             submissions=submissions,
                             host_submit_resolve_median_ms={
                                 name: statistics.median(values)
                                 for name, values in times.items()
                             },
                             timing_scope="two ABBA rounds of host submit+resolve; diagnostic only, not E2E or a speedup verdict")
                cases.append(entry)
                print("NATIVE_LAYOUT_GATE_MIRROR_CASE_PASS " + json.dumps(entry), flush=True)
    result = dict(rank=rank,
                  world=world,
                  cases=cases,
                  case_count=len(cases),
                  scope="real_16rank_MCCL_Gloo_policy_only_no_weight_FFN_model_or_performance_claim",
                  warm_state_scope="declared isolated CPU cache/stamp policy fixture, not copied expert evidence",
                  reference_whole_source_sha256=declarations["REFERENCE_WHOLE_SOURCE_SHA256"],
                  reference_function_sha256=original_hash,
                  candidate_source_sha256=hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest(),
                  costs=costs,
                  original_policy_and_six_field_protocol_preserved=True)
    assert len(cases) == 12
    print("NATIVE_LAYOUT_GATE_MIRROR_PASS " + json.dumps(result), flush=True)
    return result


def native_consecutive_forward_contract(value, executor, binding, reference, rank, world, device, rows, hidden, cpu_source):
    """Two opaque forwards without a fixture fence; native slot fences stay active."""
    assert executor.prepared_input is None and executor.input_workspace is None
    assert not value._cross_pending_batches and not getattr(value, "_normal_cross_deferred_registered", False)
    logical = torch.tensor([0, 128, 1, 129, 2, 130, 3, 131], dtype=torch.int64).repeat(rows, 1)
    physical = logical // value.home * value.slots + logical % value.home
    source_b = (((torch.arange(rows) * 5 + rank + 3) % 17 - 8).float() / 32).view(rows, 1).expand(rows, hidden).contiguous().bfloat16()
    cpu_sources = [cpu_source, source_b]
    cpu_gates = [torch.full((rows, 8), 1 / 8.), (torch.arange(1, 9).float() / 36).repeat(rows, 1)]
    expected = [reference.ffn_reference(torch, source, logical, gates).double() for source, gates in zip(cpu_sources, cpu_gates)]
    assert not torch.equal(expected[0], expected[1]), "consecutive oracle inputs are indistinguishable"
    signatures = [
        dict(source_sha256=hashlib.sha256(source.view(torch.uint8).numpy().tobytes()).hexdigest(),
             gate_sha256=hashlib.sha256(gates.view(torch.uint8).numpy().tobytes()).hexdigest())
        for source, gates in zip(cpu_sources, cpu_gates)
    ]
    assert signatures[0] != signatures[1]
    sources = [source.to(device) for source in cpu_sources]
    gates = [gate.to(device) for gate in cpu_gates]
    routes = [physical.to(device), physical.clone().to(device)]
    assert sources[0].data_ptr() != sources[1].data_ptr()
    assert gates[0].data_ptr() != gates[1].data_ptr() and routes[0].data_ptr() != routes[1].data_ptr()
    original_dispatch = executor._dispatch_a
    had_override = "_dispatch_a" in executor.__dict__
    saved_override = executor.__dict__.get("_dispatch_a")
    preparation = []

    def fresh_dispatch(source, topk):
        index = len(preparation)
        assert index < 2 and source is sources[index], "normal preparation ignored the passed source"
        assert topk.topk_weights is gates[index], "normal preparation ignored the passed gates"
        assert topk.topk_ids is routes[index], "normal preparation reused another route tensor"
        preparation.append(
            dict(source_data_ptr=source.data_ptr(), gate_data_ptr=gates[index].data_ptr(), route_data_ptr=routes[index].data_ptr()))
        return original_dispatch(source, topk)

    native = value.buffer
    generation_before = native.get_normal_dispatch_generation()
    executor._dispatch_a = fresh_dispatch
    try:
        output_a = executor(sources[0], routes[0], gates[0])
        output_b = executor(sources[1], routes[1], gates[1])
        # This is the first fixture synchronization after either forward starts.
        value.stream.synchronize()
        generation_after = native.get_normal_dispatch_generation()
        assert generation_after == generation_before + 2 and len(preparation) == 2
        assert binding.consumer_complete(value) and executor.impl.handle is None
        outputs = [output_a, output_b]
        storage = [
            dict(tensor_id=id(output), data_ptr=output.data_ptr(), storage_data_ptr=output.untyped_storage().data_ptr())
            for output in outputs
        ]
        assert storage[0]["storage_data_ptr"] != storage[1]["storage_data_ptr"], \
            "owned normal outputs alias while both are retained"
        errors = []
        for output, oracle in zip(outputs, expected):
            actual = output.cpu().double()
            per_token = (actual - oracle).norm(dim=1) / oracle.norm(dim=1).clamp_min(1e-6)
            relative_l2 = float((actual - oracle).norm() / oracle.norm().clamp_min(1e-6))
            maximum = float(per_token.max())
            assert bool(torch.isfinite(actual).all()) and relative_l2 <= .015 and maximum <= .015
            errors.append(dict(relative_l2=relative_l2, max_token_relative_l2=maximum))
    finally:
        if had_override:
            executor._dispatch_a = saved_override
        else:
            del executor._dispatch_a
    result = dict(scope="two_opaque_forwards_no_fixture_fence_not_interleaved_dispatch_or_performance",
                  rank=rank,
                  world=world,
                  input_signatures=signatures,
                  preparation=preparation,
                  buffer_python_id=id(native),
                  buffer_native_id=id(native.runtime),
                  generation_before=generation_before,
                  generation_after=generation_after,
                  outputs=storage,
                  comparisons=errors,
                  relative_l2_limit=.015,
                  output_ownership="normal_combine_owned_tensor_strongly_retained_without_clone",
                  backend_intrinsic_counter_slot_fences_preserved=True)
    print("NATIVE_CONSECUTIVE_FORWARD_PASS " + json.dumps(result), flush=True)
    return result


def native_cross_owner_route_contract(value, executor, binding, reference, rank, world, device, rows, hidden, intermediate, cpu_source,
                                      cpu_gates):
    """Forced real copies and routes: numerical capability, never admission or timing."""
    from probeep_runtime.musa_experts import _CrossPublishUpdate
    assert (world, value.home, value.slots, rows, hidden, intermediate) == (16, 16, 32, 227, 4096, 2048)
    assert not value._cross_pending_batches and not getattr(value, "_normal_cross_deferred_registered", False)
    logical = [0, 128, 1, 129, 2, 130, 3, 131]
    cpu_ids = torch.tensor(logical, dtype=torch.int64).repeat(rows, 1)
    home_ids = cpu_ids // value.home * value.slots + cpu_ids % value.home
    cross_ids = torch.tensor([9 * value.slots + 16 + expert if expert < 16 else value.slots + 16 + expert - 128
                              for expert in logical]).repeat(rows, 1)
    source_local_ids = torch.where(cpu_ids // value.home // 8 == rank // 8, home_ids, cross_ids)
    partitions = {owner: [k for k, expert in enumerate(logical) if expert // 16 == owner] for owner in (0, 8)}
    assert partitions == {0: [0, 2, 4, 6], 8: [1, 3, 5, 7]}
    assert all(len({int(cross_ids[0, column]) // value.slots for column in columns}) == 1 for columns in partitions.values())
    assert {int(cross_ids[0, columns[0]]) // value.slots for columns in partitions.values()} == {1, 9}
    source_local_destinations = {owner: int(source_local_ids[0, columns[0]]) // value.slots for owner, columns in partitions.items()}
    assert len(set(source_local_destinations.values())) == 2
    assert all(destination // 8 == rank // 8 for destination in source_local_destinations.values())
    plan = tuple([(9, 16 + offset, offset) for offset in range(4)] + [(1, 16 + offset, 128 + offset) for offset in range(4)])
    assert all(destination // 8 != (expert // 16) // 8 for destination, _, expert in plan)
    payload = value._cross_publish_payload_bytes(0)
    assert payload == 25171968
    copied = value.transfer_weight_batch(_CrossPublishUpdate(transfers=plan), migration_batch=True)
    expected_bytes = 4 * payload if rank in (1, 9) else 0
    assert copied == expected_bytes, "forced cross-group payload bytes differ"
    value.stream.synchronize()  # standalone component copy boundary, outside the pipeline cases
    if rank in (1, 9):
        first_expert = 128 if rank == 1 else 0
        for offset in range(4):
            expert = first_expert + offset
            for part, (packed, scale) in enumerate(value.replica_fp8_weights):
                assert bool((packed[offset].float() == 1).all())
                coefficient = ((1 + expert % 4 / 4) / hidden if part < 2 else (1 + expert % 3 / 4) / intermediate)
                assert bool((scale[offset] == coefficient).all()), "forced cross-group scale differs"
    source, gates = cpu_source.to(device), cpu_gates.to(device)
    value.stage(source, cpu_ids.to(device), gates, borrow_inputs=True)
    expected = reference.ffn_reference(torch, cpu_source, cpu_ids, cpu_gates).double()
    original_dispatch, original_run = executor.impl.dispatch_b, executor.runner.run
    received, combine_metadata = [], []

    def dispatch_received(*args, **kwargs):
        result = original_dispatch(*args, **kwargs)
        received.append((result.topk_ids.detach().clone(), list(result.num_recv_tokens_per_expert)))
        return result

    def runner_result(*args, **kwargs):
        result = original_run(*args, **kwargs)
        partial = result[0]
        assert partial.dtype == torch.bfloat16, "native combine partial changed precision"
        combine_metadata.append(dict(dtype=str(partial.dtype), shape=list(partial.shape)))
        return result

    executor.impl.dispatch_b, executor.runner.run = dispatch_received, runner_result
    outputs, comparisons, consumed = [], [], []
    try:
        for label, ids in (("home", home_ids), ("whole_owner_cross_swap", cross_ids), ("source_local_whole_owner", source_local_ids)):
            output = executor(source, ids.to(device), gates)
            value.stream.synchronize()  # independent correctness boundary, never a timing sample
            assert binding.consumer_complete(value)
            actual = output.cpu().double()
            relative_l2 = float((actual - expected).norm() / expected.norm().clamp_min(1e-6))
            assert bool(torch.isfinite(actual).all()) and relative_l2 <= .015
            local_ids, padded = received[-1]
            local_ids = local_ids.cpu()
            counts = torch.bincount(local_ids[local_ids >= 0].flatten(), minlength=value.slots)
            replica_counts = counts[16:20].tolist()
            expected_count = (world * rows if label == "whole_owner_cross_swap" else world // 2 *
                              rows) if label != "home" and rank in (1, 9) else 0
            assert replica_counts == [expected_count] * 4, "native dispatch did not consume forced replica groups"
            assert int(counts[16:].sum()) == expected_count * 4
            assert all(padded[16 + offset] >= count for offset, count in enumerate(replica_counts))
            if label == "source_local_whole_owner":
                expected_home = world // 2 * rows if rank in (0, 8) else 0
                assert counts[:4].tolist() == [expected_home] * 4
                assert int(counts.sum()) == (expected_home + expected_count) * 4
            comparisons.append(dict(case=label, relative_l2=relative_l2))
            consumed.append(dict(case=label, physical_replica_rows=replica_counts, physical_home_rows=counts[:4].tolist()))
            outputs.append(actual)
    finally:
        executor.impl.dispatch_b, executor.runner.run = original_dispatch, original_run
    home_relative_l2 = float((outputs[1] - outputs[0]).norm() / outputs[0].norm().clamp_min(1e-6))
    source_local_relative_l2 = float((outputs[2] - outputs[0]).norm() / outputs[0].norm().clamp_min(1e-6))
    assert home_relative_l2 <= .015 and source_local_relative_l2 <= .015 and len(combine_metadata) == 3
    assert executor.impl.handle is None and not value._cross_pending_batches
    result = dict(scope="forced_copy_route_correctness_only_not_admission_model_or_performance",
                  rank=rank,
                  true_cross_edges=len(plan),
                  copied_bytes=copied,
                  expected_bytes=expected_bytes,
                  payload_bytes_per_expert=payload,
                  logical_topk=logical,
                  owner_partitions=partitions,
                  destination_by_owner={
                      0: 9,
                      8: 1
                  },
                  source_local_destination_by_owner=source_local_destinations,
                  partial_metadata=combine_metadata,
                  comparisons=comparisons,
                  replica_vs_home_relative_l2=home_relative_l2,
                  source_local_vs_home_relative_l2=source_local_relative_l2,
                  relative_l2_limit=.015,
                  actual_dispatch_consumption=consumed)
    print("NATIVE_CROSS_OWNER_ROUTE_PROBE_PASS " + json.dumps(result), flush=True)
    return result


def _native_stage_event_samples(executors, source, routes, gates, stream, *, event_factory, drain):
    """Record opaque official forwards, then inspect only after one final drain."""
    order = ("deepep", "probeep", "probeep", "deepep") * 2
    names = ("quant_start", "quant_done", "dispatch_done", "ffn_start", "ffn_done", "combine_start", "combine_done", "executor_return")
    records = [dict(arm=arm, events={name: event_factory() for name in names}) for arm in order]
    saved, active = [], {}

    def record(arm, name):
        assert active["arm"] == arm
        active["events"][name].record(stream)

    def install(arm, target, name, before=None, after=None):
        original = getattr(target, name)
        owned = name in target.__dict__
        saved.append((target, name, owned, target.__dict__.get(name)))

        def observed(*args, **kwargs):
            if before is not None:
                record(arm, before)
            result = original(*args, **kwargs)
            if after is not None:
                record(arm, after)
            if name == "dispatch_b":
                counts = list(result.num_recv_tokens_per_expert)
                assert all(type(count) is int and count >= 0 for count in counts)
                active["recv_counts"] = counts
            return result

        setattr(target, name, observed)

    try:
        for arm, executor in executors.items():
            assert executor.prepared_input is None and executor.input_workspace is None
            install(arm, executor.impl, "dispatch_a", "quant_start", "quant_done")
            install(arm, executor.impl, "dispatch_b", after="dispatch_done")
            install(arm, executor.runner, "run", "ffn_start", "ffn_done")
            install(arm, executor.impl, "combine_a", before="combine_start")
            install(arm, executor.impl, "combine_b", after="combine_done")
        for item in records:
            active = item
            started = time.perf_counter_ns()
            item["output"] = executors[item["arm"]](source, routes[item["arm"]], gates)
            item["host_executor_ms"] = (time.perf_counter_ns() - started) / 1e6
            record(item["arm"], "executor_return")
        # Sole fixture fence after both complete ABBA rounds have been submitted.
        drain()
        intervals = dict(quant_ms=("quant_start", "quant_done"),
                         dispatch_ms=("quant_done", "dispatch_done"),
                         weight_wait_ms=("dispatch_done", "ffn_start"),
                         ffn_ms=("ffn_start", "ffn_done"),
                         precombine_gap_ms=("ffn_done", "combine_start"),
                         combine_ms=("combine_start", "combine_done"),
                         output_ready_ms=("quant_start", "combine_done"),
                         executor_return_tail_ms=("combine_done", "executor_return"),
                         executor_gpu_span_ms=("quant_start", "executor_return"))
        for item in records:
            events = item.pop("events")
            item["gpu_ms"] = {name: float(events[first].elapsed_time(events[last])) for name, (first, last) in intervals.items()}
            assert all(value >= 0 and value == value and value != float("inf")
                       for value in item["gpu_ms"].values()), "invalid timing event result"
        return records
    finally:
        for target, name, owned, previous in reversed(saved):
            if owned:
                setattr(target, name, previous)
            else:
                delattr(target, name)


def _native_stage_profile_ids(profile):
    if profile == "two_owner":
        return [0, 128, 1, 129, 2, 130, 3, 131]
    if profile in ("single_owner", "fixed_layout"):
        return list(range(8))
    if profile == "peer_owner":
        return list(range(128, 136))
    raise ValueError("unknown native stage A/B route profile")


def _fixed_layout_candidates(requested):
    """Functional fixture: keep one real local and one real remote proposal."""
    if len(requested) != 16 or any(len(row) != 16 for row in requested):
        raise ValueError("fixed layout requires 2x8 ranks and 16 replica slots")
    hot = set(range(8))
    if any(not hot.issubset(requested[dst]) for dst in (1, 8)):
        raise ValueError("planner did not propose both complete hot groups")
    return [[expert if dst in (1, 8) and expert in hot else -1 for expert in row] for dst, row in enumerate(requested)]


def _native_stage_cross_evidence(runtime, logical, physical, rank):
    """CPU-only receipts distinguish copied banks, owner racks and source racks."""
    assert logical.device.type == physical.device.type == "cpu"
    assert logical.dtype == physical.dtype == torch.int64 and logical.shape == physical.shape
    home, slots, world = runtime.home, runtime.slots, runtime.world
    assert bool(((logical >= 0) & (logical < world * home)).all())
    assert bool(((physical >= 0) & (physical < world * slots)).all())
    racks = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", str(min(8, world))))
    posted, local_bytes, local_cross_bytes = [], 0, 0
    resolved = torch.full((world * slots, ), -1, dtype=torch.int64)
    for destination in range(world):
        resolved[destination * slots:destination * slots + home] = torch.arange(destination * home, (destination + 1) * home)
    for (destination, slot), (expert, version) in sorted(runtime._cross_posted_pairs.items()):
        assert all(type(item) is int for item in (destination, slot, expert, version))
        assert 0 <= destination < world and home <= slot < slots and 0 <= expert < world * home
        assert version == runtime.cache.weight_version == 0 and destination != expert // home
        payload = runtime._cross_publish_payload_bytes(slot - home)
        assert type(payload) is int and payload > 0
        crosses = destination // racks != (expert // home) // racks
        posted.append(
            dict(destination=destination, slot=slot, expert=expert, weight_version=version, payload_bytes=payload, cross_rack=crosses))
        resolved[destination * slots + slot] = expert
        if destination == rank:
            assert (destination, slot) in runtime._cross_ready_slots
            assert runtime._cross_ready_experts.get((destination, slot)) == (expert, version)
            local_bytes += payload
            if crosses:
                local_cross_bytes += payload
    assert local_bytes == getattr(runtime, "_cross_reaped_bytes", 0), "received byte counter does not match completed physical copies"
    assert torch.equal(resolved[physical], logical), "postguard physical route resolves to the wrong expert"
    logical_racks = (logical // home) // racks
    physical_racks = (physical // slots) // racks
    owner_cross = physical_racks != logical_racks
    activation_home = logical_racks != rank // racks
    activation_actual = physical_racks != rank // racks
    proposed = getattr(runtime, "_cross_plan_replicas_host", None)
    proposed_cross = sorted({(destination, int(expert))
                             for destination, row in enumerate(proposed or ())
                             for expert in row if expert >= 0 and destination // racks != (int(expert) // home) // racks})
    report = runtime.normal_admission_report or {}
    admitted_cross = sorted({(int(destination), int(expert))
                             for destination, expert in report.get("admitted_pairs", ())
                             if int(destination) // racks != (int(expert) // home) // racks})
    hot_groups = {
        int(expert) // home: sorted({int(item)
                                     for item in logical.flatten().tolist() if int(item) // home == int(expert) // home})
        for expert in logical[0].tolist()
    }
    group_keys = sorted({(destination, expert // home)
                         for destination, expert in proposed_cross + admitted_cross}
                        | {(pair["destination"], pair["expert"] // home)
                           for pair in posted if pair["cross_rack"]})
    coverage = []
    for destination, owner in group_keys:
        required = hot_groups.get(owner, [])
        copied = sorted({
            pair["expert"]
            for pair in posted if pair["cross_rack"] and pair["destination"] == destination and pair["expert"] // home == owner
        })
        coverage.append(
            dict(destination=destination,
                 owner_rank=owner,
                 required_hot_experts=required,
                 proposed_experts=sorted({expert
                                          for target, expert in proposed_cross if target == destination and expert // home == owner}),
                 admitted_experts=sorted({expert
                                          for target, expert in admitted_cross if target == destination and expert // home == owner}),
                 copied_ready_experts=copied,
                 complete_hot_group=bool(required) and set(required) <= set(copied)))
    return dict(posted_physical_pairs=posted,
                local_received_weight_bytes=local_bytes,
                local_cross_received_weight_bytes=local_cross_bytes,
                proposed_cross_pairs=proposed_cross,
                admitted_cross_pairs=admitted_cross,
                effective_pair_cap=runtime._cross_server_pair_cap(),
                cross_owner_group_coverage=coverage,
                postguard_logical_expert_resolution_exact=True,
                owner_cross_route_entries=int(owner_cross.sum()),
                owner_cross_token_rows=int(owner_cross.any(dim=1).sum()),
                postguard_routed_cross_rows=int(owner_cross.any(dim=1).sum()),
                activation_home_cross_entries=int(activation_home.sum()),
                activation_actual_cross_entries=int(activation_actual.sum()),
                activation_home_cross_token_rows=int(activation_home.any(dim=1).sum()),
                activation_actual_cross_token_rows=int(activation_actual.any(dim=1).sum()),
                scope="actual completed physical bank receipts; route entries and any-cross token rows are distinct from wire bytes")


def native_stage_ab_contract(value,
                             executor,
                             binding,
                             banks,
                             buffer,
                             metadata,
                             reference,
                             rank,
                             world,
                             device,
                             rows,
                             hidden,
                             intermediate,
                             route_profile="two_owner"):
    """One real admitted hot layout versus genuine official home-only geometry."""
    from dataclasses import replace
    from probeep_runtime.sglang_prefill import OfficialNormalExecutor
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.utils import MoeRunnerBackend, DeepEPMode
    import statistics
    assert (world, value.home, value.slots, hidden, intermediate) == (16, 16, 32, 4096, 2048)
    assert rows in (227, 453, 1812, 3804) and not value.normal_event_timeline_enabled
    config = value.planner_extension.get_planner_config()
    assert config["max_tokens"] >= value.planner_capacity >= rows, "stage A/B exceeds approved native planner capacity"
    cpu_source = (((torch.arange(rows) + rank) % 13 - 6).float() / 16).view(rows, 1).expand(rows, hidden).contiguous().bfloat16()
    cpu_ids = torch.tensor(_native_stage_profile_ids(route_profile)).repeat(rows, 1)
    if route_profile in ("single_owner", "fixed_layout", "peer_owner"):
        assert value._cross_server_pair_cap() == 8, "single-owner component requires its declared lifetime pair cap8"
    cpu_gates = torch.full((rows, 8), 1 / 8.)
    expected = reference.ffn_reference(torch, cpu_source, cpu_ids, cpu_gates).double()
    source, ids, gates = cpu_source.to(device), cpu_ids.to(device), cpu_gates.to(device)
    home_physical = ids // value.home * value.slots + ids % value.home
    deep_impl = type(executor.impl)(async_finish=True,
                                    group=metadata,
                                    router_topk=8,
                                    permute_fusion=True,
                                    num_experts=world * value.home,
                                    num_local_experts=value.home,
                                    hidden_size=hidden,
                                    params_dtype=torch.bfloat16,
                                    deepep_mode=DeepEPMode.NORMAL)
    assert deep_impl.use_fp8 == executor.impl.use_fp8
    deep_impl._get_buffer = lambda borrowed=buffer: borrowed
    deep_runner = MoeRunner(
        MoeRunnerBackend.DEEP_GEMM,
        MoeRunnerConfig(num_experts=world * value.home,
                        num_local_experts=value.home,
                        hidden_size=hidden,
                        intermediate_size_per_partition=intermediate,
                        layer_id=1,
                        top_k=8,
                        params_dtype=torch.bfloat16,
                        activation="silu",
                        is_gated=True,
                        gate_up_interleaved=False))
    assert deep_runner.fused_func is None
    deep_runner.use_contiguous_gemm = executor.runner.use_contiguous_gemm
    deep_runner.contiguous_gemm_block_m = executor.runner.contiguous_gemm_block_m
    deep = OfficialNormalExecutor.__new__(OfficialNormalExecutor)
    deep.runtime = deep.bank_binding = deep.gpu_replica_cache = None
    deep.impl, deep.runner, deep.topk_output = deep_impl, deep_runner, executor.topk_output
    deep.prepared_input = deep.input_workspace = None
    deep.quant_info = replace(executor.quant_info, **{name: tensor[:value.home] for name, tensor in banks.items()})
    assert all(getattr(deep.quant_info, name).shape[0] == value.home for name in banks)
    original_precompile = os.environ.get("SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE")
    controls = []

    def verify(output):
        actual = output.cpu().double()
        per_token = (actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-6)
        relative = float((actual - expected).norm() / expected.norm().clamp_min(1e-6))
        assert bool(torch.isfinite(actual).all()) and relative <= .015 and float(per_token.max()) <= .015
        return actual, dict(relative_l2=relative, max_token_relative_l2=float(per_token.max()))

    try:
        value._normal_no_migration, value._normal_cross_server_active = True, False
        value.selected = ids
        os.environ["SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE"] = "1"
        home_outputs = [deep(source, ids, gates), executor(source, home_physical, gates)]
        value.stream.synchronize()
        assert binding.consumer_complete(value)
        for output in home_outputs:
            verify(output)
        os.environ["SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE"] = "0"
        for label in ("cold", "ready"):
            parts = {}
            pipeline_started = time.perf_counter_ns()
            started = pipeline_started
            value.stage(source, ids, gates, borrow_inputs=True)
            parts["stage_ms"] = (time.perf_counter_ns() - started) / 1e6
            started = time.perf_counter_ns()
            value.plan(native_only=True)
            parts["plan_ms"] = (time.perf_counter_ns() - started) / 1e6
            started = time.perf_counter_ns()
            if route_profile == "fixed_layout":
                from unittest.mock import patch
                derive = value._derive_cross_server_requests
                with patch.object(value,
                                  "_derive_cross_server_requests",
                                  lambda requested, demand, derive=derive: _fixed_layout_candidates(derive(requested, demand))):
                    value.sync_weights(0, replicas_host=value._cross_plan_replicas_host, collect_migration_bytes=False)
            else:
                value.sync_weights(0, replicas_host=getattr(value, "_cross_plan_replicas_host", None), collect_migration_bytes=False)
            parts["sync_weights_ms"] = (time.perf_counter_ns() - started) / 1e6
            value.placement_generation, value.placement_version = value.cache.generation, value.cache.weight_version
            report = value.normal_admission_report or {}
            if report.get("admitted_count", 0) < 4:
                print("NATIVE_STAGE_AB_ADMISSION_REJECTED " + json.dumps(
                    dict(rank=rank,
                         rows=rows,
                         route_profile=route_profile,
                         horizon=4,
                         effective_pair_cap=value._cross_server_pair_cap(),
                         proposed_replicas=getattr(value, "_cross_plan_replicas_host", None),
                         admission=report)),
                      flush=True)
            assert report.get("admitted_count", 0) >= 4, "original admission rejected the hot component"
            started = time.perf_counter_ns()
            probe_routes = value.normal_route_ids()
            parts["route_ids_ms"] = (time.perf_counter_ns() - started) / 1e6
            if route_profile in ("fixed_layout", "peer_owner") and label == "cold":
                assert torch.equal(probe_routes, home_physical), "unpublished bank selected on cold dispatch"
            started = time.perf_counter_ns()
            output = executor(source, probe_routes, gates)
            parts["executor_host_ms"] = (time.perf_counter_ns() - started) / 1e6
            parts["control_and_executor_host_ms"] = (time.perf_counter_ns() - pipeline_started) / 1e6
            value.stream.synchronize()
            _, oracle = verify(output)
            assert binding.consumer_complete(value) and not value._cross_pending_batches
            controls.append(
                dict(state=label,
                     host_ms=parts,
                     oracle=oracle,
                     published_total=getattr(value, "_cross_published_total", 0),
                     reaped_bytes=getattr(value, "_cross_reaped_bytes", 0),
                     admission=dict(report),
                     scope="control_and_cold_copy_separate_from_warm_stage_ROI"))
        migrated = int(((probe_routes // value.slots) != (ids // value.home)).sum().item())
        # A fully local home quota may correctly retain every token of one
        # source; require real migration across the group, not on every source.
        published = getattr(value, "_cross_published_total", 0)
        native_before = buffer.get_normal_dispatch_generation()
        records = _native_stage_event_samples(dict(deepep=deep, probeep=executor),
                                              source,
                                              dict(deepep=ids, probeep=probe_routes),
                                              gates,
                                              value.stream,
                                              event_factory=lambda: torch.musa.Event(enable_timing=True),
                                              drain=value.stream.synchronize)
        native_after = buffer.get_normal_dispatch_generation()
        assert native_after == native_before + 8 and binding.consumer_complete(value)
        assert not value._cross_pending_batches and getattr(value, "_cross_published_total", 0) == published
        cross = _native_stage_cross_evidence(value, cpu_ids, probe_routes.cpu(), rank)
        outputs = [item["output"] for item in records]
        pointers = [output.untyped_storage().data_ptr() for output in outputs]
        assert len(set(pointers)) == 8, "stage A/B owned outputs alias while retained"
        deep_reference = None
        for index, item in enumerate(records):
            actual, oracle = verify(item.pop("output"))
            if deep_reference is None:
                assert item["arm"] == "deepep"
                deep_reference = actual
            pair_error = float((actual - deep_reference).norm() / deep_reference.norm().clamp_min(1e-6))
            assert pair_error <= .015
            home_token_error = float(((actual - deep_reference).norm(dim=1) / deep_reference.norm(dim=1).clamp_min(1e-6)).max())
            assert home_token_error <= .015
            local_slots = value.home if item["arm"] == "deepep" else value.slots
            assert len(item["recv_counts"]) == local_slots
            item.update(sample=index,
                        oracle=oracle,
                        vs_home_relative_l2=pair_error,
                        vs_home_max_token_relative_l2=home_token_error,
                        local_slots=local_slots,
                        physical_experts=world * local_slots,
                        home_padded_rows=sum(item["recv_counts"][:value.home]),
                        replica_padded_rows=sum(item["recv_counts"][value.home:]),
                        cross_replica_padded_rows=(sum(
                            item["recv_counts"][pair["slot"]] for pair in cross["posted_physical_pairs"]
                            if pair["destination"] == rank and pair["cross_rack"]) if item["arm"] == "probeep" else 0),
                        output_storage_data_ptr=pointers[index])
        local = dict(rank=rank,
                     records=records,
                     cold_control=controls,
                     actual_migrated_routes=migrated,
                     actual_copy_bytes=getattr(value, "_cross_reaped_bytes", 0),
                     cross_evidence=cross)
        peers = [None] * world
        dist.all_gather_object(peers, local, group=value.reuse_metadata)
        assert sum(peer["actual_migrated_routes"] for peer in peers) > 0, "no actual migrated routes"
        assert sum(peer["actual_copy_bytes"] for peer in peers) > 0
        assert sum(row["replica_padded_rows"] for peer in peers for row in peer["records"] if row["arm"] == "probeep") > 0
        assert all(peer["cross_evidence"]["posted_physical_pairs"] == cross["posted_physical_pairs"] for peer in peers)
        cross_pairs = [pair for pair in cross["posted_physical_pairs"] if pair["cross_rack"]]
        cross_bytes = sum(peer["cross_evidence"]["local_cross_received_weight_bytes"] for peer in peers)
        assert cross_bytes == sum(pair["payload_bytes"] for pair in cross_pairs)
        cross_entries = sum(peer["cross_evidence"]["owner_cross_route_entries"] for peer in peers)
        cross_rows = sum(peer["cross_evidence"]["owner_cross_token_rows"] for peer in peers)
        consumed_cross = sum(item["cross_replica_padded_rows"] for peer in peers for item in peer["records"])
        if cross_entries:
            assert consumed_cross >= cross_entries * 4, "cross routed entries have no matching actual replica dispatch rows"
        cross_qualified = bool(cross_pairs and cross_entries and consumed_cross)
        if route_profile == "peer_owner":
            assert cross_qualified and cross_bytes > 0, "automatic remote migration not exercised"
            local_bytes = sum(p["actual_copy_bytes"] for p in peers) - cross_bytes
            local_rows = sum(r["replica_padded_rows"] - r["cross_replica_padded_rows"] for p in peers for r in p["records"]
                             if r["arm"] == "probeep")
            assert local_bytes > 0 and local_rows > 0, "automatic intra-node migration not exercised"
        if route_profile == "fixed_layout":
            assert cross_qualified and cross_bytes > 0
            assert {(p["destination"], p["expert"])
                    for p in cross["posted_physical_pairs"]} == {(dst, e)
                                                                 for dst in (1, 8)
                                                                 for e in range(8)}
            assert all(p["cold_control"][0]["published_total"] == p["cold_control"][1]["published_total"]
                       for p in peers), "warm reuse issued a second publication"
            for dst in (1, 8):
                receipt = peers[dst]["cross_evidence"]
                assert receipt["local_received_weight_bytes"] > 0
                assert all(r["replica_padded_rows"] > 0 for r in peers[dst]["records"] if r["arm"] == "probeep")
        cross_reason = (
            None if cross_qualified else "planner_proposed_no_cross_pair" if not cross["proposed_cross_pairs"] else
            "final_admission_rejected_cross_pairs" if not cross["admitted_cross_pairs"] else "admitted_cross_pairs_not_published_ready"
            if not cross_pairs else "postguard_cross_routes_zero" if not cross_entries else "no_actual_cross_replica_dispatch_rows")
        maxima = [
            dict(sample=index,
                 arm=records[index]["arm"],
                 gpu_ms={name: max(peer["records"][index]["gpu_ms"][name] for peer in peers)
                         for name in records[index]["gpu_ms"]},
                 host_executor_ms=max(peer["records"][index]["host_executor_ms"] for peer in peers)) for index in range(8)
        ]
        result = dict(
            scope="diagnostic_OfficialNormalExecutor_FP8_warm_data_plane_not_model_or_speedup_verdict",
            rank=rank,
            world=world,
            rows=rows,
            hidden=hidden,
            intermediate=intermediate,
            topk=8,
            dp=4,
            route_profile=route_profile,
            cross_evidence=cross,
            candidate_scope=("two_fixed_proposed_destinations_production_admission_and_publish"
                             if route_profile == "fixed_layout" else "unrestricted_production_candidates"),
            cross_execution=dict(qualified=cross_qualified,
                                 status="EXERCISED" if cross_qualified else "NOT_EXERCISED",
                                 reason=cross_reason,
                                 completed_cross_pairs=cross_pairs,
                                 received_cross_weight_bytes=cross_bytes,
                                 postguard_owner_cross_route_entries=cross_entries,
                                 postguard_owner_cross_token_rows=cross_rows,
                                 postguard_routed_cross_rows=cross_rows,
                                 effective_pair_cap=cross["effective_pair_cap"],
                                 cross_replica_padded_rows_all_samples=consumed_cross,
                                 activation_home_cross_entries=sum(peer["cross_evidence"]["activation_home_cross_entries"]
                                                                   for peer in peers),
                                 activation_actual_cross_entries=sum(peer["cross_evidence"]["activation_actual_cross_entries"]
                                                                     for peer in peers)),
            original_relative_l2_limit=.015,
            namespace=dict(deepep=dict(experts=256, local_slots=16), probeep=dict(experts=512, local_slots=32)),
            source_sha256=hashlib.sha256(cpu_source.view(torch.uint8).numpy().tobytes()).hexdigest(),
            gates_sha256=hashlib.sha256(cpu_gates.numpy().tobytes()).hexdigest(),
            logical_topk=cpu_ids[0].tolist(),
            records=records,
            cold_control=controls,
            max_rank_samples=maxima,
            median_max_rank_output_ready_ms={
                arm: statistics.median(row["gpu_ms"]["output_ready_ms"] for row in maxima if row["arm"] == arm)
                for arm in ("deepep", "probeep")
            },
            native_generation_before=native_before,
            native_generation_after=native_after,
            endpoint_reaped_bytes_all_ranks=sum(peer["actual_copy_bytes"] for peer in peers),
            actual_replica_padded_rows_all_ranks=sum(row["replica_padded_rows"] for peer in peers for row in peer["records"]
                                                     if row["arm"] == "probeep"),
            planner_config=config,
            planner_capacity=value.planner_capacity,
            timing_scope=
            "preallocated events on consumer dependency timeline; includes enqueue gaps, not pure kernel sums; control/cold copy excluded",
            synchronization_scope="8 sampled forwards then one final correctness drain; native intrinsic counter fences preserved")
        print("NATIVE_STAGE_AB_PASS " + json.dumps(result), flush=True)
        return [result], int(getattr(value, "_cross_reaped_bytes", 0))
    finally:
        deep_impl._get_buffer = None
        if original_precompile is None:
            os.environ.pop("SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE", None)
        else:
            os.environ["SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE"] = original_precompile


def native_counts_host_handoff_contract(metadata, device, rank, world):
    """Real gathered counts cross owners without a second accelerator host read."""
    from collections import Counter
    from torch.utils._python_dispatch import TorchDispatchMode
    from probeep_runtime.prefill_metadata import CrossReadinessMetadata
    assert world == 16 and metadata.size() == world
    device = torch.device(device)

    class Copies(TorchDispatchMode):

        def __init__(self):
            super().__init__()
            self.directions, self.scalar_reads = Counter(), 0

        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            name = str(operation)
            if name.startswith("aten.copy_"):
                destination, source = args[:2]

                def classify(tensor):
                    return "cpu" if tensor.device.type == "cpu" else "gpu"

                self.directions[classify(source) + "_to_" + classify(destination)] += 1
            elif name.startswith("aten._to_copy") and args[0].device.type != "cpu":
                destination = kwargs.get("device")
                if destination is not None and torch.device(destination).type == "cpu":
                    self.directions["gpu_to_cpu"] += 1
            if name.startswith("aten._local_scalar_dense"):
                self.scalar_reads += 1
            return operation(*args, **kwargs)

    def histogram(rows, skew, epoch, source_rank):
        ids = ((torch.arange(rows * 8).reshape(rows, 8) + source_rank * 17 + epoch * 11) % 256 if skew == "balanced" else
               (torch.tensor([0, 128, 1, 129, 2, 130, 3, 131]) + epoch * 4).repeat(rows, 1))
        return torch.bincount(ids.flatten(), minlength=256).to(torch.int32)

    cases = []
    for rows, alignment in ((127, 128), (227, 256), (453, 256)):
        for skew in ("balanced", "hot"):
            producer = CrossReadinessMetadata(world, 256, 16, 16, device, rank)
            consumer = CrossReadinessMetadata(world, 256, 16, 16, device, rank)
            source = torch.empty((world, 256), dtype=torch.int32, device=device)
            target = torch.empty_like(source)
            first_handoff = None
            source_address = source.data_ptr()
            for epoch in (0, 1):
                expected = torch.stack([histogram(rows, skew, epoch, source_rank) for source_rank in range(world)])
                local = expected[rank].to(device)
                producer.collect(local, source, metadata, epoch=epoch)
                handoff = producer.export_counts_handoff(source)
                assert handoff.source is source and source.data_ptr() == source_address
                assert torch.equal(producer.counts_for_step(source, epoch=epoch, source="collect"), expected)
                audit = Copies()
                with audit:
                    host = consumer.import_counts_handoff(handoff, target, epoch=100 + epoch)
                    reused = consumer.counts_for_step(target, epoch=100 + epoch, source="external")
                assert reused is host is consumer.fallback_counts_host
                directions = dict(audit.directions)
                expected_directions = ({"cpu_to_cpu": 2} if device.type == "cpu" else {"gpu_to_gpu": 1, "cpu_to_cpu": 1})
                assert directions == expected_directions and audit.scalar_reads == 0, "counts handoff added a copy direction or scalar read"
                # All accelerator verification reads occur after the observed import.
                assert torch.equal(target.cpu(), expected) and torch.equal(host, expected)
                assert host.data_ptr() != producer.counts_host.data_ptr()
                assert handoff.epoch == epoch and consumer.counts_epoch == 100 + epoch
                stale = None
                if epoch == 0:
                    first_handoff = handoff
                else:
                    target.fill_(-777)
                    before_host = consumer.fallback_counts_host.clone()
                    old_epoch = consumer.counts_epoch
                    rejected = False
                    stale_audit = Copies()
                    with stale_audit:
                        try:
                            consumer.import_counts_handoff(first_handoff, target, epoch=200)
                        except RuntimeError as error:
                            assert "current completed source epoch" in str(error)
                            rejected = True
                    assert rejected and not stale_audit.directions and stale_audit.scalar_reads == 0
                    assert consumer.counts_epoch == old_epoch
                    assert torch.equal(consumer.fallback_counts_host, before_host)
                    assert bool((target.cpu() == -777).all()), "stale certificate wrote target counts"
                    stale = dict(rejected_before_copy=True,
                                 same_source_tensor=True,
                                 producer_epoch=epoch,
                                 certificate_epoch=first_handoff.epoch,
                                 target_unchanged=True,
                                 copy_directions=dict(stale_audit.directions))
                record = dict(
                    rank=rank,
                    case=len(cases),
                    rows=rows,
                    alignment=alignment,
                    skew=skew,
                    epoch=epoch,
                    consumer_epoch=consumer.counts_epoch,
                    import_copy_directions=directions,
                    import_scalar_reads=audit.scalar_reads,
                    additional_gpu_to_cpu_copies=audit.directions.get("gpu_to_cpu", 0),
                    cpu_counts_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
                    source_tensor_reused=source.data_ptr() == source_address,
                    consumer_host_independent=True,
                    values_equal=True,
                    stale_previous_epoch=stale,
                    observation_scope="TorchDispatch copy-direction/scalar proxy for import+counts_for_step only; verification outside")
                cases.append(record)
                print("NATIVE_COUNTS_HOST_HANDOFF_CASE_PASS " + json.dumps(record), flush=True)
    result = dict(rank=rank,
                  world=world,
                  device=str(device),
                  cases=cases,
                  case_count=len(cases),
                  source_sha256=hashlib.sha256(Path(sys.modules[CrossReadinessMetadata.__module__].__file__).read_bytes()).hexdigest(),
                  scope="counts_collect_export_import_only_no_Buffer_weights_FFN_or_model",
                  additional_gpu_to_cpu_copies=0,
                  stale_epoch_rejections=sum(row["stale_previous_epoch"] is not None for row in cases))
    assert len(cases) == 12 and result["stale_epoch_rejections"] == 6
    print("NATIVE_COUNTS_HOST_HANDOFF_PASS " + json.dumps(result), flush=True)
    return result


class _NativePlanCallProxy:
    """Count only real native planning; all other APIs retain their owner."""

    def __init__(self, planner):
        self.owner = planner
        self.plan_counts_calls = 0

    def plan_counts(self, *args, **kwargs):
        self.plan_counts_calls += 1
        return self.owner.plan_counts(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.owner, name)


def _native_proposal_layer_receipt(runtime, root, key, before, layer):
    """Inspect tensor descriptors only; never wait or read accelerator values."""
    placement_names = ("slot_expert", "replica_expert", "slot_count")
    route_names = ("tokens_per_expert_prefix", "alloc_prefix", "initial_alloc", "expert_slot")
    entry = root.normal_proposal
    plans = runtime.planner.plan_counts_calls - before
    hit = runtime._normal_root_proposal_hit
    assert type(hit) is bool and key is not None, "native proposal fixture was not eligible"
    assert entry is not None and entry.event is not None, "fresh native proposal has no recorded GPU event"
    matches = entry.key == key
    assert entry.key.root_id == id(root) and entry.key.generation == root.generation
    assert plans == (0 if hit else 1)
    if layer == 1:
        assert matches and not hit and plans == 1, "first layer did not publish a fresh native proposal"
    else:
        assert hit == matches, "matching second-layer proposal was not reused"

    def describe(tensor):
        return dict(data_ptr=tensor.data_ptr(),
                    shape=list(tensor.shape),
                    stride=list(tensor.stride()),
                    dtype=str(tensor.dtype),
                    device=str(tensor.device))

    snapshot = {name: entry.placement[name] for name in placement_names}
    snapshot.update({name: entry.route_state[name] for name in route_names})
    assert len({tensor.data_ptr() for tensor in snapshot.values()}) == 7
    result = dict(layer=layer,
                  actual_plan_counts_calls=plans,
                  root_proposal_hit=hit,
                  key_matches_first=matches,
                  root_generation=root.generation,
                  planner_capacity=runtime.planner_capacity,
                  count_mirror_epoch=runtime._normal_counts_host_epoch,
                  counts_digest=key.counts_digest.hex(),
                  native_signature=repr(key.signature),
                  snapshot={
                      name: describe(tensor)
                      for name, tensor in snapshot.items()
                  },
                  event_present=True,
                  event_helper_scope="actual_capture_normal_proposal_record_and_take_normal_proposal_wait",
                  current_stream_raw=int(torch.musa.current_stream(runtime.device).musa_stream))
    if layer == 1:
        exported = runtime.export_normal_gate_plan()
        borrowed = dict(exported["placement"])
        borrowed.update({name: exported["route_state"][name] for name in route_names})
        assert set(borrowed) == set(snapshot)
        assert not ({tensor.data_ptr()
                     for tensor in borrowed.values()}
                    & {tensor.data_ptr()
                       for tensor in snapshot.values()}), "proposal snapshot borrows producer storage"
        result["producer_borrowed"] = {name: describe(tensor) for name, tensor in borrowed.items()}
        result["snapshot_independent_from_producer"] = True
    elif hit:
        shared = runtime._normal_gate_shared_route_state
        assert runtime._normal_shared_proposal_owner is entry
        for name in route_names:
            assert shared[name] is entry.route_state[name], "immutable route prefix was not shared"
        private = runtime.normal_placement
        assert len({private[name].data_ptr() for name in placement_names}) == 3
        assert not ({private[name].data_ptr()
                     for name in placement_names}
                    & {tensor.data_ptr()
                       for tensor in snapshot.values()}), "consumer placement aliases frozen snapshot"
        result["consumer_private"] = {name: describe(private[name]) for name in placement_names}
        result["readonly_route_prefixes_shared"] = True
        result["consumer_placement_private"] = True
    return result


def native_migration_pipeline_contract(value,
                                       executor,
                                       binding,
                                       banks,
                                       buffer,
                                       metadata,
                                       extension,
                                       admission,
                                       reference,
                                       rank,
                                       world,
                                       device,
                                       rows,
                                       hidden,
                                       intermediate,
                                       source_delay_ms=0,
                                       attention_handoff=False,
                                       second_layer_ffn=False,
                                       cross_owner_route_probe=False,
                                       root_proposal_reuse_probe=False):
    """Real FFN then deferred publication and fresh-layer metadata, without a server."""
    from types import SimpleNamespace
    import weakref
    from probeep_runtime import musa_experts as runtime_module
    from probeep_runtime.musa_experts import MusaExpertRuntime
    from probeep_runtime.sglang_prefill import (bind_normal_replica_bank, current_normal_root_forward, normal_root_forward_scope)
    from probeep_runtime.musa_ffn import prepare_normal_gemm_launches, prepare_normal_quantization

    attention_output = None
    attention_scattered = None
    if attention_handoff:
        from sglang.srt.layers.dp_attention import (attn_tp_all_gather_into_tensor, attn_tp_reduce_scatter_tensor, get_attn_tp_group)
        attention_group = get_attn_tp_group()
        attention_ranks = dist.get_process_group_ranks(attention_group.device_group)
        assert len(attention_ranks) == 4, "pipeline requires the model's TP16/DP4 attention group"
        attention_output = torch.empty((4 * rows, hidden), dtype=torch.bfloat16, device=device)
        if second_layer_ffn:
            attention_scattered = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    assert not second_layer_ffn or attention_handoff

    def mark(phase, **fields):
        print("NATIVE_MIGRATION_STAGE " + json.dumps(dict(rank=rank, layer=fields.pop("layer", 1), phase=phase, **fields)), flush=True)

    def route_map_metadata(runtime, layer):
        copies = runtime.normal_stage_counters.get("route_map_copy", 0)
        assert type(copies) is int and copies >= 0
        return dict(layer=layer,
                    route_map_copy=copies,
                    deferred_map_present=getattr(runtime, "_normal_pending_route_map", None) is not None)

    def sync_pipeline_weights(runtime, layer):
        host_rows = getattr(runtime, "_cross_plan_replicas_host", None)
        static_key = getattr(runtime, "_active_static_plan_key", None)
        assert static_key is None, "pipeline host placement must remain a dynamic plan"
        poison_tested = not getattr(runtime, "_normal_cross_has_choices", False)
        if poison_tested:
            runtime.routed.fill_(world * runtime.slots + 7)
        empty_candidate_rank = world - layer if second_layer_ffn and label == "ready_reuse" else None
        restrict_candidates = rank == empty_candidate_rank
        original_admit = runtime_module.admit_normal_replicas
        admissions = []

        def fixture_admit(cache, requested, *args, **kwargs):
            if cache is runtime.cache and restrict_candidates:
                assert not any(expert >= 0 and runtime._cross_slot_ready(
                    rank, cache.home_experts + index, expert=expert,
                    weight_version=cache.weight_version)
                    for index, expert in enumerate(cache.residents[rank])), \
                    "empty-admission probe must have no committed ready receive bank"
                assert all(expert < 0 or expert // cache.home_experts != rank for row in requested
                           for expert in row), "empty-admission probe must be a source bystander"
                requested = [[-1] * len(row) for row in requested]
            replay = None
            if (second_layer_ffn and rank == 0 and layer == 1 and label == "ready_reuse" and generation == 1 and cache is runtime.cache):
                assert len(args) == 4, "admission replay requires the production argument contract"
                callback = kwargs.get("resident_fn")
                native_search = kwargs.get("native_search")
                resident_calls = []
                replay = dict(rank=rank,
                              layer=layer,
                              generation=generation,
                              state=label,
                              cache=dict(world_size=cache.world_size,
                                         home_experts=cache.home_experts,
                                         replica_slots=cache.replica_slots,
                                         residents=[list(row) for row in cache.residents],
                                         weight_version=cache.weight_version,
                                         generation=cache.generation),
                              requested=[list(row) for row in requested],
                              assigned=[list(row) for row in args[0]],
                              expert_counts=list(args[1]),
                              weight_version=args[2],
                              costs=dict(args[3]),
                              flags={
                                  name: value
                                  for name, value in kwargs.items() if name not in ("resident_fn", "native_search")
                              },
                              native_search_backend=dict(
                                  requested=native_search is not None,
                                  name=getattr(native_search, "__name__",
                                               type(native_search).__name__) if native_search is not None else None,
                                  module=getattr(native_search, "__module__",
                                                 type(native_search).__module__) if native_search is not None else None,
                                  abi_requested=1 if native_search is not None else None),
                              replay_backend="python_reference_functional_only_not_native_performance",
                              resident_fn_present=callback is not None,
                              resident_calls=resident_calls)
                if callback is not None:

                    def recorded_resident(*callback_args, **callback_kwargs):
                        answer = callback(*callback_args, **callback_kwargs)
                        assert type(answer) is bool, "resident replay requires a CPU boolean"
                        resident_calls.append(dict(args=list(callback_args), kwargs=callback_kwargs, result=answer))
                        return answer

                    kwargs = dict(kwargs, resident_fn=recorded_resident)
            result = original_admit(cache, requested, *args, **kwargs)
            if replay is not None:
                replay.update(report=result[1], update_is_none=result[0] is None)
                print("NATIVE_ADMISSION_REPLAY_INPUT " + json.dumps(replay), flush=True)
            if cache is runtime.cache:
                admissions.append((result[0] is None, result[1], 0 if result[0] is None else len(result[0].transfers)))
            return result

        votes_before = runtime.normal_stage_counters.get("publish_consensus", 0)
        runtime_module.admit_normal_replicas = fixture_admit
        try:
            runtime.sync_weights(0, replicas_host=host_rows, collect_migration_bytes=False)
        finally:
            runtime_module.admit_normal_replicas = original_admit
        report = runtime.normal_admission_report or {}
        if restrict_candidates:
            assert len(admissions) == 1 and admissions[0][0], "empty candidates did not yield a real None update"
            assert admissions[0][1] is runtime.normal_admission_report
            assert report.get("candidate_count") == report.get("admitted_count") == 0
        else:
            assert report.get("admitted_count", 0) >= 4, "original cost model rejected hot fixture"
        votes_after = runtime.normal_stage_counters.get("publish_consensus", 0)
        publish_needed = getattr(runtime, "_normal_cross_publish_needed", None)
        registered = getattr(runtime, "_normal_cross_deferred_registered", False)
        if second_layer_ffn:
            assert votes_after == votes_before + 1, "admission skipped the publication vote"
            if label == "ready_reuse":
                assert publish_needed is False and not registered, \
                    "resident-only group registered an unnecessary publication"
                assert len(admissions) == 1 and admissions[0][2] == 0
            else:
                assert len(admissions) == 1 and admissions[0][2] > 0, \
                    "cold control did not request real weight transfers"
                assert publish_needed is True and registered, \
                    "cold transfers did not register publication on every rank"
        return dict(layer=layer,
                    host_handoff_present=host_rows is not None,
                    routed_poison_tested=poison_tested,
                    host_static_key=static_key,
                    empty_candidate_rank=empty_candidate_rank,
                    candidates_restricted_here=restrict_candidates,
                    admission_calls=len(admissions),
                    admission_update_none=admissions[-1][0] if admissions else None,
                    admission_new_transfers=admissions[-1][2] if admissions else None,
                    admitted_count=report.get("admitted_count"),
                    cross_publish_needed=publish_needed,
                    deferred_registered=registered,
                    publish_consensus_votes=votes_after,
                    publish_consensus_vote_delta=votes_after - votes_before)

    def plan_pipeline_layer(runtime, layer):
        invalidating_rank = ((generation + layer - 1) % world if second_layer_ffn and label == "ready_reuse" else None)
        invalidated_here = invalidating_rank is not None and rank == invalidating_rank
        if invalidated_here:
            runtime._normal_layout_cache_valid = False
        votes_before = runtime.normal_stage_counters.get("plan_cache_consensus", 0)
        published_before = getattr(runtime, "_cross_published_total", 0)
        runtime.plan(native_only=True)
        votes_after = runtime.normal_stage_counters.get("plan_cache_consensus", 0)
        hit = getattr(runtime, "_normal_plan_last_hit", False)
        assert type(hit) is bool and type(votes_before) is int and type(votes_after) is int
        if invalidating_rank is not None:
            assert not hit, "one-rank invalidation did not force a collective cache miss"
            assert votes_after == votes_before + 1, "cache consensus vote was skipped"
        return dict(layer=layer,
                    invalidating_rank=invalidating_rank,
                    invalidated_here=invalidated_here,
                    plan_cache_hit=hit,
                    plan_cache_votes=votes_after,
                    plan_cache_vote_delta=votes_after - votes_before,
                    published_before=published_before)

    def plan_native_layer(runtime, layer):
        if not root_proposal_reuse_probe:
            return plan_pipeline_layer(runtime, layer)
        planner_before = runtime.planner.plan_counts_calls
        proposal_key = None
        original_key = runtime_module.normal_proposal_key

        def record_key(current, prices):
            nonlocal proposal_key
            proposal_key = original_key(current, prices)
            return proposal_key

        runtime_module.normal_proposal_key = record_key
        try:
            probe = plan_pipeline_layer(runtime, layer)
        finally:
            runtime_module.normal_proposal_key = original_key
        proposal_layers.append(_native_proposal_layer_receipt(runtime, current_normal_root_forward(), proposal_key, planner_before, layer))
        return probe

    buffer_owner = weakref.ref(buffer)

    def observe(target, name, phase, layer=1):
        operation = getattr(target, name)

        def observed(*args, **kwargs):
            before = None
            mark(phase + "_enter", layer=layer)
            if second_layer_ffn and name == "dispatch_b":
                shared = target._get_buffer()
                assert shared is not None and shared is buffer_owner(), \
                    "two dispatchers do not borrow the same native Buffer"
                before = shared.get_normal_dispatch_generation()
                mark("dispatch_generation_ready", layer=layer, native_generation_before=before)
            result = operation(*args, **kwargs)
            mark(phase + "_return", layer=layer)
            if second_layer_ffn and name == "dispatch_b":
                after = shared.get_normal_dispatch_generation()
                if before is not None:
                    assert after == before + 1, "shared native generation did not advance exactly once"
                print("NATIVE_TWO_LAYER_DISPATCH " + json.dumps(
                    dict(rank=rank,
                         layer=layer,
                         buffer_python_id=id(shared),
                         buffer_native_id=id(shared.runtime),
                         generation_before=before,
                         generation_after=after,
                         counter_ring_slots=getattr(shared, "normal_counter_ring_slots", None))),
                      flush=True)
            return result

        setattr(target, name, observed)

    if source_delay_ms > 0:
        allocate_staging = value._cross_server_staging_sets

        def delayed_source_staging(count):
            if rank == 0 and count > 0:
                mark("source_delay", milliseconds=source_delay_ms, source_sets=count)
                time.sleep(source_delay_ms / 1000.)
            return allocate_staging(count)

        value._cross_server_staging_sets = delayed_source_staging

    prepare_normal_gemm_launches(torch.float8_e4m3fn, torch.float8_e4m3fn, value.normal_alignment)
    prepare_normal_quantization()
    next_banks = {name: tensor.clone() for name, tensor in banks.items()}
    gate, up = next_banks["w13_weight"].chunk(2, dim=1)
    gs, us = next_banks["w13_scale"].chunk(2, dim=1)
    parts = ((gate, gs), (up, us), (next_banks["w2_weight"], next_banks["w2_scale"]))
    next_layer = MusaExpertRuntime(buffer,
                                   None,
                                   metadata,
                                   tokens=rows,
                                   chunk_tokens=rows,
                                   experts=world * value.home,
                                   topk=8,
                                   planner_extension=extension,
                                   ffn_mode="fp8",
                                   replica_policy="transfer",
                                   replicas=value.slots - value.home,
                                   fp8_source=tuple((w[:value.home], s[:value.home]) for w, s in parts),
                                   packed_home_w13=(next_banks["w13_weight"][:value.home], next_banks["w13_scale"][:value.home]),
                                   normal_admission=admission,
                                   borrow_native_inputs=True,
                                   reuse_metadata_group=value.reuse_metadata)
    next_layer.home_fp8_weights = tuple((w[:value.home], s[:value.home]) for w, s in parts)
    next_layer.replica_fp8_weights = tuple((w[value.home:], s[value.home:]) for w, s in parts)
    fused = ((next_banks["w13_weight"], next_banks["w13_scale"]), (next_banks["w2_weight"], next_banks["w2_scale"]))
    next_layer.fp8_transfer_banks = (tuple(
        (w[:value.home], s[:value.home]) for w, s in fused), tuple((w[value.home:], s[value.home:]) for w, s in fused))
    next_layer.normal_alignment, next_layer.diagnostic_layer = value.normal_alignment, 2
    next_layer.normal_cross_server_trace = value.normal_cross_server_trace
    next_binding = bind_normal_replica_bank(SimpleNamespace(layer_id=2), next_layer, next_banks)
    next_executor = None
    if second_layer_ffn:
        from dataclasses import replace
        from probeep_runtime.sglang_prefill import OfficialNormalExecutor
        from sglang.srt.layers.moe.utils import DeepEPMode
        next_impl = type(executor.impl)(async_finish=True,
                                        group=metadata,
                                        router_topk=8,
                                        permute_fusion=True,
                                        num_experts=world * value.slots,
                                        num_local_experts=value.slots,
                                        hidden_size=hidden,
                                        params_dtype=torch.bfloat16,
                                        deepep_mode=DeepEPMode.NORMAL)
        next_impl._get_buffer = lambda borrowed=buffer: borrowed
        next_executor = OfficialNormalExecutor.__new__(OfficialNormalExecutor)
        next_executor.runtime, next_executor.bank_binding, next_executor.impl = (next_layer, next_binding, next_impl)
        next_executor.prepared_input = next_executor.input_workspace = None
        next_executor.gpu_replica_cache = None
        next_executor.topk_output, next_executor.runner = executor.topk_output, executor.runner
        next_executor.quant_info = replace(executor.quant_info,
                                           w13_weight=next_banks["w13_weight"],
                                           w2_weight=next_banks["w2_weight"],
                                           w13_scale=next_banks["w13_scale"],
                                           w2_scale=next_banks["w2_scale"])
        next_layer.normal_executor = next_executor
        observe(next_impl, "dispatch_a", "dispatch_a", layer=2)
        observe(next_impl, "dispatch_b", "dispatch_b", layer=2)
        observe(next_impl, "combine_a", "combine_a", layer=2)
        observe(next_impl, "combine_b", "combine_b", layer=2)
    assert all(next_banks[name].data_ptr() != banks[name].data_ptr() for name in banks)
    observe(executor.impl, "dispatch_a", "dispatch_a")
    observe(executor.impl, "dispatch_b", "dispatch_b")
    observe(executor.runner, "run", "ffn")
    observe(executor.impl, "combine_a", "combine_a")
    observe(executor.impl, "combine_b", "combine_b")
    observe(value, "post_normal_cross_migration", "post")

    cpu_source = (((torch.arange(rows) + rank) % 13 - 6).float() / 16).view(rows, 1).expand(rows, hidden).contiguous().bfloat16()
    source = cpu_source.to(device)
    cpu_gates = torch.full((rows, 8), 1 / 8.)
    gates = cpu_gates.to(device)
    base = torch.tensor([0, 128, 1, 129, 2, 130, 3, 131]).repeat(rows, 1)
    ids_device = [base.to(device), (base + 4).to(device)]
    # Prepare immutable GEMM/quant modules and kernels before the cold copy.
    # No migration is admitted or posted by this home-only initialization.
    value._normal_no_migration = True
    value._normal_cross_server_active = False
    value.selected = ids_device[0]
    os.environ["SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE"] = "1"
    mark("home_warmup_enter")
    warmup = executor(source, value.normal_route_ids(), gates)
    value.stream.synchronize()
    assert binding.consumer_complete(value)
    assert not getattr(value, "_cross_pending_batches", ())
    del warmup
    os.environ["SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE"] = "0"
    dist.barrier()

    if root_proposal_reuse_probe:
        assert second_layer_ffn and attention_handoff
        assert value.cache is not next_layer.cache
        for runtime in (value, next_layer):
            runtime.normal_root_forward_provider = current_normal_root_forward
            runtime.planner = _NativePlanCallProxy(runtime.planner)
    from contextlib import nullcontext
    cases = []
    for generation, ids in enumerate(ids_device):
        cpu_ids = base + generation * 4
        expected = reference.ffn_reference(torch, cpu_source, cpu_ids, cpu_gates).double()
        for label in ("cold", "ready_reuse"):
            proposal_layers = []
            root_context = (normal_root_forward_scope(SimpleNamespace(
                top_logprobs_nums=None)) if root_proposal_reuse_probe else nullcontext())
            with root_context as proposal_root:
                if root_proposal_reuse_probe:
                    proposal_root.begin_normal()
                mark("plan_enter", generation=generation, state=label)
                value.stage(source, ids, gates, borrow_inputs=True)
                first_cache_probe = plan_native_layer(value, 1)
                mark("sync_enter", generation=generation, state=label)
                first_sync_contract = sync_pipeline_weights(value, 1)
                value.placement_generation = value.cache.generation
                value.placement_version = value.cache.weight_version
                report = value.normal_admission_report or {}
                routes = value.normal_route_ids()
                mark("executor_enter", generation=generation, state=label, admitted=report["admitted_count"])
                result = executor(source, routes, gates)
                mark("executor_return", generation=generation, state=label, pending=len(getattr(value, "_cross_pending_batches", ())))
                if attention_handoff:
                    assert result.shape == (rows, hidden) and result.dtype == torch.bfloat16
                    assert result.is_contiguous()
                    mark("attention_handoff_enter", generation=generation, state=label)
                    attn_tp_all_gather_into_tensor(attention_output, result)
                    mark("attention_handoff_return", generation=generation, state=label)
                    if second_layer_ffn:
                        mark("attention_reduce_scatter_enter", generation=generation, state=label)
                        attn_tp_reduce_scatter_tensor(attention_scattered, attention_output)
                        mark("attention_reduce_scatter_return", generation=generation, state=label)
                # No event synchronization, CPU tensor read or manual writer drain
                # may intervene between the real FFN/publish and the next plan.
                next_layer.stage(source, ids, gates, borrow_inputs=True)
                mark("next_layer_plan_enter", generation=generation, state=label)
                second_cache_probe = plan_native_layer(next_layer, 2)
                mark("next_layer_plan_return", generation=generation, state=label)
                assert not getattr(value, "_cross_pending_batches", ())
                second_result = None
                second_sync_contract = None
                if second_layer_ffn:
                    mark("second_sync_enter", layer=2, generation=generation, state=label)
                    second_sync_contract = sync_pipeline_weights(next_layer, 2)
                    next_layer.placement_generation = next_layer.cache.generation
                    next_layer.placement_version = next_layer.cache.weight_version
                    second_report = next_layer.normal_admission_report or {}
                    mark("second_sync_return", layer=2, generation=generation, state=label, admitted=second_report["admitted_count"])
                    mark("second_executor_enter",
                         layer=2,
                         generation=generation,
                         state=label,
                         scope="production_stage_plan_sync_512_namespace_original_input")
                    second_routes = next_layer.normal_route_ids()
                    second_result = next_executor(source, second_routes, gates)
                    mark("second_executor_return", layer=2, generation=generation, state=label)

            # The collective and its blocking metadata read are now complete.
            # Only this safe boundary may inspect numerical/copy evidence.
            value.stream.synchronize()
            actual = result.cpu().double()
            relative_l2 = float((actual - expected).norm() / expected.norm().clamp_min(1e-6))
            assert bool(torch.isfinite(actual).all()) and relative_l2 <= .015
            assert binding.consumer_complete(value)
            second_relative_l2 = None
            if second_layer_ffn:
                second_actual = second_result.cpu().double()
                second_relative_l2 = float((second_actual - expected).norm() / expected.norm().clamp_min(1e-6))
                assert bool(torch.isfinite(second_actual).all()) and second_relative_l2 <= .015
                assert next_binding.consumer_complete(next_layer)
                assert not getattr(next_layer, "_cross_pending_batches", ())
            if attention_handoff:
                local_start = attention_ranks.index(rank) * rows
                assert torch.equal(attention_output[local_start:local_start + rows].cpu(),
                                   result.cpu()), "attention handoff changed the local source rows"
                if second_layer_ffn:
                    assert torch.equal(attention_scattered.cpu(), result.cpu() * 4), \
                        "attention reduce-scatter changed the source contribution"
            migrated = int(((routes // value.slots) != (ids // value.home)).sum().item())
            if label == "ready_reuse":
                if first_sync_contract["candidates_restricted_here"]:
                    assert migrated == 0, "empty local admission used a replica"
                else:
                    assert migrated > 0, "completed copies have no actual replica execution"
                if second_layer_ffn:
                    second_migrated = int(((second_routes // next_layer.slots) != (ids // next_layer.home)).sum().item())
                    if second_sync_contract["candidates_restricted_here"]:
                        assert second_migrated == 0, "second empty local admission used a replica"
                    else:
                        assert second_migrated > 0, "second completed copies have no actual replica execution"
            ready_slots = 0
            for slot, expert in enumerate(value.cache.residents[rank]):
                if expert < 0 or not value._cross_slot_ready(rank, value.home + slot, expert=expert, weight_version=0):
                    continue
                ready_slots += 1
                for part, (packed, scale) in enumerate(value.replica_fp8_weights):
                    assert bool((packed[slot].float() == 1).all())
                    coefficient = ((1 + expert % 4 / 4) / hidden if part < 2 else (1 + expert % 3 / 4) / intermediate)
                    assert bool((scale[slot] == coefficient).all()), "replica scale differs"
            for runtime, probe in ((value, first_cache_probe), (next_layer, second_cache_probe)):
                probe["new_publications"] = (getattr(runtime, "_cross_published_total", 0) - probe.pop("published_before"))
                if second_layer_ffn and label == "ready_reuse":
                    assert probe["new_publications"] == 0, "cache invalidation recopied resident weights"
            record = dict(generation=generation,
                          state=label,
                          relative_l2=relative_l2,
                          relative_l2_limit=.015,
                          actual_migrated_routes=migrated,
                          ready_slots=ready_slots,
                          metadata_errors=0,
                          attention_handoff=attention_handoff,
                          second_layer_ffn=second_layer_ffn,
                          second_relative_l2=second_relative_l2,
                          route_map_publications=[route_map_metadata(value, 1),
                                                  route_map_metadata(next_layer, 2)],
                          host_handoffs=[first_sync_contract] + ([second_sync_contract] if second_layer_ffn else []),
                          plan_cache_consensus=[first_cache_probe, second_cache_probe])
            if root_proposal_reuse_probe:
                assert current_normal_root_forward() is None, "proposal root leaked into later fixtures"
                assert len(proposal_layers) == 2
                if proposal_layers[1]["root_proposal_hit"]:
                    producer_pointers = {row["data_ptr"] for row in proposal_layers[0]["producer_borrowed"].values()}
                    consumer_pointers = {row["data_ptr"] for row in proposal_layers[1]["consumer_private"].values()}
                    assert not producer_pointers & consumer_pointers, "consumer placement borrows the producer tables"
                    assert proposal_layers[0]["snapshot"] == proposal_layers[1]["snapshot"]
                assert first_sync_contract["admission_calls"] == second_sync_contract["admission_calls"] == 1
                record["root_proposal_reuse"] = dict(
                    layers=proposal_layers,
                    root_generation=proposal_root.generation,
                    actual_plan_counts_calls=sum(row["actual_plan_counts_calls"] for row in proposal_layers),
                    per_layer_admission_calls=[first_sync_contract["admission_calls"], second_sync_contract["admission_calls"]],
                    layer_weights_and_cache_independent=True,
                    scope="logical_proposal_only_actual_two_layer_FFN_original_precision")
                print("NATIVE_ROOT_PROPOSAL_REUSE_CASE_PASS " +
                      json.dumps(dict(rank=rank, generation=generation, state=label, **record["root_proposal_reuse"])),
                      flush=True)
            cases.append(record)
            print("NATIVE_MIGRATION_CASE_PASS " + json.dumps(dict(rank=rank, **record)), flush=True)
            dist.barrier()
    copied = int(getattr(value, "_cross_reaped_bytes", 0))
    consecutive_result = None
    if second_layer_ffn:
        consecutive_result = native_consecutive_forward_contract(value, executor, binding, reference, rank, world, device, rows, hidden,
                                                                 cpu_source)
        cases[-1]["consecutive_forwards"] = consecutive_result
    probe_result = None
    if cross_owner_route_probe:
        probe_result = native_cross_owner_route_contract(value, executor, binding, reference, rank, world, device, rows, hidden,
                                                         intermediate, cpu_source, cpu_gates)
        cases[-1]["cross_owner_route_probe"] = probe_result
    next_layer.buffer = None
    if next_executor is not None:
        next_executor.impl._get_buffer = None
        next_layer.normal_executor = None
    print("NATIVE_MIGRATION_PIPELINE_PASS " + json.dumps(
        dict(rank=rank,
             cases=len(cases),
             bytes=copied,
             hidden=hidden,
             intermediate=intermediate,
             home=value.home,
             slots=value.slots,
             topk=8,
             route_map_publications=cases[-1]["route_map_publications"],
             host_handoffs=cases[-1]["host_handoffs"],
             plan_cache_consensus=cases[-1]["plan_cache_consensus"],
             root_proposal_reuse_probe=root_proposal_reuse_probe,
             cross_owner_route_probe=probe_result,
             consecutive_forwards=consecutive_result,
             rows=rows,
             scope="full_sized_native_FFN_publish_next_metadata_not_model_or_performance")),
          flush=True)
    return cases, copied


def native_contract_sources(candidate_root, expected_native_sha=None):
    """Keep the declared native owner ahead of the ProbeEP source package."""
    import importlib
    root = Path(candidate_root).resolve()
    declared = os.environ.get("PROBEEP_MT_DEEPEP_CANDIDATE")
    native_root = Path(declared).resolve() if declared else None
    if expected_native_sha is not None:
        if (len(expected_native_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_native_sha)):
            raise ValueError("expected native SHA must be a lowercase SHA256")
        if native_root is None:
            raise ValueError("verified native FFN requires PROBEEP_MT_DEEPEP_CANDIDATE")
    priority = ([str(native_root)] if native_root is not None else []) + [str(root)]
    sys.path[:] = priority + [path for path in sys.path if path not in priority]
    deep_ep = importlib.import_module("deep_ep")
    native = importlib.import_module("deep_ep_cpp")
    wrapper_path, native_path = Path(deep_ep.__file__).resolve(), Path(native.__file__).resolve()
    digest = hashlib.sha256(native_path.read_bytes()).hexdigest()
    if native_root is not None and (wrapper_path != native_root / "deep_ep/__init__.py" or native_path.parent != native_root):
        raise RuntimeError("DeepEP wrapper/native did not resolve to the declared native owner")
    if expected_native_sha is not None and digest != expected_native_sha:
        raise RuntimeError("loaded DeepEP native SHA differs from the declared owner SHA")
    receipt = dict(rank=int(os.environ["RANK"]) if "RANK" in os.environ else None,
                   source_root=str(root),
                   native_root=None if native_root is None else str(native_root),
                   wrapper_path=str(wrapper_path),
                   native_path=str(native_path),
                   native_sha256=digest)
    print("NATIVE_FFN_IMPORT_RECEIPT " + json.dumps(receipt), flush=True)
    return root, deep_ep, receipt


def native_ffn_contract(candidate_root,
                        reference_source,
                        deepep_config,
                        output,
                        marker_bench=False,
                        certificate_mode=False,
                        migration_pipeline=False,
                        expected_native_sha=None,
                        source_delay_ms=0,
                        attention_handoff=False,
                        second_layer_ffn=False,
                        cross_owner_route_probe=False,
                        layout_gate_mirror_probe=False,
                        root_proposal_reuse_probe=False,
                        counts_host_handoff_probe=False,
                        native_stage_ab_rows=None,
                        native_stage_ab_profile="two_owner"):
    """Actual native FFN correctness/lifetime, not model weights or A/B timing."""
    from types import SimpleNamespace
    import importlib.util
    import inspect
    import math
    import torch_musa  # noqa: F401

    if migration_pipeline:
        assert torch.is_inference_mode_enabled(), "migration pipeline must match model inference mode"
    root, deep_ep, import_receipt = native_contract_sources(candidate_root, expected_native_sha)
    local = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local)
    from probeep_runtime.musa_experts import MusaExpertRuntime
    from probeep_runtime.replica_cache import ReplicaCache
    from probeep_runtime.sglang_prefill import bind_normal_replica_bank, OfficialNormalExecutor
    import probeep_runtime.musa_experts as runtime_module
    from sglang.srt.distributed.parallel_state import (init_distributed_environment, initialize_model_parallel, get_tp_group,
                                                       destroy_model_parallel, destroy_distributed_environment)
    from sglang.srt.layers.moe.utils import (initialize_moe_config, MoeRunnerBackend, DeepEPMode)
    from sglang.srt.layers.dp_attention import initialize_dp_attention, set_dp_buffer_len
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher.deepep import (_DeepEPDispatcherImplNormal, DeepEPConfig)
    if second_layer_ffn or native_stage_ab_rows is not None:
        from probeep_runtime.sglang_prefill import _install_normal_receive_consumers
        _install_normal_receive_consumers(_DeepEPDispatcherImplNormal)
        assert getattr(_DeepEPDispatcherImplNormal.dispatch_b, "_probeep_receive_consumers", False)
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_context
    server_context = get_context().override_server_args(deepep_dispatcher_output_dtype="fp8")
    server_context.install()
    assert Path(runtime_module.__file__).resolve().parent == root / "probeep_runtime"
    assert deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
    assert not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
    os.environ["PROBEEP_CROSS_SERVER_ASYNC"] = "1"
    os.environ["PROBEEP_CROSS_SERVER_OFF_FILE"] = ""
    os.environ["DEEPEP_RANKS_PER_SERVER"] = "8"
    if migration_pipeline:
        os.environ["PROBEEP_CROSS_SERVER_MIGRATION"] = "1"
        os.environ["PROBEEP_CROSS_SERVER_DIRECT_P2P"] = "1"
        os.environ["PROBEEP_CROSS_SERVER_DERIVE_PLACEMENT"] = "1"
    if certificate_mode:
        os.environ["PROBEEP_NORMAL_ASYNC_WEIGHT_TRANSFER"] = "0"
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 16
    device = torch.device(f"musa:{local}")
    initialize_moe_config(
        SimpleNamespace(moe_a2a_backend="deepep",
                        moe_runner_backend="deep_gemm",
                        speculative_moe_runner_backend=None,
                        speculative_moe_a2a_backend=None,
                        deepep_mode="normal",
                        deepep_config=str(deepep_config),
                        enable_two_batch_overlap=False,
                        enable_single_batch_overlap=False,
                        tbo_token_distribution_threshold=.48,
                        disable_flashinfer_cutlass_moe_fp4_allgather=False,
                        quantization="fp8"))
    init_distributed_environment(world_size=world, rank=rank, local_rank=local, backend="mccl", timeout=120)
    initialize_model_parallel(tensor_model_parallel_size=16, expert_model_parallel_size=16, attention_data_parallel_size=4, backend="mccl")
    hidden, intermediate, home = 4096, 2048, 16
    slots, rows = (32, native_stage_ab_rows or 227) if migration_pipeline else (17, 32)
    initialize_dp_attention(
        SimpleNamespace(enable_dp_attention=True, dp_size=4, attn_cp_size=1, elastic_ep_backend=None, max_ep_size=0, device=str(device)),
        SimpleNamespace(hf_config=SimpleNamespace(), hidden_size=hidden, dtype=torch.bfloat16))
    set_dp_buffer_len(rows * 4, rows, True, [rows] * 4)
    metadata = get_tp_group().device_group
    if layout_gate_mirror_probe or counts_host_handoff_probe:
        assert migration_pipeline, "layout gate mirror probe requires the native distributed owner"
        setup_stream = torch.musa.current_stream(device)
        default_stream = torch.musa.default_stream(device)
        consumer_stream = torch.musa.Stream(device=device)
        assert int(consumer_stream.musa_stream) not in (int(setup_stream.musa_stream), int(default_stream.musa_stream))
        consumer_stream.wait_stream(setup_stream)
        with torch.musa.stream(consumer_stream):
            if counts_host_handoff_probe:
                result = native_counts_host_handoff_contract(metadata, device, rank, world)
            else:
                result = native_layout_gate_mirror_contract(metadata, device, rank, world, failure_output=output)
        result["streams"] = dict(setup_raw=int(setup_stream.musa_stream),
                                 default_raw=int(default_stream.musa_stream),
                                 consumer_raw=int(consumer_stream.musa_stream))
        destroy_model_parallel()
        destroy_distributed_environment()
        server_context.restore()
        evidence = dict(scope="counts_handoff_only_no_Buffer_weights_FFN_or_model"
                        if counts_host_handoff_probe else "layout_gate_only_no_Buffer_weights_FFN_or_model",
                        rank=rank,
                        import_receipt=import_receipt)
        evidence["counts_host_handoff" if counts_host_handoff_probe else "layout_gate_mirror"] = result
        with Path(output + f".rank{rank}.json").open("x") as handle:
            json.dump(evidence, handle, indent=2)
        return
    if native_stage_ab_rows is not None:
        stage_extension = importlib.import_module("probeep_sglang_mimo_cpp")
        capacity = int(os.environ.get("PROBEEP_MUSA_PLANNER_CAPACITY", "2048"))
        if stage_extension.get_planner_config()["max_tokens"] < max(capacity, rows):
            raise RuntimeError("stage A/B rows/capacity exceed the pinned native planner")
    config = DeepEPConfig.get_instance()
    nvl = max(c.get_nvl_buffer_size_hint(hidden * 2, world) for c in (config.normal_dispatch_config, config.normal_combine_config))
    rdma = max(c.get_rdma_buffer_size_hint(hidden * 2, world) for c in (config.normal_dispatch_config, config.normal_combine_config))
    spec = importlib.util.spec_from_file_location("native_ffn_existing_reference", reference_source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    buffer_group = metadata if second_layer_ffn or native_stage_ab_rows is not None else dist.group.WORLD
    print("NATIVE_FFN_SETUP " + json.dumps({
        "rank": rank,
        "nvl_bytes": nvl,
        "rdma_bytes": rdma,
        "hidden": hidden,
        "intermediate": intermediate,
        "home": home,
        "slots": slots,
        "topk": 8,
        "buffer_group_backend": str(dist.get_backend(buffer_group)),
        "buffer_group_ranks": dist.get_process_group_ranks(buffer_group),
        "inference_mode_enabled": torch.is_inference_mode_enabled()
    }),
          flush=True)
    buffer = deep_ep.Buffer(buffer_group,
                            nvl,
                            rdma,
                            low_latency_mode=False,
                            num_qps_per_rank=config.num_sms,
                            **reference.buffer_lifetime_options(deep_ep.Buffer))
    banks = {
        "w13_weight": torch.empty((slots, 2 * intermediate, hidden), dtype=torch.float8_e4m3fn, device=device),
        "w2_weight": torch.empty((slots, hidden, intermediate), dtype=torch.float8_e4m3fn, device=device),
        "w13_scale": torch.zeros((slots, 2 * intermediate // 128, hidden // 128), device=device),
        "w2_scale": torch.zeros((slots, hidden // 128, intermediate // 128), device=device)
    }
    one = int(torch.ones(1, device=device).to(torch.float8_e4m3fn).view(torch.uint8).item())
    for name in ("w13_weight", "w2_weight"):
        banks[name].view(torch.uint8).zero_()
        banks[name][:home].view(torch.uint8).fill_(one)
    experts = torch.arange(rank * home, (rank + 1) * home, device=device)
    banks["w13_scale"][:home].copy_(((1 + (experts % 4).float() / 4) / hidden).view(home, 1, 1))
    banks["w2_scale"][:home].copy_(((1 + (experts % 3).float() / 4) / intermediate).view(home, 1, 1))
    gate, up = banks["w13_weight"].chunk(2, dim=1)
    gs, us = banks["w13_scale"].chunk(2, dim=1)
    parts = ((gate, gs), (up, us), (banks["w2_weight"], banks["w2_scale"]))
    if certificate_mode or migration_pipeline:
        import importlib
        extension = importlib.import_module("probeep_sglang_mimo_cpp")
        assert extension.get_balanced_world_size() == world
        admission = None
        if migration_pipeline:
            profile = json.loads(Path(os.environ["PROBEEP_NORMAL_ADMISSION_PROFILE"]).read_text())
            admission = dict(profile["surfaces"]["world16"]["costs"], horizon=4, ranks_per_node=8)
        value = MusaExpertRuntime(buffer,
                                  None,
                                  metadata,
                                  tokens=rows,
                                  chunk_tokens=rows,
                                  experts=world * home,
                                  topk=8,
                                  planner_extension=extension,
                                  ffn_mode="fp8",
                                  replica_policy="transfer",
                                  replicas=slots - home,
                                  fp8_source=tuple((w[:home], s[:home]) for w, s in parts),
                                  packed_home_w13=(banks["w13_weight"][:home], banks["w13_scale"][:home]),
                                  borrow_native_inputs=True,
                                  replan_interval=1 if migration_pipeline else 4,
                                  reuse_metadata_group=get_tp_group().cpu_group,
                                  normal_admission=admission)
    else:
        value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.world, value.home, value.slots, value.rank = world, home, slots, rank
    value.device, value.stream, value.metadata = device, torch.musa.current_stream(), metadata
    value.reuse_metadata = get_tp_group().cpu_group
    if migration_pipeline:
        value.normal_alignment, value.diagnostic_layer = deep_gemm_wrapper.DEEPGEMM_BLOCK_M, 1
    value.home_fp8_weights = tuple((w[:home], s[:home]) for w, s in parts)
    value.replica_fp8_weights = tuple((w[home:], s[home:]) for w, s in parts)
    fused = ((banks["w13_weight"], banks["w13_scale"]), (banks["w2_weight"], banks["w2_scale"]))
    value.fp8_transfer_banks = (tuple((w[:home], s[:home]) for w, s in fused), tuple((w[home:], s[home:]) for w, s in fused))
    if certificate_mode:
        from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
        unit_layer = DeepEPMoE.__new__(DeepEPMoE)
        torch.nn.Module.__init__(unit_layer)
        unit_layer.layer_id = 1
    else:
        unit_layer = SimpleNamespace(layer_id=1)
    binding = bind_normal_replica_bank(unit_layer, value, banks)
    value.weight_ipc = value.gpu_replica_cache = value.normal_prefetch_cache = None
    value.fp8_transfer_storage = value.fp8_weights = None
    value.fp8_weight_p2p, value.packed_replica_transfer = True, False
    value.pending_requests = []
    value.normal_event_timeline_enabled = False
    value.normal_weight_pending_update = None
    value._normal_cross_server_active = True
    value._normal_cross_admitted = None
    value.normal_cross_server_trace = bool(migration_pipeline)
    value.normal_route_ns = dict(owner=0, slots=0, map=0, cached=0)
    if not certificate_mode and not migration_pipeline:
        value.cache = ReplicaCache(world, home, slots - home)
    value.normal_executor = object()
    copied = 0
    if not migration_pipeline:
        requested = [[-1] for _ in range(world)]
        requested[8][0] = 0
        value.cache.commit(value.cache.prepare(requested, 0))
        value.placement_generation, value.placement_version = value.cache.generation, 0
        value._cross_publish_weight_version = 0
        plan = ((8, home, 0), )
        value._global_cross_transfers = lambda: plan
        value.stream.synchronize()
        dist.barrier()
        copied = value._publish_cross_server_pairs(plan)
        deadline = time.monotonic() + 30.
        while value._cross_pending_batches:
            if time.monotonic() > deadline:
                raise RuntimeError("real FFN unit weight publication stalled")
            copied += value._reap_cross_server_publishes()
            time.sleep(.001)
        if rank == 8:
            assert copied == 25171968 and value._cross_ready_experts == {(8, home): (0, 0)}
    runner = MoeRunner(
        MoeRunnerBackend.DEEP_GEMM,
        MoeRunnerConfig(num_experts=world * slots,
                        num_local_experts=slots,
                        hidden_size=hidden,
                        intermediate_size_per_partition=intermediate,
                        layer_id=1,
                        top_k=8,
                        params_dtype=torch.bfloat16,
                        activation="silu",
                        is_gated=True,
                        gate_up_interleaved=False))
    assert runner.fused_func is None, "unexpected alternate runner path; do not disable it"
    runner.use_contiguous_gemm = True
    runner.contiguous_gemm_block_m = deep_gemm_wrapper.DEEPGEMM_BLOCK_M
    impl = _DeepEPDispatcherImplNormal(async_finish=True,
                                       group=metadata,
                                       router_topk=8,
                                       permute_fusion=True,
                                       num_experts=world * slots,
                                       num_local_experts=slots,
                                       hidden_size=hidden,
                                       params_dtype=torch.bfloat16,
                                       deepep_mode=DeepEPMode.NORMAL)
    assert impl.use_fp8
    impl._get_buffer = lambda borrowed=buffer: borrowed
    received = []
    dispatch_b = impl.dispatch_b

    def observed_dispatch(*args, **kwargs):
        result = dispatch_b(*args, **kwargs)
        received.append((result.topk_ids.detach().clone(), list(result.num_recv_tokens_per_expert)))
        return result

    impl.dispatch_b = observed_dispatch
    executor = OfficialNormalExecutor.__new__(OfficialNormalExecutor)
    executor.runtime, executor.bank_binding, executor.impl = value, binding, impl
    executor.prepared_input = executor.input_workspace = None
    executor.gpu_replica_cache = None
    executor.topk_output = StandardTopKOutput
    executor.runner = runner
    executor.quant_info = DeepGemmMoeQuantInfo(w13_weight=banks["w13_weight"],
                                               w2_weight=banks["w2_weight"],
                                               w13_scale=banks["w13_scale"],
                                               w2_scale=banks["w2_scale"],
                                               use_fp8=True,
                                               block_shape=[128, 128])
    value.normal_executor = executor
    registry = None
    held_observations = []
    if certificate_mode:
        from probeep_runtime.placement_reuse import BatchPlacementRegistry, current_batch_placement_execution
        unit_model = torch.nn.Module()
        unit_model.add_module("moe", unit_layer)
        registry = BatchPlacementRegistry(unit_model, DeepEPMoE, lambda layer: value, metadata, get_tp_group().cpu_group)
        original_run = runner.run

        def observed_run(dispatch, quant):
            active = current_batch_placement_execution()
            if active is not None:
                assert binding.access.get("batch_certificate") is not None
                assert binding.access.get("reader") is not None
                assert value.cache._batch_freeze is not None
                try:
                    value.cache.invalidate()
                except RuntimeError as error:
                    assert "frozen" in str(error)
                else:
                    raise AssertionError("native FFN lost its metadata freeze")
                held_observations.append(True)
            return original_run(dispatch, quant)

        runner.run = observed_run
    cases = []
    for label, masked in (() if migration_pipeline else (("warmup", False), ("hot", False), ("masked", True))):
        os.environ["SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE"] = "1" if label == "warmup" else "0"
        assert bool(envs.SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE.get()) == (label == "warmup")
        cpu_source = (((torch.arange(rows) + rank) % 13 - 6).float() / 16).view(rows, 1).expand(rows, hidden).contiguous().bfloat16()
        cpu_ids = torch.arange(8).repeat(rows, 1)
        cpu_gates = torch.full((rows, 8), 1 / 8.)
        if masked:
            cpu_ids[-1].fill_(-1)
            cpu_ids[0, -1] = -1
        expected = reference.ffn_reference(torch, cpu_source, cpu_ids, cpu_gates)
        value.tokens = rows
        value.selected = cpu_ids.to(device)
        value.routed = torch.empty_like(value.selected)
        value._route_resident_cross_layout(value.selected)
        print("NATIVE_FFN_BEFORE " + json.dumps({"rank": rank, "masked": masked}), flush=True)
        if registry is None:
            output_tensor = executor(cpu_source.to(device), value.normal_route_ids(), cpu_gates.to(device))
        else:
            batch_number = {"warmup": 1, "hot": 2, "masked": 3}[label]

            def native_root(batch_number=batch_number, cpu_gates=cpu_gates, cpu_source=cpu_source):
                active = current_batch_placement_execution()
                if active is None:
                    return executor(cpu_source.to(device), value.normal_route_ids(), cpu_gates.to(device))
                options = active.runtime_options(value, batch_id=batch_number, layer_id=1)
                result, moved = value.forward(cpu_source.to(device),
                                              value.selected,
                                              cpu_gates.to(device),
                                              weight_version=0,
                                              native_forward=executor,
                                              normal_gate_decision=False,
                                              **options)
                assert moved == 0
                return result

            output_tensor = registry.run(batch_number, native_root, shape_key=("native_unit", rows, hidden, 8))
            if label == "warmup":
                # Unit seam: the fixture is already admitted/copied. Record the
                # successful direct native warmup; no admission/profit verdict.
                value.eager_forward_count += 1
                value.placement_age = 1
            else:
                assert registry.last_flags == (True, )
                assert registry.last_execution.state == "finished"
                assert value.cache._batch_freeze is None
        assert binding.access.get("reader") is None and binding.access.get("pending")
        value.stream.synchronize()  # correctness drain only, not performance timing
        assert binding.consumer_complete(value)
        actual = output_tensor.cpu().double()
        reference_cpu = expected.double()
        error = float((actual - reference_cpu).norm() / reference_cpu.norm().clamp_min(1e-6))
        assert bool(torch.isfinite(actual).all()) and math.isfinite(error) and error <= .015
        ids, padded = received[-1]
        replica_rows = int((ids == home).sum().item())
        if rank == 8:
            assert replica_rows > 0 and padded[home] >= replica_rows
        else:
            assert replica_rows == 0
        assert impl.handle is None
        result_case = {
            "masked": masked,
            "relative_l2": error,
            "received_replica_rows": replica_rows,
            "padded_replica_rows": padded[home],
            "formal_consumer_complete": True,
            "precompile_barriers": label == "warmup"
        }
        if label != "warmup":
            cases.append(result_case)
        print("NATIVE_FFN_CASE_PASS " + json.dumps({"rank": rank, "label": label, **result_case}), flush=True)
        dist.barrier()
    consumer_streams = None
    if migration_pipeline:
        from contextlib import nullcontext
        consumer_context = nullcontext()
        if second_layer_ffn or native_stage_ab_rows is not None:
            setup_stream = torch.musa.current_stream(device)
            default_stream = torch.musa.default_stream(device)
            consumer_stream = torch.musa.Stream(device=device)
            consumer_stream.wait_stream(setup_stream)
            value.stream = consumer_stream
            consumer_streams = dict(setup_raw=int(setup_stream.musa_stream),
                                    default_raw=int(default_stream.musa_stream),
                                    consumer_raw=int(consumer_stream.musa_stream))
            assert consumer_streams["consumer_raw"] not in (
                consumer_streams["default_raw"], consumer_streams["setup_raw"]), \
                "two-layer fixture must use an independent non-default model consumer stream"
            print("NATIVE_FFN_CONSUMER_STREAM " + json.dumps(dict(rank=rank, **consumer_streams)), flush=True)
            consumer_context = torch.musa.stream(consumer_stream)
        with consumer_context:
            if native_stage_ab_rows is not None:
                # Keep correctness-only topk clone/stdout observers outside the ROI.
                impl.dispatch_b = dispatch_b
                cases, copied = native_stage_ab_contract(value,
                                                         executor,
                                                         binding,
                                                         banks,
                                                         buffer,
                                                         metadata,
                                                         reference,
                                                         rank,
                                                         world,
                                                         device,
                                                         rows,
                                                         hidden,
                                                         intermediate,
                                                         route_profile=native_stage_ab_profile)
            else:
                cases, copied = native_migration_pipeline_contract(value,
                                                                   executor,
                                                                   binding,
                                                                   banks,
                                                                   buffer,
                                                                   metadata,
                                                                   extension,
                                                                   admission,
                                                                   reference,
                                                                   rank,
                                                                   world,
                                                                   device,
                                                                   rows,
                                                                   hidden,
                                                                   intermediate,
                                                                   source_delay_ms=source_delay_ms,
                                                                   attention_handoff=attention_handoff,
                                                                   second_layer_ffn=second_layer_ffn,
                                                                   cross_owner_route_probe=cross_owner_route_probe,
                                                                   root_proposal_reuse_probe=root_proposal_reuse_probe)
    assert not value._cross_pending_batches and binding.consumer_complete(value)
    if certificate_mode:
        assert held_observations == [True, True]
        assert registry.certified_batches == 2 and registry.legacy_batches == 1
        value.buffer = None
    if migration_pipeline:
        value.buffer = None
    import gc
    import weakref
    wrapper_ref = weakref.ref(buffer)
    native_ref = weakref.ref(buffer.runtime)
    impl._get_buffer = None  # remove the unit's borrowed-buffer provider
    del buffer
    gc.collect()
    assert wrapper_ref() is None, "unit still retains the borrowed DeepEP buffer"
    assert native_ref() is None, "unit still retains the native DeepEP runtime"
    dist.barrier()
    marker_result = event_marker_bench(value.stream) if marker_bench else None
    evidence = {
        "scope": ("native_official_DeepEP_ProbeEP_stage_AB_diagnostic_not_model"
                  if native_stage_ab_rows is not None else "full_sized_native_FFN_async_publish_next_layer_metadata_not_model_or_AB"
                  if migration_pipeline else "real_normal_DeepEP_MoeRunner_MATE_FP8_and_formal_lifetime_not_model_or_AB"),
        "rank":
        rank,
        "world":
        world,
        "hidden":
        hidden,
        "intermediate":
        intermediate,
        "inference_mode_enabled":
        torch.is_inference_mode_enabled(),
        "source_delay_ms":
        source_delay_ms,
        "native_stage_ab_rows":
        native_stage_ab_rows,
        "native_stage_ab_profile":
        native_stage_ab_profile if native_stage_ab_rows is not None else None,
        "attention_handoff":
        attention_handoff,
        "second_layer_ffn":
        second_layer_ffn,
        "root_proposal_reuse_probe":
        root_proposal_reuse_probe,
        "cross_owner_route_probe":
        cross_owner_route_probe,
        "second_layer_mode": ("production_stage_plan_sync_512_namespace_original_input" if second_layer_ffn else None),
        "consumer_streams":
        consumer_streams,
        "buffer_group_backend":
        str(dist.get_backend(buffer_group)),
        "buffer_group_ranks":
        dist.get_process_group_ranks(buffer_group),
        "receive_consumer_patch":
        bool(getattr(_DeepEPDispatcherImplNormal.dispatch_b, "_probeep_receive_consumers", False)),
        "home":
        home,
        "slots":
        slots,
        "topk":
        8,
        "rows":
        rows,
        "cases":
        cases,
        "unique_native_payload_bytes":
        copied,
        "buffer_release":
        "python_and_native_weakrefs_cleared_after_consumer",
        "buffer_wrapper_released":
        True,
        "native_runtime_released":
        True,
        "weights":
        "expert_dependent_dense_diagnostic_not_checkpoint",
        "relative_l2_limit":
        .015,
        "event_marker_component":
        marker_result,
        "native_certificate_mode":
        certificate_mode,
        "native_migration_pipeline":
        migration_pipeline,
        "certificate_entry":
        "explicit_one_layer_unit_registry_not_ModelRunner" if certificate_mode else None,
        "held_FFN_observations":
        len(held_observations),
        "constructor": ("actual_runtime_and_CountsPlanner" if certificate_mode or migration_pipeline else "runtime_new_fixture"),
        "plan_scope": ("production_stage_plan_sync_with_original_cost_profile"
                       if migration_pipeline else "given_legal_after_admission_fixture_not_admission_or_profit"),
        "warmup_state_seam":
        "successful_direct_native_call_count" if certificate_mode else None,
        "warmup_precompile_barriers_only":
        True,
        "dispatcher":
        type(impl).__name__,
        "runner_core":
        type(runner.runner_core).__name__,
        "dispatcher_sha256":
        hashlib.sha256(Path(inspect.getfile(type(impl))).read_bytes()).hexdigest(),
        "runner_sha256":
        hashlib.sha256(Path(inspect.getfile(MoeRunner)).read_bytes()).hexdigest(),
        "runtime_sha256":
        hashlib.sha256(Path(runtime_module.__file__).read_bytes()).hexdigest()
    }
    evidence["import_receipt"] = import_receipt
    destroy_model_parallel()
    destroy_distributed_environment()
    server_context.restore()
    with Path(output + f".rank{rank}.json").open("x") as f:
        json.dump(evidence, f, indent=2)
    print("NATIVE_FFN_CONTRACT_PASS " + json.dumps({"rank": rank}), flush=True)


def certificate_gloo_contract(source_path, output):
    import ast
    import importlib.util
    from types import SimpleNamespace
    text = Path(source_path).read_text()
    tree = ast.parse(text)
    names = {
        "BatchPlacementCertificate", "BatchPlacementManifest", "collect_normal_moe_layer_ids", "BatchPlacementExecution",
        "current_batch_placement_execution", "BatchPlacementRegistry"
    }
    nodes = [
        n for n in tree.body if (isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names) or (isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_batch_execution" for t in n.targets))
    ]
    scope = {
        "torch": torch,
        "__name__": __name__,
        "ContextVar": __import__("contextvars").ContextVar,
        "dataclass": __import__("dataclasses").dataclass,
        "field": __import__("dataclasses").field,
        "dist": dist
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "actual-batch-certificate", "exec"), scope)
    validator_source = Path(source_path).with_name("musa_experts.py").read_text()
    validator_node = next(n for n in ast.parse(validator_source).body
                          if isinstance(n, ast.FunctionDef) and n.name == "validate_reuse_metadata_group")
    exec(compile(ast.Module(body=[validator_node], type_ignores=[]), "actual-EP-group-validator", "exec"), scope)
    Certificate = scope["BatchPlacementCertificate"]
    Manifest = scope["BatchPlacementManifest"]
    validator = scope["validate_reuse_metadata_group"]
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2

    cache_spec = importlib.util.spec_from_file_location("certificate_actual_cache", Path(source_path).with_name("replica_cache.py"))
    cache_module = importlib.util.module_from_spec(cache_spec)
    sys.modules[cache_spec.name] = cache_module
    cache_spec.loader.exec_module(cache_module)
    ReplicaCache = cache_module.ReplicaCache
    runtime_source = Path(source_path).with_name("sglang_prefill.py").read_text()
    binding_nodes = [
        n for n in ast.parse(runtime_source).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in {"NormalReplicaBankBinding", "bind_normal_replica_bank"}
    ]
    binding_scope = {
        "torch": torch,
        "dataclass": __import__("dataclasses").dataclass,
        "field": __import__("dataclasses").field,
        "__name__": __name__
    }
    exec(compile(ast.Module(body=binding_nodes, type_ignores=[]), "actual-bank-binding", "exec"), binding_scope)
    bind_fn = binding_scope["bind_normal_replica_bank"]

    def make_runtime():
        runtime = SimpleNamespace(normal_bank_binding=None,
                                  world=2,
                                  home=2,
                                  slots=4,
                                  hidden=128,
                                  intermediate=256,
                                  tokens=8,
                                  topk=2,
                                  ffn_mode="fp8",
                                  data_graph=None,
                                  normal_prefetch_cache=None,
                                  normal_async_weight_transfer_enabled=False,
                                  normal_prepare_input_overlap=False,
                                  replan_interval=4,
                                  placement_age=1,
                                  eager_forward_count=2,
                                  planner=object(),
                                  _cross_pending_batches=[],
                                  normal_weight_pending_requests=[],
                                  normal_weight_pending_update=None,
                                  placement_generation=7,
                                  placement_version=3)
        runtime.cache = ReplicaCache(2, 2, 2)
        for _ in range(7):
            runtime.cache.commit(runtime.cache.prepare([[2, -1], [-1, -1]], 3))
        banks = {
            "w13_weight": torch.empty((4, 512, 128), dtype=torch.float8_e4m3fn),
            "w13_scale": torch.ones((4, 4, 1)),
            "w2_weight": torch.empty((4, 128, 256), dtype=torch.float8_e4m3fn),
            "w2_scale": torch.ones((4, 1, 2))
        }
        gate, up = banks["w13_weight"].chunk(2, dim=1)
        gs, us = banks["w13_scale"].chunk(2, dim=1)
        parts = ((gate, gs), (up, us), (banks["w2_weight"], banks["w2_scale"]))
        runtime.home_fp8_weights = tuple((w[:2], s[:2]) for w, s in parts)
        runtime.replica_fp8_weights = tuple((w[2:], s[2:]) for w, s in parts)
        fused = ((banks["w13_weight"], banks["w13_scale"]), (banks["w2_weight"], banks["w2_scale"]))
        runtime.fp8_transfer_banks = (tuple((w[:2], s[:2]) for w, s in fused), tuple((w[2:], s[2:]) for w, s in fused))
        runtime.normal_bank_binding = bind_fn(SimpleNamespace(), runtime, banks)
        runtime._normal_cross_server_active = True
        runtime.weight_ipc = runtime.gpu_replica_cache = None
        runtime.metadata = runtime.reuse_metadata = dist.group.WORLD
        return runtime

    layers = (1, 4, 9)

    class Moe(torch.nn.Module):

        def __init__(self, layer):
            super().__init__()
            self.layer_id = layer

    model = torch.nn.Sequential(Moe(1), torch.nn.Sequential(Moe(4), Moe(9)))
    manifest = Manifest.from_model(model, Moe, dist.group.WORLD, dist.group.WORLD, validator=validator)
    assert manifest.layers == layers and manifest.ranks == (0, 1)
    manifest_checks = []
    for name, peer_layers in (("length", (1, 4)), ("order", (1, 9, 4)), ("invalid", ())):
        local = layers if rank == 0 else peer_layers
        shapes = []
        original_reduce = dist.all_reduce

        def observed_reduce(packet, *args, original_reduce=original_reduce, shapes=shapes, **kwargs):
            shapes.append(tuple(packet.shape))
            return original_reduce(packet, *args, **kwargs)

        dist.all_reduce = observed_reduce
        try:
            try:
                Manifest.agree(local, dist.group.WORLD, dist.group.WORLD, validator=validator)
            except ValueError:
                rejected = True
            else:
                rejected = False
        finally:
            dist.all_reduce = original_reduce
        assert rejected
        assert shapes == ([(5, ), (3, 2)] if name == "order" else [(5, )])
        gathered_checks = [None] * world
        dist.all_gather_object(gathered_checks, rejected)
        assert gathered_checks == [True, True]
        manifest_checks.append({"case": name, "both_rejected": True, "collective_shapes": shapes})
    try:
        Manifest.agree(layers, dist.group.WORLD, None, validator=validator)
    except ValueError:
        pass
    else:
        raise AssertionError("missing validated control group accepted")
    runtime_class = next(n for n in ast.parse(validator_source).body if isinstance(n, ast.ClassDef) and n.name == "MusaExpertRuntime")
    runtime_forward = next(n for n in runtime_class.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_impl")
    decision_node = next(n for n in ast.walk(runtime_forward) if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                         and isinstance(n.test.left, ast.Name) and n.test.left.id == "certificate_reuse")
    decision_fn = ast.FunctionDef(
        name="runtime_reuse_decision",
        args=ast.arguments(posonlyargs=[],
                           args=[ast.arg(arg=name) for name in ("self", "local_reuse", "certificate_reuse", "no_admission_reuse")],
                           vararg=None,
                           kwonlyargs=[],
                           kw_defaults=[],
                           kwarg=None,
                           defaults=[]),
        body=[decision_node, ast.Return(value=ast.Name(id="reuse", ctx=ast.Load()))],
        decorator_list=[])
    scope["os"] = os
    exec(compile(ast.fix_missing_locations(ast.Module(body=[decision_fn], type_ignores=[])), "actual-runtime-reuse-decision", "exec"),
         scope)
    choose_reuse = scope["runtime_reuse_decision"]
    results = []
    for case in ("healthy", "peer_stale_generation", "peer_new_version", "pending_completion"):
        runtimes = [make_runtime() for _ in range(3)]
        if rank == 1 and case == "peer_stale_generation":
            runtimes[1].placement_generation += 1
        if rank == 1 and case == "peer_new_version":
            runtime = runtimes[1]
            runtime.cache.commit(runtime.cache.prepare([[2, -1], [-1, -1]], 4))
            runtime.placement_generation = runtime.cache.generation
            runtime.placement_version = 4
        events = []
        if case == "pending_completion":
            for runtime in runtimes:
                event = SimpleNamespace(done=False)
                event.query = lambda event=event: event.done
                runtime.normal_bank_binding.access.update(done=event, pending=True)
                events.append(event)
        certificate = Certificate(manifest, runtimes)
        packet = certificate.prepare(99)
        assert packet.shape == (3, 24) and packet.dtype == torch.int64
        for _index, runtime, binding, token in certificate.held:
            assert runtime.cache._batch_freeze is token
            for mutation in (runtime.cache.invalidate,
                             lambda runtime=runtime: runtime.cache.commit(runtime.cache.prepare([[-1, -1], [-1, -1]], 3)),
                             lambda runtime=runtime, binding=binding: binding.before_write(runtime)):
                try:
                    mutation()
                except RuntimeError as error:
                    assert "frozen" in str(error)
                else:
                    raise AssertionError("actual writer or cache mutation bypassed freeze")
        calls = []
        original_reduce = dist.all_reduce

        def observed_vote(packet, *args, calls=calls, original_reduce=original_reduce, **kwargs):
            calls.append(tuple(packet.shape))
            return original_reduce(packet, *args, **kwargs)

        dist.all_reduce = observed_vote
        try:
            flags = certificate.vote(dist.group.WORLD)
        finally:
            dist.all_reduce = original_reduce
        expected = (True, False, True) if case.startswith("peer_") else (True, True, True)
        assert flags == expected and calls == [(3, 24)]
        for index, runtime in enumerate(runtimes):
            assert (runtime.cache._batch_freeze is not None) == expected[index]
        old_tokens = [(runtime, binding, token) for _, runtime, binding, token in certificate.held]
        decisions = []
        original_reduce = dist.all_reduce

        def forbidden_layer_vote(*args, **kwargs):
            raise AssertionError("certified layer attempted an old scalar vote")

        dist.all_reduce = forbidden_layer_vote
        try:
            for layer_id, runtime in zip(layers, runtimes):
                certified = certificate.consume(runtime, batch_id=99, layer_id=layer_id, weight_version=3, input_shape=(8, 128, 2))
                local_reuse = (runtime.placement_generation == runtime.cache.generation and runtime.placement_version == 3
                               and runtime.placement_age < runtime.replan_interval)
                decisions.append(choose_reuse(runtime, local_reuse, certified, False))
        finally:
            dist.all_reduce = original_reduce
        assert tuple(decisions) == expected
        certificate.finish()
        assert certificate.state == "released"
        assert all(runtime.cache._batch_freeze is None for runtime in runtimes)
        stale_rejected = False
        if case == "healthy":
            next_certificate = Certificate(manifest, runtimes)
            next_certificate.prepare(100)
            assert next_certificate.vote(dist.group.WORLD) == (True, True, True)
            for runtime, binding, old_token in old_tokens:
                try:
                    binding.end_batch_certificate(runtime, old_token)
                except RuntimeError as error:
                    assert "stale" in str(error)
                else:
                    raise AssertionError("released batch token thawed the new batch")
                assert runtime.cache._batch_freeze is not None
            next_certificate.release()
            stale_rejected = True
        assert all(runtime.normal_bank_binding.access.get("batch_certificate") is None for runtime in runtimes)
        if events:
            for runtime, event in zip(runtimes, events):
                binding = runtime.normal_bank_binding
                assert binding.access["done"] is event and binding.access["pending"]
                assert not binding.consumer_complete(runtime)
                event.done = True
                assert binding.consumer_complete(runtime)
        all_flags = [None] * world
        dist.all_gather_object(all_flags, flags)
        assert all(value == expected for value in all_flags)
        results.append({
            "case": case,
            "flags": flags,
            "vote_shapes": calls,
            "real_cache_released": True,
            "writer_blocked_while_held": True,
            "runtime_decisions": decisions,
            "scalar_layer_votes": 0,
            "complete_manifest_consumed": True,
            "old_batch_tokens_rejected": stale_rejected,
            "pending_storage_lease_preserved": bool(events)
        })
    root_results = []
    Execution = scope["BatchPlacementExecution"]
    for root_case in ("success", "mixed_official", "root_exception", "missing_layer"):
        root_runtimes = [make_runtime() for _ in range(3)]
        root_certificate = Certificate(manifest, root_runtimes)
        root_certificate.prepare(101)
        assert root_certificate.vote(dist.group.WORLD) == (True, True, True)
        execution = Execution(root_certificate)
        official_calls = []

        def root_forward(execution=execution, root_case=root_case, root_runtimes=root_runtimes, official_calls=official_calls):
            outputs = []
            for index, (layer_id, runtime) in enumerate(zip(layers, root_runtimes)):
                if root_case == "root_exception" and index == 1:
                    raise ValueError("unit root exception")
                if root_case == "missing_layer" and index == 1:
                    return outputs
                if root_case == "mixed_official" and index == 1:

                    def original_official(layer_id=layer_id, official_calls=official_calls, runtime=runtime):
                        assert runtime.cache._batch_freeze is None
                        official_calls.append(layer_id)
                        return "official"

                    outputs.append(
                        execution.official(layer_id, original_official, batch_id=101, globally_agreed=True, data_group=manifest.data_group))
                else:
                    options = execution.runtime_options(runtime, batch_id=101, layer_id=layer_id)
                    outputs.append(options["normal_reuse_certificate"].consume(runtime,
                                                                               batch_id=options["normal_reuse_batch_id"],
                                                                               layer_id=options["normal_reuse_layer_id"],
                                                                               weight_version=3,
                                                                               input_shape=(8, 128, 2)))
            return outputs

        try:
            root_output = execution.run(root_forward)
        except (ValueError, RuntimeError) as error:
            assert root_case in ("root_exception", "missing_layer")
            assert "unit root exception" in str(error) or "complete model manifest" in str(error)
            assert execution.state == "aborted"
        else:
            assert root_case in ("success", "mixed_official")
            assert execution.state == "finished" and len(root_output) == 3
        assert scope["current_batch_placement_execution"]() is None
        assert all(runtime.cache._batch_freeze is None for runtime in root_runtimes)
        if root_case == "mixed_official":
            assert official_calls == [4]
        status = {
            "case": root_case,
            "state": execution.state,
            "cursor": root_certificate.cursor,
            "all_thawed": True,
            "context_cleared": True
        }
        peer_statuses = [None] * world
        dist.all_gather_object(peer_statuses, status)
        assert peer_statuses == [status, status]
        root_results.append(status)
    module_list = tuple(module for _, module in model.named_modules(remove_duplicate=False) if isinstance(module, Moe))
    registered_states = {}
    Registry = scope["BatchPlacementRegistry"]
    registry = Registry(model, Moe, registered_states.get, dist.group.WORLD, dist.group.WORLD, validator=validator)
    registry_results = []
    for frame in range(4):
        key = ("unit_shape", 8 if frame < 3 else 9)

        def registered_forward(frame=frame):
            active = scope["current_batch_placement_execution"]()
            decisions = []
            for index, module in enumerate(module_list):
                runtime = registered_states.get(module)
                if runtime is None and not (rank == 1 and index == 1 and frame == 0):
                    runtime = make_runtime()
                    registered_states[module] = runtime
                if active is None:
                    decisions.append("legacy")
                else:
                    options = active.runtime_options(runtime, batch_id=200 + frame, layer_id=module.layer_id)
                    decisions.append(options["normal_reuse_certificate"].consume(runtime,
                                                                                 batch_id=200 + frame,
                                                                                 layer_id=module.layer_id,
                                                                                 weight_version=3,
                                                                                 input_shape=(8, 128, 2)))
            return decisions

        decisions = registry.run(200 + frame, registered_forward, shape_key=key)
        expected_flags = ((False, False, False) if frame in (0, 3) else (True, False, True) if frame == 1 else (True, True, True))
        assert registry.last_flags == expected_flags
        assert decisions == (["legacy"] * 3 if frame in (0, 3) else list(expected_flags))
        assert all(runtime.cache._batch_freeze is None for runtime in registered_states.values())
        assert scope["current_batch_placement_execution"]() is None
        record = {
            "frame": frame,
            "flags": registry.last_flags,
            "decisions": decisions,
            "legacy_completed": registry.legacy_batches,
            "certified_completed": registry.certified_batches
        }
        peers = [None] * world
        dist.all_gather_object(peers, record)
        assert peers == [record, record]
        registry_results.append(record)
    evidence = {
        "scope": "real_CPU_cache_binding_and_two_process_gloo_not_native_FFN",
        "rank": rank,
        "world": world,
        "layers": layers,
        "packet_shape": (3, 24),
        "model_registry_cases": registry_results,
        "root_execution_cases": root_results,
        "cases": results,
        "peer_veto_uniform": True,
        "released": True,
        "manifest_from_root_model": True,
        "manifest_mismatch_checks": manifest_checks,
        "ordered_group_validator": "actual_production_function",
        "binding_scope": "actual_binding_and_ReplicaCache_CPU_FP8_metadata"
    }
    with Path(output + f".rank{rank}.json").open("x") as f:
        json.dump(evidence, f, indent=2)
    if rank == 0:
        print("CERTIFICATE_GLOO_PASS " + json.dumps(evidence), flush=True)
    dist.destroy_process_group()


def _scheduler_bootstrap_child(candidate_root, launcher_source, output, node_rank):
    import inspect
    import multiprocessing
    import runpy
    from pathlib import Path
    sys.path.insert(0, str(Path(candidate_root).resolve()))
    result = {"scope": "real_scheduler_bootstrap_until_constructor_boundary_not_model", "model_constructed": False, "status": "failed"}

    class ProbeBoundary(BaseException):
        pass

    try:
        import torchada  # noqa: F401
        runpy.run_path(launcher_source, run_name="__mp_main__")
        import probeep_runtime
        from sglang.srt.managers import scheduler
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.runtime_context import get_context
        fixture = get_context().override_server_args(tp_size=16,
                                                     ep_size=16,
                                                     nnodes=2,
                                                     dp_size=4,
                                                     pp_size=1,
                                                     attn_cp_size=1,
                                                     moe_dp_size=1,
                                                     device="musa",
                                                     disaggregation_mode="prefill",
                                                     enable_trace=False,
                                                     log_level="warning")
        server_args = fixture.install()
        original_plugins = scheduler.load_plugins

        def boundary(*args, **kwargs):
            # All checks raise BaseException at the constructor seam, so the
            # real entry's Exception handler cannot signal its parent/pgroup.
            try:
                keys = ("PROBEEP_NORMAL_BATCH_CERTIFICATE", "PROBEEP_SGLANG_FP8", "PROBEEP_NORMAL_PREFILL", "PROBEEP_MUSA_REPLAN_INTERVAL")
                observed = {key: os.environ.get(key) for key in keys}
                assert observed["PROBEEP_NORMAL_BATCH_CERTIFICATE"] == "1"
                assert observed["PROBEEP_SGLANG_FP8"] == "1"
                assert callable(ModelRunner._probeep_batch_registration)
                assert hasattr(ModelRunner.initialize, "__wrapped__")
                assert Path(probeep_runtime.__file__).resolve().parent == Path(candidate_root).resolve() / "probeep_runtime"
                assert not dist.is_initialized()
                assert multiprocessing.current_process().name != "MainProcess"
                raw_env = Path("/proc/self/environ").read_bytes()
                title = Path("/proc/self/cmdline").read_bytes().split(b"\x00")[0].decode(errors="replace")
                result.update(status="passed",
                              python_environment=observed,
                              proc_environ_contains_flag=b"PROBEEP_NORMAL_BATCH_CERTIFICATE=1" in raw_env,
                              title=title,
                              hook_registered=True,
                              process_name=multiprocessing.current_process().name,
                              scheduler_file=inspect.getfile(scheduler),
                              entry="run_scheduler_process",
                              actual_configuration=True,
                              overlay_applied=probeep_runtime.APPLIED_RUNTIME_ENV)
            except BaseException as error:
                result["error"] = repr(error)
            raise ProbeBoundary()

        def plugins_then_boundary():
            original_plugins()
            scheduler.Scheduler = boundary

        scheduler.load_plugins = plugins_then_boundary
        try:
            scheduler.run_scheduler_process(server_args, None, 0, node_rank * 8, 0, 0, node_rank * 8, 0, node_rank * 2, None)
        except ProbeBoundary:
            pass
        finally:
            fixture.restore()
    except BaseException as error:
        result["error"] = repr(error)
    with Path(output).open("x") as handle:
        json.dump(result, handle, indent=2)
    if result["status"] != "passed":
        raise RuntimeError("scheduler bootstrap probe failed: " + result.get("error", "boundary not reached"))


def scheduler_bootstrap_contract(candidate_root, launcher_source, output, node_rank):
    import multiprocessing
    context = multiprocessing.get_context("spawn")
    child_output = output + ".child.json"
    child = context.Process(target=_scheduler_bootstrap_child,
                            args=(candidate_root, launcher_source, child_output, node_rank),
                            name="probeep-scheduler-bootstrap")
    child.start()
    child.join(90)
    if child.is_alive():
        child.terminate()
        child.join(10)
        if child.is_alive():
            child.kill()
            child.join(10)
        raise RuntimeError("owned scheduler bootstrap child timed out")
    assert child.exitcode == 0, "scheduler bootstrap child failed"
    record = json.loads(Path(child_output).read_text())
    assert record["status"] == "passed" and not record["model_constructed"]
    print("SCHEDULER_BOOTSTRAP_BOUNDARY_PASS " + json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduler-bootstrap-env", action="store_true")
    parser.add_argument("--launcher-source")
    parser.add_argument("--bootstrap-node-rank", type=int, default=0)
    parser.add_argument("--certificate-gloo-env", action="store_true")
    parser.add_argument("--certificate-source")
    parser.add_argument("--native-ffn-env", action="store_true")
    parser.add_argument("--native-certificate-env", action="store_true")
    parser.add_argument("--native-migration-pipeline-env", action="store_true")
    parser.add_argument("--expected-native-sha")
    parser.add_argument("--source-delay-ms", type=int, default=0)
    parser.add_argument("--attention-handoff", action="store_true")
    parser.add_argument("--second-layer-ffn", action="store_true")
    parser.add_argument("--cross-owner-route-probe", action="store_true")
    parser.add_argument("--layout-gate-mirror-probe", action="store_true")
    parser.add_argument("--root-proposal-reuse-probe", action="store_true")
    parser.add_argument("--counts-host-handoff-probe", action="store_true")
    parser.add_argument("--native-stage-ab-rows", type=int, choices=(227, 453, 1812, 3804))
    parser.add_argument("--native-stage-ab-profile",
                        choices=("two_owner", "single_owner", "fixed_layout", "peer_owner"),
                        default="two_owner")
    parser.add_argument("--event-marker-bench", action="store_true")
    parser.add_argument("--reference-source")
    parser.add_argument("--deepep-config")
    parser.add_argument("--publish-bank-env", action="store_true")
    parser.add_argument("--publish-drain-env", action="store_true")
    parser.add_argument("--publish-drain-side-steps", type=int)
    parser.add_argument("--candidate-root")
    parser.add_argument("--publish-work-env", action="store_true")
    parser.add_argument("--consumer-event-env", action="store_true")
    parser.add_argument("--cache-source")
    parser.add_argument("--binding-source")
    parser.add_argument("--runtime-source")
    parser.add_argument("--metadata-bench-env", action="store_true")
    parser.add_argument("--padding-source")
    parser.add_argument("--init-file")
    parser.add_argument("--control-bench-env", action="store_true")
    parser.add_argument("--layers", type=int, default=47)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 0 <= args.source_delay_ms <= 1000:
        parser.error("source delay must be between 0 and 1000 milliseconds")
    if args.source_delay_ms and not args.native_migration_pipeline_env:
        parser.error("source delay requires the native migration pipeline")
    if args.attention_handoff and not args.native_migration_pipeline_env:
        parser.error("attention handoff requires the native migration pipeline")
    if args.second_layer_ffn and not (args.native_migration_pipeline_env and args.attention_handoff):
        parser.error("second layer FFN requires the native migration pipeline and attention handoff")
    if args.cross_owner_route_probe and not args.second_layer_ffn:
        parser.error("cross owner route probe requires the second layer FFN fixture")
    if args.layout_gate_mirror_probe and not args.native_migration_pipeline_env:
        parser.error("layout gate mirror probe requires the native migration pipeline")
    if args.root_proposal_reuse_probe and (not (args.native_migration_pipeline_env and args.attention_handoff and args.second_layer_ffn)
                                           or args.layout_gate_mirror_probe):
        parser.error("root proposal reuse probe requires the two-layer migration pipeline and no layout-only probe")
    if args.counts_host_handoff_probe and (not (args.native_migration_pipeline_env and args.attention_handoff)
                                           or args.layout_gate_mirror_probe or args.root_proposal_reuse_probe or args.second_layer_ffn
                                           or args.cross_owner_route_probe):
        parser.error("counts host handoff probe requires pipeline and attention, without FFN or another probe")
    if args.native_stage_ab_profile != "two_owner" and args.native_stage_ab_rows is None:
        parser.error("native stage A/B route profile requires a stage A/B shape")
    if args.native_stage_ab_rows is not None and (not (args.native_migration_pipeline_env and args.attention_handoff)
                                                  or args.second_layer_ffn or args.layout_gate_mirror_probe
                                                  or args.root_proposal_reuse_probe or args.counts_host_handoff_probe
                                                  or args.cross_owner_route_probe or args.source_delay_ms):
        parser.error("native stage A/B requires pipeline and attention, without another probe or source delay")
    if args.expected_native_sha and not (args.native_migration_pipeline_env or args.native_ffn_env or args.native_certificate_env):
        parser.error("expected native SHA requires a native FFN mode")
    if args.native_migration_pipeline_env:
        if (args.scheduler_bootstrap_env or args.certificate_gloo_env or args.native_ffn_env or args.native_certificate_env
                or args.publish_bank_env or args.publish_drain_env or args.publish_work_env or args.consumer_event_env
                or args.metadata_bench_env or args.control_bench_env or args.event_marker_bench or args.publish_drain_side_steps is not None
                or not args.candidate_root or not args.reference_source or not args.deepep_config or not args.expected_native_sha):
            parser.error("native migration pipeline requires candidate/oracle/config/native SHA and no other mode")
        with torch.inference_mode():
            options = dict(migration_pipeline=True,
                           expected_native_sha=args.expected_native_sha,
                           source_delay_ms=args.source_delay_ms,
                           attention_handoff=args.attention_handoff,
                           second_layer_ffn=args.second_layer_ffn,
                           cross_owner_route_probe=args.cross_owner_route_probe)
            if args.root_proposal_reuse_probe:
                options["root_proposal_reuse_probe"] = True
            if args.counts_host_handoff_probe:
                options["counts_host_handoff_probe"] = True
            if args.native_stage_ab_rows is not None:
                options["native_stage_ab_rows"] = args.native_stage_ab_rows
                options["native_stage_ab_profile"] = args.native_stage_ab_profile
            if args.layout_gate_mirror_probe:
                options["layout_gate_mirror_probe"] = True
            native_ffn_contract(args.candidate_root, args.reference_source, args.deepep_config, args.output, **options)
        return
    if args.publish_drain_env:
        if (not args.candidate_root or args.publish_bank_env or args.publish_work_env or args.consumer_event_env or args.metadata_bench_env
                or args.control_bench_env or args.native_ffn_env or args.native_certificate_env or args.certificate_gloo_env
                or args.scheduler_bootstrap_env or args.event_marker_bench):
            parser.error("publish drain requires candidate root and no other mode")
        side_steps = 128 if args.publish_drain_side_steps is None else args.publish_drain_side_steps
        if not 8 <= side_steps <= 256:
            parser.error("publish drain side steps must be between 8 and 256")
        publish_bank_contract(args.candidate_root, args.output, drain_probe=True, side_steps=side_steps)
        return
    if args.publish_drain_side_steps is not None:
        parser.error("side steps require --publish-drain-env")
    if args.scheduler_bootstrap_env:
        if (not args.candidate_root or not args.launcher_source or args.bootstrap_node_rank not in (0, 1) or args.native_certificate_env
                or args.native_ffn_env or args.certificate_gloo_env or args.publish_bank_env or args.publish_work_env
                or args.consumer_event_env or args.metadata_bench_env or args.control_bench_env or args.event_marker_bench):
            parser.error("scheduler bootstrap requires candidate/launcher and no other mode")
        scheduler_bootstrap_contract(args.candidate_root, args.launcher_source, args.output, args.bootstrap_node_rank)
        return
    if args.native_certificate_env:
        if (args.certificate_gloo_env or args.native_ffn_env or args.publish_bank_env or args.publish_work_env or args.consumer_event_env
                or args.metadata_bench_env or args.control_bench_env or args.event_marker_bench or not args.candidate_root
                or not args.reference_source or not args.deepep_config):
            parser.error("native certificate requires candidate/oracle/config and no other mode")
        native_ffn_contract(args.candidate_root,
                            args.reference_source,
                            args.deepep_config,
                            args.output,
                            certificate_mode=True,
                            expected_native_sha=args.expected_native_sha)
        return
    if args.certificate_gloo_env:
        if (not args.certificate_source or args.native_ffn_env or args.publish_bank_env or args.publish_work_env or args.consumer_event_env
                or args.metadata_bench_env or args.control_bench_env or args.event_marker_bench):
            parser.error("certificate Gloo mode requires its source and no other test mode")
        certificate_gloo_contract(args.certificate_source, args.output)
        return
    if args.event_marker_bench and not args.native_ffn_env:
        parser.error("event marker component requires the native FFN unit")
    if args.native_ffn_env:
        if (args.publish_bank_env or args.publish_work_env or args.consumer_event_env or args.metadata_bench_env or args.control_bench_env
                or not args.candidate_root or not args.reference_source or not args.deepep_config):
            parser.error("native FFN unit requires candidate, oracle and exact owner config only")
        native_ffn_contract(args.candidate_root,
                            args.reference_source,
                            args.deepep_config,
                            args.output,
                            args.event_marker_bench,
                            expected_native_sha=args.expected_native_sha)
        return
    if args.publish_bank_env:
        if (args.publish_work_env or args.consumer_event_env or args.metadata_bench_env or args.control_bench_env
                or not args.candidate_root):
            parser.error("native bank lifecycle requires candidate root and no other test mode")
        publish_bank_contract(args.candidate_root, args.output)
        return
    if args.publish_work_env:
        if (args.consumer_event_env or args.metadata_bench_env or args.control_bench_env or not args.runtime_source):
            parser.error("publish Work unit requires runtime source and no other mode")
        publish_work_contract(args.runtime_source, args.output)
        return
    if args.consumer_event_env:
        if (args.metadata_bench_env or args.control_bench_env or not args.cache_source or not args.runtime_source):
            parser.error("consumer event unit requires source paths and no benchmark mode")
        consumer_event_contract(args.cache_source, args.runtime_source, args.output, args.binding_source)
        return
    if args.metadata_bench_env:
        if args.control_bench_env or not args.padding_source:
            parser.error("metadata bench requires --padding-source and no control bench")
        publish_metadata_bench(args.output, args.padding_source, args.cycles, args.iterations)
        return
    if args.control_bench_env:
        if args.layers < 1 or args.cycles < 2 or args.iterations < 1:
            parser.error("invalid control bench dimensions")
        control_vote_bench(args.output, args.layers, args.cycles, args.iterations)
        return
    if args.init_file is None:
        parser.error("--init-file is required for the production contract")
    init_file = str(Path(args.init_file).resolve())
    output = Path(args.output).resolve()
    if Path(init_file).exists():
        raise RuntimeError("refusing an existing Gloo initialization file")
    output.mkdir(parents=True, exist_ok=False)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["PROBEEP_NORMAL_REUSE_ALIGNED"] = "0"
    os.environ["PROBEEP_NORMAL_REUSE_ON_NO_ADMISSION"] = "0"
    mp.spawn(worker, args=(init_file, str(output)), nprocs=2, join=True)
    results = [json.loads((output / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert [item["votes"] for item in results] == [[1, 0, 1, 0], [1, 0, 1, 0]]
    print("GLOO_REUSE_CONTROL_CONTRACT_PASS " + json.dumps({
        "scope": "production_forward_control_real_gloo_no_gpu_or_model",
        "results": results
    }))


if __name__ == "__main__":
    main()
