"""Check FP8 bank publication and consumption on two eight-rank MUSA nodes."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__" and any(flag in sys.argv for flag in ("--publish-bank-env", "--publish-drain-env")):
    import torchada  # noqa: F401

import torch
import torch.distributed as dist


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
    import probeep_sglang_mimo_cpp as planner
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
    value.topk, value.planner_extension = 8, planner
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
        value.selected = torch.arange(value.topk, device=device).repeat(value.tokens, 1)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--publish-bank-env", action="store_true")
    mode.add_argument("--publish-drain-env", action="store_true")
    parser.add_argument("--publish-drain-side-steps", type=int)
    parser.add_argument("--candidate-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    steps = args.publish_drain_side_steps
    if steps is not None and (not args.publish_drain_env or not 8 <= steps <= 256):
        parser.error("side steps require --publish-drain-env and must be between 8 and 256")
    if args.publish_drain_env:
        publish_bank_contract(args.candidate_root, args.output, drain_probe=True, side_steps=128 if steps is None else steps)
    else:
        publish_bank_contract(args.candidate_root, args.output)


if __name__ == "__main__":
    main()
