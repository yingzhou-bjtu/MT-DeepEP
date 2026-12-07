"""CPU binding/entry contracts; no real IPC, MUSA or model evidence."""
import ast
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime.musa_experts import MusaExpertRuntime
from probeep_runtime.musa_replica_cache import GPUReplicaCache, GPUReplicaPrefetchCache
from probeep_runtime.musa_weight_ipc import ImmutableWeightIPC
from probeep_runtime.replica_cache import ReplicaUpdate

SOURCE = Path(__file__).with_name("sglang_prefill.py")
TREE = ast.parse(SOURCE.read_text())
SCOPE = {"__name__": __name__, "dataclass": dataclass, "field": field, "torch": torch}
NAMES = {"NormalReplicaBankBinding", "bind_normal_replica_bank"}
NODES = [n for n in TREE.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in NAMES]
exec(compile(ast.Module(body=NODES, type_ignores=[]), str(SOURCE), "exec"), SCOPE)
bind = SCOPE["bind_normal_replica_bank"]


def fixture():
    banks = {
        "w13_weight": torch.zeros(4, 8, 4),
        "w13_scale": torch.ones(4, 4, 1),
        "w2_weight": torch.zeros(4, 4, 4),
        "w2_scale": torch.ones(4, 2, 1)
    }
    gate, up = banks["w13_weight"].chunk(2, dim=1)
    gs, us = banks["w13_scale"].chunk(2, dim=1)
    parts = ((gate, gs), (up, us), (banks["w2_weight"], banks["w2_scale"]))
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.world, value.home, value.slots, value.rank = 2, 2, 4, 0
    value.home_fp8_weights = tuple((w[:2], s[:2]) for w, s in parts)
    value.replica_fp8_weights = tuple((w[2:], s[2:]) for w, s in parts)
    transfer = ((banks["w13_weight"], banks["w13_scale"]), (banks["w2_weight"], banks["w2_scale"]))
    value.fp8_transfer_banks = (tuple((w[:2], s[:2]) for w, s in transfer), tuple((w[2:], s[2:]) for w, s in transfer))
    layer = SimpleNamespace(layer_id=1)
    return layer, value, banks


@pytest.mark.parametrize("failure", [None, "post", "drain"])
def test_formal_executor_retires_publication_before_next_attention(failure):
    owner = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "OfficialNormalExecutor")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    calls = []
    value = SimpleNamespace(_cross_collective_fence_pending=False)

    def post():
        calls.append("post")
        value._cross_collective_fence_pending = True
        if failure == "post":
            raise RuntimeError("unit post failure")

    def drain():
        calls.append("drain")
        if failure == "drain":
            raise RuntimeError("unit drain failure")
        value._cross_collective_fence_pending = False

    value.post_normal_cross_migration = post
    value._wait_cross_server_publishes_before_collective = drain
    scope = {
        "official_path_trace": SimpleNamespace(dispatch_observed=lambda *args: None),
        "layer_dump": SimpleNamespace(observe_dispatch_stage=lambda *args: None, executor_capture_active=lambda: False),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "actual-executor-attention-boundary", "exec"), scope)
    executor = SimpleNamespace(runtime=value,
                               prepared_input=None,
                               bank_binding=None,
                               topk_output=SimpleNamespace,
                               _dispatch_a=lambda source, topk: (source, ),
                               impl=SimpleNamespace(dispatch_b=lambda source: source,
                                                    combine_a=lambda result: (result, ),
                                                    combine_b=lambda result: result),
                               gpu_replica_cache=None,
                               runner=SimpleNamespace(run=lambda dispatch, quant: (dispatch, )),
                               quant_info=None)
    if failure:
        with pytest.raises(RuntimeError, match="unit " + failure + " failure"):
            scope["__call__"](executor, object(), None, None)
        assert value._cross_collective_fence_pending
        assert calls == (["post"] if failure == "post" else ["post", "drain"])
    else:
        result = object()
        assert scope["__call__"](executor, result, None, None) is result
        # MiMo submits attention TP all-gather as soon as the MoE returns.
        assert not value._cross_collective_fence_pending
        assert calls == ["post", "drain"]


@pytest.mark.parametrize("mode,steps,valid", [
    ("drain", None, True),
    ("drain", 8, True),
    ("drain", 256, True),
    ("drain", 7, False),
    ("drain", 257, False),
    ("bank", None, True),
    ("bank", 8, False),
    ("mixed", None, False),
    ("missing_root", None, False),
])
def test_publish_drain_cli_is_explicit_and_bounded(monkeypatch, mode, steps, valid):
    import argparse
    import sys

    entry = Path(__file__).parents[1] / "tests/musa_reuse_control_contract.py"
    tree = ast.parse(entry.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = []
    scope = {
        "argparse": argparse,
        "__doc__": "CPU CLI contract",
        "publish_bank_contract": lambda *args, **kwargs: calls.append((args, kwargs))
    }
    exec(compile(ast.Module(body=[main], type_ignores=[]), str(entry), "exec"), scope)
    argv = [str(entry), "--output", "owned-evidence"]
    argv += ["--publish-bank-env"] if mode == "bank" else ["--publish-drain-env"]
    if mode == "mixed":
        argv += ["--publish-bank-env"]
    if mode != "missing_root":
        argv += ["--candidate-root", "candidate"]
    if steps is not None:
        argv += ["--publish-drain-side-steps", str(steps)]
    monkeypatch.setattr(sys, "argv", argv)
    if not valid:
        with pytest.raises(SystemExit) as error:
            scope["main"]()
        assert error.value.code == 2 and calls == []
    else:
        scope["main"]()
        kwargs = {} if mode == "bank" else {"drain_probe": True, "side_steps": steps or 128}
        assert calls == [(("candidate", "owned-evidence"), kwargs)]


@pytest.mark.parametrize("wide,side_steps,failure", [
    (False, 0, None),
    (False, 8, None),
    (True, 8, None),
    (False, 8, "work"),
    (False, 8, "metadata"),
    (False, 8, "drain"),
    (False, 8, "work_false"),
    (False, 8, "enqueue"),
    (False, 8, "event_record"),
    (False, 8, "side_early"),
    (False, 8, "ticket"),
])
def test_publish_drain_observes_real_boundary_and_cleans_owned_side(wide, side_steps, failure):
    import time
    from contextlib import nullcontext
    from datetime import timedelta

    entry = Path(__file__).parents[1] / "tests/musa_reuse_control_contract.py"
    tree = ast.parse(entry.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_observe_publication_drain")
    calls, events = [], []

    class Event:
        done = False

        def record(self, stream):
            calls.append("side_record")
            if failure == "event_record":
                raise RuntimeError("event record failure")

        def query(self):
            return self.done or failure == "side_early"

        def synchronize(self):
            calls.append("side_cleanup")
            self.done = True

    def event():
        result = Event()
        events.append(result)
        return result

    def wait(**kwargs):
        assert kwargs["timeout"].total_seconds() == 2
        calls.append("work_error_check")
        if failure == "work":
            raise RuntimeError("work failure")
        return failure != "work_false"

    def drain():
        calls.append("drain")
        if failure == "drain":
            raise RuntimeError("drain failure")
        if wide and events:
            events[0].done = True
        if failure != "ticket":
            runtime._cross_pending_batches = []
        return 49164

    group = object()

    def gather(output, value, *, group):
        assert group is runtime.metadata
        calls.append("metadata")
        expected = torch.tensor([[rank, 2] for rank in range(16)], dtype=torch.int64)
        output.copy_((expected + int(failure == "metadata")).reshape(-1))

    def matmul(*args, **kwargs):
        calls.append("side_mm")
        if failure == "enqueue":
            raise RuntimeError("side enqueue failure")

    def stream_cleanup():
        calls.append("side_stream_cleanup")
        events[0].done = True

    fake = SimpleNamespace(tensor=torch.tensor,
                           empty=torch.empty,
                           int64=torch.int64,
                           testing=torch.testing,
                           mm=matmul,
                           musa=SimpleNamespace(Event=event, stream=lambda stream: nullcontext()))
    runtime = SimpleNamespace(rank=8,
                              world=16,
                              device="cpu",
                              metadata=group,
                              stream=object(),
                              _cross_pending_batches=[{
                                  "works": [SimpleNamespace(is_completed=lambda: True, wait=wait)],
                                  "completion_event": SimpleNamespace(query=lambda: True),
                                  "posting_complete": True
                              }],
                              _wait_cross_server_publishes_before_collective=drain)
    side = (SimpleNamespace(wait_stream=lambda stream: calls.append("side_dependency"), synchronize=stream_cleanup), torch.ones(2, 2),
            torch.empty(2, 2)) if side_steps else None
    scope = {"torch": fake, "dist": SimpleNamespace(all_gather_into_tensor=gather), "time": time, "timedelta": timedelta}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(entry), "exec"), scope)
    if failure:
        with pytest.raises((RuntimeError, AssertionError)):
            scope[function.name](runtime, 2, side, side_steps)
    else:
        record = scope[function.name](runtime, 2, side, side_steps)
        assert record["publication_ready_before_side"] is True
        assert record["published_bytes"] == 49164 and record["metadata_errors"] == 0
        assert record["side_done_before_drain"] is (False if side else None)
        assert record["side_done_after_drain"] is (wide if side else None)
        assert record["drain_ms"] >= 0
    if failure in ("work", "work_false"):
        assert calls == ["work_error_check"] and events == []
    else:
        if failure not in ("enqueue", "event_record", "side_early"):
            assert calls.index("work_error_check") < calls.index("drain")
        if side:
            assert calls.count("side_mm") == (1 if failure == "enqueue" else side_steps)
            cleanup = "side_stream_cleanup" if failure in ("enqueue", "event_record") else "side_cleanup"
            assert calls[-1] == cleanup and events[0].done
        if failure not in ("drain", "enqueue", "event_record", "side_early", "ticket"):
            assert calls.index("drain") < calls.index("metadata")


@pytest.mark.parametrize("drain_probe,fails", [(False, False), (True, False), (True, True)])
def test_publish_drain_keeps_actual_ticket_and_restores_reaper(drain_probe, fails):
    import json
    import time

    entry = Path(__file__).parents[1] / "tests/musa_reuse_control_contract.py"
    tree = ast.parse(entry.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "publish_bank_contract")
    branch = next(n for n in ast.walk(function)
                  if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "drain_probe" and any(
                      isinstance(child, ast.Assign) and isinstance(child.targets[0], ast.Name) and child.targets[0].id == "reap"
                      for child in n.body))

    def original_reap():
        return 19

    value = SimpleNamespace(_reap_cross_server_publishes=original_reap, _cross_pending_batches=[])
    calls = []

    def publish(plan):
        calls.append("publish")
        assert value._reap_cross_server_publishes() == (0 if drain_probe else 19)
        if fails:
            raise RuntimeError("post failure")
        return 0

    def observe(*args):
        assert value._reap_cross_server_publishes is original_reap
        calls.append("observe")
        return {"published_bytes": 7}

    value._publish_cross_server_pairs = publish
    scope = {
        "drain_probe": drain_probe,
        "value": value,
        "version": 1,
        "side": object(),
        "side_steps": 8,
        "plan": (),
        "drain_records": [],
        "time": time,
        "_observe_publication_drain": observe,
        "json": json,
        "rank": 8
    }
    code = compile(ast.Module(body=[branch], type_ignores=[]), str(entry), "exec")
    if fails:
        with pytest.raises(RuntimeError, match="post failure"):
            exec(code, scope)
    else:
        exec(code, scope)
        assert scope["copied"] == (7 if drain_probe else 0)
        assert calls == (["publish", "observe"] if drain_probe else ["publish"])
    assert value._reap_cross_server_publishes is original_reap


@pytest.mark.parametrize("rank,damage", [(0, None), (8, None), (0, "packed"), (8, "packed"), (0, "scale"), (8, "scale")])
def test_publish_drain_checks_packed_and_scale_bytes(rank, damage):
    import json

    entry = Path(__file__).parents[1] / "tests/musa_reuse_control_contract.py"
    tree = ast.parse(entry.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "publish_bank_contract")
    branch = next(n for n in ast.walk(function)
                  if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "drain_probe" and any(
                      isinstance(child, ast.Assign) and isinstance(child.targets[0], ast.Name) and child.targets[0].id == "checked_bytes"
                      for child in n.body))
    expected = 2. if rank == 8 else 0.
    banks = [(torch.full((1, 2, 2), expected).to(torch.float8_e4m3fn), torch.full((1, 1, 1), expected / 16.)) for _ in range(3)]
    if damage == "packed":
        banks[0][0].view(torch.uint8).reshape(-1)[0] ^= 128
    if damage == "scale":
        bits = banks[0][1].view(torch.int32).reshape(-1)
        bits[0] = bits[0] ^ -2147483648
    if damage and rank == 0:
        # Signed zero would pass a value-only comparison; the byte oracle must reject it.
        assert torch.equal(banks[0][0].float(), torch.zeros(1, 2, 2))
        assert torch.equal(banks[0][1], torch.zeros(1, 1, 1))
    observation = {}
    scope = {
        "drain_probe": True,
        "value": SimpleNamespace(replica_fp8_weights=banks),
        "torch": torch,
        "rank": rank,
        "version": 1,
        "device": "cpu",
        "observation": observation,
        "json": json
    }
    code = compile(ast.Module(body=[branch], type_ignores=[]), str(entry), "exec")
    if damage:
        with pytest.raises(AssertionError, match="bank byte mismatch"):
            exec(code, scope)
        assert observation == {}
    else:
        exec(code, scope)
        assert observation == {"bank_byte_errors": 0, "bank_bytes_checked": 24}


@pytest.mark.parametrize("retained", [None, "wrapper", "native"])
def test_native_unit_teardown_releases_owned_references(retained):
    entry = Path(__file__).parents[1] / "tests/musa_reuse_control_contract.py"
    function = next(n for n in ast.parse(entry.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "native_ffn_contract")
    start = next(i for i, n in enumerate(function.body) if isinstance(n, ast.Import) and n.names[0].name == "gc")
    end = next(i for i, n in enumerate(function.body)
               if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "marker_result" for t in n.targets))

    class Native:
        pass

    class Buffer:

        def __init__(self):
            self.runtime = Native()

    calls = []
    namespace = {
        "buffer": Buffer(),
        "impl": SimpleNamespace(_get_buffer=object()),
        "dist": SimpleNamespace(barrier=lambda: calls.append("barrier"))
    }
    if retained:
        namespace["retained"] = namespace["buffer"] if retained == "wrapper" else namespace["buffer"].runtime
    code = compile(ast.Module(body=function.body[start:end], type_ignores=[]), "actual-native-buffer-teardown", "exec")
    if retained:
        with pytest.raises(AssertionError, match="still retains"):
            exec(code, namespace)
        assert calls == []
    else:
        exec(code, namespace)
        assert namespace["wrapper_ref"]() is None and namespace["native_ref"]() is None
        assert calls == ["barrier"]


@pytest.fixture
def streams(monkeypatch):
    events = []

    class Stream:

        def wait_event(self, event):
            events.append(("wait", self, event))

    owner, pull, other = Stream(), Stream(), Stream()
    current = [owner]

    class Event:
        done = False
        fail = False

        def record(self, stream):
            if self.fail:
                raise RuntimeError("completion record failed")
            events.append(("record", stream))
            self.done = False

        def query(self):
            events.append(("query", ))
            return self.done

    monkeypatch.setattr(torch, "musa", SimpleNamespace(current_stream=lambda *args: current[0], Event=Event), raising=False)
    return owner, pull, other, current, events, Event


@pytest.mark.parametrize("failure", [None, "ffn", "combine"])
def test_actual_formal_ffn_lease_blocks_writer_and_gates_retirement(streams, failure):
    owner_stream, _, _, _, events, _ = streams
    layer, value, banks = fixture()
    value.stream = owner_stream
    value.normal_event_timeline_enabled = False
    value.normal_weight_pending_update = None
    value.gpu_replica_cache = value.normal_prefetch_cache = None
    closed = []
    value.weight_ipc = SimpleNamespace(closed=False, close=lambda **kw: closed.append(kw))
    binding = bind(layer, value, banks)
    executor_type = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "OfficialNormalExecutor")
    method = next(n for n in executor_type.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    scope = {
        "official_path_trace": SimpleNamespace(dispatch_observed=lambda *args: None),
        "layer_dump": SimpleNamespace(observe_dispatch_stage=lambda *args: None, executor_capture_active=lambda: False),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "actual-FFN-lease-boundary", "exec"), scope)

    def run(dispatch, quant):
        assert binding.access["reader"] is not None
        with pytest.raises(RuntimeError, match="overlaps active"):
            value.transfer_weights(ReplicaUpdate(0, 0, (), (), ((0, 2, 2), )))
        assert not value.retire_normal_data_plane()
        if failure == "ffn":
            raise RuntimeError("unit FFN failure")
        return (dispatch, )

    def combine(result):
        if failure == "combine":
            raise RuntimeError("unit combine failure")
        return result

    executor = SimpleNamespace(runtime=value,
                               bank_binding=binding,
                               prepared_input=None,
                               topk_output=SimpleNamespace,
                               _dispatch_a=lambda source, topk: (source, ),
                               impl=SimpleNamespace(dispatch_b=lambda source: source,
                                                    combine_a=lambda result: (result, ),
                                                    combine_b=combine),
                               gpu_replica_cache=None,
                               runner=SimpleNamespace(run=run),
                               quant_info=None)
    if failure:
        with pytest.raises(RuntimeError, match="unit .* failure"):
            scope["__call__"](executor, torch.ones(1), None, None)
    else:
        torch.testing.assert_close(scope["__call__"](executor, torch.ones(1), None, None), torch.ones(1))
    assert binding.access["reader"] is None and binding.access["pending"]
    assert not value.retire_normal_data_plane() and closed == []
    binding.access["done"].done = True
    assert value.retire_normal_data_plane()
    assert closed == [{"synchronize": False, "collective": False}]
    assert [e[0] for e in events].count("record") == 1


def test_failed_completion_record_retains_consumer_lease(streams):
    owner, _, _, _, _, Event = streams
    layer, value, banks = fixture()
    value.stream = owner
    binding = bind(layer, value, banks)
    token = binding.begin_consumer(value)
    event = Event()
    event.fail = True
    binding.access["done"] = event
    with pytest.raises(RuntimeError, match="completion record failed"):
        binding.finish_consumer(value, token)
    assert binding.access["reader"] is token
    with pytest.raises(RuntimeError, match="overlaps active"):
        binding.before_write(value)
    assert not binding.consumer_complete(value)


def test_shared_event_reused_and_stale_reader_release_rejected(streams):
    owner, _, _, _, events, _ = streams
    layer, value, banks = fixture()
    value.stream = owner
    binding = bind(layer, value, banks)
    first = binding.begin_consumer(value)
    binding.finish_consumer(value, first)
    event = binding.access["done"]
    second = binding.begin_consumer(value)
    with pytest.raises(RuntimeError, match="stale"):
        binding.finish_consumer(value, first)
    assert binding.access["reader"] is second
    binding.finish_consumer(value, second)
    assert binding.access["done"] is event
    assert [e[0] for e in events] == ["record", "record"]


def test_only_registered_pending_ticket_can_enter_native_writer(streams):
    owner, _, _, _, _, _ = streams
    layer, value, banks = fixture()
    value.stream = owner
    binding = bind(layer, value, banks)
    state = {"posting_complete": False, "destination_banks": value.replica_fp8_weights}
    value._cross_pending_batches = [state]
    with pytest.raises(RuntimeError, match="in-flight ticket"):
        value.transfer_weight_batch(ReplicaUpdate(0, 0, (), (), ((0, 2, 2), )))
    binding.before_write(value, ticket=state)
    with pytest.raises(RuntimeError, match="uncommitted"):
        binding.begin_consumer(value)
    state["posting_complete"] = True
    # A healthy late copy must not introduce a wait on the owner/home consumer.
    token = binding.begin_consumer(value)
    binding.finish_consumer(value, token)
    with pytest.raises(RuntimeError, match="in-flight ticket"):
        binding.before_write(value, ticket=state)


@pytest.mark.parametrize("plane", ["prefetch", "weight_stream"])
def test_only_owned_secondary_writer_stream_waits_on_last_consumer(streams, plane):
    owner, pull, other, current, events, _ = streams
    layer, value, banks = fixture()
    value.stream = owner
    binding = bind(layer, value, banks)
    token = binding.begin_consumer(value)
    binding.finish_consumer(value, token)
    event = binding.access["done"]
    if plane == "prefetch":
        value.gpu_replica_cache = SimpleNamespace(normal_bank_binding=binding, pull_stream=pull)
    else:
        value.normal_async_weight_transfer_enabled = True
        value.normal_weight_stream = pull
    current[0] = other
    with pytest.raises(RuntimeError, match="ordered owning stream"):
        binding.before_write(value)
    with pytest.raises(RuntimeError, match="owning stream"):
        binding.begin_consumer(value)
    current[0] = pull
    binding.before_write(value)
    assert events[-1] == ("wait", pull, event)
    current[0] = owner
    before = len(events)
    binding.before_write(value)
    assert len(events) == before  # existing same-stream FIFO adds no wait/poll


def test_binding_is_one_descriptor_for_layer_runtime_and_ipc():
    layer, value, banks = fixture()
    binding = bind(layer, value, banks)
    assert binding is layer._probeep_normal_bank_binding is value.normal_bank_binding
    assert bind(layer, value, banks) is binding
    ipc = SimpleNamespace(replica_weights=tuple(t for pair in value.fp8_transfer_banks[1] for t in pair))
    binding.attach_ipc(ipc)
    assert ipc.normal_bank_binding is binding
    binding.check_ipc(ipc)
    assert len(binding.storages) == 4


def test_second_runtime_cannot_steal_layer_bank():
    layer, first, banks = fixture()
    binding = bind(layer, first, banks)
    _, second, _ = fixture()
    with pytest.raises((RuntimeError, ValueError)):
        bind(layer, second, banks)
    assert layer._probeep_normal_bank_binding is binding
    assert not hasattr(second, "normal_bank_binding")


@pytest.mark.parametrize("mutation", ["new_dict", "new_storage", "new_view", "tensor_data"])
def test_implicit_root_rebind_is_rejected_and_old_storage_pinned(mutation):
    layer, value, banks = fixture()
    binding = bind(layer, value, banks)
    original_ptr = binding.storages[-1].data_ptr()
    if mutation == "new_dict":
        candidate = dict(banks)
    else:
        candidate = banks
        if mutation == "new_storage":
            candidate["w2_weight"] = candidate["w2_weight"].clone()
        elif mutation == "new_view":
            candidate["w2_weight"] = candidate["w2_weight"].view_as(candidate["w2_weight"])
        else:
            candidate["w2_weight"].data = candidate["w2_weight"].clone()
    with pytest.raises(RuntimeError, match="cannot be rebound"):
        bind(layer, value, candidate)
    assert binding.storages[-1].data_ptr() == original_ptr


def test_unrelated_runtime_views_do_not_create_a_binding():
    layer, value, banks = fixture()
    value.replica_fp8_weights = tuple((w.clone(), s.clone()) for w, s in value.replica_fp8_weights)
    with pytest.raises(ValueError, match="not backed"):
        bind(layer, value, banks)
    assert not hasattr(layer, "_probeep_normal_bank_binding")
    assert not hasattr(value, "normal_bank_binding")


@pytest.mark.parametrize("field", ["home_fp8_weights", "replica_fp8_weights", "fp8_transfer_banks"])
def test_actual_writer_entries_reject_swapped_runtime_before_transport(field):
    layer, value, banks = fixture()
    binding = bind(layer, value, banks)
    saved = getattr(value, field)
    setattr(value, field, ())
    update = ReplicaUpdate(0, 0, (), (), ((0, 2, 2), ))
    for call in (lambda: value.transfer_weights(update), lambda: value.transfer_weight_batch(update),
                 lambda: value._publish_cross_server_pairs(update.transfers)):
        with pytest.raises(RuntimeError, match="views changed"):
            call()
    setattr(value, field, saved)
    binding.check(value)


@pytest.mark.parametrize("site", ["consumer", "lazy_setup"])
def test_formal_consumer_and_lazy_binding_reject_wrong_bank_before_dispatch(site):
    layer, value, banks = fixture()
    binding = bind(layer, value, banks)
    value.replica_fp8_weights = ()
    owner = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "OfficialNormalExecutor")
    method_name = "__call__" if site == "consumer" else "_init_replica_data_plane"
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    scope = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "actual-formal-consumer-entry", "exec"), scope)
    executor = SimpleNamespace(runtime=value, bank_binding=binding)
    with pytest.raises(RuntimeError, match="views changed"):
        if site == "consumer":
            scope[method_name](executor, None, None, None)
        else:
            scope[method_name](executor, layer)


@pytest.mark.parametrize("mutation", ["destination", "owner_token"])
def test_local_ipc_and_gpu_pull_cannot_bypass_binding(mutation):
    layer, value, banks = fixture()
    binding = bind(layer, value, banks)
    ipc = ImmutableWeightIPC.__new__(ImmutableWeightIPC)
    ipc.replica_weights = tuple(t for pair in value.fp8_transfer_banks[1] for t in pair)
    binding.attach_ipc(ipc)
    if mutation == "destination":
        ipc.replica_weights = tuple(t.clone() for t in ipc.replica_weights)
    else:
        ipc.normal_bank_binding = object()
    with pytest.raises(RuntimeError):
        ipc.copy_local(((0, 2, 2), ))
    cache = GPUReplicaCache.__new__(GPUReplicaCache)
    cache.ipc, cache.normal_bank_binding = ipc, binding
    with pytest.raises(RuntimeError):
        cache._pull()
    prefetch = GPUReplicaPrefetchCache.__new__(GPUReplicaPrefetchCache)
    prefetch.ipc, prefetch.normal_bank_binding = ipc, binding
    with pytest.raises(RuntimeError):
        prefetch.ready_row(None)
