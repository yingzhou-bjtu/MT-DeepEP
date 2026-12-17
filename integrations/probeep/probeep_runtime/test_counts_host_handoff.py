"""Certified counts mirrors cross owners without another device-to-host read."""

from dataclasses import FrozenInstanceError, fields, replace
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime.prefill_metadata import CountsHostHandoff, CrossReadinessMetadata


def _owner():
    return CrossReadinessMetadata(2, 4, 2, 1, "cpu", 0)


def _collect(monkeypatch, owner, counts, rows, epoch):

    def gather(output, local, **kwargs):
        table = output.view(2, 7)
        table[:, :4].copy_(rows)
        table[:, 4:].fill_(-1)

    monkeypatch.setattr("probeep_runtime.prefill_metadata.dist.all_gather_into_tensor", gather)
    owner.collect(rows[0], counts, object(), epoch=epoch)


@pytest.fixture
def completed(monkeypatch):
    producer, consumer = _owner(), _owner()
    rows = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
    source = torch.empty_like(rows)
    _collect(monkeypatch, producer, source, rows, 3)
    return producer, consumer, source, rows


def _state(owner, target):
    return (
        owner.counts_epoch,
        owner.previous_counts_epoch,
        owner._counts_source,
        owner._counts_origin,
        owner._current_counts_host,
        owner.fallback_counts_host.clone(),
        owner.previous_counts_host.clone(),
        target.clone(),
    )


def _assert_state(owner, target, before):
    assert owner.counts_epoch == before[0] and owner.previous_counts_epoch == before[1]
    assert owner._counts_source is before[2]
    assert owner._counts_origin == before[3] and owner._current_counts_host is before[4]
    assert torch.equal(owner.fallback_counts_host, before[5])
    assert torch.equal(owner.previous_counts_host, before[6])
    assert torch.equal(target, before[7])


def test_handoff_copies_existing_device_counts_and_cpu_mirror_once(monkeypatch, completed):
    producer, consumer, source, rows = completed
    target = torch.full_like(source, -99)
    handoff = producer.export_counts_handoff(source)
    copies = []
    original = torch.Tensor.copy_

    def copy(destination, value, *args, **kwargs):
        copies.append((destination, value))
        return original(destination, value, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("handoff performed an extra host read")

    with monkeypatch.context() as spy:
        spy.setattr(torch.Tensor, "copy_", copy)
        for name in ("cpu", "tolist", "item", "numpy", "__array__"):
            spy.setattr(torch.Tensor, name, forbidden)
        host = consumer.import_counts_handoff(handoff, target, epoch=7)
        assert consumer.counts_for_step(target, epoch=7, source="external") is host
        assert producer.export_counts_handoff(source) == handoff
    assert len(copies) == 2
    assert copies[0][0] is target and copies[0][1] is source
    assert copies[1][0] is consumer.fallback_counts_host
    assert copies[1][1] is producer.counts_host
    assert host is consumer.fallback_counts_host
    assert consumer.counts_epoch == 7 and consumer._counts_source is target
    assert consumer._counts_origin == "external"
    assert torch.equal(host, rows) and torch.equal(target, rows)
    producer.counts_host.fill_(50)
    assert torch.equal(host, rows)  # The consumer owns an independent CPU copy.


def test_handoff_certificate_is_frozen_and_retains_only_owner_epoch_source(completed):
    producer, _, source, _ = completed
    handoff = producer.export_counts_handoff(source)
    assert [field.name for field in fields(handoff)] == ["producer", "epoch", "source"]
    assert (handoff.producer is producer and handoff.source is source and handoff.epoch == 3)
    with pytest.raises(FrozenInstanceError):
        handoff.epoch = 9


@pytest.mark.parametrize(
    "invalid",
    [
        "tuple",
        "producer",
        "epoch",
        "source_identity",
        "source_shape",
        "source_dtype",
        "target_shape",
        "target_dtype",
        "target_device",
        "host_identity",
        "consumer_epoch",
        "bool_epoch",
        "negative_epoch",
        "same_owner",
        "source_alias",
        "host_alias",
        "consumer_host_alias",
    ],
)
def test_invalid_handoff_is_rejected_before_any_target_or_owner_mutation(monkeypatch, completed, invalid):
    producer, consumer, source, _ = completed
    handoff = producer.export_counts_handoff(source)
    target, epoch = torch.full_like(source, -99), 7
    if invalid == "tuple":
        handoff = (producer, 3, source)
    elif invalid == "producer":
        handoff = replace(handoff, producer=SimpleNamespace())
    elif invalid == "epoch":
        handoff = replace(handoff, epoch=2)
    elif invalid == "source_identity":
        handoff = replace(handoff, source=source.clone())
    elif invalid == "source_shape":
        handoff = replace(handoff, source=source[:, :3])
    elif invalid == "source_dtype":
        handoff = replace(handoff, source=source.to(torch.int64))
    elif invalid == "target_shape":
        target = target[:, :3]
    elif invalid == "target_dtype":
        target = target.to(torch.int64)
    elif invalid == "target_device":
        target = torch.empty_like(source, device="meta")
    elif invalid == "host_identity":
        producer._current_counts_host = producer.counts_host.clone()
    elif invalid == "consumer_epoch":
        consumer.counts_for_step(torch.zeros_like(source), epoch=7, source="external")
    elif invalid == "bool_epoch":
        epoch = True
    elif invalid == "negative_epoch":
        epoch = -1
    elif invalid == "same_owner":
        consumer = producer
    elif invalid == "source_alias":
        target = source.view_as(source)
    elif invalid == "host_alias":
        target = producer.counts_host.view_as(source)
    elif invalid == "consumer_host_alias":
        target = consumer.fallback_counts_host.view_as(source)
    if target.device.type == "meta":
        # A meta stand-in proves the device check runs before a copy is tried.
        before = _state(consumer, torch.zeros_like(source))
    else:
        before = _state(consumer, target)
    copies = []
    original = torch.Tensor.copy_

    def copy(destination, value, *args, **kwargs):
        copies.append((destination, value))
        return original(destination, value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    with pytest.raises((ValueError, RuntimeError), match="count|consumer|producer"):
        consumer.import_counts_handoff(handoff, target, epoch=epoch)
    assert not copies
    _assert_state(
        consumer,
        torch.zeros_like(source) if target.device.type == "meta" else target,
        before,
    )


def test_new_producer_epoch_invalidates_old_certificate_even_when_source_reused(monkeypatch, completed):
    producer, consumer, source, rows = completed
    old = producer.export_counts_handoff(source)
    next_rows = rows + 40
    _collect(monkeypatch, producer, source, next_rows, 4)
    target = torch.full_like(source, -99)
    before = _state(consumer, target)
    with pytest.raises(RuntimeError, match="completed source epoch"):
        consumer.import_counts_handoff(old, target, epoch=1)
    _assert_state(consumer, target, before)
    new = producer.export_counts_handoff(source)
    host = consumer.import_counts_handoff(new, target, epoch=1)
    assert torch.equal(host, next_rows) and torch.equal(target, next_rows)
    with pytest.raises(ValueError, match="epoch must increase"):
        consumer.import_counts_handoff(new, target, epoch=1)
    # A new consumer epoch can reuse the still-current producer certificate.
    assert consumer.import_counts_handoff(new, target, epoch=2) is host
    assert consumer.counts_for_step(target, epoch=2, source="external") is host


def test_incomplete_producer_cannot_export_or_import(completed):
    _, consumer, source, _ = completed
    producer = _owner()
    with pytest.raises(RuntimeError, match="completed source epoch"):
        producer.export_counts_handoff(source)
    target = torch.full_like(source, -99)
    before = _state(consumer, target)
    with pytest.raises(RuntimeError, match="completed source epoch"):
        consumer.import_counts_handoff(CountsHostHandoff(producer, 0, source), target, epoch=1)
    _assert_state(consumer, target, before)


def test_imported_mirror_can_be_remembered_for_existing_plan_cache(completed):
    producer, consumer, source, rows = completed
    target = torch.empty_like(source)
    host = consumer.import_counts_handoff(producer.export_counts_handoff(source), target, epoch=0)
    assert consumer.remember_counts_for_cache(epoch=0) is consumer.previous_counts_host
    assert torch.equal(consumer.previous_counts_host, rows)
    assert consumer.previous_counts_epoch == 0
    host.fill_(3)
    assert torch.equal(consumer.previous_counts_host, rows)


def test_actual_forward_handoff_and_plan_consume_imported_epoch_without_another_read(monkeypatch, ):
    import ast
    import inspect
    import textwrap

    from probeep_runtime import musa_experts

    fake_device = SimpleNamespace(type="musa")

    class DeviceTensor(torch.Tensor):
        """CPU storage with explicit MUSA identity to enter the production branch."""

        @property
        def device(self):
            return fake_device

        def cpu(self):
            pytest.fail("runtime read device counts after importing their mirror")

        def detach(self):
            pytest.fail("runtime bypassed the imported CPU count owner")

    for name, setting in {
            "PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC": "0",
            "PROBEEP_NORMAL_GATE_PERIOD": "1",
            "PROBEEP_NORMAL_PREFETCH": "0",
            "PROBEEP_PLAN_SKIP_COUNTS_GATHER": "0",
    }.items():
        monkeypatch.setenv(name, setting)
    monkeypatch.delenv("PROBEEP_PLANNER_TRACE_LAYER", raising=False)
    monkeypatch.setattr(musa_experts.dist, "is_initialized", lambda: False)
    producer, consumer = _owner(), _owner()
    producer.device = consumer.device = fake_device
    source = torch.empty((2, 4), dtype=torch.int32).as_subclass(DeviceTensor)
    target = torch.empty_like(source)
    value = musa_experts.MusaExpertRuntime.__new__(musa_experts.MusaExpertRuntime)
    value.world, value.home, value.slots, value.rank, value.tokens = 2, 2, 3, 0, 2
    value.normal_admission = None
    value.replica_policy = "transfer"
    value.metadata, value.reuse_metadata = "ep", None
    value.dynamic_plan_calls = 0
    value._plan_marks = None
    value.normal_stage_counters = {"histogram": 0, "metadata_all_gather": 0}
    value.normal_counts_gate_enabled = True
    value._normal_prefetch_protocol_checked = True
    value.planner_extension = None
    value.planner = object()
    value.selected = torch.tensor([[0, 2] * 4] * 2, dtype=torch.int64)
    value.routed = torch.full_like(value.selected, -999)
    value._planner_topk = lambda: value.selected
    value._cross_server_plan_mode = lambda: "python"
    value.normal_prefetch_cache = None
    value.cross_readiness_metadata, value.counts = consumer, target
    value._normal_layout_cache_valid = False
    value._normal_layout_cache_counts = None
    value.source = value.gates = None
    tree = ast.parse(textwrap.dedent(inspect.getsource(value._forward_impl)))
    block = next(node for node in ast.walk(tree)
                 if isinstance(node, ast.If) and ast.unparse(node.test).startswith("normal_gate_counts is not None"))
    host_calls, copies, gates = [], [], []
    original_copy, original_view = torch.Tensor.copy_, consumer.counts_for_step

    def copy(destination, incoming, *args, **kwargs):
        if (destination is target or destination is consumer.fallback_counts_host or incoming is target or incoming is source):
            copies.append((destination, incoming))
        # The device-identity subclass otherwise reenters this Python spy via
        # __torch_function__; count one actual copy API invocation only.
        with torch._C.DisableTorchFunctionSubclass():
            return original_copy(destination, incoming, *args, **kwargs)

    def host_view(counts, *, epoch, source):
        host_calls.append((counts, epoch, source))
        return original_view(counts, epoch=epoch, source=source)

    def cheap_gate():
        assert value._normal_counts_host is consumer.fallback_counts_host
        assert value._normal_counts_host_epoch == consumer.counts_epoch
        assert torch.equal(value._normal_counts_host, rows)
        gates.append(True)
        return True  # Stop at the real cheap gate, before GPU placement kernels.

    consumer.counts_for_step = host_view
    value._normal_counts_cheap_gate = cheap_gate
    for step in range(2):
        rows = torch.arange(8, dtype=torch.int32).view(2, 4) + step * 40
        _collect(monkeypatch, producer, source, rows.as_subclass(DeviceTensor), step)
        handoff = producer.export_counts_handoff(source)
        copies.clear()
        with monkeypatch.context() as spy:
            spy.setattr(torch.Tensor, "copy_", copy)
            scope = dict(
                vars(musa_experts),
                self=value,
                normal_gate_counts=source,
                normal_gate_counts_handoff=handoff,
                prepare_input=None,
            )
            exec(  # noqa: S102 - execute the production forward handoff block
                compile(
                    ast.Module(body=[block], type_ignores=[]),
                    "actual-forward-counts-handoff",
                    "exec",
                ),
                scope,
            )
            imported_epoch = consumer.counts_epoch
            assert value._normal_gate_counts_mirror_epoch == imported_epoch
            assert value._normal_counts_host_handoff_used
            assert len(copies) == 2, [(
                type(a).__name__,
                a is target,
                b is source,
                a is consumer.fallback_counts_host,
                b is producer.counts_host,
            ) for a, b in copies]
            assert copies[0][0] is target and copies[0][1] is source
            assert copies[1][0] is consumer.fallback_counts_host
            assert copies[1][1] is producer.counts_host
            value._plan_impl(native_only=True)
            assert len(copies) == 2, "planner repeated a counts copy/readback"
        assert host_calls[-1][0] is target
        assert host_calls[-1][1:] == (imported_epoch, "external")
        assert value._normal_gate_counts_mirror_epoch is None
        assert value._normal_counts_gate_no_migration
    assert len(host_calls) == len(gates) == 2
    assert [call[1] for call in host_calls] == [0, 1]


def test_actual_forward_rejects_a_forged_carrier_before_counts_writes(completed, monkeypatch):
    from probeep_runtime.musa_experts import MusaExpertRuntime

    producer, consumer, source, _ = completed
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.counts, value.cross_readiness_metadata = torch.zeros_like(source), consumer
    before = _state(consumer, value.counts)
    copies = []
    monkeypatch.setattr(torch.Tensor, "copy_", lambda *args, **kwargs: copies.append(args))
    with pytest.raises(ValueError, match="certified device counts"):
        value._forward_impl(
            None,
            None,
            None,
            weight_version=0,
            normal_gate_counts=source,
            normal_gate_counts_handoff=(producer, 3, source),
        )
    assert not copies
    _assert_state(consumer, value.counts, before)
