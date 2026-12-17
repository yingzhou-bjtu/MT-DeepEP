"""Retirement may skip fences only with a global empty-resource certificate."""

from types import SimpleNamespace

import pytest
import torch
from probeep_runtime import musa_experts as runtime


def empty_runtime(**changes):
    fields = dict(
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
    fields.update(changes)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "field",
    [
        "weight_ipc",
        "gpu_replica_cache",
        "normal_prefetch_cache",
        "data_graph",
        "weight_stream",
        "normal_weight_stream",
        "normal_weight_pending_update",
    ],
)
def test_any_import_cache_or_graph_requires_original_fences(field):
    assert runtime.normal_retirement_required([empty_runtime(**{field: object()})])


@pytest.mark.parametrize(
    "changes",
    [
        {
            "ffn_mode": "bf16"
        },
        {
            "normal_async_weight_transfer_enabled": True
        },
        {
            "normal_prepare_input_overlap": True
        },
        {
            "_normal_async_tensors": [object()]
        },
        {
            "_cross_pending_batches": [{
                "staging": [object()]
            }]
        },
        {
            "_cross_pending_batches": None
        },
        {
            "_lag1_cross_planner": object()
        },
        {
            "normal_weight_pending_requests": [object()]
        },
    ],
)
def test_other_lifecycles_never_receive_empty_certificate(changes):
    assert runtime.normal_retirement_required([empty_runtime(**changes)])


@pytest.mark.parametrize("field", ["ffn_mode", "weight_ipc", "normal_weight_pending_requests"])
def test_resource_snapshot_does_not_read_tensor_metadata(monkeypatch, field):
    state = empty_runtime(**{field: torch.tensor(0)})

    def forbidden(*args, **kwargs):
        raise AssertionError("resource certificate read tensor data")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    assert runtime.normal_retirement_required([state])


def test_only_explicit_empty_capabilities_form_local_zero_vote():
    assert not runtime.normal_retirement_required([])
    assert not runtime.normal_retirement_required([empty_runtime()])
    assert runtime.normal_retirement_required([SimpleNamespace()])


@pytest.mark.parametrize("local_pending, remote_pending", [(False, False), (False, True), (True, False)])
def test_global_max_not_local_state_controls_retirement(monkeypatch, local_pending, remote_pending):
    events = []
    group = object()
    state = empty_runtime(weight_ipc=object() if local_pending else None)
    state.retire_normal_data_plane = lambda: events.append("retire") or local_pending
    monkeypatch.setattr(runtime.dist, "get_backend", lambda g: "gloo")

    def vote(value, *, op, group):
        assert value.device.type == "cpu" and value.dtype == torch.int32
        assert op == runtime.dist.ReduceOp.MAX
        events.append("vote")
        value.fill_(max(int(value), int(remote_pending)))

    monkeypatch.setattr(runtime.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(runtime.dist, "all_reduce", vote)
    monkeypatch.setattr(runtime.dist, "barrier", lambda **kwargs: events.append("barrier"))
    monkeypatch.setattr(
        runtime.torch,
        "musa",
        SimpleNamespace(synchronize=lambda: events.append("sync"), empty_cache=lambda: events.append("empty")),
        raising=False,
    )
    result = runtime.retire_normal_data_planes_at_batch_boundary({"layer": state}, group)
    if local_pending or remote_pending:
        assert events == ["vote", "sync", "barrier", "retire", "empty"]
        assert result == int(local_pending)
    else:
        assert events == ["vote"] and result == 0


def test_non_gloo_backend_preserves_old_path(monkeypatch):
    events = []
    monkeypatch.setattr(runtime.dist, "get_backend", lambda g: "mccl")
    monkeypatch.setattr(runtime.dist, "all_reduce", lambda *a, **k: pytest.fail("CPU vote on device backend"))
    monkeypatch.setattr(runtime.dist, "barrier", lambda **kwargs: events.append("barrier"))
    monkeypatch.setattr(
        runtime.torch,
        "musa",
        SimpleNamespace(synchronize=lambda: events.append("sync"), empty_cache=lambda: events.append("empty")),
        raising=False,
    )
    assert runtime.retire_normal_data_planes_at_batch_boundary({}, object()) == 0
    assert events == ["sync", "barrier", "empty"]


def test_invalid_group_does_not_choose_a_different_collective_path(monkeypatch):

    def unknown(group):
        raise RuntimeError("invalid process group")

    monkeypatch.setattr(runtime.dist, "get_backend", unknown)
    monkeypatch.setattr(runtime.dist, "all_reduce", lambda *a, **k: pytest.fail("unexpected vote"))
    monkeypatch.setattr(runtime.dist, "barrier", lambda *a, **k: pytest.fail("unexpected barrier"))
    with pytest.raises(RuntimeError, match="invalid process group"):
        runtime.retire_normal_data_planes_at_batch_boundary({}, object())


def idle_cross_runtime(**changes):
    """The cross publisher owns no local-async resources in this exact state."""
    fields = dict(
        _normal_cross_server_active=True,
        normal_async_weight_transfer_enabled=True,
        _normal_async_tensors=[],
        _cross_pending_batches=[],
        _lag1_cross_planner=None,
    )
    fields.update(changes)
    return empty_runtime(**fields)


def test_idle_cross_publisher_does_not_use_enabled_local_async_capability():
    state = idle_cross_runtime()
    assert state.normal_async_weight_transfer_enabled is True
    assert not runtime.normal_retirement_required([state])


@pytest.mark.parametrize("cross_active", [False, None, 1, torch.tensor(True)])
def test_only_exact_cross_active_certifies_unused_local_async(cross_active):
    assert runtime.normal_retirement_required([idle_cross_runtime(_normal_cross_server_active=cross_active)])


@pytest.mark.parametrize("field", [
    "weight_ipc",
    "gpu_replica_cache",
    "normal_prefetch_cache",
    "data_graph",
    "weight_stream",
    "normal_weight_stream",
    "normal_weight_pending_update",
    "_lag1_cross_planner",
])
def test_cross_publisher_with_any_retained_resource_keeps_fences(field):
    assert runtime.normal_retirement_required([idle_cross_runtime(**{field: object()})])


@pytest.mark.parametrize("field", [
    "weight_ipc",
    "gpu_replica_cache",
    "normal_prefetch_cache",
    "data_graph",
    "weight_stream",
    "normal_weight_stream",
    "normal_weight_pending_update",
    "normal_weight_pending_requests",
    "normal_prepare_input_overlap",
])
def test_cross_publisher_unknown_resource_is_not_an_empty_certificate(field):
    state = idle_cross_runtime()
    delattr(state, field)
    assert runtime.normal_retirement_required([state])


@pytest.mark.parametrize("field", [
    "normal_weight_pending_requests",
    "_normal_async_tensors",
    "_cross_pending_batches",
])
@pytest.mark.parametrize("pending", [[object()], None, object()])
def test_cross_publisher_pending_or_unknown_lists_keep_fences(field, pending):
    assert runtime.normal_retirement_required([idle_cross_runtime(**{field: pending})])


def test_cross_publisher_input_overlap_still_requires_original_fences():
    assert runtime.normal_retirement_required([idle_cross_runtime(normal_prepare_input_overlap=True)])


@pytest.mark.parametrize("remote_pending", [False, True])
def test_cross_publisher_global_vote_preserves_remote_resource_drain(monkeypatch, remote_pending):
    events = []
    group = object()
    state = idle_cross_runtime()
    state.retire_normal_data_plane = lambda: events.append("retire") or False
    monkeypatch.setattr(runtime.dist, "get_backend", lambda g: "gloo")

    def vote(value, *, op, group):
        assert value.device.type == "cpu" and value.dtype == torch.int32
        assert op == runtime.dist.ReduceOp.MAX
        assert int(value) == 0, "idle cross path voted for unused local-async capability"
        value.fill_(int(remote_pending))
        events.append("vote")

    monkeypatch.setattr(runtime.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(runtime.dist, "all_reduce", vote)
    monkeypatch.setattr(runtime.dist, "barrier", lambda **kwargs: events.append("barrier"))
    monkeypatch.setattr(runtime.torch,
                        "musa",
                        SimpleNamespace(synchronize=lambda: events.append("sync"), empty_cache=lambda: events.append("empty")),
                        raising=False)
    assert runtime.retire_normal_data_planes_at_batch_boundary({"layer": state}, group) == 0
    assert events == (["vote", "sync", "barrier", "retire", "empty"] if remote_pending else ["vote"])


def test_idle_cross_uncreated_lazy_resources_preserve_existing_empty_defaults():
    state = idle_cross_runtime()
    for name in ("_normal_async_tensors", "_cross_pending_batches", "_lag1_cross_planner"):
        delattr(state, name)
    assert not runtime.normal_retirement_required([state])


def inactive_configured_cross_runtime(**changes):
    fields = dict(normal_cross_server_enabled=True, _normal_cross_server_active=False)
    fields.update(changes)
    return idle_cross_runtime(**fields)


def test_configured_cross_without_admission_does_not_drain_unused_async():
    state = inactive_configured_cross_runtime()
    assert state.normal_async_weight_transfer_enabled is True
    assert not runtime.normal_retirement_required([state])


@pytest.mark.parametrize("field,value", [
    ("normal_cross_server_enabled", False),
    ("normal_cross_server_enabled", None),
    ("normal_cross_server_enabled", 1),
    ("_normal_cross_server_active", None),
    ("_normal_cross_server_active", 0),
])
def test_configured_cross_skip_requires_exact_known_capability_and_activity(field, value):
    assert runtime.normal_retirement_required([inactive_configured_cross_runtime(**{field: value})])


@pytest.mark.parametrize("field", ["normal_cross_server_enabled", "_normal_cross_server_active"])
def test_configured_cross_missing_state_cannot_skip(field):
    state = inactive_configured_cross_runtime()
    delattr(state, field)
    assert runtime.normal_retirement_required([state])


@pytest.mark.parametrize("field", [
    "weight_ipc",
    "gpu_replica_cache",
    "normal_prefetch_cache",
    "data_graph",
    "weight_stream",
    "normal_weight_stream",
    "normal_weight_pending_update",
    "_lag1_cross_planner",
])
def test_configured_cross_without_admission_retained_resources_still_drain(field):
    assert runtime.normal_retirement_required([inactive_configured_cross_runtime(**{field: object()})])


@pytest.mark.parametrize("field", [
    "normal_weight_pending_requests",
    "_normal_async_tensors",
    "_cross_pending_batches",
])
@pytest.mark.parametrize("pending", [[object()], None])
def test_configured_cross_without_admission_pending_lists_still_drain(field, pending):
    assert runtime.normal_retirement_required([inactive_configured_cross_runtime(**{field: pending})])


def test_configured_cross_without_admission_preserves_warm_allocator(monkeypatch):
    state = inactive_configured_cross_runtime()
    votes = []
    group = object()
    monkeypatch.setattr(runtime.dist, "get_backend", lambda _: "gloo")

    def vote(value, *, op, group):
        assert op == runtime.dist.ReduceOp.MAX and value.device.type == "cpu"
        votes.append(int(value))

    def forbidden(*args, **kwargs):
        pytest.fail("idle configured publisher drained the device or allocator")

    monkeypatch.setattr(runtime.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(runtime.dist, "all_reduce", vote)
    monkeypatch.setattr(runtime.dist, "barrier", forbidden)
    monkeypatch.setattr(runtime.torch, "musa", SimpleNamespace(synchronize=forbidden, empty_cache=forbidden), raising=False)
    state.retire_normal_data_plane = forbidden
    assert runtime.retire_normal_data_planes_at_batch_boundary({"layer": state}, group) == 0
    assert votes == [0]
