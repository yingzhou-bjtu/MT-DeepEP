"""Actual local cache/bank freeze guards, separate from vector voting tests."""
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime.test_normal_bank_binding import fixture as bank_fixture
from probeep_runtime.replica_cache import ReplicaCache

SHAPE = (2, 2, 4, 128, 256, 8, 2)
LAYERS = (1, 4, 9)


def fixture():
    layer, runtime, banks = bank_fixture()
    from probeep_runtime.test_normal_bank_binding import bind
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
    for name, value in zip(("world", "home", "slots", "hidden", "intermediate", "tokens", "topk"), SHAPE):
        setattr(runtime, name, value)
    runtime.cache = ReplicaCache(2, 2, 2)
    for _ in range(7):
        runtime.cache.commit(runtime.cache.prepare([[2, -1], [-1, -1]], 3))
    runtime.placement_generation, runtime.placement_version = 7, 3
    runtime.ffn_mode = "fp8"
    runtime.data_graph = None
    runtime.normal_prefetch_cache = None
    runtime.normal_async_weight_transfer_enabled = False
    runtime.normal_prepare_input_overlap = False
    runtime.replan_interval = 4
    runtime.placement_age = 1
    runtime.eager_forward_count = 2
    runtime.planner = object()
    runtime._cross_pending_batches = []
    runtime.normal_weight_pending_requests = []
    runtime.normal_weight_pending_update = None
    return runtime, bind(layer, runtime, banks)


def start(runtime, binding, **changes):
    args = dict(layers=LAYERS, epoch=7, version=3, shape=SHAPE)
    args.update(changes)
    return binding.begin_batch_certificate(runtime, **args)


def test_freeze_blocks_actual_writer_and_weight_update():
    runtime, binding = fixture()
    token = start(runtime, binding)
    assert binding.validate_batch_certificate(runtime, token)
    with pytest.raises(RuntimeError, match="frozen"):
        binding.before_write(runtime)
    with pytest.raises(RuntimeError, match="certificate"):
        runtime.sync_weights(4)
    with pytest.raises(RuntimeError, match="frozen"):
        runtime.transfer_weight_batch(SimpleNamespace(transfers=()))
    binding.end_batch_certificate(runtime, token)
    assert runtime.cache._batch_freeze is None


@pytest.mark.parametrize("change", [
    {
        "layers": ()
    },
    {
        "layers": (1, 1)
    },
    {
        "layers": (-1, )
    },
    {
        "epoch": -1
    },
    {
        "version": -1
    },
    {
        "epoch": 8
    },
    {
        "version": 4
    },
    {
        "shape": (2, 2, 4, 128, 256, 9, 2)
    },
])
def test_invalid_request_never_installs_freeze(change):
    runtime, binding = fixture()
    with pytest.raises((ValueError, RuntimeError)):
        start(runtime, binding, **change)
    assert binding.access.get("batch_certificate") is None and runtime.cache._batch_freeze is None


@pytest.mark.parametrize("field,value", [
    ("_cross_pending_batches", [{
        "works": [object()]
    }]),
    ("normal_weight_pending_requests", [object()]),
    ("normal_weight_pending_update", object()),
    ("placement_generation", 8),
    ("placement_version", 4),
    ("tokens", torch.tensor(8)),
    ("hidden", None),
])
def test_pending_or_unknown_runtime_proof_rejected(field, value):
    runtime, binding = fixture()
    setattr(runtime, field, value)
    with pytest.raises((ValueError, RuntimeError)):
        start(runtime, binding)
    assert binding.access.get("batch_certificate") is None


@pytest.mark.parametrize("field", ["generation", "weight_version"])
def test_changed_state_detected_before_consumer_and_freeze_retained(field):
    runtime, binding = fixture()
    token = start(runtime, binding)
    setattr(runtime.cache, field, getattr(runtime.cache, field) + 1)
    with pytest.raises(RuntimeError):
        binding.validate_batch_certificate(runtime, token)
    with pytest.raises(RuntimeError):
        binding.begin_consumer(runtime)  # validation precedes stream/GPU access
    with pytest.raises(RuntimeError):
        binding.end_batch_certificate(runtime, token)
    assert runtime.cache._batch_freeze is token


def test_repeated_same_epoch_rejects_old_token():
    runtime, binding = fixture()
    old = start(runtime, binding)
    binding.end_batch_certificate(runtime, old)
    new = start(runtime, binding)
    assert old is not new
    with pytest.raises(RuntimeError, match="stale"):
        binding.end_batch_certificate(runtime, old)
    binding.end_batch_certificate(runtime, new)


def test_metadata_thaw_keeps_gpu_storage_lease():
    runtime, binding = fixture()
    token = start(runtime, binding)
    event = SimpleNamespace(done=False)
    event.query = lambda: event.done
    binding.access.update(done=event, pending=True)
    closed = []
    runtime.weight_ipc = SimpleNamespace(closed=False, close=lambda **kw: closed.append(kw))
    binding.end_batch_certificate(runtime, token)
    assert runtime.cache._batch_freeze is None
    assert not runtime.retire_normal_data_plane() and closed == []
    event.done = True
    assert runtime.retire_normal_data_plane() and len(closed) == 1


def test_next_batch_does_not_force_gpu_host_sync():
    runtime, binding = fixture()
    event = SimpleNamespace(query=lambda: pytest.fail("metadata freeze must not poll GPU"))
    binding.access.update(done=event, pending=True)
    for _ in range(2):
        token = start(runtime, binding)
        binding.end_batch_certificate(runtime, token)
    assert binding.access["pending"] and binding.access["done"] is event


def test_active_host_reader_prevents_thaw():
    runtime, binding = fixture()
    token = start(runtime, binding)
    binding.access["reader"] = object()
    with pytest.raises(RuntimeError, match="consumer"):
        binding.end_batch_certificate(runtime, token)
    assert runtime.cache._batch_freeze is token
    binding.access["reader"] = None
    binding.end_batch_certificate(runtime, token)


def test_direct_cache_mutators_and_stolen_token_rejected():
    runtime, binding = fixture()
    update = runtime.cache.prepare([[-1, -1], [-1, -1]], 4)
    before = (runtime.cache.generation, runtime.cache.weight_version, runtime.cache.residents)
    token = start(runtime, binding)
    for mutation in (lambda: runtime.cache.commit(update), runtime.cache.invalidate, lambda: runtime.cache.release_batch_freeze(object())):
        with pytest.raises(RuntimeError):
            mutation()
    assert before == (runtime.cache.generation, runtime.cache.weight_version, runtime.cache.residents)
    binding.end_batch_certificate(runtime, token)
    runtime.cache.commit(update)
    assert runtime.cache.weight_version == 4


def test_identical_metadata_cache_replacement_is_detected():
    runtime, binding = fixture()
    token = start(runtime, binding)
    old = runtime.cache
    replacement = ReplicaCache(2, 2, 2)
    for _ in range(7):
        replacement.commit(replacement.prepare([[2, -1], [-1, -1]], 3))
    runtime.cache = replacement
    with pytest.raises(RuntimeError, match="changed"):
        binding.validate_batch_certificate(runtime, token)
    assert old._batch_freeze is token
    runtime.cache = old
    binding.end_batch_certificate(runtime, token)


def test_current_batch_survives_reuse_age_increment_but_next_batch_vetoes():
    runtime, binding = fixture()
    runtime.placement_age = runtime.replan_interval - 1
    token = start(runtime, binding)
    runtime.placement_age += 1
    runtime.eager_forward_count += 1
    assert binding.validate_batch_certificate(runtime, token)
    binding.end_batch_certificate(runtime, token)
    with pytest.raises(RuntimeError, match="reusable"):
        start(runtime, binding)


@pytest.mark.parametrize("field,value", [("hidden", 256), ("intermediate", 128), ("slots", 5)])
def test_runtime_dimensions_cannot_certify_another_physical_bank(field, value):
    runtime, binding = fixture()
    setattr(runtime, field, value)
    with pytest.raises(ValueError, match="physical FP8"):
        binding.begin_batch_certificate(
            runtime,
            layers=LAYERS,
            epoch=7,
            version=3,
            shape=tuple(getattr(runtime, name) for name in ("world", "home", "slots", "hidden", "intermediate", "tokens", "topk")))
    assert runtime.cache._batch_freeze is None


def test_second_local_freeze_cannot_replace_first():
    runtime, binding = fixture()
    token = start(runtime, binding)
    with pytest.raises(RuntimeError, match="already active"):
        start(runtime, binding)
    binding.end_batch_certificate(runtime, token)
