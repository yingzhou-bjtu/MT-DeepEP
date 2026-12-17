"""Root-forward ownership and actual adapter handoff; CPU-only, no model FFN."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime.placement_reuse import (BatchPlacementCertificate, BatchPlacementExecution, BatchPlacementManifest,
                                             current_batch_placement_execution)
from probeep_runtime.test_batch_freeze import fixture as bank_fixture

LAYERS = (1, 4, 9)
SOURCE = Path(__file__).with_name("sglang_prefill.py")
TREE = ast.parse(SOURCE.read_text())
INSTALL = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "install")
OFFICIAL = next(n for n in INSTALL.body if isinstance(n, ast.FunctionDef) and n.name == "run_official")
FORWARD = next(n for n in INSTALL.body if isinstance(n, ast.FunctionDef) and n.name == "forward")


def execution(monkeypatch, veto=()):
    runtimes = [bank_fixture()[0] for _ in LAYERS]
    manifest = BatchPlacementManifest(LAYERS, object(), object(), (0, 1))
    certificate = BatchPlacementCertificate(manifest, runtimes)
    certificate.prepare(17)

    def reduce(packet, **kwargs):
        for index in veto:
            packet[index, 0] = 0

    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    certificate.vote(manifest.control_group)
    return BatchPlacementExecution(certificate), runtimes


def native(scope, runtimes, index):
    runtime = runtimes[index]
    options = scope.runtime_options(runtime, batch_id=17, layer_id=LAYERS[index])
    return options["normal_reuse_certificate"].consume(runtime,
                                                       batch_id=options["normal_reuse_batch_id"],
                                                       layer_id=options["normal_reuse_layer_id"],
                                                       weight_version=3,
                                                       input_shape=(8, 128, 2))


def assert_thawed(runtimes):
    assert current_batch_placement_execution() is None
    assert all(runtime.cache._batch_freeze is None for runtime in runtimes)


def test_root_success_consumes_complete_manifest_and_is_one_shot(monkeypatch):
    scope, runtimes = execution(monkeypatch, veto=(1, ))
    assert scope.run(lambda: [native(scope, runtimes, i) for i in range(3)]) == [True, False, True]
    assert scope.state == "finished" and scope.certificate.state == "released"
    assert_thawed(runtimes)
    with pytest.raises(RuntimeError, match="fresh"):
        scope.run(lambda: pytest.fail("cannot replay a root certificate"))


def test_actual_adapter_official_handoff_mixed_with_cached_layers(monkeypatch):
    monkeypatch.delenv("PROBEEP_GRAPH_BACKEND_DECODE", raising=False)
    scope, runtimes = execution(monkeypatch)
    calls = []

    def original(layer, hidden, topk):
        assert runtimes[1].cache._batch_freeze is None
        calls.append(layer.layer_id)
        return "official"

    namespace = dict(os=os, torch=torch, original=original, current_batch_placement_execution=current_batch_placement_execution)
    exec(compile(ast.Module(body=[OFFICIAL], type_ignores=[]), str(SOURCE), "exec"), namespace)

    def root():
        first = native(scope, runtimes, 0)
        middle = namespace["run_official"](SimpleNamespace(layer_id=4),
                                           None,
                                           None,
                                           agreed_gate=True,
                                           data_group=scope.certificate.manifest.data_group,
                                           batch_id=17)
        last = native(scope, runtimes, 2)
        return first, middle, last

    assert scope.run(root) == (True, "official", True)
    assert calls == [4]
    assert_thawed(runtimes)


@pytest.mark.parametrize("damage", ["unproved", "group", "batch", "order"])
def test_unproved_official_exit_fails_before_original_and_aborts(monkeypatch, damage):
    scope, runtimes = execution(monkeypatch)
    calls = []
    kwargs = dict(globally_agreed=True, data_group=scope.certificate.manifest.data_group, batch_id=17)
    layer = 1
    if damage == "unproved":
        kwargs["globally_agreed"] = False
    if damage == "group":
        kwargs["data_group"] = object()
    if damage == "batch":
        kwargs["batch_id"] = 18
    if damage == "order":
        layer = 4
    with pytest.raises(RuntimeError):
        scope.run(lambda: scope.official(layer, lambda: calls.append(True), **kwargs))
    assert calls == [] and scope.state == "aborted"
    assert_thawed(runtimes)


@pytest.mark.parametrize("after", [0, 1, 3])
def test_root_exception_preserves_original_and_thaws_metadata(monkeypatch, after):
    scope, runtimes = execution(monkeypatch)
    error = ValueError("root failed")

    def root():
        for i in range(after):
            native(scope, runtimes, i)
        raise error

    with pytest.raises(ValueError) as caught:
        scope.run(root)
    assert caught.value is error and scope.state == "aborted"
    assert_thawed(runtimes)


def test_missing_layer_success_is_error_not_partial_certificate(monkeypatch):
    scope, runtimes = execution(monkeypatch)
    with pytest.raises(RuntimeError, match="complete"):
        scope.run(lambda: native(scope, runtimes, 0))
    assert scope.state == "aborted"
    assert_thawed(runtimes)


def test_nested_root_is_rejected_without_context_leak(monkeypatch):
    scope, runtimes = execution(monkeypatch)
    other = BatchPlacementExecution(scope.certificate)
    with pytest.raises(RuntimeError, match="non-nested"):
        scope.run(lambda: other.run(lambda: None))
    assert scope.state == "aborted"
    assert_thawed(runtimes)


def test_abort_keeps_pending_gpu_completion_metadata(monkeypatch):
    scope, runtimes = execution(monkeypatch)
    event = SimpleNamespace(query=lambda: pytest.fail("root abort must not poll GPU"))
    runtimes[0].normal_bank_binding.access.update(done=event, pending=True)
    with pytest.raises(ValueError, match="stop"):
        scope.run(lambda: (_ for _ in ()).throw(ValueError("stop")))
    assert_thawed(runtimes)
    assert runtimes[0].normal_bank_binding.access["done"] is event
    assert runtimes[0].normal_bank_binding.access["pending"]


def test_stale_cleanup_pins_freezes_but_restores_context(monkeypatch):
    scope, runtimes = execution(monkeypatch)
    error = ValueError("root failed")

    def root():
        runtimes[1].cache.generation += 1  # illegal direct mutation, bypassing guarded API
        raise error

    with pytest.raises(RuntimeError, match="could not be released") as caught:
        scope.run(root)
    assert caught.value.__cause__ is error
    assert hasattr(caught.value, "cleanup_error")
    assert scope.state == "pinned" and current_batch_placement_execution() is None
    assert all(runtime.cache._batch_freeze is not None for runtime in runtimes)


def test_no_root_scope_preserves_official_adapter_body(monkeypatch):
    monkeypatch.delenv("PROBEEP_GRAPH_BACKEND_DECODE", raising=False)
    namespace = dict(os=os,
                     torch=torch,
                     original=lambda *args: "original",
                     current_batch_placement_execution=current_batch_placement_execution)
    exec(compile(ast.Module(body=[OFFICIAL], type_ignores=[]), str(SOURCE), "exec"), namespace)
    assert namespace["run_official"](SimpleNamespace(layer_id=1), None, None) == "original"


@pytest.mark.parametrize("mode", ["graph", "decode"])
def test_certified_root_rejects_actual_capture_decode_boundaries(monkeypatch, mode):
    scope, runtimes = execution(monkeypatch)
    if mode == "graph":
        node = next(n for n in FORWARD.body if isinstance(n, ast.If) and isinstance(n.test, ast.Call)
                    and getattr(n.test.func, "id", None) == "_normal_graph_capture_active")
    else:
        node = next(n for n in FORWARD.body if isinstance(n, ast.If) and isinstance(n.test, ast.UnaryOp)
                    and isinstance(n.test.operand, ast.Call) and getattr(n.test.operand.func, "id", None) == "get_is_extend_in_batch")
    namespace = {
        "current_batch_placement_execution": current_batch_placement_execution,
        "_normal_graph_capture_active": lambda: True,
        "get_is_extend_in_batch": lambda: False
    }
    guard = ast.FunctionDef(name="guard",
                            args=ast.arguments(posonlyargs=[], args=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None,
                                               defaults=[]),
                            body=[node],
                            decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[])), str(SOURCE), "exec"), namespace)
    with pytest.raises(RuntimeError, match="eager prefill"):
        scope.run(namespace["guard"])
    assert scope.state == "aborted"
    assert_thawed(runtimes)


def test_actual_adapter_forward_options_include_explicit_root_certificate(monkeypatch):
    scope, runtimes = execution(monkeypatch)
    node = next(
        n for n in ast.walk(FORWARD)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name) and n.test.left.id == "execution"
        and any(isinstance(k, ast.Call) and isinstance(k.func, ast.Attribute) and k.func.attr == "runtime_options" for k in ast.walk(n)))
    namespace = dict(execution=scope, runtime=runtimes[0], batch_identity=17, layer_id=1, forward_options={"native_forward": object()})

    def root():
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
        assert namespace["forward_options"]["normal_reuse_certificate"] is scope.certificate
        return [native(scope, runtimes, i) for i in range(3)]

    assert scope.run(root) == [True, True, True]
    assert_thawed(runtimes)
