"""Actual runtime entry and cached/planner decision; no GPU or serving claim."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime.placement_reuse import BatchPlacementCertificate, BatchPlacementManifest
from probeep_runtime.test_batch_freeze import fixture

SOURCE = Path(__file__).with_name("musa_experts.py")
TREE = ast.parse(SOURCE.read_text())
CLASS = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "MusaExpertRuntime")
FORWARD = next(n for n in CLASS.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_impl")
DECISION = next(n for n in ast.walk(FORWARD) if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                and isinstance(n.test.left, ast.Name) and n.test.left.id == "certificate_reuse")
FUNCTION = ast.FunctionDef(name="decide",
                           args=ast.arguments(
                               posonlyargs=[],
                               args=[ast.arg(arg=name) for name in ("self", "local_reuse", "certificate_reuse", "no_admission_reuse")],
                               vararg=None,
                               kwonlyargs=[],
                               kw_defaults=[],
                               kwarg=None,
                               defaults=[]),
                           body=[DECISION, ast.Return(value=ast.Name(id="reuse", ctx=ast.Load()))],
                           decorator_list=[])


@pytest.mark.parametrize("certificate,local,result,calls", [(True, True, True, 0), (False, True, False, 0), (False, False, False, 0),
                                                            (None, True, True, 1), (None, False, False, 1)])
def test_actual_vote_branch_reuses_consensus_or_preserves_legacy_vote(monkeypatch, certificate, local, result, calls):
    monkeypatch.setenv("PROBEEP_DP_FORCE_MAX_LEN", "0")
    operations = []
    dist = SimpleNamespace(ReduceOp=SimpleNamespace(MIN="min"), all_reduce=lambda value, **kw: operations.append(kw))
    scope = {"os": os, "torch": torch, "dist": dist}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[FUNCTION], type_ignores=[])), str(SOURCE), "exec"), scope)
    runtime = SimpleNamespace(replan_interval=4,
                              planner=object(),
                              cache=object(),
                              reuse_metadata="control",
                              metadata="data",
                              _reuse_cpu_vote=torch.zeros((), dtype=torch.int32))
    assert scope["decide"](runtime, local, certificate, False) is result
    assert len(operations) == calls
    if calls:
        assert operations[0]["group"] == "control"


@pytest.mark.parametrize("local", [True, False])
def test_existing_aligned_legacy_path_already_has_zero_layer_votes(monkeypatch, local):
    monkeypatch.setenv("PROBEEP_DP_FORCE_MAX_LEN", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_REUSE_ALIGNED", "1")
    scope = {
        "os": os,
        "torch": torch,
        "dist": SimpleNamespace(all_reduce=lambda *a, **kw: pytest.fail("aligned legacy branch already skips MIN"))
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[FUNCTION], type_ignores=[])), str(SOURCE), "exec"), scope)
    runtime = SimpleNamespace(replan_interval=4, planner=object(), cache=object())
    assert scope["decide"](runtime, local, None, False) is local


def test_certificate_true_never_silently_falls_back_after_eligibility_changes():
    scope = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[FUNCTION], type_ignores=[])), str(SOURCE), "exec"), scope)
    with pytest.raises(RuntimeError, match="eligibility changed"):
        scope["decide"](object(), False, True, False)


def voted(runtime, monkeypatch):
    manifest = BatchPlacementManifest((1, ), "data", "control", (0, 1))
    certificate = BatchPlacementCertificate(manifest, (runtime, ))
    certificate.prepare(17)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    assert certificate.vote(manifest.control_group) == (True, )
    return certificate


def inputs():
    return (torch.empty((8, 128), dtype=torch.bfloat16), torch.zeros((8, 2), dtype=torch.int64), torch.ones((8, 2)))


@pytest.mark.parametrize("change", ["batch", "layer", "version", "shape", "gate"])
def test_actual_forward_rejects_stale_certificate_before_staging(monkeypatch, change):
    runtime, binding = fixture()
    certificate = voted(runtime, monkeypatch)
    staged = []
    runtime.stage = lambda *a, **kw: staged.append(True)
    args = list(inputs())
    options = dict(weight_version=3,
                   native_forward=lambda *a: None,
                   normal_gate_decision=False,
                   normal_reuse_certificate=certificate,
                   normal_reuse_batch_id=17,
                   normal_reuse_layer_id=1)
    if change == "batch":
        options["normal_reuse_batch_id"] = 18
    if change == "layer":
        options["normal_reuse_layer_id"] = 2
    if change == "version":
        options["weight_version"] = 4
    if change == "shape":
        args[0] = torch.empty((9, 128), dtype=torch.bfloat16)
    if change == "gate":
        options["normal_gate_decision"] = True
    with pytest.raises((RuntimeError, ValueError)):
        runtime._forward_impl(*args, **options)
    assert staged == [] and certificate.cursor == 0
    assert runtime.cache._batch_freeze is not None
    certificate.release()


def test_valid_actual_forward_authorizes_before_stage_and_abort_keeps_storage_rules(monkeypatch):
    runtime, binding = fixture()
    certificate = voted(runtime, monkeypatch)
    runtime.normal_admission = None
    runtime.normal_event_timeline_enabled = False

    class StageReached(Exception):
        pass

    def stage(*a, **kw):
        assert certificate.cursor == 1 and runtime.cache._batch_freeze is not None
        raise StageReached()

    runtime.stage = stage
    with pytest.raises(StageReached):
        runtime._forward_impl(*inputs(),
                              weight_version=3,
                              native_forward=lambda *a: None,
                              normal_gate_decision=False,
                              normal_reuse_certificate=certificate,
                              normal_reuse_batch_id=17,
                              normal_reuse_layer_id=1)
    certificate.release()
    assert runtime.cache._batch_freeze is None
