"""Planner capacity must fail closed before a rank enters its native extension."""

import ast
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from probeep_runtime.prefill_metadata import PlannerCapacity


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=8))
    try:
        # Even if the peer has a larger build and the other rank has no rows, the
        # choice is made with the narrowest ceiling, not this worker's preference.
        planner = PlannerCapacity(4096 if rank == 0 else 8192)
        for requests, padding, fits in [([2048, 2047], 0, True), ([2048, 2047], 1, True), ([2048, 2048], 1, False), ([17], 0, True)]:
            local = torch.empty(sum(requests) + padding if rank else 0, 8)
            assert planner.admits(dist.group.WORLD, local.shape[0]) is fits
    finally:
        dist.destroy_process_group()


def test_all_ranks_agree_even_without_layout_vote(tmp_path):
    torch.multiprocessing.spawn(_worker, args=("file://" + str(tmp_path / "store"), ), nprocs=2)


def test_reservation_cannot_exceed_compiled_limit():
    assert PlannerCapacity.scratch_rows(1, 2048, 512) == 512
    assert PlannerCapacity.scratch_rows(4096, 2048, 4096) == 4096
    assert PlannerCapacity.scratch_rows(17, 8192, 4096) == 4096
    with pytest.raises(ValueError, match="compiled capacity"):
        PlannerCapacity.scratch_rows(4097, 2048, 4096)


def test_resolved_gate_exposes_max_even_without_diagnostics(monkeypatch):
    from probeep_runtime.sglang_prefill import _NormalLayoutGateDecision

    monkeypatch.delenv("PROBEEP_NORMAL_HOT_GATE_EMA_ACT", raising=False)
    gate = _NormalLayoutGateDecision(work=SimpleNamespace(wait=lambda: None),
                                     values=torch.tensor([0, 0, -4097, 17, -17, 2]),
                                     world=2,
                                     batch_value=17,
                                     histogram=None,
                                     stats=(),
                                     diagnostics={})
    gate.resolve()
    assert gate.max_rank_rows == 4097
    assert not gate.tokens_consistent


def test_adapter_uses_current_layer_vote_without_another_shape_collective(monkeypatch):
    source = Path(__file__).with_name("sglang_prefill.py")
    tree = ast.parse(source.read_text())
    forward = next(f for fn in tree.body if getattr(fn, "name", None) == "install" for f in fn.body
                   if getattr(f, "name", None) == "forward" and any(
                       isinstance(node, ast.Name) and node.id == "planner_capacity" for node in ast.walk(f)))
    branch = next(node for node in forward.body
                  if isinstance(node, ast.If) and ast.unparse(node.test).startswith("planner_capacity is not None"))
    forward.body = [branch]
    calls = []
    monkeypatch.setattr(dist, "all_reduce", lambda value, *, op, group: calls.append(op))
    layer, group, routes = object(), object(), object()
    home = []
    scope = dict(planner_capacity=PlannerCapacity(4096),
                 impl=SimpleNamespace(group=group),
                 _normal_gate_control_group=lambda g: g,
                 drain_normal_cross_publishes=lambda runtimes: None,
                 states={},
                 deactivate_normal_weight_banks=home.append,
                 trace=SimpleNamespace(emit=lambda *a, **kw: None),
                 early_pack=None,
                 batch_identity=3,
                 run_official=lambda layer, hidden, topk, **kwargs: (topk, kwargs))
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(source), "exec"), scope)
    # This rank's own rows always fit. It must follow the current layer's global
    # maximum, not the previous layer's answer or this rank's shape.
    hidden = torch.empty(64, 1)
    for global_rows in (4095, 4096, 4097, 4096):
        scope["voted_rows"] = global_rows
        result = scope["forward"](layer, hidden, routes)
        if global_rows > 4096:
            assert result == (routes, {"agreed_gate": True, "data_group": group, "batch_id": 3})
        else:
            assert result is None
    assert home == [layer]
    assert calls == [dist.ReduceOp.MIN]
