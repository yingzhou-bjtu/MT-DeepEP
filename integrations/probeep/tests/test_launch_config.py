"""Verify parent/worker selection without importing MUSA or applying server patches."""
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_gate_capture_uses_token_rows_without_editing_sglang(monkeypatch):
    # Importing the launcher itself starts the service.
    tree = ast.parse((ROOT / 'launch.py').read_text())
    names = {'_install_musa_topk_scope_compat', '_install_breakable_moe_gate_contract'}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = dict(torch=torch, os=os, Path=Path)
    exec(compile(tree, 'launch.py', 'exec'), scope)
    gate = SimpleNamespace(_is_musa=True, biased_grouped_topk_gpu=lambda *args: 'fallback', moe_fused_gate=lambda *args: 'replay')
    monkeypatch.setitem(sys.modules, 'sglang.srt.layers.moe', SimpleNamespace(topk=gate))
    backend = 'sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph'
    monkeypatch.setitem(sys.modules, backend, SimpleNamespace(eager_on_graph=lambda enabled: lambda fn: fn))
    mode = 'sglang.srt.model_executor.runner_utils.capture_mode'
    capturing = True
    monkeypatch.setitem(sys.modules, mode, SimpleNamespace(get_is_capture_mode=lambda: capturing))
    monkeypatch.setenv('PROBEEP_GRAPH_BACKEND_DECODE', 'breakable')
    scope['_install_musa_topk_scope_compat']()
    scope['_install_breakable_moe_gate_contract']()
    logits = torch.empty(3, 256)
    args = (torch.empty(3, 8), logits, torch.zeros(256), 8, True, 1, 1)
    weights, ids = gate.biased_grouped_topk_gpu(*args)
    assert weights.shape == ids.shape == (3, 8)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert gate.moe_fused_gate(gating_output=logits, correction_bias=None, topk=6)[0].shape == (3, 6)
    capturing = False
    assert gate.biased_grouped_topk_gpu(*args) == 'replay'


@pytest.mark.parametrize('mode', ['--baseline', '--probeep'])
def test_worker_with_filtered_env_uses_parent_mode(mode):
    parent = '''
import json, os, subprocess, sys
from pathlib import Path
from service_config import configure
configure()
assert sys.argv[1:] == ['--deepep-mode', 'normal']
worker = {k:v for k,v in os.environ.items() if not k.startswith('PROBEEP_')}
code = "from service_config import configure; configure(); import os, json; print(json.dumps(dict(os.environ)))"
restored = json.loads(subprocess.check_output([sys.executable,'-c',code], env=worker))
on = 'PROBEEP_NORMAL_PREFILL' in os.environ
assert on == ('PROBEEP_NORMAL_PREFILL' in restored)
assert ('PROBEEP_NORMAL_ADMISSION_PROFILE' in restored) == on
if on:
    assert restored['PROBEEP_NORMAL_PREFILL'] == 'probeep'
    assert Path(restored['PROBEEP_NORMAL_ADMISSION_PROFILE']).is_file()
    assert restored['PROBEEP_MUSA_REPLICA_SLOTS'] == '16'
    assert restored['PROBEEP_CROSS_SERVER_MIGRATION'] == '0'
assert 'PROBEEP_BENCH_CONTROL_HOST' not in restored
print(os.environ['MT_DEEPEP_SESSION_DIR'])
'''
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PROBEEP_', 'MT_DEEPEP_SESSION'))}
    path = subprocess.check_output([sys.executable, '-c', parent, mode, '--deepep-mode', 'normal'], cwd=ROOT, env=env, text=True).strip()
    assert not Path(path).exists()


@pytest.mark.parametrize('mode', ['--probeep', '--baseline'])
def test_reject_benchmark_controller(monkeypatch, mode):
    from service_config import configure
    monkeypatch.delenv('MT_DEEPEP_SESSION_DIR', raising=False)
    monkeypatch.setenv('PROBEEP_BENCH_CONTROL_HOST', 'unused')
    monkeypatch.setattr(sys, 'argv', ['launch.py', mode])
    with pytest.raises(ValueError, match='unset benchmark controls'):
        configure()


@pytest.mark.parametrize('mode', ['--probeep', '--baseline'])
def test_synthetic_routing_requires_cli_opt_in(monkeypatch, mode):
    from service_config import checked_server_args, configure
    monkeypatch.delenv('MT_DEEPEP_SESSION_DIR', raising=False)
    monkeypatch.setattr(sys, 'argv', ['launch.py', mode, '--test-skew', '100'])
    with monkeypatch.context() as context:
        context.setattr(os, 'environ', {k: v for k, v in os.environ.items() if not k.startswith('PROBEEP_')})
        test_skew = configure()
        assert sys.argv[1:] == ['--ep-dispatch-algorithm', 'fake']
        resolved = SimpleNamespace(ep_dispatch_algorithm='fake')
        assert checked_server_args(lambda argv: resolved, test_skew)(sys.argv[1:]) is resolved
        assert os.environ['PROBEEP_FAKE_SKEW'] == '100'
        assert (os.environ.get('PROBEEP_NORMAL_PREFILL') == 'probeep') == (mode == '--probeep')


@pytest.mark.parametrize('mode', ['--probeep', '--baseline'])
def test_production_rejects_resolved_fake_route(monkeypatch, mode):
    from service_config import checked_server_args, configure
    monkeypatch.setattr(os, 'environ', {k: v for k, v in os.environ.items() if not k.startswith(('PROBEEP_', 'MT_DEEPEP_SESSION'))})
    monkeypatch.setattr(sys, 'argv', ['launch.py', mode])
    test_skew = configure()
    resolved = SimpleNamespace(ep_dispatch_algorithm='fake')
    parse = checked_server_args(lambda argv: resolved, test_skew)
    with pytest.raises(ValueError, match='requires explicit --test-skew'):
        parse(['--config', 'business.yaml'])
    resolved.ep_dispatch_algorithm = 'static'
    assert parse(['--config', 'business.yaml']) is resolved


def test_cross_selects_world16_surface(monkeypatch):
    from service_config import configure
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PROBEEP_', 'MT_DEEPEP_SESSION'))}
    monkeypatch.setattr(os, 'environ', dict(env, PROBEEP_CROSS_SERVER_MIGRATION='1'))
    monkeypatch.setattr(sys, 'argv', ['launch.py', '--probeep'])
    configure()
    assert Path(os.environ['PROBEEP_NORMAL_ADMISSION_PROFILE']).name == 's5000-ep16.json'
    assert os.environ['PROBEEP_CROSS_SERVER_PLAN_MODE'] == 'python'
    assert os.environ['PROBEEP_CROSS_SERVER_DIRECT_P2P'] == os.environ['PROBEEP_CROSS_SERVER_DERIVE_PLACEMENT'] == '1'
