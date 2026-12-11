"""Verify parent/worker selection without importing MUSA or applying server patches."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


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
