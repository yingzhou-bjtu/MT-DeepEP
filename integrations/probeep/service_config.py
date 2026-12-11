"""Carry the selected prefill policy across SGLang's scheduler spawn boundary."""
import atexit
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SESSION = "MT_DEEPEP_SESSION_DIR"


def checked_server_args(prepare, test_skew):

    def prepare_checked(argv):
        args = prepare(argv)
        if (args.ep_dispatch_algorithm == 'fake') != test_skew:
            raise ValueError('fake expert routing requires explicit --test-skew')
        return args

    return prepare_checked


def configure():
    skew = None
    session = os.environ.get(SESSION)
    if session:
        # These workers may have had their PROBEEP_* environment filtered.
        policy = json.loads((Path(session) / 'runtime_env.json').read_text())
    else:
        if len(sys.argv) < 2 or sys.argv[1] not in ('--probeep', '--baseline'):
            raise SystemExit('usage: launch.py (--probeep | --baseline) <SGLang server arguments>')
        enabled = sys.argv.pop(1) == '--probeep'
        if sys.argv[1:2] == ['--test-skew']:
            if len(sys.argv) < 3 or not sys.argv[2].isdecimal() or not 0 <= int(sys.argv[2]) <= 100:
                raise ValueError('--test-skew requires an integer percentage from 0 to 100')
            skew = sys.argv[2]
            del sys.argv[1:3]
        if any(k.startswith(('PROBEEP_BENCH_', 'PROBEEP_FAKE_')) for k in os.environ):
            raise ValueError('unset benchmark controls before starting the serving integration')
        defaults = json.loads((ROOT / 'profiles/normal.json').read_text())
        policy = {k: os.environ.get(k, v) for k, v in defaults.items()}
        if enabled:
            cross = policy['PROBEEP_CROSS_SERVER_MIGRATION'] == '1'
            profile = str(ROOT / 'profiles' / ('s5000-ep16.json' if cross else 's5000-ep8.json'))
            if cross:
                for key in ('PROBEEP_CROSS_SERVER_DERIVE_PLACEMENT', 'PROBEEP_CROSS_SERVER_DIRECT_P2P'):
                    policy[key] = os.environ.get(key, '1')
            policy.update(PROBEEP_NORMAL_PREFILL='probeep',
                          PROBEEP_NORMAL_ADMISSION_PROFILE=os.environ.get('PROBEEP_NORMAL_ADMISSION_PROFILE', profile),
                          PROBEEP_NORMAL_HOT_GATE_TABLE=os.environ.get('PROBEEP_NORMAL_HOT_GATE_TABLE', profile))
            for k, v in os.environ.items():
                if k.startswith('PROBEEP_'):
                    policy.setdefault(k, v)
            if policy['PROBEEP_DEEPEP_MODE'] != 'normal':
                raise ValueError('ProbeEP requires normal prefill')
            for key in ('PROBEEP_NORMAL_ADMISSION_PROFILE', 'PROBEEP_NORMAL_HOT_GATE_TABLE'):
                policy[key] = str(Path(policy[key]).resolve(strict=True))
        else:
            if os.environ.get('PROBEEP_NORMAL_PREFILL'):
                raise ValueError('unset PROBEEP_NORMAL_PREFILL for the baseline')
            policy = {
                k: policy[k]
                for k in ('PROBEEP_MUSA_GRAPH_MODE', 'PROBEEP_DEEPEP_MODE', 'PROBEEP_DP_FORCE_MAX_LEN', 'PROBEEP_MIMO_TEXT_ONLY',
                          'PROBEEP_MUSA_ROPE_DTYPE_COMPAT')
            }
        if skew is not None:
            if any(arg.split('=')[0] == '--ep-dispatch-algorithm' for arg in sys.argv):
                raise ValueError('--test-skew selects the fake dispatcher itself')
            policy.update(PROBEEP_FAKE_SKEW=skew, PROBEEP_FAKE_PHYSICAL_EXPERTS='256')
            sys.argv.extend(['--ep-dispatch-algorithm', 'fake'])
        private = tempfile.TemporaryDirectory(prefix='mt-deepep-')
        atexit.register(private.cleanup)
        (Path(private.name) / 'runtime_env.json').write_text(json.dumps(policy))
        os.environ[SESSION] = private.name
    os.environ.update(policy)
    for name, value in {
            "SGLANG_MOE_PADDING": "1",
            "SGLANG_USE_MUSA_FUSED_KERNEL": "1",
            "SGLANG_USE_MTT": "0",
            "SGLANG_ENABLE_COLOCATED_BATCH_GEN": "1"
    }.items():
        os.environ.setdefault(name, value)
    return skew is not None
