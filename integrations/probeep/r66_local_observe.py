"""Installed only for the drained, untimed, same-epoch C8 copy witness. Never an admission input."""
import json
import os
from pathlib import Path
from functools import wraps

_saved = []
_seq = {}


def short(x):
    if isinstance(x, (str, int, float, bool, type(None))):
        return x
    if hasattr(x, 'numel') and x.numel() == 1:
        return x.item()
    return None


def emit(kind, fields):
    import torch.distributed as dist
    from probeep_runtime import benchmark_toggle as toggle
    rank = dist.get_rank()
    key = (kind, rank)
    n = _seq.get(key, 0) + 1
    _seq[key] = n
    if n not in (1, 2, 16, 47):
        return
    e = toggle.precision_entry_identity() or {}
    data = dict(kind=kind, n=n, rank=rank, epoch=e.get('epoch'), token=e.get('token'), arm=e.get('arm'))
    data.update(fields())
    p = Path(os.environ['PROBEEP_INTRA_BUNDLE']) / 'output' / f'local-gate-{rank}.jsonl'
    with p.open('a') as f:
        f.write(json.dumps(data, sort_keys=True) + '\n')


def switch(active):
    if not active:
        while _saved:
            cls, k, fn, wrap = _saved.pop()
            assert getattr(cls, k) is wrap
            setattr(cls, k, fn)
        _seq.clear()
        return
    if _saved:
        return
    from probeep_runtime import sglang_prefill as sp, musa_replica_cache as cache

    def record(cls, attr, wrapper):
        f = getattr(cls, attr)
        g = wraps(f)(wrapper(f))
        _saved.append((cls, attr, f, g))
        setattr(cls, attr, g)

    def resolved(fn):

        def run(self, *a, **kw):
            v = fn(self, *a, **kw)

            def fields():
                det = self.diagnostics or {}
                z = {
                    k: short(val)
                    for k, val in det.items()
                    if isinstance(val, (bool, float, int, str)) or k in ('max_expert', 'mean_expert', 'gain_routes', 'admit', 'bypass',
                                                                         'share_min_used', 'credible_routes', 'hot_share',
                                                                         'endogenous_break_even_routes', 'local_group_economics',
                                                                         'local_group_explored')
                }
                z.update(cheap=bool(v[0]), same_batch=bool(v[1]), tokens_consistent=self.tokens_consistent, gate_batch=self.batch_value)
                return z

            emit('resolved', fields)
            return v

        return run

    def admission(fn):

        def run(self, requested, assigned, counts, costs, **kw):
            v = fn(self, requested, assigned, counts, costs, **kw)

            def fields():
                return dict(requested_slots=int((requested >= 0).sum().item()),
                            admitted_slots=int(v.sum().item()) if v is not None else None,
                            world=self.ipc.world,
                            home=self.ipc.home,
                            bytes_per_expert=self.bytes_per_expert,
                            selector_version=type(self).__name__)

            emit('admission', fields)
            return v

        return run

    record(sp._NormalLayoutGateDecision, 'resolve', resolved)
    record(cache.GPUReplicaCache, 'admission_mask', admission)
