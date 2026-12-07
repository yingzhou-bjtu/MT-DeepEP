"""Install host stage timers only during one drained diagnostic request token."""
import functools
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from threading import local


class StageTimes:

    def __init__(self, clock=time.perf_counter_ns, device=None):
        self.clock = clock
        self.thread = local()
        self.stages = defaultdict(lambda: [0, 0, 0])  # calls, inclusive ns, exclusive ns
        self.saved = []
        self.local_reuse = defaultdict(int)
        self.device = device
        self.events = defaultdict(list)
        self.direct_copy_bytes = None

    def wrap(self, owner, name, label):
        original = getattr(owner, name)
        had_attr = name in vars(owner)

        @functools.wraps(original)
        def call(*args, **kwargs):
            stack = getattr(self.thread, 'stack', None)
            if stack is None:
                self.thread.stack = stack = []
            stack.append(0)
            event = None
            if self.device is not None and label in ('ffn', 'dispatch_b', 'combine_b', '_pull'):
                stream = self.device.current_stream()
                event = self.device.Event(enable_timing=True)
                end = self.device.Event(enable_timing=True)
                event.record(stream)
            start = self.clock()
            try:
                value = original(*args, **kwargs)
                if label == "apply_host_update":
                    self.direct_copy_bytes = (self.direct_copy_bytes or 0) + value
                if (label == 'gate_submit' and value.counts is None and value.diagnostics.get('gate_protocol') == 'ep8_current_home'):
                    self.local_reuse['source_certificate_home'] += 1
                if label == 'early_header_submit':
                    transport = getattr(value[1], 'probeep_transport', 'gloo')
                    self.local_reuse['header_backend_' + transport] += 1
                if label == 'native_receipt_home':
                    self.local_reuse['intra_receipt_consumed'] += 1
                if name == 'gate_live_counts' and value is not None:
                    self.local_reuse['live_counts_only'] += 1
                if label == 'early_header_verdict':
                    arm = {None: 'fallback', True: 'home', False: 'warm'}[value[0]]
                    self.local_reuse['early_header_' + arm] += 1
                return value
            finally:
                elapsed = self.clock() - start
                if label == "plan":
                    r = args[0]
                    self.local_reuse["host_mirror"] += int(getattr(r, "_local_price_counts", None) is not None)
                    prefix = getattr(getattr(r, '_local_price_counts', None), '_probeep_resident_prefix', 0)
                    self.local_reuse['resident_prefix_' + str(prefix)] += 1
                    self.local_reuse["proposal_hit"] += int(getattr(r, "_local_counts_proposal_hit", False))
                    self.local_reuse["miss_preagreed"] += int(getattr(r, "_local_miss_agreed", False))
                    self.local_reuse["inner_preagreed"] += int(getattr(r, "_local_admit_agreed", False))
                if event is not None:
                    end.record(stream)
                    self.events[label].append((event, end))
                if (label == '_pull' and getattr(args[0].ipc, 'owners_by_expert', False) and kwargs.get('completed_blocks') is None
                        and os.environ.get('PROBEEP_NORMAL_DIRECT_IPC_COPY', '1') == '1'):
                    value = args[0]._direct_copy_bytes
                    self.direct_copy_bytes = (self.direct_copy_bytes or 0) + value
                nested = stack.pop()
                if stack:
                    stack[-1] += elapsed
                stats = self.stages[label]
                stats[0] += 1
                stats[1] += elapsed
                stats[2] += elapsed - nested

        if name == "dispatch_a":
            call._probeep_stage_observed_method = original
        setattr(owner, name, call)
        self.saved.append((owner, name, original, call, had_attr))

    def close(self):
        for owner, name, original, wrapped, had_attr in reversed(self.saved):
            if getattr(owner, name) is not wrapped:
                raise RuntimeError('stage observer lost ownership: ' + name)
            if had_attr:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        self.saved.clear()


_active = None


def switch(token, arm, rank):
    global _active
    if _active is not None:
        tracer, identity = _active
        tracer.close()
        stages = {k: dict(calls=n, inclusive_ms=t / 1e6, exclusive_ms=e / 1e6) for k, (n, t, e) in tracer.stages.items()}
        # Retire events after the client has received the completed batch.
        # With asynchronous communication these are caller stream spans;
        # they are not isolated GEMM/collective kernel durations.
        spans = {}
        for label, pairs in tracer.events.items():
            for _, end in pairs:
                end.synchronize()
            spans[label] = sum(begin.elapsed_time(end) for begin, end in pairs)
        path = Path(os.environ['PROBEEP_INTRA_BUNDLE']) / 'output' / f'stage-rank-{rank}.jsonl'
        with path.open('a') as f:
            print(json.dumps(
                dict(**identity,
                     scope='host_call_includes_wait_not_device_ms',
                     stages=stages,
                     caller_stream_ms=spans,
                     direct_copy_bytes=tracer.direct_copy_bytes,
                     local_reuse=dict(tracer.local_reuse))),
                  file=f)
        _active = None
    if '-stage-diag-' not in token:
        return
    import torch
    import torch.distributed as dist
    from probeep_runtime import sglang_prefill as sp
    from probeep_runtime.musa_experts import MusaExpertRuntime as R
    from probeep_runtime.musa_replica_cache import GPUReplicaCache as C
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.token_dispatcher.deepep import _DeepEPDispatcherImplNormal as D
    tracer = StageTimes(device=torch.musa)
    specs = [(sp, '_normal_layout_gate', 'gate_submit'), (sp._NormalLayoutGateDecision, 'resolve', 'gate_resolve'),
             (dist, 'all_gather_into_tensor', 'counts_collective'), (dist, 'all_gather', 'counts_collective'), (MoeRunner, 'run', 'ffn'),
             (sp, 'retire_normal_data_planes_at_batch_boundary', 'retire'),
             (sp.OfficialNormalExecutor, '_dispatch_a', 'probeep_dispatch_a'), (sp.OfficialNormalExecutor, '__call__', 'probeep_executor')]
    specs.append((sp.once_home.IntraReceipt, 'official', 'native_receipt_home'))
    specs.extend([(sp.once_home.GatePack, 'hot', 'gate_pack_hot'), (sp.once_home.GatePack, 'take_home', 'gate_pack_home'),
                  (sp.once_home, 'prepare_gate_pack', 'gate_pack_prepare')])
    specs.extend([(sp.local_pool_price, 'start_ep8_header', 'early_header_submit'),
                  (sp.local_pool_price, 'ep8_header_verdict', 'early_header_verdict')])
    specs.extend([(R, 'gate_histogram', 'gate_histogram'), (R, 'gate_live_counts', 'gate_histogram'),
                  (R, 'consume_gate_topk', 'consume_gate_topk')])
    for owner, names in [(R, ('stage', 'plan', 'sync_weights', 'normal_route_ids', 'transfer_weights', 'wait_normal_weights')),
                         (C, ('admission_mask', 'update', '_pull', 'apply_host_update', 'wait_ready')),
                         (D, ('dispatch_a', 'dispatch_b', 'combine_a', 'combine_b'))]:
        specs.extend((owner, n, n) for n in names)
    try:
        for spec in specs:
            tracer.wrap(*spec)
    except BaseException:
        tracer.close()
        raise
    _active = tracer, dict(arm=arm, token=token, rank=rank)
