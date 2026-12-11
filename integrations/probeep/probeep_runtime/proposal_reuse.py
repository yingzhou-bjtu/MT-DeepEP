"""Reuse one independently owned logical proposal within an explicit root call.

Physical residents, weights, admission, readiness and token cuts remain owned
by each layer. Shared route-state tensors are read-only native inputs.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import os
import struct
from types import MappingProxyType

import torch

_PLACEMENT = ('slot_expert', 'replica_expert', 'slot_count')
_ROUTE = ('tokens_per_expert_prefix', 'alloc_prefix', 'initial_alloc', 'expert_slot')
_CONFIG = ('experts', 'topk', 'hidden', 'intermediate', 'world', 'ranks_per_server', 'replica_slots', 'max_tokens', 'owner_group_split')
_MISSING = object()


def local_counts_proposal(runtime, snapshot, prices):
    """Reuse only the pure plan_counts outputs for exactly equal gathered input.

    Neither token ordinals, the executable route map, nor weight residency is
    shared. The current layer still runs route_cached_state and sync_weights.
    """
    from .prefill_metadata import read_planner_metadata
    import marshal
    root = _root(runtime)
    if root is None or runtime.normal_cross_server_enabled or runtime.normal_prefetch_cache is not None:
        return runtime.planner.plan_counts(runtime.counts, runtime.rank, **prices), None, None
    if snapshot.dtype != torch.int32 or snapshot.device.type != "cpu" or snapshot.shape != runtime.counts.shape:
        raise ValueError("incorrect local counts snapshot")
    key = (id(runtime.planner_extension), type(runtime.planner), id(runtime.metadata), runtime.rank, str(runtime.device), runtime.world,
           runtime.home, runtime.slots, runtime.hidden, runtime.intermediate, runtime.topk, runtime.planner_capacity, runtime.tokens,
           tuple(sorted(prices.items())), snapshot.numpy().tobytes())
    entry = getattr(root, "local_counts_proposal", None)
    if entry is not None and entry[0] == key:
        _, placement, state, meta, event = entry
        with _stream_scope(runtime) as stream:
            if event is not None:
                stream.wait_event(event)
            for t in (*placement.values(), *(state[n] for n in _ROUTE)):
                _record_stream(t, stream)
            result = {n: t.clone() for n, t in placement.items()}
        return result, dict(state), marshal.loads(meta)
    result = runtime.planner.plan_counts(runtime.counts, runtime.rank, **prices)
    with _stream_scope(runtime) as stream:
        state = runtime.planner.export_cached_state()
        if set(state) != {"tokens", *_ROUTE} or state["tokens"] != runtime.planner_capacity:
            raise ValueError("invalid local route state export")
        saved = {k: result[k].clone() for k in _PLACEMENT}
        state = {k: t.clone() if k != "tokens" else t for k, t in state.items()}
        meta = read_planner_metadata(result,
                                     runtime.counts,
                                     runtime.home,
                                     include_expert_counts=True,
                                     include_demand=True,
                                     counts_host=snapshot)
        event = None
        if stream is not None:
            event = getattr(torch, torch.device(runtime.device).type).Event()
            event.record(stream)
    root.local_counts_proposal = (key, saved, state, marshal.dumps(meta), event)
    return result, None, meta


@dataclass(frozen=True)
class _ProposalKey:
    root_id: int
    generation: int
    signature: tuple
    prices: tuple
    counts_digest: bytes


@dataclass(frozen=True)
class _Proposal:
    key: _ProposalKey
    counts: torch.Tensor
    placement: object
    route_state: object
    host_metadata: tuple
    event: object


def _root(runtime):
    provider = getattr(runtime, 'normal_root_forward_provider', None)
    owner = provider() if callable(provider) else None
    if (owner is None or type(getattr(owner, 'generation', None)) is not int or owner.generation < 1
            or getattr(owner, 'normal_proposal', _MISSING) is _MISSING):
        return None
    return owner


def _counts(runtime):
    counts = getattr(runtime, '_normal_counts_host', None)
    if (not isinstance(counts, torch.Tensor) or counts.device.type != 'cpu' or counts.dtype != torch.int32
            or tuple(counts.shape) != (runtime.world, runtime.world * runtime.home)):
        return None
    data = getattr(runtime, 'counts', None)
    if isinstance(data, torch.Tensor) and data.device.type == 'cpu':
        return counts if torch.equal(counts, data) else None
    owner = getattr(runtime, 'cross_readiness_metadata', None)
    epoch = getattr(runtime, '_normal_counts_host_epoch', None)
    if (owner is None or type(epoch) is not int or epoch < 0 or epoch != getattr(owner, 'counts_epoch', None)
            or counts is not getattr(owner, '_current_counts_host', None) or data is not getattr(owner, '_counts_source', None)):
        return None
    return counts


def _signature(runtime):
    interval = getattr(runtime, 'replan_interval', 1)
    if (os.environ.get('PROBEEP_CROSS_SERVER_PRICE', '0') == '1' or type(interval) is not int or interval != 1
            or getattr(runtime, 'ffn_mode', None) != 'fp8' or getattr(runtime, 'replica_policy', None) != 'transfer'
            or not getattr(runtime, 'normal_admission', None) or getattr(runtime, 'fixed_planner', False) is not True
            or getattr(runtime, 'planner', None) is None or getattr(runtime, 'normal_executor', None) is None
            or getattr(runtime, '_active_static_plan_key', None) is not None or getattr(runtime, 'static_plans', None) or any(
                getattr(runtime, field, None) is not None
                for field in ('gpu_replica_cache', 'normal_prefetch_cache', 'normal_prefetch_submit', 'dispatch_graph', 'data_graph',
                              'migration_budget'))
            or (getattr(runtime, 'defer_gpu_replica_cache', False) and os.environ.get('PROBEEP_MUSA_GPU_REPLICA_CACHE') == '1')):
        return None
    mode = getattr(runtime, '_cross_server_plan_mode', None)
    cross = getattr(runtime, 'uses_cross_server_now', None)
    if not callable(mode) or mode() != 'python' or not callable(cross) or not cross():
        return None
    fields = ('rank', 'world', 'home', 'slots', 'hidden', 'intermediate', 'topk', 'tokens', 'planner_capacity', 'normal_alignment')
    values = tuple(getattr(runtime, field, None) for field in fields)
    if (any(type(value) is not int or value < (0 if field == 'rank' else 1) for field, value in zip(fields, values))
            or runtime.rank >= runtime.world or runtime.slots <= runtime.home or runtime.tokens > runtime.planner_capacity):
        return None
    selected = getattr(runtime, 'planner_selected', None)
    try:
        device = torch.device(runtime.device)
    except (AttributeError, RuntimeError, TypeError):
        return None
    if (not isinstance(selected, torch.Tensor) or selected.dtype != torch.int64
            or tuple(selected.shape) != (runtime.planner_capacity, runtime.topk) or selected.device != device):
        return None
    extension = getattr(runtime, 'planner_extension', None)
    getter = getattr(extension, 'get_planner_config', None)
    if not callable(getter) or getattr(extension, 'owner_group_costed', False) is not True:
        return None
    cached = getattr(runtime, '_normal_proposal_native_config', None)
    if cached is None or cached[0] is not extension:
        config = getter()
        if (not isinstance(config, dict) or any(name not in config for name in _CONFIG)
                or any(type(config[name]) is not int or config[name] < 1 for name in _CONFIG[:-1])
                or config['owner_group_split'] is not True):
            return None
        cached = (extension, tuple(config[name] for name in _CONFIG))
        runtime._normal_proposal_native_config = cached
    config = dict(zip(_CONFIG, cached[1]))
    try:
        ranks_per_server = int(os.environ.get('DEEPEP_RANKS_PER_SERVER', str(min(8, runtime.world))))
    except ValueError:
        return None
    expected = dict(experts=runtime.world * runtime.home,
                    topk=runtime.topk,
                    hidden=runtime.hidden,
                    intermediate=runtime.intermediate,
                    world=runtime.world,
                    ranks_per_server=ranks_per_server,
                    replica_slots=runtime.slots - runtime.home)
    split = (runtime.world, runtime.home, runtime.slots - runtime.home, ranks_per_server)
    limit = getattr(runtime, '_cross_server_placement_limit', None)
    if (any(config[name] != value for name, value in expected.items()) or config['max_tokens'] < runtime.planner_capacity
            or getattr(extension, 'owner_group_split', None) != split or not callable(limit)):
        return None
    placement_limit = limit()
    if type(placement_limit) is not int:
        return None
    return (id(extension), cached[1], id(getattr(runtime, 'metadata', None)), str(device), values, tuple(selected.shape),
            str(selected.dtype), ranks_per_server, placement_limit, 'python')


def normal_proposal_key(runtime, group_plan_prices):
    """Name exactly the native proposal inputs, using the completed CPU mirror."""
    owner = _root(runtime)
    if owner is None or not isinstance(group_plan_prices, dict):
        return None
    signature = _signature(runtime)
    if signature is None:
        return None
    prices = []
    for name in ('group_copy_rows', 'group_fixed_rows'):
        value = group_plan_prices.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return None
        try:
            encoded = struct.pack('!f', value)  # Native launch casts double to float.
        except (OverflowError, struct.error):
            return None
        if not math.isfinite(struct.unpack('!f', encoded)[0]):
            return None
        prices.append(encoded)
    alignment = group_plan_prices.get('group_alignment')
    if type(alignment) is not int or not 0 < alignment <= 4096:
        return None
    counts = _counts(runtime)
    if counts is None:
        return None
    return _ProposalKey(id(owner), owner.generation, signature, (*prices, alignment), hashlib.sha256(counts.numpy().tobytes()).digest())


def _matching(runtime, key):
    if not isinstance(key, _ProposalKey):
        return None
    owner = _root(runtime)
    if (owner is None or id(owner) != key.root_id or owner.generation != key.generation or _signature(runtime) != key.signature):
        return None
    counts = _counts(runtime)
    return (owner, counts) if counts is not None else None


@contextmanager
def _stream_scope(runtime):
    device = torch.device(runtime.device)
    if device.type == 'cpu':
        yield None
        return
    backend = getattr(torch, device.type)
    stream = backend.current_stream(device)
    # Native plan_counts uses the caller's current stream, which need not be
    # the stream captured when this runtime was constructed.
    with backend.stream(stream):
        yield stream


def _record_stream(tensor, stream):
    if tensor.device.type != 'cpu':
        tensor.record_stream(stream)


def _freeze_metadata(metadata, world, home, slots):
    if not isinstance(metadata, (tuple, list)) or len(metadata) != 5:
        raise ValueError('proposal requires full current host planner metadata')
    shapes = ((world, slots - home), (world, slots), (world, ), (world * home, ), (world, world * home))

    def freeze(value, shape):
        if not shape:
            if type(value) is not int:
                raise ValueError('proposal metadata must contain host integers')
            return value
        if type(value) not in (tuple, list) or len(value) != shape[0]:
            raise ValueError('proposal metadata geometry differs')
        return tuple(freeze(item, shape[1:]) for item in value)

    return tuple(freeze(value, shape) for value, shape in zip(metadata, shapes))


def _tensor(value, runtime, shape):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.int32 or value.device != torch.device(runtime.device)
            or tuple(value.shape) != shape or not value.is_contiguous()):
        raise ValueError('proposal exported tensor geometry, dtype or device differs')
    return value


def capture_normal_proposal(runtime, key):
    """Freeze the first successful fresh proposal before its host tuple is consumed."""
    match = _matching(runtime, key)
    if match is None or getattr(runtime, '_normal_cross_server_active', False) is not True:
        return False
    owner, counts = match
    if owner.normal_proposal is not None:
        if not isinstance(owner.normal_proposal, _Proposal):
            raise ValueError('malformed root proposal entry')
        return False
    if hashlib.sha256(counts.numpy().tobytes()).digest() != key.counts_digest:
        return False
    metadata = getattr(runtime, '_normal_plan_host_metadata', None)
    placement = getattr(runtime, 'normal_placement', None)
    if metadata is None:
        return False
    if not isinstance(metadata, tuple) or len(metadata) != 3 or not isinstance(placement, dict):
        raise ValueError('malformed current host planner metadata')
    if (type(metadata[0]) is not int or metadata[0] != runtime.dynamic_plan_calls or metadata[1] is not placement):
        return False
    host = _freeze_metadata(metadata[2], runtime.world, runtime.home, runtime.slots)
    if host[4] != tuple(tuple(row) for row in counts.tolist()):
        return False
    exported = runtime.export_normal_gate_plan()
    if (not isinstance(exported, dict) or set(exported) != {'placement', 'route_state'} or not isinstance(exported['placement'], dict)
            or not isinstance(exported['route_state'], dict) or set(exported['route_state']) != {'tokens', *_ROUTE}
            or type(exported['route_state']['tokens']) is not int or exported['route_state']['tokens'] != runtime.planner_capacity):
        raise ValueError('proposal export requires the complete native capacity state')
    shapes = ((runtime.world, runtime.slots), (runtime.world, runtime.slots - runtime.home), (runtime.world, runtime.slots))
    for name, shape in zip(_PLACEMENT, shapes):
        if exported['placement'].get(name) is not placement.get(name):
            raise ValueError('proposal export does not name current placement')
        _tensor(exported['placement'][name], runtime, shape)
    route_shapes = ((runtime.world, runtime.world * runtime.home), (runtime.world * runtime.home, runtime.world),
                    (runtime.world * runtime.home, runtime.world), (runtime.world, runtime.world * runtime.home))
    for name, shape in zip(_ROUTE, route_shapes):
        _tensor(exported['route_state'][name], runtime, shape)
    with _stream_scope(runtime) as stream:
        frozen_placement = {name: exported['placement'][name].clone() for name in _PLACEMENT}
        frozen_route = {name: exported['route_state'][name].clone() for name in _ROUTE}
        frozen_route['tokens'] = runtime.planner_capacity
        event = None
        if torch.device(runtime.device).type != 'cpu':
            event = getattr(torch, torch.device(runtime.device).type).Event()
            event.record(stream)
    owner.normal_proposal = _Proposal(key, counts.clone(), MappingProxyType(frozen_placement), MappingProxyType(frozen_route), host, event)
    return True


def take_normal_proposal(runtime, key):
    """Consume private placement tables; retain shared immutable route-state storage."""
    match = _matching(runtime, key)
    if match is None:
        return None
    owner, counts = match
    entry = owner.normal_proposal
    if entry is None:
        return None
    if not isinstance(entry, _Proposal):
        raise ValueError('malformed root proposal entry')
    if entry.key != key or not torch.equal(entry.counts, counts):
        return None
    if type(getattr(runtime, 'dynamic_plan_calls', None)) is not int or runtime.dynamic_plan_calls < 1:
        raise ValueError('proposal consumer requires its current plan generation')
    with _stream_scope(runtime) as stream:
        if entry.event is not None:
            if stream is None:
                raise ValueError('accelerator proposal requires a current consumer stream')
            stream.wait_event(entry.event)
        for tensor in (*entry.placement.values(), *(entry.route_state[name] for name in _ROUTE)):
            _record_stream(tensor, stream)
        placement = {name: entry.placement[name].clone() for name in _PLACEMENT}
        for tensor in placement.values():
            _record_stream(tensor, stream)

    rows, assigned, loads, expert_counts, demand = entry.host_metadata
    # Capture already validated this fixed schema; integers are immutable, and
    # only the list containers need layer-private ownership on every hit.
    metadata = ([list(row) for row in rows], [list(row)
                                              for row in assigned], list(loads), list(expert_counts), [list(row) for row in demand])
    runtime.normal_placement = placement
    runtime._normal_plan_host_metadata = (runtime.dynamic_plan_calls, placement, metadata)
    runtime._cross_plan_replicas_host = entry.host_metadata[0]
    runtime._normal_cross_has_choices = False
    runtime._normal_cross_route_choices = runtime._normal_cross_route_counts = None
    runtime._normal_cross_admitted = None
    runtime._cross_derived_demand = {}
    runtime._cross_device_requested_cross = None
    runtime._normal_cross_plan_split = dict(intra=0, cross=0)
    runtime._normal_shared_proposal_owner = entry
    return dict(placement=placement, route_state=dict(entry.route_state))
