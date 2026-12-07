"""Keep official stages/hooks/recorder/handle construction around one native payload."""
from contextvars import ContextVar
from functools import wraps
from types import MethodType, SimpleNamespace
import torch

# These are AST fingerprints, not paths: a different owner must never change
# an accepted payload after the native notification. Resolve each function
# only once; re-binding a method changes the cache key and forces re-check.
from functools import lru_cache
import ast
import hashlib
import inspect

_APPROVED = {
    'BaseDispatcher._dispatch_with_hook': ['a95fb2ea3373ba398b5efb84d5294eb793f8a1e05a93df137e8d9dae4c65bbca'],
    'Buffer.dispatch': ['01951eab02959b9563653c7495eaf8f9c69609ca6871394bf37ead2db6f73a30'],
    'Buffer.get_dispatch_layout': ['7257e71c32fb19fc88cf48c6789e6bec9fcf724dbca13f0cded201174b9a4f80'],
    'Buffer.internode_dispatch': ['959d16a017d11c6dd1dae50685de0cad9dec0baa7677ec09faced3df902caa0e'],
    'DeepEPDispatcher._get_impl': ['784823291516fed9553bf063734300249fb14ae0eb9c447e104a3e72a2f0d1fe'],
    'DeepEPDispatcher._update_stage': ['8841402e4661b539a5ea1844feac4557cc432313dcb864f8b2572cefa2ce26fd'],
    'DeepEPDispatcher.dispatch': ['6079fadf0476c3536fa76316779f2bcefdad21a4618a87c7240be300850e2693'],
    'DeepEPDispatcher.dispatch_a': ['a71e6b1dcb59af29e2cb1381afd0b159bcbf939b2168296e8f0e2a52a9623f24'],
    'DeepEPDispatcher.dispatch_b': ['6ab9fc6db2b75cdc31223fc9651179e918812591dc2eb133a6aa379e251d8977'],
    'FusedMoE.forward_impl': ['17f9cc77912ea3f6b3062dc4ce9bad406d02162efd0f7d9ea87391d4847d4f32'],
    'MaybeTboDeepEPDispatcher._execute': ['090d22b012290eb7932c0adc5f5dab023afca01dfa3b193aae3d171eab2d04f1'],
    'MaybeTboDeepEPDispatcher.dispatch': ['29555548f6ace6d468e9ffcd67473bbef0bb383ae37b9f92ae5faa16206d8fa2'],
    '_DeepEPDispatcherImplNormal._dispatch_core': ['1e08ede1d92d2f36fd58c4e621a4d5ae0a2dce123de08afdf923f3e48576ea6f'],
    '_DeepEPDispatcherImplNormal.dispatch_a': ['37bfcfbc1b07bda8c2ab82187acb5960f1ec45069e0505d822e6147cd9569213'],
    '_DeepEPDispatcherImplNormal.dispatch_b': ['df96a871fc1fa32d55b393d6d7ad9cc84e7920414961ee5a6ee4b9c12ff23ea7']
}
_APPROVED['_DeepEPDispatcherImplNormal._get_buffer'] = ['122c8dc9b1199b6ffe77eb9281f2d49c0e167ad9a681063df676e758b78d5911']
# ca030a0's non-ACE, fresh intranode branch has the same handle and callback ABI.
_APPROVED['official_ep8.dispatch'] = ['f19c154ee9510b4db2e6bbdae226fb802fae888e9327d48060596b5d7d0ff391']
_APPROVED['official_ep8.get_dispatch_layout'] = ['07acfb6af37c5c8cb81df7a226fe6cfe02faba99683818dbefd23bf98c321972']
_BINDINGS = {}

# The optional R92 native ABI is instantiated from the vendor's
# SWITCH_RANKS table. Keep this capability in one place so every caller
# (owner discovery, group arm, and the Python fallback) makes the same
# decision. Unsupported EP widths remain on the untouched DeepEP path.
NATIVE_LOCAL_WORLDS = frozenset((2, 4, 8))


def native_world_supported(world):
    return type(world) is int and world in NATIVE_LOCAL_WORLDS


@lru_cache(maxsize=96)
def _known(fn, name):
    if fn is None or getattr(fn, '__wrapped__', None) is not None:
        return False
    try:
        source = inspect.getsource(fn)
        # Preserve method indentation *inside* multiline string literals,
        # matching the exact AST of the whole module used by the allow-list.
        if source.startswith((' ', '\t')):
            body = ast.parse('if True:\n' + source).body[0].body[0]
        else:
            body = ast.parse(source).body[0]
        return hashlib.sha256(ast.dump(body, include_attributes=False).encode()).hexdigest() in _APPROVED[name]
    except (OSError, TypeError, ValueError, KeyError, SyntaxError):
        return False


def _unbound(obj, name):
    fn = getattr(obj, name, None)
    return getattr(fn, '__func__', fn)


def _dispatch_known(obj, cls):
    fn = _unbound(obj, 'dispatch')
    if _known(fn, cls + '.dispatch'):
        return True
    return (_known(fn, 'BaseDispatcher._dispatch_with_hook') and _known(_unbound(obj, '_original_dispatch_func'), cls + '.dispatch'))


def bound_path(layer, outer, disp, impl, owner):
    try:
        raw = _BINDINGS['raw']
        wrap = _BINDINGS['wrap']
        ff = _BINDINGS['official']
        if (_unbound(impl, 'dispatch_a') is not wrap[0] or _unbound(owner.buffer, 'get_dispatch_layout') is not wrap[1]
                or _unbound(owner.buffer, 'internode_dispatch') is not wrap[2]):
            return False
        # The R48 dispatch_b wrapper still owns handle/event accounting; only
        # its checked predecessor may consume the already submitted payload.
        rb = _unbound(impl, 'dispatch_b')
        pred = getattr(rb, '__wrapped__', None)
        return (_known(ff, 'FusedMoE.forward_impl') and _dispatch_known(outer, 'MaybeTboDeepEPDispatcher')
                and _known(_unbound(outer, '_execute'), 'MaybeTboDeepEPDispatcher._execute') and _dispatch_known(disp, 'DeepEPDispatcher')
                and all(
                    _known(_unbound(disp, k), 'DeepEPDispatcher.' + k) for k in ('dispatch_a', 'dispatch_b', '_get_impl', '_update_stage'))
                and getattr(rb, '_probeep_receive_consumers', False) and rb is _BINDINGS['receiver']
                and _known(pred, '_DeepEPDispatcherImplNormal.dispatch_b')
                and _known(_unbound(impl, '_dispatch_core'), '_DeepEPDispatcherImplNormal._dispatch_core')
                and _known(raw[0], '_DeepEPDispatcherImplNormal.dispatch_a') and _known(raw[1], 'Buffer.get_dispatch_layout')
                and _known(raw[2], 'Buffer.internode_dispatch') and _unbound(owner.buffer, 'dispatch') is _BINDINGS['dispatch_wrap']
                and _known(_BINDINGS['dispatch_raw'], 'Buffer.dispatch'))
    except (KeyError, TypeError, AttributeError):
        return False


_active = ContextVar('probeep_once_home', default=None)


def hooks_clear(*dispatchers):
    # A pre-dispatch or between-stage hook could change inputs. Post-dispatch
    # and combine hooks still execute at their ordinary stage on real outputs.
    for d in dispatchers:
        for key in ('_pre_dispatch_hooks', '_deepep_dispatch_hooks'):
            hooks = getattr(d, key, None)
            if hooks is not None and getattr(hooks, 'hook_dict', True):
                return False
    return True


def usable(ctx, impl, owner, ids):
    return False


class Receipt:

    def __init__(self, owner, impl, ctx, packed, layout, result, before, after, stream, event):
        self.owner, self.impl, self.ctx, self.packed = owner, impl, ctx, packed
        self.layout, self.result, self.before, self.after, self.stream = layout, result, before, after, stream
        self.dep = event
        self.phase = 0
        self.spent = False

    def demand(self, condition):
        if not condition:
            raise RuntimeError('R53 already submitted: route/stream/stage/owner mismatch; unsafe to redispatch')

    def official(self, fn, layer, source, top, **kwargs):
        self.demand(not self.spent and _active.get() is None and layer is self.ctx[0] and source is self.ctx[2] and top is self.ctx[3])
        self.spent = True
        token = _active.set(self)
        try:
            value = fn(layer, source, top, **kwargs)
            self.demand(self.phase == 4)
            return value
        finally:
            _active.reset(token)

    # Called by the untouched public Buffer.internode_dispatch wrapper via a
    # scoped facade. It unpacks this actual native tuple and builds its actual
    # production Python handle; no cached-dispatch path is entered.
    def internode_dispatch(self, x, sc, ids, weights, rank, rdma, mask, expert, n, nr, rc, rp, gc, gp, a, cfg, dep, asyn, alloc):
        pack, ids0, w0, _ = self.packed
        values, scales = pack
        r, d, e, m = self.layout
        self.demand(self.phase == 3 and x is values and sc is scales and ids is ids0 and weights is w0 and rank is r and rdma is d
                    and mask is m and expert is e and n == 0 and nr == 0 and rc is None and rp is None and gc is None and gp is None
                    and dep is self.dep.event and cfg is self.owner.config and a == self.alignment and asyn and alloc)
        self.phase = 4
        return self.result


class GatePack:
    """One current-layer official dispatch_a payload; never a route/handle cache."""

    def __init__(self, impl, source, top, packed):
        self.impl, self.source, self.top, self.packed = impl, source, top, packed
        self.stream = torch.musa.current_stream(source.device)

    def official(self, fn, layer, source, top, **kw):
        token = _active.set(self)
        try:
            return fn(layer, source, top, **kw)
        finally:
            _active.reset(token)

    def take_home(self, impl, source, top):
        # Clear before dispatch_b: its handle/generation belongs to DeepEP.
        _active.set(None)
        if (impl is self.impl and source is self.source and top is self.top and torch.musa.current_stream(source.device) == self.stream):
            packed, self.packed = self.packed, None
            return packed
        return None

    def hot(self, executor, source, route_ids, weights):
        if (self.packed is None or source is not self.source or executor.input_workspace is not None
                or executor.prepared_input is not None):
            return executor(source, route_ids, weights)
        pair, _, _, _ = self.packed
        self.packed = None
        # The caller's runtime stream already waits for outer, which produced
        # the pair. Keep storage live there and fence the *new* routes in __call__.
        stream = torch.musa.current_stream(source.device)
        for tensor in pair:
            tensor.record_stream(stream)
        executor.prepared_input = (source, pair, None)
        try:
            return executor(source, route_ids, weights)
        finally:
            executor.prepared_input = None


def prepare_gate_pack(impl, layer, dispatcher, source, top):
    raw = _BINDINGS.get('raw')
    method = _unbound(impl, 'dispatch_a')
    method = getattr(method, '_probeep_stage_observed_method', method)
    if (not raw or _active.get() is not None or not impl.use_fp8 or not source.is_contiguous() or not source.shape[0]
            or not hooks_clear(layer.dispatcher, dispatcher) or method is not _BINDINGS['wrap'][0]
            or not _known(raw[0], '_DeepEPDispatcherImplNormal.dispatch_a')
            or not getattr(raw[0].__globals__.get('deep_gemm_wrapper'), 'ENABLE_JIT_DEEPGEMM', False)):
        return None
    # The production method is the owner of the quantization format.
    packed = impl.dispatch_a(source, top)
    if not isinstance(packed[0], tuple) or len(packed[0]) != 2:
        raise RuntimeError('official FP8 dispatch_a payload changed')
    return GatePack(impl, source, top, packed)


def generation_before(buffer, current):
    h = _active.get()
    if h is None or isinstance(h, GatePack):
        return current
    h.demand(buffer is h.owner.buffer and current == h.after and h.after == h.before + 1 and h.phase == 1)
    return h.before


def submit(owner, current, impl, ctx, ids, generation, layer, alignment):
    local = owner is current
    rt = owner.buffer.runtime
    from deep_ep.utils import EventOverlap
    if local:
        source = ctx[2]
        top = ctx[3]
        packed = impl.dispatch_a(source, top)
        pair, k, w, dep = packed
        local = (isinstance(pair, tuple) and len(pair) == 2 and pair[0].element_size() == 1 and tuple(pair[0].shape) == tuple(source.shape)
                 and pair[0].is_contiguous() and tuple(pair[1].shape) == (source.shape[0], owner.scales)
                 and pair[1].dtype in (torch.int32, torch.float32) and k.dtype == torch.int64 and k.is_contiguous() and k.shape == ids.shape
                 and w is top.topk_weights and dep is not None and dep.event is not None)
    if local:
        x, sc = pair
        ev = dep.event
        g, l, a = generation, layer, alignment
        async_finish = allocate = True
    else:
        # Every source still calls the very same API/communicator. A valid
        # shape with a single -1 cannot produce a payload for *any* rank.
        x = torch.empty((1, owner.hidden // 2), dtype=torch.bfloat16, device=owner.device)
        sc = None
        k = torch.full((1, 1), -1, dtype=torch.int64, device=owner.device)
        w = torch.zeros((1, 1), dtype=torch.float32, device=owner.device)
        ev = None
        g = l = 0
        a = 1
        async_finish = allocate = False
    before = rt.get_normal_dispatch_generation()
    result = rt.try_home_dispatch_normal_layout(x, sc, k, w, owner.experts, g, l, a, owner.config, ev, async_finish, allocate)
    after = rt.get_normal_dispatch_generation()
    if result is None:
        if before != after:
            raise RuntimeError('veto consumed normal generation')
        return None
    if not local or after != before + 1:
        raise RuntimeError('native once accepted an ineligible source or invalid generation')
    lay, out = result
    if len(lay) != 4 or len(out) != 15 or out[-1] is None:
        raise RuntimeError('wrong native once return ABI')
    receipt = Receipt(owner, impl, ctx, packed, lay, out, before, after, torch.musa.current_stream(owner.device), EventOverlap(out[-1]))
    receipt.alignment = a
    return receipt


def install(normal, buffer_cls, official=None):
    if getattr(normal.dispatch_a, '_r53_once', False):
        return
    da = normal.dispatch_a
    gl = buffer_cls.get_dispatch_layout
    internode = buffer_cls.internode_dispatch
    original_dispatch = buffer_cls.dispatch

    @wraps(original_dispatch)
    def dispatch(self, *args, **kwargs):
        receipt = _active.get()
        if isinstance(receipt, IntraReceipt):
            return receipt.public(self, original_dispatch, *args, **kwargs)
        return original_dispatch(self, *args, **kwargs)

    @wraps(da)
    def first(self, hidden_states, topk_output):
        h = _active.get()
        if h is None:
            return da(self, hidden_states, topk_output)
        if isinstance(h, GatePack):
            value = h.take_home(self, hidden_states, topk_output)
            return da(self, hidden_states, topk_output) if value is None else value
        h.demand(h.phase == 0 and self is h.impl and hidden_states is h.ctx[2] and topk_output is h.ctx[3]
                 and torch.musa.current_stream(h.owner.device) == h.stream)
        h.phase = 1
        return h.packed

    @wraps(gl)
    def layout(self, topk_idx, num_experts, previous_event=None, async_finish=False, allocate_on_comm_stream=False):
        h = _active.get()
        if h is None or isinstance(h, GatePack):
            return gl(self,
                      topk_idx,
                      num_experts,
                      previous_event=previous_event,
                      async_finish=async_finish,
                      allocate_on_comm_stream=allocate_on_comm_stream)
        h.demand(h.phase == 1 and self is h.owner.buffer and topk_idx is h.packed[1] and num_experts == h.owner.experts
                 and previous_event is h.packed[3] and async_finish and allocate_on_comm_stream)
        h.phase = 2
        return (*h.layout, h.dep)

    @wraps(internode)
    def payload(self, *args, **kwargs):
        h = _active.get()
        if h is None or isinstance(h, GatePack):
            return internode(self, *args, **kwargs)
        h.demand(h.phase == 2 and self is h.owner.buffer)
        h.phase = 3
        return internode(SimpleNamespace(runtime=h), *args, **kwargs)

    for fn in (first, layout, payload):
        fn._r53_once = True
    _BINDINGS.update(raw=(da, gl, internode), wrap=(first, layout, payload), receiver=normal.dispatch_b, official=official)
    _BINDINGS.update(dispatch_raw=original_dispatch, dispatch_wrap=dispatch)
    normal.dispatch_a = first
    buffer_cls.get_dispatch_layout = layout
    buffer_cls.internode_dispatch = payload
    buffer_cls.dispatch = dispatch


from typing import NamedTuple


class IntraOwner(NamedTuple):
    buffer: object
    runtime: object
    config: object
    group: object
    device: object
    signature: tuple

    world = property(lambda self: self.signature[0])
    experts = property(lambda self: self.signature[1])
    hidden = property(lambda self: self.signature[2])
    topk = property(lambda self: self.signature[3])
    scales = property(lambda self: self.signature[4])
    alignment = property(lambda self: self.signature[6])
    sms = property(lambda self: self.signature[7])
    nvl_bytes = property(lambda self: self.signature[10])


def _bound_function(obj, name):
    # A method borrowed from a different instance has the same __func__ but
    # would dispatch through the wrong buffer or dispatcher.
    method = getattr(obj, name, None)
    if type(method) is MethodType and method.__self__ is obj:
        return method.__func__
    return None


def _bound_dispatch_known(obj, cls):
    fn = _bound_function(obj, 'dispatch')
    return (_known(fn, cls + '.dispatch') or (_known(fn, 'BaseDispatcher._dispatch_with_hook')
                                              and _known(_bound_function(obj, '_original_dispatch_func'), cls + '.dispatch')))


@lru_cache(maxsize=8)
def _approved_intra_sources(dispatch, layout, pack, official):
    # The install-time source approvals depend only on these four raw functions.
    # The live bound methods and their owners are checked on every call.
    return ((_known(dispatch, 'Buffer.dispatch') or _known(dispatch, 'official_ep8.dispatch'))
            and (_known(layout, 'Buffer.get_dispatch_layout') or _known(layout, 'official_ep8.get_dispatch_layout'))
            and _known(pack, '_DeepEPDispatcherImplNormal.dispatch_a') and _known(official, 'FusedMoE.forward_impl'))


def _intra_bindings(impl, ctx, owner):
    import sys
    l, disp, _, _ = ctx
    outer = l.dispatcher
    raw = _BINDINGS['raw']
    wrap = _BINDINGS['wrap']
    da = _bound_function(impl, 'dispatch_a')
    db = _bound_function(impl, 'dispatch_b')
    active = getattr(sys.modules.get('stage_diag'), '_active', None)
    if active:
        # Only the actual installed observer may be unwrapped here.
        for _, n, orig, wrapped, _ in active[0].saved:
            if n == 'dispatch_a' and da is wrapped:
                da = orig
            if n == 'dispatch_b' and db is wrapped:
                db = orig
    return (len(outer._inners) == 1 and outer._inners[0] is disp and hooks_clear(outer, disp) and da is wrap[0]
            and db is _BINDINGS['receiver'] and getattr(db, '_probeep_receive_consumers', False)
            and _bound_function(owner.buffer, 'get_dispatch_layout') is wrap[1]
            and _bound_function(owner.buffer, 'dispatch') is _BINDINGS['dispatch_wrap']
            and _approved_intra_sources(_BINDINGS['dispatch_raw'], raw[1], raw[0], _BINDINGS['official'])
            and _known(getattr(db, '__wrapped__', None), '_DeepEPDispatcherImplNormal.dispatch_b')
            and _known(_bound_function(impl, '_dispatch_core'), '_DeepEPDispatcherImplNormal._dispatch_core')
            and _known(_bound_function(impl, '_get_buffer'), '_DeepEPDispatcherImplNormal._get_buffer')
            and _bound_dispatch_known(outer, 'MaybeTboDeepEPDispatcher')
            and _known(_bound_function(outer, '_execute'), 'MaybeTboDeepEPDispatcher._execute')
            and _bound_dispatch_known(disp, 'DeepEPDispatcher') and all(
                _known(_bound_function(disp, n), 'DeepEPDispatcher.' + n)
                for n in ('dispatch_a', 'dispatch_b', '_get_impl', '_update_stage')) and disp._get_impl() is impl
            and owner.buffer.runtime is owner.runtime)


@lru_cache(maxsize=32)
def _intra_spec(conf, cfgstr):
    from sglang.srt.layers.moe.token_dispatcher.deepep import load_json_config
    v = load_json_config(cfgstr)['normal_dispatch']
    return tuple(v[n] for n in ('num_sms', 'num_max_nvl_chunked_send_tokens', 'num_max_nvl_chunked_recv_tokens'))


def _intra_state():
    from sglang.srt.layers.moe.token_dispatcher import deepep as ep
    from sglang.srt.runtime_context import get_resources
    return ep, get_resources().buffers.get('deepep_ep_state')


def intra_owner(impl, ctx, ids, alignment, previous=None, *, for_submit=False):
    """Current local capability only. Never create a speculative DeepEP Buffer."""
    try:
        if ctx is None or _active.get() is not None or torch.musa.is_current_stream_capturing():
            return None
        layer, disp, src, top = ctx
        w = impl.group.size()
        e = impl.num_experts
        dev = src.device
        if (dev.type != 'musa' or ids is not top.topk_ids or dev != ids.device or not native_world_supported(w) or type(e) is not int
                or e <= 0 or e % w or e // w > 128 or src.ndim != 2 or ids.ndim != 2 or not 0 < ids.shape[0] == src.shape[0] <= 1048576
                or not 0 < ids.shape[1] <= min(e, 32) or ids.numel() * w >= 1 << 22 or not ids.is_contiguous()
                or ids.dtype not in (torch.int32, torch.int64) or src.dtype != torch.bfloat16 or not src.is_contiguous()
                or not 0 < src.shape[1] == impl.hidden_size <= 65536 or src.shape[1] % 128 or top.topk_weights.shape != ids.shape
                or top.topk_weights.device != dev or top.topk_weights.dtype != torch.float32 or not top.topk_weights.is_contiguous()
                or not impl.async_finish or not impl.use_fp8 or getattr(impl, 'handle', None) is not None
                or getattr(impl, '_probeep_generation_handles', None) or disp._stage.name != 'INITIAL' or type(alignment) is not int
                or not 0 < alignment <= 65536):
            return None
        ep, state = _intra_state()
        buf = getattr(state, 'buffer', None)
        cfg = ep.DeepEPConfig._instance
        if (buf is None or state.dispatch_mode != ep.DeepEPDispatchMode.NORMAL or buf.group is not impl.group or buf.group_size != w
                or buf.use_ace or buf.low_latency_mode or buf.num_rdma_bytes != 0 or not ep.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                or ep.envs.SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE.get() or cfg is None or cfg.normal_dispatch_config is None):
            return None
        rt = buf.runtime
        if callable(getattr(rt, 'can_pin_probeep_home', None)):
            import deep_ep
            if deep_ep.topk_idx_t is not torch.int64:
                return None
        conf = cfg.normal_dispatch_config
        k = ids.shape[1]
        hidden = src.shape[1]
        nvl = buf.num_nvl_bytes
        pinned = (previous is not None and previous.buffer is buf and previous.runtime is rt and previous.config is conf
                  and previous.group is impl.group and previous.device == dev)
        if not callable(getattr(rt, 'try_home_intranode_layout', None)) or rt.get_num_rdma_ranks() != 1:
            return None
        # submit_intra immediately checks the pinned physical device/comm stream
        # and all live method/hook bindings before it packs the current payload.
        submitting_pinned = for_submit and pinned
        if not submitting_pinned and (rt.get_local_device_id() != dev.index or torch.musa.current_stream(dev) == buf.get_comm_stream()):
            return None
        sms, send, recv = _intra_spec(conf, ep.get_deepep_config())
        packed = bool(ep.deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0)
        scales = (hidden // 128 + 3) // 4 if packed else hidden // 128
        ch = sms // 2 * w
        sig = (w, e, hidden, k, scales, 1 if packed else 2, alignment, sms, send, recv, nvl)
        if (submitting_pinned and all(type(v) is int for v in (sms, send, recv, nvl)) and previous.signature == sig and sms == cfg.num_sms
                and conf.get_nvl_buffer_size_hint(hidden, w) <= nvl):
            return previous  # immutable native Config and exactly certified capacity
        offset = (nvl - 104 * w) & ~7
        payload = 4 * (w * w + 4 * ch) + ch * recv * (hidden + 4 + 12 * k + 4 * scales)
        if (any(type(x) is not int for x in (sms, send, recv, nvl)) or sms != cfg.num_sms or sms <= 0 or sms % 2 or not 0 < send < recv
                or not 0 < scales <= 128 or payload > min(offset, (1 << 31) - 1) or offset < 4 * (w * w + max(e, 4 * ch))
                or conf.get_nvl_buffer_size_hint(hidden, w) > nvl):
            return None
        owner = previous if pinned and previous.signature == sig else IntraOwner(buf, rt, conf, impl.group, dev, sig)
        return owner if _intra_bindings(impl, ctx, owner) else None
    except (AttributeError, TypeError, KeyError, ValueError, IndexError, ImportError, OSError):
        return None


class IntraReceipt(Receipt):
    """Strict native replay sink for one committed intra dispatch."""

    def official(self, fn, layer, source, top, **kwargs):
        self.demand(not self.spent and self.phase == 0)
        ep, state = _intra_state()
        self.demand(
            getattr(state, 'buffer', None) is self.owner.buffer and state.dispatch_mode == ep.DeepEPDispatchMode.NORMAL
            and ep.DeepEPConfig._instance.normal_dispatch_config is self.owner.config and self.ctx[1]._stage.name == 'INITIAL'
            and _intra_bindings(self.impl, self.ctx, self.owner) and self.owner.runtime.get_normal_dispatch_generation() == self.after
            and torch.musa.current_stream(self.owner.device) == self.stream and top.topk_ids is self.logical
            and top.topk_weights is self.packed[2])
        return super().official(fn, layer, source, top, **kwargs)

    def get_num_rdma_ranks(self):
        self.demand(self.phase == 3)
        return 1

    def public(self,
               buffer,
               raw,
               x,
               handle=None,
               num_tokens_per_rank=None,
               num_tokens_per_rdma_rank=None,
               is_token_in_rank=None,
               num_tokens_per_expert=None,
               topk_idx=None,
               topk_weights=None,
               expert_alignment=1,
               num_worst_tokens=0,
               config=None,
               previous_event=None,
               async_finish=False,
               allocate_on_comm_stream=False,
               ace_buffer_idx=0):
        self.demand(self.phase == 2)
        a, b, c, m = self.layout
        pair, k, w, _ = self.packed
        self.demand(buffer is self.owner.buffer and buffer.runtime is self.owner.runtime and not buffer.use_ace
                    and torch.musa.current_stream(self.owner.device) == self.stream and x is pair and topk_idx is k and topk_weights is w
                    and num_tokens_per_rank is a and b is None and num_tokens_per_rdma_rank is None and is_token_in_rank is m
                    and num_tokens_per_expert is c and handle is None and num_worst_tokens == 0 and ace_buffer_idx == 0
                    and config is self.owner.config and previous_event is self.dep and async_finish is True
                    and allocate_on_comm_stream is True and expert_alignment == self.alignment)
        self.phase = 3
        # Retain the vendor's assertions, output type and official combine handle.
        # No reference to the real native dispatch is present on this facade.
        return raw(SimpleNamespace(use_ace=False, runtime=self), x, handle, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank,
                   num_tokens_per_expert, topk_idx, topk_weights, expert_alignment, num_worst_tokens, config, previous_event, async_finish,
                   allocate_on_comm_stream, ace_buffer_idx)

    def intranode_dispatch(self, x, sc, k, w, r, m, e, n, rpm, cpm, a, worst, cfg, dep, asyn, alloc):
        self.demand(self.phase == 3)
        pair, k0, w0, _ = self.packed
        r0, _, e0, m0 = self.layout
        self.demand(x is pair[0] and sc is pair[1] and k is k0 and w is w0 and r is r0 and m is m0 and e is e0 and n == 0 and rpm is None
                    and cpm is None and a == self.alignment and worst == 0 and cfg is self.owner.config and dep is self.dep.event
                    and asyn is True and alloc is True)
        self.phase = 4
        # Buffer.dispatch now owns the result and constructs the official handle.
        # Drop the replay-only references before the downstream FFN starts.
        result = self.result
        self.packed = self.layout = self.result = self.dep = None
        return result


def submit_intra(armed, current, impl, ctx, ids, batch, layer, alignment, *, group_nonce, attempt, cold_pool=False, unpriced=False):
    """Every member of the armed group enters. A native exception is never a veto."""
    from deep_ep.utils import EventOverlap
    rt = armed.runtime
    buf = armed.buffer
    dev = armed.device
    if (buf.runtime is not rt or buf.group is not armed.group or rt.get_local_device_id() != dev.index
            or torch.musa.current_device() != dev.index or torch.musa.is_current_stream_capturing()
            or torch.musa.current_stream(dev) == buf.get_comm_stream()):
        raise RuntimeError('armed local communicator no longer usable')
    if type(group_nonce) is not int or not 0 < group_nonce < 1 << 64 or type(attempt) is not int or not 0 < attempt < 1 << 64:
        raise RuntimeError('invalid native attempt/group identity')
    local = (current is armed and type(batch) is int and 0 <= batch < 1 << 63 and type(layer) is int and 0 <= layer < 1 << 63
             and alignment == armed.alignment and ctx[0].layer_id == layer and _intra_bindings(impl, ctx, armed))
    packed = None
    if local:
        packed = impl.dispatch_a(ctx[2], ctx[3])
        pair, k, w, dep = packed
        local = (isinstance(pair, tuple) and len(pair) == 2 and pair[0].dtype == torch.float8_e4m3fn and pair[0].device == dev
                 and pair[0].is_contiguous() and pair[0].shape == ctx[2].shape and pair[1].shape == (ids.shape[0], armed.scales)
                 and pair[1].device == dev and pair[1].dtype == (torch.int32 if armed.signature[5] == 1 else torch.float32)
                 and min(pair[1].stride()) > 0 and sum(n * s for n, s in zip(pair[1].shape, pair[1].stride())) < 1 << 31
                 and k.dtype == torch.int64 and k.device == dev and k.is_contiguous() and k.shape == ids.shape and w is ctx[3].topk_weights
                 and dep is not None and dep.event is not None)
    if local:
        x, sc = pair
        event = dep.event
    else:
        x = torch.empty((1, 8), dtype=torch.bfloat16, device=dev)
        sc = None
        k = torch.full((1, 1), -1, dtype=torch.int64, device=dev)
        w = torch.zeros((1, 1), dtype=torch.float32, device=dev)
        dep = buf.capture()
        event = dep.event
        batch = layer = 0
    before = rt.get_normal_dispatch_generation()
    result = rt.try_home_intranode_layout(x, sc, k, w, armed.experts, group_nonce, attempt, batch, layer, armed.alignment, armed.config,
                                          event, True, True, local, armed.nvl_bytes,
                                          *((cold_pool, True) if unpriced else (True, ) if cold_pool else ()))
    after = rt.get_normal_dispatch_generation()
    if result is None:
        if before != after:
            raise RuntimeError('local native veto advanced normal generation')
        return None
    if not local or after != before + 1:
        raise RuntimeError('local native commit without matching generation and source')
    lay, out = result
    if len(lay) != 4 or lay[1] is not None or len(out) != 11 or out[-1] is None:
        raise RuntimeError('invalid committed local result; cannot dispatch again')
    receipt = IntraReceipt(armed, impl, ctx, packed, lay, out, before, after, torch.musa.current_stream(dev), EventOverlap(out[-1]))
    receipt.alignment = armed.alignment
    receipt.logical = ids
    return receipt
