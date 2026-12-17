"""Current-layer, native multi-node normal vote. A previous *group* result only arms the probe."""
from typing import NamedTuple
import json
import sys
import torch

_hints = {}
_seen = set()


def hint_for(control_group):
    key = id(control_group)
    if key not in _hints:
        _hints[key] = [control_group, None]
    return _hints[key]


class Owner(NamedTuple):
    buffer: object
    config: object
    configured: object
    hidden: int
    scales: int
    device: object
    sms: int
    world: int
    experts: int


def eligible_shape(ids, generation, layer, alignment, world):
    if (not isinstance(generation, int) or not 0 <= generation < 1 << 64 or not isinstance(layer, int) or not 0 <= layer < 1 << 64
            or type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1) or ids.ndim != 2
            or ids.dtype not in (torch.int32, torch.int64)):
        return False
    rows, k = ids.shape
    routes = rows * k
    return (world in (16, 32, 64, 128) and 0 < rows <= 1048576 and 0 < k <= 128 and world * routes <= 1 << 22)


def geometry_key(owner):
    # E determines count-packet stride. Hidden/scale width determines payload
    # offsets. Certify their equality *before* using this native communicator.
    if owner is None:
        return 0
    return ((owner.experts << 17) | owner.hidden) << 8 | owner.scales


def current_owner(impl, ids, hidden_width, previous):
    world, experts = impl.group.size(), impl.num_experts
    if (world not in (16, 32, 64, 128) or experts <= 0 or experts % world or experts // (world // 8) > 512 or ids.device.type != 'musa'
            or not getattr(impl, 'use_fp8', False) or not getattr(impl, 'async_finish', False) or getattr(impl, 'handle', None) is not None
            or hidden_width != impl.hidden_size or not 0 < hidden_width <= 65536 or hidden_width % 128):
        return None
    from sglang.srt.layers.moe.token_dispatcher import deepep as ep
    state = ep.DeepEPBuffer._state()
    buf = state.buffer
    if (buf is None or buf.group is not impl.group or buf.use_ace or buf.low_latency_mode
            or state.dispatch_mode != ep.DeepEPDispatchMode.NORMAL or not ep.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
            or ep.envs.SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE.get()):
        return None
    groups = hidden_width // 128
    scales = (groups + 3) // 4 if ep.deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0 else groups
    if scales > 128:
        return None
    cfg = ep.DeepEPConfig.get_instance()
    configured = cfg.normal_dispatch_config
    if (previous is not None and previous.buffer is buf and previous.configured is configured and previous.world == world
            and previous.experts == experts and previous.hidden == hidden_width and previous.scales == scales
            and previous.device == ids.device):
        return previous
    rt = buf.runtime
    if not hasattr(rt, 'try_home_dispatch_normal_layout') or rt.get_local_device_id() != ids.device.index:
        return None
    dc = configured if configured is not None else ep.Buffer.get_dispatch_config(world)
    if (dc.get_nvl_buffer_size_hint(hidden_width, world) > buf.num_nvl_bytes
            or dc.get_rdma_buffer_size_hint(hidden_width, world) > buf.num_rdma_bytes):
        return None
    return Owner(buf, dc, configured, hidden_width, scales, ids.device, cfg.num_sms, world, experts)


def receipt(owner, answer, local, ids, generation, layer, alignment, batch):
    if answer not in _seen:
        _seen.add(answer)
        print('SGLANG_NATIVE_HOME_ONCE ' + json.dumps(
            dict(rank=owner.buffer.rank,
                 verdict=answer,
                 locally_eligible=local,
                 batch=batch,
                 generation=generation,
                 layer=layer,
                 rows=ids.shape[0],
                 topk=ids.shape[-1],
                 alignment=alignment,
                 ep=owner.world,
                 experts=owner.experts,
                 hidden_bytes=owner.hidden,
                 fp8_scale_words=owner.scales,
                 sms=owner.sms,
                 nvl_bytes=owner.buffer.num_nvl_bytes,
                 rdma_bytes=owner.buffer.num_rdma_bytes,
                 config_source='normal_dispatch_config' if owner.configured is not None else 'Buffer.get_dispatch_config',
                 native_path=sys.modules['deep_ep_cpp'].__file__)),
              flush=True)
