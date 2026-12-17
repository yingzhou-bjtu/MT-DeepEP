"""Backport SGLang's real-row eager attention contract to the MiMo MUSA image.

Reference: sgl-project/sglang@fbf8d730fd9ff94d13b4345b394b9c0c9cd92032,
python/sglang/srt/layers/radix_attention.py, Apache-2.0.
The installed ForwardBatch keeps the global CPU count as num_token_non_padded_cpu.
"""

import __future__
import ast
import functools
import inspect
import importlib
import json
import textwrap

import torch


def patch_musa_varlen_mask(original):
    """Backport missing MHA varlen kwargs without copying the backend forward."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    branches = [
        node for node in tree.body[0].body if isinstance(node, ast.If) and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not) and isinstance(node.test.operand, ast.Attribute)
        and isinstance(node.test.operand.value, ast.Name) and node.test.operand.value.id == "self" and node.test.operand.attr == "use_mla"
    ]
    if len(branches) != 1 or original.__closure__:
        raise RuntimeError("Unsupported MUSA attention forward layout")
    calls = [
        node for stmt in branches[0].body for node in ast.walk(stmt)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "flash_attn_varlen_func"
    ]
    if not calls:
        raise RuntimeError("Expected at least one MUSA varlen branch")
    changed = False
    for call in calls:
        names = {kw.arg for kw in call.keywords}
        for name, expression in (("window_size", "window_size"), ("softcap", "layer.logit_cap")):
            if name not in names:
                call.keywords.insert(0, ast.keyword(arg=name, value=ast.parse(expression, mode="eval").body))
                changed = True
    if not changed:
        return original
    tree.body[0].decorator_list = []
    ast.fix_missing_locations(tree)
    namespace = {}
    flags = original.__code__.co_flags & __future__.annotations.compiler_flag
    exec(compile(tree, inspect.getfile(original) + ":varlen_mask_backport", "exec", flags=flags, dont_inherit=True), original.__globals__,
         namespace)
    return functools.update_wrapper(namespace[original.__name__], original)


def install_musa_varlen_mask_fix():
    from sglang.srt.hardware_backend.musa.attention.flashattention_backend import MusaFlashAttentionBackend

    original = MusaFlashAttentionBackend.forward_extend
    if getattr(original, "_probeep_varlen_mask", False):
        return
    patched = patch_musa_varlen_mask(original)
    patched._probeep_varlen_mask = True
    MusaFlashAttentionBackend.forward_extend = patched
    print("SGLANG_MUSA_VARLEN_MASK=window_and_softcap", flush=True)


def paged_swa_lsu_config(config):
    if config.get("paged_kv") and config.get("is_local"):
        return dict(config, use_lsu_load_k=True, use_lsu_load_v=True)
    return config


def varlen_lsu_config(config):
    if not config.get("paged_kv") and config.get("has_cu_seqlens_q"):
        return dict(config, use_lsu_load_k=True, use_lsu_load_v=True)
    return config


def install_musa_paged_swa_lsu(*, varlen=False):
    """Select existing MATE LSU loads for the explicitly requested attention path."""
    fmha = importlib.import_module("mate.jit.attention.fmha.fmha_fwd")
    original = fmha._fmha_fwd_module
    seen = set()

    @functools.wraps(original)
    def module(config):
        selected = varlen_lsu_config(config) if varlen else paged_swa_lsu_config(config)
        if selected is not config:
            key = tuple(sorted(selected.items()))
            if key not in seen:
                seen.add(key)
                print("MUSA_ATTENTION_LOAD_CONFIG " + json.dumps(selected), flush=True)
        return original(selected)

    fmha._fmha_fwd_module = module
    print("SGLANG_MUSA_ATTN_LOAD=lsu target=" + ("varlen" if varlen else "paged_swa"), flush=True)


def with_output_buffer(kernel):
    """Preserve SGLang's optional output contract around the official MUSA ABI."""
    if "out" in inspect.signature(kernel).parameters:
        return kernel

    @functools.wraps(kernel)
    def call(*args, out=None, **kwargs):
        result = kernel(*args, **kwargs)
        if out is None:
            return result
        value = result[0] if isinstance(result, tuple) else result
        if value.shape != out.shape or value.dtype != out.dtype:
            raise ValueError("MUSA FA3 output buffer does not match kernel result")
        out.copy_(value)
        return (out, *result[1:]) if isinstance(result, tuple) else out

    return call


def install_musa_fa3_routing():
    from sglang.jit_kernel import flash_attention_v3 as fa3
    if not fa3.is_musa():
        return
    import flash_attn_interface as official

    kernels = {name: with_output_buffer(getattr(official, name)) for name in ("flash_attn_with_kvcache", "flash_attn_varlen_func")}
    fa3._load_fa3_kernels = lambda: kernels
    print("SGLANG_MUSA_FA3_ROUTING=flash_attn_interface", flush=True)


def attention_on_real_rows(original, layer, q, k, v, batch, real, metadata, save_kv_cache, **kwargs):
    rows = q.shape[0]
    kwargs = dict(kwargs)
    for name in ("q_rope", "k_rope", "topk_indices", "q_descale", "k_descale", "v_descale"):
        value = kwargs.get(name)
        if value is not None and value.shape[0] == rows:
            kwargs[name] = value[:real]
    cache_loc, positions = batch.out_cache_loc, batch.positions
    old_output = getattr(batch, "_attn_output", None)
    swa_loc = getattr(metadata, "swa_out_cache_loc", None)
    dtype = v.dtype if v is not None else q.dtype
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        dtype = torch.bfloat16
    output = torch.empty((rows, layer.tp_q_head_num * layer.v_head_dim), dtype=dtype, device=q.device)
    batch.out_cache_loc = cache_loc[:real]
    batch.positions = positions[:real] if positions is not None else None
    batch._attn_output = output[:real]
    if swa_loc is not None:
        metadata.swa_out_cache_loc = swa_loc[:real]
    try:
        result = original(layer, q[:real], k[:real] if k is not None else None, v[:real] if v is not None else None, batch, save_kv_cache,
                          **kwargs)
    finally:
        batch.out_cache_loc = cache_loc
        batch.positions = positions
        batch._attn_output = old_output
        if swa_loc is not None:
            metadata.swa_out_cache_loc = swa_loc
    if not isinstance(result, torch.Tensor) or result.numel() != output[:real].numel():
        raise ValueError("MiMo padded attention returned an unexpected output layout")
    if result.data_ptr() != output.data_ptr():
        output[:real].view(result.shape).copy_(result)
    output[real:].zero_()
    return output.view(rows, *result.shape[1:])


def install():
    from sglang.srt.layers import radix_attention as radix

    if hasattr(radix, "padded_extend_real_tokens"):
        return
    original = radix.RadixAttention.forward
    if getattr(original, "_probeep_real_rows", False):
        return

    @functools.wraps(original)
    def forward(layer, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
        batch = forward_batch
        mode = batch.forward_mode
        real = batch.num_token_non_padded_cpu
        if (q.device.type != "musa" or not mode.is_extend() or mode.is_target_verify()
                or radix.get_tc_piecewise_forward_context() is not None or torch.musa.is_current_stream_capturing() or real is None
                or not 0 < real < q.shape[0]):
            return original(layer, q, k, v, batch, save_kv_cache, **kwargs)
        if layer.is_cross_attention or any(value is not None and value.shape[0] != q.shape[0] for value in (k, v)):
            raise ValueError("MiMo padding backport requires self-attention Q/K/V rows")
        return attention_on_real_rows(original, layer, q, k, v, batch, real, getattr(radix.get_attn_backend(), "forward_metadata", None),
                                      save_kv_cache, **kwargs)

    forward._probeep_real_rows = True
    radix.RadixAttention.forward = forward
    print("SGLANG_MUSA_EAGER_ATTN_REAL_ROWS=enabled", flush=True)


def install_sampler_positions_restore():
    """Keep `positions` at the real batch size for the sampler.

    `ForwardBatch._pad_inputs_to_size` pads `positions` to the DP-attention
    MLP-sync token count, but `ForwardBatch.post_forward_mlp_sync_batch` only
    slices `next_token_logits` back to the real batch count.  Deterministic
    sampling then pairs one `sampling_seed` entry per request with the padded
    `positions` and aborts in `murmur_hash32`:
    "Seed and positions must have the same shape (n,)".
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    original = ForwardBatch.post_forward_mlp_sync_batch
    if getattr(original, "_probeep_positions_restore", False):
        return

    @functools.wraps(original)
    def post_forward_mlp_sync_batch(batch, logits_output):
        original(batch, logits_output)
        if (batch.spec_info is None and batch.positions is not None and (batch.forward_mode.is_decode() or batch.forward_mode.is_idle())):
            batch.positions = batch.positions[:batch.batch_size]

    post_forward_mlp_sync_batch._probeep_positions_restore = True
    ForwardBatch.post_forward_mlp_sync_batch = post_forward_mlp_sync_batch
    print("SGLANG_SAMPLER_POSITIONS_RESTORE=enabled", flush=True)
