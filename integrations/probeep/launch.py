"""SGLang prefill entry point for the MUSA normal-mode integration."""

import multiprocessing
import os
import runpy
import sys
import time
import types
from pathlib import Path

from service_config import checked_server_args, configure

test_skew = configure()

import torch
import torch_musa  # noqa: F401 - register the PrivateUse1 backend before importing SGLang

_is_musa = (hasattr(torch.version, "musa") and torch.version.musa is not None)
if _is_musa:
    import triton.language as _tl

    _tl_range = _tl.range

    def _musa_tl_range(*args, **kwargs):
        kwargs.pop("flatten", None)
        return _tl_range(*args, **kwargs)

    _tl.range = _musa_tl_range
    print("SGLANG_BATCH_INVARIANT_MUSA_RANGE_FLATTEN=disabled", flush=True)

try:
    from sglang.srt.batch_invariant_ops import batch_invariant_ops as _bio
    from sglang.srt import server_args as _server_args
    from sglang.srt.managers import scheduler as _scheduler
    from sglang.srt.utils import common as _sgl_common
except ImportError:
    _bio = None
    _server_args = None
    _scheduler = None
    _sgl_common = None

if (_bio is not None and _is_musa):

    def _musa_dispatch_device_backend():
        return "PrivateUse1"

    _bio.get_dispatch_device_backend = _musa_dispatch_device_backend
    _sgl_common.get_dispatch_device_backend = _musa_dispatch_device_backend
    print("SGLANG_BATCH_INVARIANT_MUSA_DISPATCH=PrivateUse1", flush=True)

    _matmul_persistent_deepgemm = _bio._matmul_persistent_deepgemm

    def _musa_matmul_persistent_deepgemm(a, b, bias=None):
        if a.stride(-1) != 1:
            a = a.contiguous()
        if b.stride(-1) != 1:
            b = b.contiguous()
        return _matmul_persistent_deepgemm(a, b, bias)

    _bio._matmul_persistent_deepgemm = _musa_matmul_persistent_deepgemm
    print("SGLANG_BATCH_INVARIANT_MUSA_CONTIGUOUS=disabled", flush=True)

    def _get_musa_deterministic_prefill_truncation_align_size(attention_backend, chunked_prefill_size, page_size):
        if attention_backend != "triton":
            return None
        align_size = int(os.environ.get("SGLANG_TRITON_PREFILL_TRUNCATION_ALIGN_SIZE", "4096"))
        if chunked_prefill_size is None or chunked_prefill_size <= 0:
            return align_size
        if page_size is None:
            return min(align_size, chunked_prefill_size)
        if chunked_prefill_size % page_size != 0:
            raise ValueError("MUSA deterministic chunked_prefill_size must be a "
                             f"multiple of page_size={page_size}, got {chunked_prefill_size}")
        if align_size <= 0 or align_size % page_size != 0:
            raise ValueError("SGLANG_TRITON_PREFILL_TRUNCATION_ALIGN_SIZE must be a "
                             f"positive multiple of page_size={page_size}, got {align_size}")
        return min(align_size, chunked_prefill_size)

    for _module in (_server_args, _scheduler):
        if _module is not None:
            _module.get_musa_deterministic_prefill_truncation_align_size = (_get_musa_deterministic_prefill_truncation_align_size)
    print("SGLANG_DETERMINISTIC_MUSA_TRUNCATION_COMPAT=enabled", flush=True)

try:
    from sglang.srt.hardware_backend.musa.layers import gemv_auto_tune
except ImportError:
    # The public 5.2 base image predates this hook, but its normal MUSA GEMV
    # path remains active.  Apply the event-timer override only when the image
    # exposes the matching autotuner object.
    gemv_auto_tune = None


def measure_event_us(target, run, *, backend, tokens, iters):
    with torch.musa.device(target.device):
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            run()
        end.record()
        end.synchronize()
        elapsed = float(start.elapsed_time(end)) * 1000 / iters
    if elapsed <= 0:
        raise RuntimeError("MUSA autotune event timer returned no GPU time")
    return elapsed


# Worker processes import this launcher too; keep the timer identical on both ranks.
if gemv_auto_tune is not None:
    gemv_auto_tune._measure_run_profiler_device_us = measure_event_us
    print("SGLANG_2X1_GEMV_AUTOTUNE_EVENT_TIMER=enabled", flush=True)
else:
    print("SGLANG_2X1_GEMV_AUTOTUNE_EVENT_TIMER=image-default", flush=True)


class RelaxedMusaGraph(torch.musa.graph):

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("capture_error_mode", "relaxed")
        super().__init__(*args, **kwargs)


# Keep graph capture/replay enabled. The native mode is useful on MUSA builds
# where the relaxed allocator mode can spin during multi-rank capture.
graph_mode = os.environ.get("PROBEEP_MUSA_GRAPH_MODE", "relaxed")
if graph_mode == "native":
    torch.cuda.graph = torch.musa.graph
else:
    torch.cuda.graph = torch.musa.graph = RelaxedMusaGraph
print("SGLANG_2X1_AUTOTUNE_TIMER=musa_event graph_api=musa "
      "runtime_graph_state=see_server_info "
      f"capture_error_mode={graph_mode}",
      flush=True)

if (os.environ.get("PROBEEP_DEEPEP_MODE", "auto") in ("auto", "normal") and os.environ.get("SGLANG_DEEPEP_V2_FORCE_MAX_LEN") is None):
    # DP-attention can schedule a different token count on each rank.  The
    # shared DeepEP AUTO context uses a symmetric A2A handshake, so eager
    # Prefill must use the same MAX_LEN padding contract as captured decode.
    os.environ["SGLANG_DEEPEP_V2_FORCE_MAX_LEN"] = "1"
    print("SGLANG_DEEPEP_V2_FORCE_MAX_LEN=enabled", flush=True)

if os.environ.get("PROBEEP_DP_FORCE_MAX_LEN", "1") == "1":
    from sglang.srt.layers.dp_attention import DpPaddingMode

    _original_dp_padding_mode = DpPaddingMode.get_dp_padding_mode.__func__
    if not getattr(DpPaddingMode, "_probeep_force_max_len", False):

        @classmethod
        def _get_dp_padding_mode_force_max_len(cls, is_extend_in_batch, global_num_tokens):
            if is_extend_in_batch:
                return cls.MAX_LEN
            return _original_dp_padding_mode(cls, is_extend_in_batch, global_num_tokens)

        DpPaddingMode.get_dp_padding_mode = (_get_dp_padding_mode_force_max_len)
        DpPaddingMode._probeep_force_max_len = True
        print("SGLANG_DP_FORCE_MAX_LEN=eager_extend_symmetric", flush=True)


def _install_musa_prefill_mccl_graph_break():
    """Keep TP all-gather eager while retaining the surrounding MUSA graph.

    MCCL 2.30.4 on the current S5000 image cannot capture
    ``all_gather_into_tensor``.  Breakable CUDA Graph already provides the
    correct replay contract for an eager segment: capture ends before the
    collective, the collective runs eagerly, and replay invokes it between
    graph segments.  This is narrower than disabling the whole Prefill graph
    and leaves ProbeEP/DeepEP data-plane capture unchanged.
    """
    if os.environ.get("PROBEEP_MUSA_GRAPH_BREAK_MCCL", "0") != "1":
        return
    if graph_mode == "native":
        raise RuntimeError("PROBEEP_MUSA_GRAPH_BREAK_MCCL requires the breakable Prefill graph backend")
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        eager_on_graph, )
    import sglang.srt.layers.dp_attention as dp_attention

    original = dp_attention.attn_tp_all_gather_into_tensor
    if getattr(original, "_probeep_musa_graph_break", False):
        return
    # The deployed SGLang branch exposes ``enable`` as a required positional
    # argument, while newer branches accept it through the same bool
    # compatibility path.  Passing True works with both APIs and returns the
    # actual decorator before applying it to the target function.
    wrapped = eager_on_graph(True)(original)
    wrapped._probeep_musa_graph_break = True
    dp_attention.attn_tp_all_gather_into_tensor = wrapped

    # A few SGLang modules import the symbol directly during startup. Update
    # aliases that were imported before this hook so they use the same break.
    import sys
    for module in tuple(sys.modules.values()):
        if module is None or getattr(module, "__name__", "") == dp_attention.__name__:
            continue
        if getattr(module, "attn_tp_all_gather_into_tensor", None) is original:
            module.attn_tp_all_gather_into_tensor = wrapped
    print("SGLANG_MUSA_PREFILL_MCCL_GRAPH_BREAK=enabled", flush=True)


_install_musa_prefill_mccl_graph_break()

from sglang_scattered_fusion_fix import install as install_scattered_fusion_fix

install_scattered_fusion_fix()

from sglang_musa_padded_attention_fix import install_sampler_positions_restore

# The sampler pairs one seed per real request with `positions`; the MLP-sync
# padding restore must bring `positions` back to that count on every decode step.
install_sampler_positions_restore()

if (os.environ.get("PROBEEP_MIMO_TEXT_ONLY") == "1" and os.environ.get("PROBEEP_DIAGNOSTIC_ORIGINAL_ATTN") != "1"):
    from sglang_musa_padded_attention_fix import install as install_padded_attention_fix
    from sglang_musa_padded_attention_fix import install_musa_fa3_routing

    install_padded_attention_fix()
    from sglang_musa_padded_attention_fix import install_musa_varlen_mask_fix

    install_musa_varlen_mask_fix()
    if (os.environ.get("PROBEEP_DIAGNOSTIC_OFFICIAL_FA3") == "1" or os.environ.get("PROBEEP_MUSA_PAGED_SWA_LSU") == "1"):
        install_musa_fa3_routing()
    if os.environ.get("PROBEEP_MUSA_PAGED_SWA_LSU") == "1":
        from sglang_musa_padded_attention_fix import install_musa_paged_swa_lsu

        install_musa_paged_swa_lsu()
    if os.environ.get("PROBEEP_MUSA_VARLEN_LSU") == "1":
        from sglang_musa_padded_attention_fix import install_musa_paged_swa_lsu

        install_musa_paged_swa_lsu(varlen=True)


def _install_musa_rope_dtype_compat():
    """Normalize RoPE tables before the strict MUSA rotary kernel contract."""
    if os.environ.get("PROBEEP_MUSA_ROPE_DTYPE_COMPAT") != "1":
        return

    from sglang.srt.layers.rotary_embedding import utils as rope_utils

    original = rope_utils.apply_rotary_pos_emb_musa
    if getattr(original, "_probeep_dtype_compat", False):
        return

    def compatible(q, k, cos, sin, unsqueeze_dim=1):
        if q.device.type == "musa":
            if cos.dtype != q.dtype:
                cos = cos.to(dtype=q.dtype)
            if sin.dtype != q.dtype:
                sin = sin.to(dtype=q.dtype)
        return original(q, k, cos, sin, unsqueeze_dim)

    compatible._probeep_dtype_compat = True
    rope_utils.apply_rotary_pos_emb_musa = compatible
    if rope_utils.apply_rotary_pos_emb is original:
        rope_utils.apply_rotary_pos_emb = compatible
    # Some MUSA startup paths import vision.py before this launcher hook and
    # retain the old function in a module-local alias.
    try:
        from sglang.srt.layers.attention import vision

        if vision.apply_rotary_pos_emb is original:
            vision.apply_rotary_pos_emb = compatible
    except (ImportError, AttributeError):
        pass
    print("SGLANG_2X1_MUSA_ROPE_DTYPE_COMPAT=enabled", flush=True)


_install_musa_rope_dtype_compat()


def _install_mimo_config_compat():
    """Keep old SGLang config alignment from treating MiMo dict fields as objects."""
    import sglang.srt.configs.update_config as update_config

    original = update_config.adjust_config_with_unaligned_cpu_tp

    class _ConfigDict(dict):

        @property
        def model_type(self):
            return self.get("model_type", "")

    def compatible(model_config, *args, **kwargs):
        hf_config = getattr(model_config, "hf_config", None)
        saved = []
        if hf_config is not None:
            for name in ("vision_config", "audio_config"):
                value = getattr(hf_config, name, None)
                if isinstance(value, dict) and not hasattr(value, "model_type"):
                    replacement = _ConfigDict(value)
                    setattr(hf_config, name, replacement)
                    saved.append((name, value))
        try:
            call_args = list(args)
            tp_index = 1
            if len(call_args) > tp_index:
                tp_size = call_args[tp_index]
            else:
                tp_size = kwargs.get("tp_size")
            if (hf_config is not None and getattr(hf_config, "attention_projection_layout", None) == "fused_qkv" and tp_size is not None
                    and tp_size > 1):
                expected = getattr(hf_config, "num_key_value_heads", None)
                if expected and tp_size % expected == 0:
                    if len(call_args) > tp_index:
                        call_args[tp_index] = expected
                    else:
                        kwargs["tp_size"] = expected
            return original(model_config, *call_args, **kwargs)
        finally:
            for name, value in saved:
                setattr(hf_config, name, value)

    update_config.adjust_config_with_unaligned_cpu_tp = compatible


_install_mimo_config_compat()


def _install_mimo_text_only_torchcodec_compat():
    """Allow text-only MiMo startup when the image lacks FFmpeg libraries."""
    if os.environ.get("PROBEEP_MIMO_TEXT_ONLY") != "1":
        return
    try:
        from torchcodec.decoders import AudioDecoder  # noqa: F401
        return
    except (ImportError, RuntimeError) as error:
        cause = error
        for name in tuple(sys.modules):
            if name == "torchcodec" or name.startswith("torchcodec."):
                sys.modules.pop(name, None)

        package = types.ModuleType("torchcodec")
        decoders = types.ModuleType("torchcodec.decoders")

        class AudioDecoder:

            def __init__(self, *args, **kwargs):
                raise RuntimeError("MiMo audio input requires a functional TorchCodec/FFmpeg install; "
                                   "this run intentionally supports text-only requests") from cause

        decoders.AudioDecoder = AudioDecoder
        package.decoders = decoders
        sys.modules["torchcodec"] = package
        sys.modules["torchcodec.decoders"] = decoders
        print("SGLANG_MIMO_TEXT_ONLY_TORCHCODEC_COMPAT=enabled", flush=True)


_install_mimo_text_only_torchcodec_compat()


def _install_mimo_audio_remap_compat():
    from sglang.srt.models import mimo_audio

    original = getattr(mimo_audio, "_remap_audio_tokenizer_state_dict", None)
    if original is None:
        return

    def remap_on_weight_device(state_dict):
        devices = {value.device for value in state_dict.values() if isinstance(value, torch.Tensor)}
        if len(devices) != 1:
            raise ValueError("MiMo audio checkpoint must have one tensor device")
        # The loader supplies CPU weights inside a model-wide MUSA context.
        with torch.device(next(iter(devices))):
            return original(state_dict)

    mimo_audio._remap_audio_tokenizer_state_dict = remap_on_weight_device


_install_mimo_audio_remap_compat()


def _install_musa_topk_scope_compat():
    from sglang.srt.layers.moe import topk as topk_module

    source_path = Path(topk_module.__file__)
    source = source_path.read_text()
    marker = "    moe_fused_gate = globals().get(\"moe_fused_gate\")\n"
    signature = ") -> Tuple[torch.Tensor, torch.Tensor]:\n"
    if marker not in source:
        function_start = source.find("def biased_grouped_topk_gpu(")
        if function_start < 0:
            return
        signature_end = source.find(signature, function_start)
        if signature_end < 0:
            return
        signature_end += len(signature)
        source = source[:signature_end] + marker + source[signature_end:]
        source_path.write_text(source)

    original = topk_module.biased_grouped_topk_gpu

    def fixed(
        hidden_states,
        gating_output,
        correction_bias,
        topk,
        renormalize,
        num_expert_group=None,
        topk_group=None,
        num_fused_shared_experts=0,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
    ):
        num_experts = gating_output.shape[1]
        groups = num_expert_group or 1
        if topk_module._is_musa and (num_experts // groups <= 32 or (groups == 1 and num_experts in {160, 256, 384})):
            return topk_module.moe_fused_gate(
                gating_output.to(dtype=torch.float32),
                correction_bias,
                num_expert_group,
                topk_group,
                topk,
                num_fused_shared_experts,
                routed_scaling_factor if routed_scaling_factor is not None else 1.0,
                True,
                apply_routed_scaling_factor_on_output,
            )
        return original(
            hidden_states,
            gating_output,
            correction_bias,
            topk,
            renormalize,
            num_expert_group,
            topk_group,
            num_fused_shared_experts,
            routed_scaling_factor,
            apply_routed_scaling_factor_on_output,
        )

    topk_module.biased_grouped_topk_gpu = fixed


_install_musa_topk_scope_compat()


def _install_breakable_moe_gate_contract():
    if os.environ.get("PROBEEP_GRAPH_BACKEND_DECODE") != "breakable":
        return
    from sglang.srt.layers.moe import topk as topk_module
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        eager_on_graph, )
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_is_capture_mode, )

    original = topk_module.moe_fused_gate
    if getattr(original, "_probeep_breakable_gate", False):
        return

    def capture_stub(*args, **kwargs):
        gating_output = args[1] if len(args) > 1 else kwargs["gating_output"]
        topk = args[4] if len(args) > 4 else kwargs["topk"]
        shape = (gating_output.shape[0], int(topk))
        return (
            gating_output.new_zeros(shape, dtype=torch.float32),
            torch.zeros(shape, device=gating_output.device, dtype=torch.int32),
        )

    def graph_gate(*args, **kwargs):
        if get_is_capture_mode():
            return capture_stub(*args, **kwargs)
        return original(*args, **kwargs)

    # The deployed breakable backend exposes the transitional positional
    # ``enable`` API.  The inner function owns the capture stub so warmup and
    # capture both avoid the rank-coupled kernel while replay executes it.
    wrapped = eager_on_graph(True)(graph_gate)
    wrapped._probeep_breakable_gate = True
    topk_module.moe_fused_gate = wrapped
    print("SGLANG_BREAKABLE_FUSED_GATE_CONTRACT=enabled", flush=True)


_install_breakable_moe_gate_contract()

if os.environ.get("PROBEEP_NORMAL_PREFILL"):
    from probeep_runtime.sglang_prefill import (
        install as install_normal_prefill,
        note_normal_forward_batch,
    )
    import functools
    from sglang.srt.hardware_backend.musa.attention.flashattention_backend import MusaFlashAttentionBackend

    # A cross-server ProbeEP run must fail closed if SGLang selects the
    # ordinary FusedMoE implementation.  The previous default only logged
    # ``impl_identity=false`` and then silently served the official path, so a
    # long validation could stop before producing any ProbeEP PLAN/COPY data.
    if (os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION") == "1" and os.environ.get("PROBEEP_NORMAL_PREFILL") == "probeep"):
        os.environ["PROBEEP_NORMAL_REQUIRE_DEEPEP"] = "1"
        print("SGLANG_NORMAL_REQUIRE_DEEPEP=1", flush=True)
    install_normal_prefill(os.environ["PROBEEP_NORMAL_PREFILL"])

    if os.environ.get("PROBEEP_GRAPH_BACKEND_DECODE") == "breakable":
        from sglang_breakable_output_contract import install as install_breakable_output

        install_breakable_output()
        print("SGLANG_BREAKABLE_DATACLASS_OUTPUT=enabled", flush=True)

    if os.environ.get("PROBEEP_FAKE_SKEW"):
        from sglang_fake_skew import install as install_fake_skew

        install_fake_skew()

    original_forward_extend = MusaFlashAttentionBackend.forward_extend

    @functools.wraps(original_forward_extend)
    def forward_extend_with_normal_batch_identity(backend, q, k, v, layer, forward_batch, *args, **kwargs):
        note_normal_forward_batch(forward_batch)
        return original_forward_extend(backend, q, k, v, layer, forward_batch, *args, **kwargs)

    MusaFlashAttentionBackend.forward_extend = (forward_extend_with_normal_batch_identity)

elif os.environ.get("PROBEEP_FAKE_SKEW"):
    from sglang_fake_skew import install as install_fake_skew

    install_fake_skew()


def _install_nonzero_rank_http_compat():
    """Do not start an HTTP app on a non-zero prefill node.

    In a multi-node prefill group sglang launches the same entrypoint on every
    node, but only node-rank 0 builds a tokenizer manager.  App startup reads
    it unconditionally (`_global_state.tokenizer_manager.serving_chat_class`),
    so a non-zero rank dies before the group can come up.

    Such a node has nothing to serve - the router talks to node 0 - so the
    honest shape is to keep the scheduler processes running and skip the HTTP
    layer, which is what the upstream multi-node path does with its dummy
    health server.  Patching the OpenAI serving base was not enough: the
    construction site dereferences the tokenizer manager before that init runs.
    """
    rank = 0
    argv = sys.argv
    for index, item in enumerate(argv):
        if item == "--node-rank" and index + 1 < len(argv):
            rank = int(argv[index + 1])
        elif item.startswith("--node-rank="):
            rank = int(item.split("=", 1)[1])
    if rank < 1:
        return

    from sglang.srt.entrypoints import http_server

    def _setup_or_wait(*args, **kwargs):
        print(f"SGLANG_NONZERO_RANK_HTTP_COMPAT=rank{rank}", flush=True)
        # Keep this process alive: it owns the scheduler children, and exiting
        # here tears down this node's half of the prefill group.
        while True:
            time.sleep(3600)

    http_server._setup_and_run_http_server = _setup_or_wait


if _is_musa:
    import ast
    import hashlib
    from sglang.srt.layers.moe.moe_runner import deep_gemm as _dg

    def _r47_install():
        source = (Path(__file__).resolve().parent / 'normal_runner.py.in').read_bytes()
        if hashlib.sha256(Path(_dg.__file__).read_bytes()).hexdigest(
        ) != 'ebf63fc72e5e4ff91b8e8238f13971b13371202620a22f8425629c9f1869c7c9' or hashlib.sha256(
                source).hexdigest() != '77efa684458e785d3e51b745298fdec89a3b7cbcf23cab145432b42d6fc0964e':
            raise RuntimeError('R47 runner hash mismatch')
        tree = ast.parse(source)
        fn, = [
            f for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DeepGemmRunnerCore' for f in node.body
            if isinstance(f, ast.FunctionDef) and f.name == '_run_contiguous_gemm'
        ]
        namespace = dict(vars(_dg))
        exec(compile(ast.Module([fn], []), 'normal_runner.py.in', 'exec', flags=__import__('__future__').annotations.compiler_flag),
             namespace)
        _dg.DeepGemmRunnerCore._run_contiguous_gemm = namespace[fn.name]
        post, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'post_permute_deep_gemm_to_deepep_normal']
        post.decorator_list = []
        exec(compile(ast.Module([post], []), 'normal_runner.py.in', 'exec', flags=__import__('__future__').annotations.compiler_flag),
             namespace)
        original_post = getattr(_dg, post.name)
        if original_post.__closure__ or namespace[post.name].__closure__:
            raise RuntimeError('unexpected closure in registered post-permute')
        original_post.__code__ = namespace[post.name].__code__
        print('R47_RUNNER_INSTALLED 77efa684458e785d3e51b745298fdec89a3b7cbcf23cab145432b42d6fc0964e', flush=True)

    _r47_install()

if multiprocessing.current_process().name == "MainProcess":
    _install_nonzero_rank_http_compat()

if __name__ == "__main__" and multiprocessing.current_process().name == "MainProcess":
    from sglang.srt import server_args

    server_args.prepare_server_args = checked_server_args(server_args.prepare_server_args, test_skew)
    runpy.run_module("sglang.launch_server", run_name="__main__")
