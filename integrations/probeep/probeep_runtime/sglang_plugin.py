"""Opt-in owner-only integration through SGLang's public plugin registry.

This is an identity placement control, not a dynamic replica planner. All
communication, expert kernels, streams, and graph ownership remain in SGLang.
"""

import inspect
import logging
import os
import pkgutil


class OwnerOnlyPlacement:

    def __init__(self, experts, local_experts, world):
        if world <= 0 or experts <= 0 or experts != local_experts * world:
            raise ValueError("owner-only requires the unexpanded native expert layout")
        self.experts = experts
        self.local_experts = local_experts
        self.world = world

    def route(self, topk_output):
        # Identity by reference is required: no remap, copy, or stream wait.
        return topk_output


def _initialize(original, instance, *args, **kwargs):
    bound = inspect.signature(original).bind(instance, *args, **kwargs)
    bound.apply_defaults()
    config = bound.arguments
    policy = OwnerOnlyPlacement(config["num_experts"], config["num_local_experts"], config["group"].size())
    original(instance, *args, **kwargs)
    # Owner-only placement is already the native DeepEP layout.  Do not wrap
    # dispatch_a in Python for an identity route: that adds a call boundary to
    # every MoE layer without changing the tensor or the data-plane schedule.
    # A non-identity planner must replace this with a native route operation,
    # not a Python-side remap.
    instance.probeep_placement = policy
    logging.getLogger(__name__).info(
        "PROBEEP_SGLANG_ACTIVE policy=owner_only planner=identity "
        "experts=%d local_experts=%d world=%d data_plane=official_deepep "
        "ffn=sglang_native replica_transfer=false",
        policy.experts,
        policy.local_experts,
        policy.world,
    )


def _fused_bf16_forward(original, instance, dispatch_output):
    """Run the native MUSA masked SwiGLU before the native down GEMM."""
    import torch

    fused_impl = os.environ.get("PROBEEP_SGLANG_FUSED_IMPL", "official")
    if fused_impl == "official":
        from sglang.srt.hardware_backend.musa.jit_kernel.csrc.moe import (
            act_and_mul_masked, )
    elif fused_impl == "probeep_extension":
        extension_name = os.environ.get("PROBEEP_SGLANG_FUSED_EXTENSION", "probeep_planner_candidate_cpp")
        try:
            from importlib import import_module
            probeep_activation = import_module(extension_name).masked_swiglu_bf16_packed
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("ProbeEP fused activation was requested but the extension does "
                               f"not export masked_swiglu_bf16_packed: {extension_name}") from exc
    else:
        raise ValueError("PROBEEP_SGLANG_FUSED_IMPL must be official or probeep_extension")

    hidden_states, hidden_states_scale, _, _, masked_m, _ = dispatch_output
    if hidden_states_scale is not None:
        return original(instance, dispatch_output)
    if instance.moe_runner_config.activation != "silu" or not instance.moe_runner_config.is_gated:
        return original(instance, dispatch_output)
    if hidden_states.dim() != 3:
        return original(instance, dispatch_output)
    if not getattr(instance, "_probeep_fused_bf16_logged", False):
        logging.getLogger(__name__).info("PROBEEP_SGLANG_FUSED_BF16_EXECUTED shape=%s", tuple(hidden_states.shape))
        instance._probeep_fused_bf16_logged = True

    num_experts, max_tokens, _ = hidden_states.shape
    gate_up_width = instance.w13_weight.shape[-2] // 2
    hidden_width = hidden_states.shape[-1]
    # Padding rows are independent in both GEMMs and are masked again after
    # the down projection.  ProbeEP can therefore skip the full padded-input
    # copy; keep the official fused control on its conservative contract.
    skip_input_mask = (os.environ.get("PROBEEP_SGLANG_SKIP_INPUT_MASK") == "1"
                       and os.environ.get("PROBEEP_SGLANG_UNSAFE_SKIP_INPUT_MASK") == "1"
                       and os.environ.get("PROBEEP_SGLANG_POLICY") == "owner_only")
    # Match SGLang's regular bmm return-value contract by default.  The MUSA
    # out= overload can select a different allocator/graph kernel path; keep
    # it only as an explicit rollback switch for A/B runs.
    use_out_bmm = os.environ.get("PROBEEP_SGLANG_USE_OUT_BMM") == "1"
    workspace_key = (
        num_experts,
        max_tokens,
        hidden_width,
        gate_up_width,
        hidden_states.dtype,
        hidden_states.device,
        skip_input_mask,
        use_out_bmm,
        fused_impl,
    )
    workspace = getattr(instance, "_probeep_fused_workspace", None)
    if workspace is None or workspace[0] != workspace_key:
        token_offsets = torch.arange(max_tokens, device=hidden_states.device)
        valid_mask = torch.empty((num_experts, max_tokens, 1), dtype=torch.bool, device=hidden_states.device)
        masked_input = None if skip_input_mask else torch.empty_like(hidden_states)
        gate_up = (torch.empty(
            (num_experts, max_tokens, gate_up_width * 2),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ) if use_out_bmm or fused_impl == "probeep_extension" else None)
        activated = torch.empty(
            (num_experts, max_tokens, gate_up_width),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ) if fused_impl in ("official", "probeep_extension") else None
        output = torch.empty_like(hidden_states) if use_out_bmm else None
        instance._probeep_fused_workspace = (workspace_key, token_offsets, valid_mask, masked_input, gate_up, activated, output)
    else:
        _, token_offsets, valid_mask, masked_input, gate_up, activated, output = workspace
    # The rows beyond masked_m are independent padding rows. They cannot
    # affect another row, and the final mask removes their output. Avoiding
    # the pre-BMM copy is enabled only for the owner-only ProbeEP path.
    # The official masked activation already clears rows >= masked_m.  On the
    # owner-only fast path, rebuilding the same mask here is redundant and is
    # not supported by MUSA Graph capture on all driver versions.  It also
    # creates an extra device-side synchronization point before W13.
    owner_masked_activation = skip_input_mask and fused_impl == "official"
    if not owner_masked_activation:
        valid_mask.copy_((token_offsets.unsqueeze(0) < masked_m[:num_experts].unsqueeze(1)).unsqueeze(-1))
    if masked_input is not None:
        masked_input.copy_(hidden_states)
        masked_input.masked_fill_(~valid_mask, 0)
        hidden_states = masked_input
    if fused_impl == "probeep_extension" or use_out_bmm:
        torch.bmm(
            hidden_states,
            instance.w13_weight.transpose(1, 2),
            out=gate_up,
        )
    else:
        gate_up = torch.bmm(hidden_states, instance.w13_weight.transpose(1, 2))
    w13_bias = getattr(instance, "w13_weight_bias", None)
    if w13_bias is not None and fused_impl == "probeep_extension" or w13_bias is not None:
        gate_up.add_(w13_bias.unsqueeze(1))
    if fused_impl == "official":
        act_and_mul_masked(gate_up, activated, masked_m, activation="silu")
    else:
        # One packed W13 BMM; the ProbeEP kernel reads gate/up halves directly
        # and writes the contiguous down-projection input without a remap.
        probeep_activation(gate_up, activated, masked_m)
    if use_out_bmm:
        torch.bmm(activated, instance.w2_weight.transpose(1, 2), out=output)
    else:
        output = torch.bmm(activated, instance.w2_weight.transpose(1, 2))
    w2_bias = getattr(instance, "w2_weight_bias", None)
    if w2_bias is not None:
        output.add_(w2_bias.unsqueeze(1))
    if owner_masked_activation:
        return output
    return output.masked_fill_(~valid_mask, 0)


def _fused_fp8_masked_gemm(original, instance, runner_input, quant_info, running_state):
    """Use ProbeEP's packed-W13 MATE path after official DeepEP dispatch.

    The hook owns only the expert FFN.  DeepEP still owns dispatch, slot
    counts, combine, streams, and events.  Unsupported scale layouts fall
    back to SGLang's native DeepGEMM runner.
    """
    import torch

    if os.environ.get("PROBEEP_SGLANG_FP8_PACKED_W13") != "1":
        return original(instance, runner_input, quant_info, running_state)
    if not getattr(runner_input, "use_masked_gemm", False):
        return original(instance, runner_input, quant_info, running_state)
    if not getattr(quant_info, "use_fp8", False):
        return original(instance, runner_input, quant_info, running_state)
    block_shape = getattr(quant_info, "block_shape", None)
    if block_shape is not None:
        block_shape = tuple(block_shape)
    if getattr(quant_info, "use_mxfp8", False) or block_shape not in (None, (128, 128)):
        return original(instance, runner_input, quant_info, running_state)

    hidden_states = runner_input.hidden_states
    hidden_states_scale = runner_input.hidden_states_scale
    masked_m = runner_input.masked_m
    expected_m = runner_input.expected_m
    w13_weight = quant_info.w13_weight
    w13_scale = quant_info.w13_scale
    w2_weight = quant_info.w2_weight
    w2_scale = quant_info.w2_scale
    if hidden_states.dim() != 3 or hidden_states_scale is None:
        return original(instance, runner_input, quant_info, running_state)
    if w13_weight.size(1) % 2 or w13_scale is None or w13_scale.size(1) % 2:
        return original(instance, runner_input, quant_info, running_state)
    if hidden_states_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return original(instance, runner_input, quant_info, running_state)

    from probeep_runtime.musa_ffn import masked_fp8_ffn

    # Qwen/SGLang stores W13 as one [gate, up] matrix, already in the layout
    # consumed by the MATE grouped GEMM.
    packed_w13 = (w13_weight, w13_scale)

    num_groups, max_tokens, intermediate = (w13_weight.shape[0], hidden_states.shape[1], w13_weight.shape[1] // 2)
    gate = torch.empty(
        (num_groups, max_tokens, intermediate),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    up = torch.empty_like(gate)
    down = torch.empty(
        (num_groups, max_tokens, w2_weight.shape[1]),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    output = masked_fp8_ffn(
        hidden_states,
        hidden_states_scale,
        (packed_w13, None, (w2_weight, w2_scale)),
        masked_m,
        gate,
        up,
        down,
        expected_m,
    )
    if not getattr(instance, "_probeep_fp8_packed_logged", False):
        logging.getLogger(__name__).info(
            "PROBEEP_SGLANG_FP8_PACKED_W13_EXECUTED shape=%s expected_m=%s",
            tuple(hidden_states.shape),
            expected_m,
        )
        instance._probeep_fp8_packed_logged = True
    return output


def register():
    # The launcher is an explicit ownership boundary.  Do not let a stale
    # container-level policy or fused flag modify an official DeepEP run.
    if os.environ.get("PROBEEP_SGLANG_ENABLE") != "1":
        return
    policy = os.environ.get("PROBEEP_SGLANG_POLICY")
    fused = os.environ.get("PROBEEP_SGLANG_FUSED_BF16") == "1"
    install_identity_hook = os.environ.get("PROBEEP_SGLANG_INSTALL_IDENTITY_HOOK") == "1"
    if policy != "owner_only" and not fused:
        return

    if policy == "owner_only":
        # The native owner-only layout is already the official DeepEP layout.
        # Installing an identity __init__ hook on every dispatcher only adds
        # construction-time Python work and cannot change dispatch decisions.
        # Keep the hook available behind an explicit diagnostic switch for
        # compatibility tests, but keep the production path hook-free.
        if install_identity_hook:
            from sglang.srt.plugins.hook_registry import HookRegistry, HookType
            HookRegistry.register(
                "sglang.srt.layers.moe.token_dispatcher.deepep.DeepEPDispatcher.__init__",
                _initialize,
                HookType.AROUND,
            )
        logging.getLogger(__name__).info(
            "PROBEEP_SGLANG_ACTIVE policy=owner_only planner=identity "
            "data_plane=official_deepep identity_dispatcher_hook=%s",
            "1" if install_identity_hook else "0",
        )
    if fused:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        fused_impl = os.environ.get("PROBEEP_SGLANG_FUSED_IMPL", "official")
        if fused_impl not in ("official", "probeep_extension"):
            raise ValueError("PROBEEP_SGLANG_FUSED_IMPL must be official or probeep_extension")
        operator = ("official_musa_act_and_mul_masked" if fused_impl == "official" else "probeep_extension_masked_swiglu_bf16")
        target = ("sglang.srt.layers.moe.ep_moe.layer."
                  "DeepEPMoE.forward_unquantized_deepep_ll")
        # SGLang's FP8/W4A8 Qwen path uses run_moe_core and CUTLASS instead
        # of the legacy BF16 low-latency method.  Do not register a stale
        # target: HookRegistry reports it only later, after worker startup,
        # which leaves a partially initialized service.  The official data
        # plane remains the fallback for unsupported model paths.
        try:
            obj_path, attr_name = target.rsplit(".", 1)
            target_obj = pkgutil.resolve_name(obj_path)
            target_available = hasattr(target_obj, attr_name)
        except (ImportError, AttributeError, ValueError):
            target_available = False
        if not target_available:
            logging.getLogger(__name__).warning(
                "PROBEEP_SGLANG_FUSED_BF16_SKIPPED target=%s "
                "reason=unsupported_sglang_moe_path operator=%s",
                target,
                operator,
            )
            if os.environ.get("PROBEEP_SGLANG_FP8_PACKED_W13") != "1":
                return
        if os.environ.get("PROBEEP_SGLANG_FP8_PACKED_W13") == "1":
            fp8_target = ("sglang.srt.layers.moe.moe_runner.deep_gemm."
                          "DeepGemmRunnerCore._run_masked_gemm")
            logging.getLogger(__name__).info("PROBEEP_SGLANG_FP8_PACKED_W13_ACTIVE path=%s", fp8_target)
            HookRegistry.register(fp8_target, _fused_fp8_masked_gemm, HookType.AROUND)
            if not target_available:
                return
        logging.getLogger(__name__).info(
            "PROBEEP_SGLANG_FUSED_BF16_ACTIVE operator=%s path=%s",
            operator,
            target,
        )
        HookRegistry.register(target, _fused_bf16_forward, HookType.AROUND)
