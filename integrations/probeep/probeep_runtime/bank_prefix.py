"""Allocate the final normal FP8 bank before loading its home rows."""

import functools
import inspect

import torch

# Public Parameter names belong to SGLang; the keys are the existing bank ABI.
BANK_FIELDS = {
    "w13_weight": "w13_weight",
    "w2_weight": "w2_weight",
    "w13_scale": "w13_weight_scale_inv",
    "w2_scale": "w2_weight_scale_inv",
}


def _supports_create(fn):
    # Unknown loader contracts retain the original post-load allocation path.
    if hasattr(fn, "__wrapped__"):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False
    names = (
        "self",
        "layer",
        "num_experts",
        "hidden_size",
        "intermediate_size_per_partition",
        "params_dtype",
        "with_bias",
        "fp4_scale_dtype",
    )
    values = tuple(params.values())
    return (len(values) == len(names) + 1 and tuple(params)[:-1] == names and all(p.kind == p.POSITIONAL_OR_KEYWORD for p in values[:6])
            and all(p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) for p in values[6:-1])
            and values[-1].kind == values[-1].VAR_KEYWORD)


def _musa_default():
    # The loader's device context can differ from the global default device.
    return torch.empty(0).device.type == "musa"


def install_create(method_type, layer_type, replicas, uses_deep_gemm, ue8m0):
    create = method_type.create_weights
    if not _supports_create(create) or ue8m0:
        return

    @functools.wraps(create)
    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        with_bias=False,
        fp4_scale_dtype=None,
        **attrs,
    ):
        direct = (type(self) is method_type and isinstance(layer, layer_type) and num_experts == layer.num_local_experts > 0
                  and not with_bias and fp4_scale_dtype is None and self.block_quant and self.quant_config.is_checkpoint_fp8_serialized
                  and self.quant_config.activation_scheme == "dynamic" and self.quant_config.weight_block_size == [128, 128]
                  and not self.is_fp4_expert and not self.use_mxfp8 and hidden_size > 0 and hidden_size % 128 == 0
                  and intermediate_size_per_partition > 0 and intermediate_size_per_partition % 128 == 0 and uses_deep_gemm()
                  and _musa_default())
        rows = num_experts + replicas if direct else num_experts
        result = create(
            self,
            layer,
            rows,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            with_bias=with_bias,
            fp4_scale_dtype=fp4_scale_dtype,
            **attrs,
        )
        if direct:
            roots = {name: getattr(layer, field).detach() for name, field in BANK_FIELDS.items()}
            if not all(root.ndim == 3 and root.size(0) == rows and root.is_contiguous() and root.storage_offset() == 0
                       and not getattr(layer, BANK_FIELDS[name]).requires_grad for name, root in roots.items()):
                raise ValueError("invalid direct-prefix expert storage")
            for name, root in roots.items():
                # Preserve the Parameter itself, including its checkpoint-loader attributes.
                getattr(layer, BANK_FIELDS[name]).data = root[:num_experts]
                root[num_experts:].view(torch.uint8).zero_()
            layer._probeep_normal_bank_roots = roots
        return result

    method_type.create_weights = create_weights


def take_matching_roots(layer, replicas):
    roots = vars(layer).pop("_probeep_normal_bank_roots", None)
    if roots is None:
        return None
    home = layer.num_local_experts
    for name, field in BANK_FIELDS.items():
        current, root = getattr(layer, field), roots[name]
        if (root.shape != (home + replicas, *current.shape[1:]) or current.size(0) != home or root.dtype != current.dtype
                or root.device != current.device or root.data_ptr() != current.data_ptr() or root.stride() != current.stride()
                or root.storage_offset() != current.storage_offset()):
            # A postprocessor replaced at least one tensor. Publish none of the old roots.
            return None
    return roots
