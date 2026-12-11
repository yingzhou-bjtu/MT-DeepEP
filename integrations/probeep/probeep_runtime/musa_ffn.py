"""MATE expert MLP on the official DeepEP fixed-capacity receive layout."""
import os
import functools
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from mate import deep_gemm

CANONICAL = os.environ.get("PROBEEP_NORMAL_FP8_CANONICAL", "0") == "1"
DUMP_QUANTIZATION = os.environ.get("PROBEEP_NORMAL_FP8_DUMP", "0") == "1"
_CANONICAL_QUANTIZER = None
_DUMPED = False


@functools.lru_cache(maxsize=1)
def prepare_normal_quantization() -> dict:
    """Load the existing shape-independent quant-v2 module before requests."""
    started = time.perf_counter()
    from sglang.srt.hardware_backend.musa.jit_kernel.csrc import quant
    from sglang.srt.hardware_backend.musa.jit_kernel.csrc.jit import musa_jit_build_dir

    quant._quant_v2_module()
    path = musa_jit_build_dir("sglang_musa_quant_v2") / "sglang_musa_quant_v2.so"
    record = dict(module=str(path),
                  bytes=path.stat().st_size,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  host_ms=(time.perf_counter() - started) * 1000,
                  scope="load_time_quantization_module_preparation_no_kernel_execution")
    print("SGLANG_NORMAL_QUANT_PREPARED " + json.dumps(record), flush=True)
    return record


@functools.lru_cache(maxsize=8)
def prepare_normal_gemm_launches(input_dtype: torch.dtype, weight_dtype: torch.dtype, alignment: int) -> tuple:
    """Load both normal-MoE cache-hint variants before requests or graph capture."""
    if alignment not in (128, 256):
        raise ValueError("normal FP8 GEMM preparation requires alignment 128 or 256")
    started = time.perf_counter()
    from mate.jit.mubin.gemm import gemm_api

    prepared = []
    for cache_hint in (False, True):
        kernel_path, _ = gemm_api._get_gemm_mubin_launch_plan("get_ragged_asm_id",
                                                              type_a=input_dtype,
                                                              type_b=weight_dtype,
                                                              type_d=torch.bfloat16,
                                                              tme_cache_hint_b=cache_hint,
                                                              quant_tile=128,
                                                              alignment_m=alignment,
                                                              quant_mode_a=gemm_api.TensorQuantMode.GROUP,
                                                              quant_mode_b=gemm_api.TensorQuantMode.BLOCK)
        path = Path(kernel_path)
        prepared.append(
            dict(cache_hint=cache_hint, kernel=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print("SGLANG_NORMAL_GEMM_PREPARED " + json.dumps(
        dict(input_dtype=str(input_dtype),
             weight_dtype=str(weight_dtype),
             alignment=alignment,
             variants=prepared,
             host_ms=(time.perf_counter() - started) * 1000,
             scope="load_time_launch_plan_preparation_no_GEMM_or_route_changes")),
          flush=True)
    return tuple(prepared)


def _hand_rolled_rows_to_fp8(x: torch.Tensor):
    """ProbeEP's own per-token block quantisation, unchanged."""
    if x.size(-1) % 128:
        raise ValueError("FP8 row quantization requires hidden size divisible by 128")
    view = x.float().view(*x.shape[:-1], x.size(-1) // 128, 128)
    amax = view.abs().amax(dim=-1).clamp_min(1e-4)
    scale = amax / 448.0
    packed = (view / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return packed.view_as(x), scale


def _canonical_quantizer():
    """The kernel the official dispatch quantises with, resolved once.

    ProbeEP's own quantiser is not the same arithmetic: a float32 scale with
    ``eps=1e-4`` and a divide, against ``eps=1e-10`` and - when the DeepGEMM
    wrapper asks for it - UE8M0 (power-of-two) scales in the installed
    quantiser.  Both are valid FP8, but they are different functions, so a hot
    path quantising with one and the reference path with the other cannot be
    bit-identical.
    """
    global _CANONICAL_QUANTIZER
    if _CANONICAL_QUANTIZER is None:
        from sglang.kernels.ops.quantization import fp8_kernel
        from sglang.srt.layers import deep_gemm_wrapper

        _CANONICAL_QUANTIZER = (fp8_kernel, bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0))
    return _CANONICAL_QUANTIZER


def _cast_rows_to_fp8_canonical(x: torch.Tensor):
    """Quantise rows exactly as the official dispatch does."""
    if x.size(-1) % 128:
        raise ValueError("FP8 row quantization requires hidden size divisible by 128")
    kernel, scale_ue8m0 = _canonical_quantizer()
    rows, hidden = int(x.numel() // x.size(-1)), int(x.size(-1))
    source = x.reshape(rows, hidden)
    values = torch.empty((rows, hidden), device=x.device, dtype=kernel.fp8_dtype)
    scales = kernel.create_per_token_group_quant_fp8_output_scale(x_shape=(rows, hidden),
                                                                  device=x.device,
                                                                  group_size=128,
                                                                  column_major_scales=scale_ue8m0,
                                                                  scale_tma_aligned=scale_ue8m0,
                                                                  scale_ue8m0=scale_ue8m0)
    kernel._run_per_token_group_quant_8bit_kernel(source,
                                                  values,
                                                  scales,
                                                  128,
                                                  1e-10,
                                                  kernel.fp8_min,
                                                  kernel.fp8_max,
                                                  column_major_scales=scale_ue8m0,
                                                  scale_ue8m0=scale_ue8m0,
                                                  fuse_silu_and_mul=False,
                                                  masked_m=None,
                                                  enable_v2=None)
    _require_gemm_scale_layout(scales, rows, hidden, scale_ue8m0)
    return values.view_as(x), scales


def _require_gemm_scale_layout(scales, rows, hidden, scale_ue8m0):
    """Fail loudly if the installed quantiser does not fit the MATE GEMM.

    ``m_grouped_fp8_gemm_nt_masked(..., recipe=(1, 128, 128))`` consumes a
    float32 ``(rows, hidden // 128)`` scale.  With UE8M0 enabled the installed
    quantiser instead returns power-of-two scales in a column-major/TMA layout,
    which that GEMM does not accept.  Silently feeding it would quantise
    differently from the reference in a *second* way and make the A/B
    uninterpretable, so this refuses instead.
    """
    expected = (int(rows), int(hidden) // 128)
    # UE8M0 is refused on the flag, not on the returned dtype: an exponent-encoded
    # scale can still arrive as float32 (values 2**k), and the grouped GEMM would
    # then scale every block wrong without any visible shape mismatch.
    if (scale_ue8m0 or tuple(scales.shape) != expected or scales.dtype != torch.float32):
        _raise_scale_mismatch(scales, expected, scale_ue8m0)


def _raise_scale_mismatch(scales, expected, scale_ue8m0):
    raise ValueError("canonical FP8 quantiser does not match the MATE grouped-GEMM scale "
                     f"layout: got {tuple(scales.shape)} {scales.dtype}, need {expected} "
                     f"float32 (DEEPGEMM_SCALE_UE8M0={scale_ue8m0}); keep UE8M0 disabled "
                     "or extend the grouped GEMM before enabling "
                     "PROBEEP_NORMAL_FP8_CANONICAL")


def _dequantise(packed, scale, rows, hidden):
    """Undo a block-128 quantisation, or return None if the layout is not one."""
    flat = scale.reshape(rows, -1) if scale.numel() == rows * (hidden // 128) else None
    if flat is None:
        return None
    return (packed.reshape(rows, hidden).float() * flat.repeat_interleave(128, dim=1))


def _quantile(values, fraction):
    if not values.numel():
        return None
    ordered = values.flatten().sort().values
    return float(ordered[min(ordered.numel() - 1, int(fraction * ordered.numel()))])


def _dump_quantization(x):
    """Record how far the two quantisers are apart, once per process.

    This is the G4 evidence for "is the divergence introduced by FP8": the same
    input through both quantisers, compared after dequantisation, with scale
    dtypes and the fraction of identical packed bytes alongside.
    """
    global _DUMPED
    if _DUMPED or x.numel() == 0:
        return
    _DUMPED = True
    import json as _json

    try:
        ours, our_scale = _hand_rolled_rows_to_fp8(x)
        theirs, their_scale = _cast_rows_to_fp8_canonical(x)
        rows, hidden = int(x.numel() // x.size(-1)), int(x.size(-1))
        record = {
            "rows": rows,
            "hidden": hidden,
            "our_scale_dtype": str(our_scale.dtype),
            "canonical_scale_dtype": str(their_scale.dtype),
            "our_scale_max": (float(our_scale.max()) if our_scale.numel() else None),
            "canonical_scale_max": (float(their_scale.max()) if their_scale.numel() else None),
            "packed_equal_fraction": float((ours.view(torch.uint8) == theirs.view(torch.uint8)).float().mean()),
        }
        # An uninitialised canonical buffer must not be reported as a quantiser
        # gap.  The first dump read canonical_scale_max = 1.0 with every packed
        # byte different and a dequantised relative error of 7.4e6 - which looks
        # like a catastrophic mismatch and is also exactly what a buffer whose
        # kernel never ran looks like.  Refuse to call that a measurement.
        degenerate = (theirs.numel() == 0 or their_scale.numel() == 0
                      or (float(their_scale.min()) == 1.0 and float(their_scale.max()) == 1.0))
        if degenerate:
            record.update(status="skipped",
                          reason=("canonical reference looks uninitialised "
                                  "(scales all 1.0); no gap is measurable here"))
            print("SGLANG_NORMAL_FP8_QUANT_DUMP " + _json.dumps(record), flush=True)
            return
        # How far the two block scales are apart is the quantity that matters: a
        # power-of-two (UE8M0) scale can move a block by up to 2x before any
        # rounding, which is larger than anything FP8 rounding contributes.
        try:
            ratio = (our_scale.float().flatten() / their_scale.float().flatten().clamp_min(1e-30))
            record["scale_ratio_p50"] = _quantile(ratio, 0.5)
            record["scale_ratio_min"] = float(ratio.min())
            record["scale_ratio_max"] = float(ratio.max())
        except Exception:
            pass
        left = _dequantise(ours, our_scale, rows, hidden)
        right = _dequantise(theirs, their_scale, rows, hidden)
        if left is not None and right is not None:
            delta = (left - right).abs()
            relative = delta / right.abs().clamp_min(1e-6)
            record.update({
                "dequant_abs_p50": _quantile(delta, 0.5),
                "dequant_abs_p99": _quantile(delta, 0.99),
                "dequant_abs_max": _quantile(delta, 1.0),
                "dequant_rel_p99": _quantile(relative, 0.99),
            })
        record["status"] = "measured"
        print("SGLANG_NORMAL_FP8_QUANT_DUMP " + _json.dumps(record), flush=True)
    except Exception as error:  # a diagnostic must never break prefill
        print("SGLANG_NORMAL_FP8_QUANT_DUMP_ERROR " + repr(error), flush=True)


def _cast_rows_to_fp8(x: torch.Tensor):
    if DUMP_QUANTIZATION:
        _dump_quantization(x)
    if CANONICAL:
        return _cast_rows_to_fp8_canonical(x)
    return _hand_rolled_rows_to_fp8(x)


def quantize_expert_weights(weights, out=None):
    """Quantize BF16 expert matrices into MATE's FP8 block layout."""
    result = []
    for weight, target in zip(weights, out or (None, None, None)):
        groups, output_dim, input_dim = weight.shape
        if output_dim % 128 or input_dim % 128:
            raise ValueError("FP8 expert weights require N/K divisible by 128")
        if target is None:
            target = (
                torch.empty_like(weight, dtype=torch.float8_e4m3fn),
                torch.empty(
                    (groups, output_dim // 128, input_dim // 128),
                    dtype=torch.float32,
                    device=weight.device,
                ),
            )
        # Quantize one expert at a time.  A whole-layer FP32 view and amax
        # temporary can exceed 1 GiB on the 32-slot MUSA bank during model
        # initialization, even though the steady-state FP8 bank fits.
        for expert in range(groups):
            source = weight[expert].float().view(output_dim // 128, 128, input_dim // 128, 128)
            amax = source.abs().amax(dim=(1, 3)).clamp_min(1e-4)
            scale = amax / 448.0
            packed = (source / scale[:, None, :, None]).to(torch.float8_e4m3fn)
            target[0][expert].copy_(packed.view_as(target[0][expert]))
            target[1][expert].copy_(scale)
        result.append(target)
    return tuple(result)


def allocate_fp8_transfer_storage(weights):
    """Allocate normal MATE storage plus per-expert contiguous transfer banks.

    The communication path can send one packed-byte row and one scale row per
    expert.  MATE keeps contiguous typed tensors, while the transfer banks
    are populated once and unpacked only for newly received replica slots.
    """
    if not weights:
        raise ValueError("at least one expert weight tensor is required")
    slots = weights[0].shape[0]
    packed_elems = sum(int(weight[0].numel()) for weight in weights)
    scale_shapes = tuple((weight.shape[1] // 128, weight.shape[2] // 128) for weight in weights)
    scale_elems = sum(int(shape[0] * shape[1]) for shape in scale_shapes)
    packed_bank = torch.empty((slots, packed_elems), dtype=torch.uint8, device=weights[0].device)
    scale_bank = torch.empty((slots, scale_elems), dtype=torch.float32, device=weights[0].device)
    fp8_storage = []
    for weight, scale_shape in zip(weights, scale_shapes):
        packed_count = int(weight[0].numel())
        scale_count = int(scale_shape[0] * scale_shape[1])
        del packed_count, scale_count
        fp8_storage.append((
            torch.empty_like(weight, dtype=torch.float8_e4m3fn),
            torch.empty(
                (slots, ) + scale_shape,
                dtype=torch.float32,
                device=weight.device,
            ),
        ))
    return tuple(fp8_storage), (packed_bank, scale_bank)


def copy_fp8_transfer_slots(fp8_weights, transfer_storage, slots, *, to_bank, include_packed=True):
    """Pack or unpack selected expert slots around a fused P2P transfer."""
    packed_bank, scale_bank = transfer_storage
    slots = tuple(sorted(set(int(slot) for slot in slots)))
    if not slots:
        return
    packed_offset = 0
    scale_offset = 0
    for packed, scales in fp8_weights:
        packed_count = int(packed[0].numel())
        scale_count = int(scales[0].numel())
        packed_view = packed_bank[:, packed_offset:packed_offset + packed_count]
        scale_view = scale_bank[:, scale_offset:scale_offset + scale_count]
        for slot in slots:
            if to_bank:
                if include_packed:
                    packed_view[slot].copy_(packed[slot].view(torch.uint8).reshape(-1))
                scale_view[slot].copy_(scales[slot].reshape(-1))
            else:
                if include_packed:
                    packed[slot].copy_(packed_view[slot].view(torch.float8_e4m3fn).view_as(packed[slot]))
                scales[slot].copy_(scale_view[slot].view_as(scales[slot]))
        packed_offset += packed_count
        scale_offset += scale_count


def quantize_expert_weight_slots(weights, out, slots):
    """Refresh only replica slots changed by the latest weight transfers."""
    slots = tuple(sorted(set(int(slot) for slot in slots)))
    if not slots:
        return out
    for weight, target in zip(weights, out):
        groups, output_dim, input_dim = weight.shape
        if output_dim % 128 or input_dim % 128:
            raise ValueError("FP8 expert weights require N/K divisible by 128")
        selected = weight[list(slots)]
        view = selected.float().view(len(slots), output_dim // 128, 128, input_dim // 128, 128)
        amax = view.abs().amax(dim=(2, 4)).clamp_min(1e-4)
        scale = amax / 448.0
        packed = (view / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
        packed = packed.view_as(selected)
        for index, slot in enumerate(slots):
            target[0][slot].copy_(packed[index])
            target[1][slot].copy_(scale[index])
    return out


def packed_fp8_weight_transfer_ops(transfers, rank, home_experts, metadata, home_weights, replica_weights):
    """Send one contiguous byte payload per expert, retaining receive staging."""
    operations, received = [], []
    copied = 0
    for destination, slot, expert in transfers:
        owner, home_slot = divmod(expert, home_experts)
        replica_slot = slot - home_experts
        if not 0 <= replica_slot < replica_weights[0][0].shape[0]:
            raise ValueError("replica transfer slot is outside the split bank")
        if rank not in (owner, destination):
            continue
        source = [t[home_slot] for pair in home_weights for t in pair]
        target = [t[replica_slot] for pair in replica_weights for t in pair]
        if owner == destination:
            for dst, src in zip(target, source):
                dst.copy_(src)
        elif rank == owner:
            payload = torch.cat([t.contiguous().view(torch.uint8).reshape(-1) for t in source])
            operations.append(dist.P2POp(dist.isend, payload, destination, metadata))
        else:
            size = sum(t.numel() * t.element_size() for t in target)
            payload = torch.empty(size, dtype=torch.uint8, device=target[0].device)
            operations.append(dist.P2POp(dist.irecv, payload, owner, metadata))
            received.append((payload, target))
            copied += size
    return operations, copied, received


def unpack_fp8_weight_transfers(received):
    for payload, tensors in received:
        offset = 0
        for tensor in tensors:
            size = tensor.numel() * tensor.element_size()
            tensor.copy_(payload[offset:offset + size].view(tensor.dtype).view_as(tensor))
            offset += size


def fp8_weight_transfer_ops(fp8_weights,
                            transfers,
                            rank,
                            home_experts,
                            metadata,
                            transfer_storage=None,
                            *,
                            home_weights=None,
                            replica_weights=None,
                            process_group=None,
                            home_weights_by_transfer=None):
    """Build P2P ops for already-quantized FP8 replica rows.

    MATE consumes the packed FP8 weights and block scales directly. Sending
    these rows avoids a BF16 transfer followed by destination-side requantize.
    The packed row is viewed as uint8 because MCCL/MUSA P2P does not require
    a float8 transport implementation.
    """
    if home_weights is not None or replica_weights is not None:
        if home_weights is None or replica_weights is None:
            raise ValueError("split FP8 transfer requires both weight banks")
        process_group = process_group or metadata
        if len(home_weights) != len(replica_weights):
            raise ValueError("FP8 transfer bank part count differs")
        if home_weights_by_transfer is not None:
            if len(home_weights_by_transfer) != len(transfers):
                raise ValueError("FP8 staged transfer count differs")
            if any(parts is not None and len(parts) != len(replica_weights) for parts in home_weights_by_transfer):
                raise ValueError("FP8 staged bank part count differs")
        operations = []
        copied = 0
        for transfer_index, (destination, slot, expert) in enumerate(transfers):
            transfer_home_weights = (home_weights_by_transfer[transfer_index] if home_weights_by_transfer is not None else home_weights)
            replica_slot = int(slot) - int(home_experts)
            if replica_slot < 0 or replica_slot >= int(replica_weights[0][0].shape[0]):
                raise ValueError("replica transfer slot is outside the split bank")
            owner, home_slot = divmod(expert, home_experts)
            if rank == owner == destination:
                for (home_packed, home_scales), (replica_packed, replica_scales) in zip(transfer_home_weights, replica_weights):
                    replica_packed[replica_slot].copy_(home_packed[home_slot])
                    replica_scales[replica_slot].copy_(home_scales[home_slot])
            elif rank == owner:
                for home_packed, home_scales in transfer_home_weights:
                    operations.extend((
                        dist.P2POp(dist.isend, home_packed[home_slot].view(torch.uint8), destination, process_group),
                        dist.P2POp(dist.isend, home_scales[home_slot], destination, process_group),
                    ))
            elif rank == destination:
                for replica_packed, replica_scales in replica_weights:
                    operations.extend((
                        dist.P2POp(dist.irecv, replica_packed[replica_slot].view(torch.uint8), owner, process_group),
                        dist.P2POp(dist.irecv, replica_scales[replica_slot], owner, process_group),
                    ))
                copied += sum(
                    int(packed[replica_slot].numel()) * packed[replica_slot].element_size() +
                    int(scales[replica_slot].numel()) * scales[replica_slot].element_size() for packed, scales in replica_weights)
        return operations, copied

    operations = []
    copied = 0
    if transfer_storage is not None:
        _, scale_bank = transfer_storage
        for destination, slot, expert in transfers:
            owner, home_slot = divmod(expert, home_experts)
            if rank == owner == destination:
                for packed, _ in fp8_weights:
                    packed[slot].copy_(packed[home_slot])
                scale_bank[slot].copy_(scale_bank[home_slot])
            else:
                for packed, _ in fp8_weights:
                    if rank == owner:
                        operations.append(dist.P2POp(dist.isend, packed[home_slot].view(torch.uint8), destination, metadata))
                    elif rank == destination:
                        operations.append(dist.P2POp(dist.irecv, packed[slot].view(torch.uint8), owner, metadata))
                if rank == owner:
                    operations.append(dist.P2POp(dist.isend, scale_bank[home_slot], destination, metadata))
                elif rank == destination:
                    operations.append(dist.P2POp(dist.irecv, scale_bank[slot], owner, metadata))
            if rank == destination:
                copied += (sum(int(packed[slot].numel()) * packed[slot].element_size()
                               for packed, _ in fp8_weights) + int(scale_bank[slot].numel()) * scale_bank.element_size())
        return operations, copied

    for destination, slot, expert in transfers:
        owner, home_slot = divmod(expert, home_experts)
        if rank == owner == destination:
            for packed, scales in fp8_weights:
                packed[slot].copy_(packed[home_slot])
                scales[slot].copy_(scales[home_slot])
        else:
            for packed, scales in fp8_weights:
                if rank == owner:
                    operations.append(dist.P2POp(dist.isend, packed[home_slot].view(torch.uint8), destination, metadata))
                    operations.append(dist.P2POp(dist.isend, scales[home_slot], destination, metadata))
                elif rank == destination:
                    operations.append(dist.P2POp(dist.irecv, packed[slot].view(torch.uint8), owner, metadata))
                    operations.append(dist.P2POp(dist.irecv, scales[slot], owner, metadata))
        if rank == destination:
            packed_bytes = sum(
                int(packed[slot].numel()) * packed[slot].element_size() + int(scales[slot].numel()) * scales[slot].element_size()
                for packed, scales in fp8_weights)
            copied += packed_bytes
    return operations, copied


def masked_fp8_ffn(values, scales, weights, counts, gate, up, down, expected_m, activation=None, packed_w13=None, packed_activation=None):
    """Run masked FP8 SwiGLU without materializing a BF16 input copy."""
    mdg = deep_gemm
    if packed_w13 is None:
        mdg.m_grouped_fp8_gemm_nt_masked(
            (values, scales),
            weights[0],
            gate,
            counts,
            expected_m,
            recipe=(1, 128, 128),
        )
        mdg.m_grouped_fp8_gemm_nt_masked(
            (values, scales),
            weights[1],
            up,
            counts,
            expected_m,
            recipe=(1, 128, 128),
        )
        if activation is None:
            torch.nn.functional.silu(gate, inplace=True)
            gate.mul_(up)
        else:
            activation(gate, up, counts)
    else:
        gate_up = torch.empty(
            (*gate.shape[:-1], gate.shape[-1] * 2),
            dtype=gate.dtype,
            device=gate.device,
        )
        mdg.m_grouped_fp8_gemm_nt_masked(
            (values, scales),
            packed_w13,
            gate_up,
            counts,
            expected_m,
            recipe=(1, 128, 128),
        )
        if packed_activation is None:
            torch.nn.functional.silu(gate_up[..., :gate.shape[-1]], inplace=True)
            gate.copy_(gate_up[..., :gate.shape[-1]])
            gate.mul_(gate_up[..., gate.shape[-1]:])
        else:
            packed_activation(gate_up, gate, counts)
    gate_fp8, gate_scales = _cast_rows_to_fp8(gate)
    mdg.m_grouped_fp8_gemm_nt_masked(
        (gate_fp8, gate_scales),
        weights[2],
        down,
        counts,
        expected_m,
        recipe=(1, 128, 128),
    )
    return down


def masked_ffn(
    values,
    weights,
    counts,
    gate,
    up,
    down,
    expected_m,
    activation=None,
    packed_w13=None,
    packed_activation=None,
):
    if packed_w13 is None:
        deep_gemm.m_grouped_bf16_gemm_nt_masked(values, weights[0], gate, counts, expected_m)
        deep_gemm.m_grouped_bf16_gemm_nt_masked(values, weights[1], up, counts, expected_m)
        if activation is None:
            gate.copy_(torch.nn.functional.silu(gate.float()).bfloat16())
            gate.mul_(up)
        else:
            activation(gate, up, counts)
    else:
        # ProbeEP's owner/static path can keep W13 in one packed matrix. This
        # lets MATE produce gate_up once and feeds the official packed masked
        # activation without a gate/up concatenation or remap.
        gate_up = torch.empty(
            (*gate.shape[:-1], gate.shape[-1] * 2),
            dtype=gate.dtype,
            device=gate.device,
        )
        deep_gemm.m_grouped_bf16_gemm_nt_masked(values, packed_w13, gate_up, counts, expected_m)
        if packed_activation is None:
            gate.copy_(torch.nn.functional.silu(gate_up[..., :gate.shape[-1]].float()).bfloat16())
            gate.mul_(gate_up[..., gate.shape[-1]:])
        else:
            packed_activation(gate_up, gate, counts)
    deep_gemm.m_grouped_bf16_gemm_nt_masked(gate, weights[2], down, counts, expected_m)
    return down


def dequantize_dispatch(packed, counts=None, operator=None):
    if operator is not None:
        values = torch.empty_like(packed[0], dtype=torch.bfloat16)
        operator(packed[0], packed[1], counts, values)
        return values
    return (packed[0].float().unflatten(-1, (-1, 128)) * packed[1].float().unsqueeze(-1)).flatten(-2).bfloat16()


def normal_fp8_roundtrip(buffer,
                         x,
                         routed,
                         gates,
                         weights,
                         *,
                         world_size,
                         slots,
                         activation=None,
                         home_weights=None,
                         replica_weights=None,
                         home_slots=None,
                         packed_home_w13=None):
    """Run the FP8 MATE path on DeepEP's normal data plane.

    ``routed`` is ProbeEP's virtual-expert namespace: each rank owns
    ``slots`` entries, including any admitted replicas.  Keeping this mapping
    in the normal layout lets every rank execute the same collective sequence
    without falling back to the low-latency buffer.
    """
    experts = slots * world_size
    packed_x, scales_x = _cast_rows_to_fp8(x)
    per_rank, per_rdma, per_expert, in_rank, ready = buffer.get_dispatch_layout(routed, experts, async_finish=True)
    received, recv_indices, recv_gates, _, handle, ready = buffer.dispatch(
        (packed_x, scales_x),
        topk_idx=routed,
        topk_weights=gates,
        num_tokens_per_rank=per_rank,
        num_tokens_per_rdma_rank=per_rdma,
        num_tokens_per_expert=per_expert,
        is_token_in_rank=in_rank,
        previous_event=ready,
        async_finish=True,
        allocate_on_comm_stream=True,
        expert_alignment=1,
        config=buffer.get_dispatch_config(world_size),
    )
    ready.current_stream_wait()
    recv_x, recv_scales = received
    if recv_indices is None or recv_gates is None:
        raise RuntimeError("normal FP8 dispatch did not return route metadata")
    # Normal DeepEP returns one activation row per source token, while an
    # activation can carry multiple local expert routes.  The MATE grouped
    # kernel instead consumes one row per route, grouped by local expert.
    route_rows = torch.nonzero(recv_indices >= 0, as_tuple=False)
    route_src = route_rows[:, 0].to(torch.int64)
    route_k = route_rows[:, 1].to(torch.int64)
    local_slot = recv_indices[route_src, route_k].to(torch.int64)
    if local_slot.numel() and (int(local_slot.min().item()) < 0 or int(local_slot.max().item()) >= slots):
        raise RuntimeError(f"normal FP8 dispatch returned invalid local expert slots: "
                           f"min={int(local_slot.min().item())} "
                           f"max={int(local_slot.max().item())} slots={slots}")
    order = torch.argsort(local_slot, stable=True)
    sorted_slots = local_slot.index_select(0, order)
    count_tensor = torch.bincount(sorted_slots, minlength=slots).to(torch.int32)
    count_list = [int(value) for value in count_tensor.tolist()]
    max_count = max(count_list, default=0)
    counts_for_ffn = count_tensor.to(device=recv_x.device)
    max_count = max(1, max_count)
    device = recv_x.device
    # The split-bank path deliberately keeps the checkpoint FP8 home bank in
    # ``home_weights`` and leaves the legacy full-bank ``weights`` unset.
    shape_weights = home_weights if home_weights is not None else weights
    if shape_weights is None:
        raise ValueError("FP8 roundtrip has no weight bank")
    intermediate = shape_weights[0][0].shape[-2]
    hidden = shape_weights[0][0].shape[-1]
    sorted_src = route_src.index_select(0, order)
    sorted_k = route_k.index_select(0, order)
    row_index = sorted_src.view(-1, 1)
    route_x = recv_x.gather(0, row_index.expand(-1, recv_x.shape[1]))
    route_scales = recv_scales.gather(0, row_index.expand(-1, recv_scales.shape[1]))
    grouped_x = torch.empty((slots, max_count, hidden), dtype=recv_x.dtype, device=device)
    grouped_scales = torch.empty((slots, max_count, recv_scales.shape[-1]), dtype=recv_scales.dtype, device=device)
    offset = 0
    for expert, count in enumerate(count_list):
        if count:
            grouped_x[expert, :count].copy_(route_x[offset:offset + count])
            grouped_scales[expert, :count].copy_(route_scales[offset:offset + count])
            offset += count
    if home_weights is None:
        gate = torch.empty((slots, max_count, intermediate), dtype=torch.bfloat16, device=device)
        up = torch.empty_like(gate)
        down = torch.empty((slots, max_count, hidden), dtype=torch.bfloat16, device=device)
        reduced = masked_fp8_ffn(
            grouped_x,
            grouped_scales,
            weights,
            counts_for_ffn,
            gate,
            up,
            down,
            max_count,
            activation=activation,
        )
    else:
        if replica_weights is None or home_slots is None:
            raise ValueError("split FP8 roundtrip requires both weight banks")
        if home_slots <= 0 or home_slots > slots:
            raise ValueError("invalid home slot count for split FP8 roundtrip")
        reduced = torch.empty((slots, max_count, hidden), dtype=torch.bfloat16, device=device)
        for begin, bank_weights in (
            (0, home_weights),
            (home_slots, replica_weights),
        ):
            bank_slots = int(bank_weights[0][0].shape[0]) if bank_weights else 0
            if bank_slots <= 0:
                continue
            end = begin + bank_slots
            if end > slots:
                raise ValueError("split FP8 bank exceeds route slot capacity")
            bank_gate = torch.empty((bank_slots, max_count, intermediate), dtype=torch.bfloat16, device=device)
            bank_up = torch.empty_like(bank_gate)
            bank_down = torch.empty((bank_slots, max_count, hidden), dtype=torch.bfloat16, device=device)
            reduced[begin:end].copy_(
                masked_fp8_ffn(
                    grouped_x[begin:end],
                    grouped_scales[begin:end],
                    bank_weights,
                    counts_for_ffn[begin:end],
                    bank_gate,
                    bank_up,
                    bank_down,
                    max_count,
                    activation=activation,
                    packed_w13=packed_home_w13 if begin == 0 else None,
                ))
    route_output_sorted = torch.empty_like(route_x, dtype=torch.bfloat16)
    offset = 0
    for expert, count in enumerate(count_list):
        if count:
            route_output_sorted[offset:offset + count].copy_(reduced[expert, :count])
            offset += count
    route_weights = recv_gates[sorted_src, sorted_k].float()
    reduced_tokens = torch.zeros_like(recv_x, dtype=torch.float32)
    reduced_tokens.index_add_(0, sorted_src, route_output_sorted.float() * route_weights.unsqueeze(-1))
    combine_input = reduced_tokens.bfloat16()
    combined, _, ready = buffer.combine(
        combine_input,
        handle,
        # The eager MATE work is ordered after this event on the current
        # stream; normal internode combine still requires a non-null event
        # handle even when the current stream already waited on it.
        previous_event=ready,
        async_finish=True,
        allocate_on_comm_stream=True,
        config=buffer.get_combine_config(world_size),
    )
    ready.current_stream_wait()
    return combined


def prepare_masked_roundtrip(buffer, x, routed, capacity, experts, *, fp8=False, async_finish=None, dequantize_operator=None):
    if async_finish is None:
        async_finish = os.environ.get("PROBEEP_LL_ASYNC", "0") == "1"
    packed, counts, handle, dispatch_event, _ = buffer.low_latency_dispatch(x,
                                                                            routed,
                                                                            capacity,
                                                                            experts,
                                                                            use_fp8=True,
                                                                            round_scale=True,
                                                                            async_finish=async_finish,
                                                                            return_recv_hook=False)
    if async_finish:
        dispatch_event.current_stream_wait()
    values = None if fp8 else dequantize_dispatch(packed, counts, dequantize_operator)
    return packed, counts, handle, values


def finish_masked_roundtrip(buffer,
                            prepared,
                            routed,
                            gates,
                            weights,
                            gate,
                            up,
                            down,
                            expected_m,
                            *,
                            activation=None,
                            fp8_weights=None,
                            async_finish=None,
                            packed_w13=None,
                            packed_activation=None,
                            packed_fp8_w13=None):
    packed, counts, handle, values = prepared
    if async_finish is None:
        async_finish = os.environ.get("PROBEEP_LL_ASYNC", "0") == "1"
    if fp8_weights is not None:
        expert_output = masked_fp8_ffn(
            packed[0],
            packed[1],
            fp8_weights,
            counts,
            gate,
            up,
            down,
            expected_m,
            activation=activation,
            packed_w13=packed_fp8_w13,
            packed_activation=packed_activation,
        )
    else:
        expert_output = masked_ffn(
            values,
            weights,
            counts,
            gate,
            up,
            down,
            expected_m,
            activation,
            packed_w13=packed_w13,
            packed_activation=packed_activation,
        )
    combined, combine_event, _ = buffer.low_latency_combine(expert_output,
                                                            routed,
                                                            gates,
                                                            handle,
                                                            async_finish=async_finish,
                                                            return_recv_hook=False)
    if async_finish:
        combine_event.current_stream_wait()
    return combined


def masked_roundtrip(buffer,
                     x,
                     routed,
                     gates,
                     weights,
                     gate,
                     up,
                     down,
                     capacity,
                     world_size=4,
                     activation=None,
                     fp8_weights=None,
                     async_finish=None,
                     packed_w13=None,
                     packed_activation=None,
                     packed_fp8_w13=None,
                     dequantize_operator=None):
    experts = weights[0].size(0) * world_size
    prepared = prepare_masked_roundtrip(buffer,
                                        x,
                                        routed,
                                        capacity,
                                        experts,
                                        fp8=fp8_weights is not None,
                                        async_finish=async_finish,
                                        dequantize_operator=dequantize_operator)
    expected_m = (world_size * x.size(0) * routed.size(1) + experts - 1) // experts
    return finish_masked_roundtrip(buffer,
                                   prepared,
                                   routed,
                                   gates,
                                   weights,
                                   gate,
                                   up,
                                   down,
                                   expected_m,
                                   activation=activation,
                                   fp8_weights=fp8_weights,
                                   async_finish=async_finish,
                                   packed_w13=packed_w13,
                                   packed_activation=packed_activation,
                                   packed_fp8_w13=packed_fp8_w13)
