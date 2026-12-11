"""Opt-in caller-owned input storage for serialized normal-prefill dispatch."""

import torch


class NormalInputWorkspace:
    """Reuse the installed quantizer's output layout on one caller stream.

    The caller must enqueue the preceding dispatch completion wait before
    quantizing another input. Decode graphs and concurrent dispatches must not
    use this workspace. Capacity grows with the largest prefill seen so far.
    """

    def __init__(self, quantization, *, scale_ue8m0):
        self.quantization = quantization
        self.scale_ue8m0 = scale_ue8m0
        self.values = self.scales = None
        self.allocations = 0
        self.calls = 0

    def quantize(self, source):
        if (source.ndim != 2 or source.shape[1] % 128 or not source.is_contiguous() or source.dtype not in (torch.float16, torch.bfloat16)):
            raise ValueError("normal workspace requires contiguous FP16/BF16 rows grouped by 128")
        q = self.quantization
        rows, hidden = source.shape
        if self.values is not None and (self.values.device != source.device or self.values.shape[1] != hidden):
            raise ValueError("normal workspace device and hidden size cannot change")
        if self.values is None or rows > self.values.shape[0]:
            self.values = torch.empty((rows, hidden), device=source.device, dtype=q.fp8_dtype)
            self.scales = q.create_per_token_group_quant_fp8_output_scale(x_shape=(rows, hidden),
                                                                          device=source.device,
                                                                          group_size=128,
                                                                          column_major_scales=self.scale_ue8m0,
                                                                          scale_tma_aligned=self.scale_ue8m0,
                                                                          scale_ue8m0=self.scale_ue8m0)
            self.allocations += 1
        values, scales = self.values[:rows], self.scales[:rows]
        if rows:
            q._run_per_token_group_quant_8bit_kernel(source,
                                                     values,
                                                     scales,
                                                     128,
                                                     1e-10,
                                                     q.fp8_min,
                                                     q.fp8_max,
                                                     column_major_scales=self.scale_ue8m0,
                                                     scale_ue8m0=self.scale_ue8m0,
                                                     fuse_silu_and_mul=False,
                                                     masked_m=None,
                                                     enable_v2=None)
        self.calls += 1
        return values, scales


class DispatchEventRetainer:
    """Retain only the latest normal dispatch event frame, without new waits.

    This belongs to a private SGLang dispatcher, never the shared DeepEP buffer.
    Installed buffer methods, their tensor ownership, and combine are unchanged.
    """

    def __init__(self):
        self.buffer = None
        self.pending = None
        self.events = None

    def __getattr__(self, name):
        return getattr(self.buffer, name)

    def get_dispatch_layout(self, *args, **kwargs):
        result = self.buffer.get_dispatch_layout(*args, **kwargs)
        self.pending = (kwargs.get("previous_event"), result[-1])
        return result

    def dispatch(self, *args, **kwargs):
        if self.pending is None:
            raise RuntimeError("normal event retention requires a fresh layout before dispatch")
        result = self.buffer.dispatch(*args, **kwargs)
        self.events = (*self.pending, result[-1])
        self.pending = None
        return result

    def attach(self, dispatcher):
        get_buffer = dispatcher._get_buffer

        def current_buffer():
            self.buffer = get_buffer()
            return self

        dispatcher._get_buffer = current_buffer
