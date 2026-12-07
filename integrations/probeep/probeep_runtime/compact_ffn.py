"""Compact normal-dispatch FFN shared by stage and full-model runners."""
import numpy as np
import torch
from mate import deep_gemm as mdg


class CompactFFN:

    def __init__(self,
                 counts,
                 recv_rows,
                 weights,
                 stream,
                 reduce_padded=None,
                 pack_input=None,
                 cache_route_metadata=False,
                 direct_input=False,
                 reuse_warmup_output=False,
                 prepared_capture=False,
                 split_graph=False,
                 *,
                 hidden=7168,
                 intermediate=2048):
        if direct_input and pack_input is None:
            raise ValueError("direct input requires the fused input packer")
        if split_graph and not direct_input:
            raise ValueError("split graph requires direct input")
        self.split_graph = split_graph
        self.direct_input = direct_input
        self.reuse_warmup_output = reuse_warmup_output
        self.prepared_capture = prepared_capture
        if hidden <= 0 or intermediate <= 0:
            raise ValueError("FFN dimensions must be positive")
        self.hidden = hidden
        self.counts = tuple(counts)
        self.recv_rows = recv_rows
        device = weights[0].device
        self.padded = [(count + 127) // 128 * 128 for count in counts]
        rows = sum(self.padded)
        self.input = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        self.m_indices = torch.repeat_interleave(torch.arange(len(counts), dtype=torch.int32, device=device),
                                                 torch.tensor(self.padded, device=device))
        self.gate = torch.empty((rows, intermediate), dtype=torch.bfloat16, device=device)
        self.up = torch.empty_like(self.gate)
        self.down = torch.empty_like(self.input)
        self.reduce_padded = reduce_padded
        self.pack_input = pack_input
        self.cache_route_metadata = cache_route_metadata
        self.weights = weights
        self.stream = stream
        self.graph = None
        self.allocate_routes()

    def allocate_routes(self):
        device = self.input.device
        recv_rows, counts = self.recv_rows, self.counts
        self.positions = torch.empty(sum(counts), dtype=torch.int64, device=device)
        self.sources = torch.empty_like(self.positions)
        self.scales = torch.empty(sum(counts), dtype=torch.float32, device=device)
        self.received = None if self.direct_input else torch.empty((recv_rows, self.hidden), dtype=torch.bfloat16, device=device)
        cache_route_metadata, reduce_padded = self.cache_route_metadata, self.reduce_padded
        if cache_route_metadata:
            self.starts = torch.tensor([0] + list(np.cumsum(self.counts)[:-1]), device=device)
            self.padded_starts = torch.tensor([0] + list(np.cumsum(self.padded)[:-1]), device=device)
        if cache_route_metadata or reduce_padded is not None:
            self.route_ids = torch.arange(sum(counts), device=device)
        self.acc = torch.empty((recv_rows, self.hidden), dtype=torch.float32, device=device) if reduce_padded is None else None
        if reduce_padded is not None:
            self.reduce_order = torch.empty_like(self.positions)
            self.reduce_offsets = torch.zeros(recv_rows + 1, dtype=torch.int32, device=device)
        self.output = torch.empty((recv_rows, self.hidden), dtype=torch.bfloat16, device=device)

    def try_update_counts(self, counts, recv_rows):
        counts = tuple(counts)
        if self.split_graph:
            if (recv_rows < 0 or len(counts) != len(self.counts) or any(count < 0 for count in counts)
                    or [(count + 127) // 128 * 128 for count in counts] != self.padded):
                return False
            if counts == self.counts and recv_rows == self.recv_rows:
                return True
            resize = recv_rows != self.recv_rows or sum(counts) != sum(self.counts)
            self.counts, self.recv_rows = counts, recv_rows
            if resize:
                self.allocate_routes()
            elif self.cache_route_metadata:
                self.starts.copy_(torch.tensor([0] + list(np.cumsum(counts)[:-1]), device=self.starts.device))
            return True
        if recv_rows != self.recv_rows or len(counts) != len(self.counts):
            return False
        if counts == self.counts:
            return True
        # Captured pointers, lengths and GEMM expert-row boundaries must all match.
        if (sum(counts) != sum(self.counts) or any(count < 0 for count in counts)
                or [(count + 127) // 128 * 128 for count in counts] != self.padded):
            return False
        if self.cache_route_metadata:
            self.starts.copy_(torch.tensor([0] + list(np.cumsum(counts)[:-1]), device=self.starts.device))
        self.counts = counts
        return True

    def gemms(self):
        mdg.m_grouped_bf16_gemm_nt_contiguous(self.input, self.weights[0], self.gate, self.m_indices, alignment_m=128)
        mdg.m_grouped_bf16_gemm_nt_contiguous(self.input, self.weights[1], self.up, self.m_indices, alignment_m=128)
        torch.nn.functional.silu(self.gate, inplace=True)
        self.gate.mul_(self.up)
        mdg.m_grouped_bf16_gemm_nt_contiguous(self.gate, self.weights[2], self.down, self.m_indices, alignment_m=128)

    def compute(self):
        if not self.direct_input:
            self.pack()
        self.gemms()
        self.reduce()

    def stage_input(self, received):
        if self.direct_input:
            self.pack_input(received, self.sources, self.positions, self.input)
            received.record_stream(torch.musa.current_stream())
        else:
            self.received.copy_(received)

    def pack(self):
        if self.pack_input is None:
            self.input.index_copy_(0, self.positions, self.received.index_select(0, self.sources))
        else:
            self.pack_input(self.received, self.sources, self.positions, self.input)

    def reduce(self):
        if self.reduce_padded is not None:
            self.reduce_padded(self.down, self.scales, self.positions, self.reduce_order, self.reduce_offsets, self.output)
        else:
            values = self.down.index_select(0, self.positions).float() * self.scales[:, None]
            self.acc.zero_()
            self.acc.index_add_(0, self.sources, values)
            self.output.copy_(self.acc)

    def prepare_routes(self, indices, gates):
        valid = indices >= 0
        routes = torch.nonzero(valid)
        slots = indices[routes[:, 0], routes[:, 1]]
        order = slots.argsort(stable=True)
        sources, choices = routes[order, 0], routes[order, 1]
        slots = slots[order]
        if self.cache_route_metadata:
            starts, padded_starts, route_ids = self.starts, self.padded_starts, self.route_ids
        else:
            starts = torch.tensor([0] + list(np.cumsum(self.counts)[:-1]), device=indices.device)
            padded_starts = torch.tensor([0] + list(np.cumsum(self.padded)[:-1]), device=indices.device)
            route_ids = torch.arange(sum(self.counts), device=indices.device)
        self.positions.copy_(padded_starts[slots] + route_ids - starts[slots])
        self.sources.copy_(sources)
        self.scales.copy_(gates[sources, choices])
        if self.reduce_padded is not None:
            # Invert the existing expert sort to recover token-major CSR order.
            self.reduce_order.scatter_(0, order, self.route_ids)
            self.reduce_offsets[1:].copy_(valid.sum(1, dtype=torch.int32).cumsum(0, dtype=torch.int32))

    def __call__(self, received, indices, gates):
        self.prepare_routes(indices, gates)
        self.stage_input(received)
        if self.graph is None:
            self.compute()
            torch.musa.synchronize()
            graph = torch.musa.MUSAGraph()
            capture_compute = self.gemms if self.split_graph else self.compute
            if self.prepared_capture:
                # Warmup already synchronized; preserve allocator cleanup without a full heap GC.
                torch.musa.empty_cache()
                with torch.musa.stream(self.stream):
                    graph.capture_begin(capture_error_mode="relaxed")
                    try:
                        capture_compute()
                    finally:
                        graph.capture_end()
            else:
                with torch.musa.graph(graph, stream=self.stream, capture_error_mode="relaxed"):
                    capture_compute()
            self.graph = graph
            if self.reuse_warmup_output:
                # Capture records work; the synchronized warmup already produced this batch.
                return self.output
        self.graph.replay()
        if self.split_graph:
            self.reduce()
        return self.output
