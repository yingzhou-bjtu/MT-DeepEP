#include <cuda_bf16.h>

#include "moonep_transport.cuh"
#if !defined(PROBEEP_MUSA_BUILD)
#include <cuda_fp8.h>
#endif

#include <cmath>
#include <cstddef>

namespace deep_ep::internode {

namespace {

template <typename Element>
__global__ void pack_indexed_rows_kernel(
    const Element* input, Element* output, const std::int64_t* sources, const std::int64_t* positions, int width) {
    const auto route = blockIdx.x;
    const auto* source = input + sources[route] * width;
    auto* destination = output + positions[route] * width;
    for (int column = threadIdx.x; column < width; column += blockDim.x)
        destination[column] = source[column];
}

__global__ void masked_dequant_bf16_kernel(const unsigned char* input,
                                           const float* scales,
                                           const int* counts,
                                           __nv_bfloat16* output,
                                           int capacity,
                                           int hidden,
                                           int64_t expert_stride,
                                           int64_t row_stride,
                                           int64_t column_stride) {
    const int expert = blockIdx.y;
    const int rows = min(counts[expert], capacity);
    // Empty slots never touch payloads; active experts use a bounded CTA grid.
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t offset = (static_cast<int64_t>(expert) * capacity + row) * hidden;
        for (int col = threadIdx.x * 4; col < hidden; col += blockDim.x * 4) {
            const unsigned int packed = *reinterpret_cast<const unsigned int*>(input + offset + col);
            const float scale = scales[expert * expert_stride + row * row_stride + (col / 128) * column_stride];
            float values[4];
#pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                const unsigned char bits = (packed >> (lane * 8)) & 0xffu;
#if defined(PROBEEP_MUSA_BUILD)
                values[lane] = probeep_fp8_e4m3_to_float(bits) * scale;
#else
                __nv_fp8_e4m3 value;
                value.__x = bits;
                values[lane] = static_cast<float>(value) * scale;
#endif
            }
            auto* pairs = reinterpret_cast<__nv_bfloat162*>(output + offset + col);
            pairs[0] = __floats2bfloat162_rn(values[0], values[1]);
            pairs[1] = __floats2bfloat162_rn(values[2], values[3]);
        }
    }
}

template <int ROWS_PER_BLOCK>
__global__ void masked_swiglu_bf16_kernel(__nv_bfloat16* gate, const __nv_bfloat16* up, const int* counts, int capacity, int hidden) {
    const int expert = static_cast<int>(blockIdx.z);
    const int row_base = static_cast<int>(blockIdx.y) * ROWS_PER_BLOCK;
    const int pair = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int column = pair * 2;
    if (expert >= gridDim.z || row_base >= capacity || column >= hidden)
        return;

    const int rows = min(counts[expert], capacity);
    for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
        const int row = row_base + r;
        if (row >= rows)
            continue;
        const std::size_t offset = (static_cast<std::size_t>(expert) * capacity + row) * hidden + column;
        const float gate0 = __bfloat162float(gate[offset]);
        const float up0 = __bfloat162float(up[offset]);
        gate[offset] = __float2bfloat16_rn((gate0 / (1.0f + expf(-gate0))) * up0);
        if (column + 1 < hidden) {
            const float gate1 = __bfloat162float(gate[offset + 1]);
            const float up1 = __bfloat162float(up[offset + 1]);
            gate[offset + 1] = __float2bfloat16_rn((gate1 / (1.0f + expf(-gate1))) * up1);
        }
    }
}

template <int ROWS_PER_BLOCK>
__global__ void masked_swiglu_bf16_packed_kernel(
    const __nv_bfloat16* gate_up, __nv_bfloat16* output, const int* counts, int capacity, int hidden) {
    const int expert = static_cast<int>(blockIdx.z);
    const int row_base = static_cast<int>(blockIdx.y) * ROWS_PER_BLOCK;
    const int pair = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int column = pair * 2;
    if (expert >= gridDim.z || row_base >= capacity || column >= hidden)
        return;

    const int rows = min(counts[expert], capacity);
    const int packed_hidden = hidden * 2;
    for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
        const int row = row_base + r;
        if (row >= rows)
            continue;
        const std::size_t packed_offset = (static_cast<std::size_t>(expert) * capacity + row) * packed_hidden + column;
        const std::size_t output_offset = (static_cast<std::size_t>(expert) * capacity + row) * hidden + column;
        const float gate0 = __bfloat162float(gate_up[packed_offset]);
        const float up0 = __bfloat162float(gate_up[packed_offset + hidden]);
        output[output_offset] = __float2bfloat16_rn((gate0 / (1.0f + expf(-gate0))) * up0);
        if (column + 1 < hidden) {
            const float gate1 = __bfloat162float(gate_up[packed_offset + 1]);
            const float up1 = __bfloat162float(gate_up[packed_offset + hidden + 1]);
            output[output_offset + 1] = __float2bfloat16_rn((gate1 / (1.0f + expf(-gate1))) * up1);
        }
    }
}

__global__ void route_reduce_kernel(
    const float* route_values, const std::int64_t* route_order, const int* route_offsets, float* reduced, int hidden) {
    const int token = static_cast<int>(blockIdx.x);
    const int begin = route_offsets[token];
    const int end = route_offsets[token + 1];
    float* output = reduced + static_cast<std::size_t>(token) * hidden;
    for (int column = static_cast<int>(threadIdx.x); column < hidden; column += static_cast<int>(blockDim.x)) {
        float value = 0.0f;
        for (int route = begin; route < end; ++route) {
            const std::int64_t source = route_order[route];
            value += route_values[source * hidden + column];
        }
        output[column] = value;
    }
}

__global__ void route_reduce_bf16_kernel(const __nv_bfloat16* route_values,
                                         const float* route_weights,
                                         const std::int64_t* route_order,
                                         const int* route_offsets,
                                         float* reduced,
                                         int hidden) {
    const int token = static_cast<int>(blockIdx.x);
    const int begin = route_offsets[token];
    const int end = route_offsets[token + 1];
    float* output = reduced + static_cast<std::size_t>(token) * hidden;
    for (int column = static_cast<int>(threadIdx.x); column < hidden; column += static_cast<int>(blockDim.x)) {
        float value = 0.0f;
        for (int route = begin; route < end; ++route) {
            const std::int64_t source = route_order[route];
            value += __bfloat162float(route_values[source * hidden + column]) * route_weights[source];
        }
        output[column] = value;
    }
}

__global__ void route_reduce_bf16_packed_kernel(const __nv_bfloat162* route_values,
                                                const float* route_weights,
                                                const std::int64_t* route_order,
                                                const int* route_offsets,
                                                float* reduced,
                                                int hidden_pairs) {
    const int token = static_cast<int>(blockIdx.x);
    const int begin = route_offsets[token];
    const int end = route_offsets[token + 1];
    float* output = reduced + static_cast<std::size_t>(token) * hidden_pairs * 2;
    for (int column = static_cast<int>(threadIdx.x); column < hidden_pairs; column += static_cast<int>(blockDim.x)) {
        float2 value = {0.0f, 0.0f};
        for (int route = begin; route < end; ++route) {
            const std::int64_t source = route_order[route];
            const float2 input = __bfloat1622float2(route_values[source * hidden_pairs + column]);
            const float weight = route_weights[source];
            value.x += input.x * weight;
            value.y += input.y * weight;
        }
        const std::size_t output_offset = static_cast<std::size_t>(column) * 2;
        output[output_offset] = value.x;
        output[output_offset + 1] = value.y;
    }
}

__global__ void route_reduce_bf16_out_packed_kernel(const __nv_bfloat162* route_values,
                                                    const float* route_weights,
                                                    const std::int64_t* route_order,
                                                    const int* route_offsets,
                                                    __nv_bfloat162* reduced,
                                                    int hidden_pairs) {
    const int token = static_cast<int>(blockIdx.x);
    const int begin = route_offsets[token];
    const int end = route_offsets[token + 1];
    auto* output = reduced + static_cast<std::size_t>(token) * hidden_pairs;
    for (int column = static_cast<int>(threadIdx.x); column < hidden_pairs; column += static_cast<int>(blockDim.x)) {
        float2 value = {0.0f, 0.0f};
        for (int route = begin; route < end; ++route) {
            const std::int64_t source = route_order[route];
            const float2 input = __bfloat1622float2(route_values[source * hidden_pairs + column]);
            const float weight = route_weights[source];
            value.x += input.x * weight;
            value.y += input.y * weight;
        }
        output[column] = __floats2bfloat162_rn(value.x, value.y);
    }
}

__global__ void route_reduce_bf16_out_kernel(const __nv_bfloat16* route_values,
                                             const float* route_weights,
                                             const std::int64_t* route_order,
                                             const int* route_offsets,
                                             __nv_bfloat16* reduced,
                                             int hidden) {
    const int token = static_cast<int>(blockIdx.x);
    const int begin = route_offsets[token];
    const int end = route_offsets[token + 1];
    auto* output = reduced + static_cast<std::size_t>(token) * hidden;
    for (int column = static_cast<int>(threadIdx.x); column < hidden; column += static_cast<int>(blockDim.x)) {
        float value = 0.0f;
        for (int route = begin; route < end; ++route) {
            const std::int64_t source = route_order[route];
            value += __bfloat162float(route_values[source * hidden + column]) * route_weights[source];
        }
        output[column] = __float2bfloat16_rn(value);
    }
}

template <bool kPacked>
__global__ void route_reduce_padded_bf16_kernel(const __nv_bfloat16* values,
                                                const float* weights,
                                                const std::int64_t* positions,
                                                const std::int64_t* order,
                                                const int* offsets,
                                                __nv_bfloat16* output,
                                                int hidden) {
    const int token = static_cast<int>(blockIdx.x);
    const int begin = offsets[token];
    const int end = offsets[token + 1];
    const int width = kPacked ? hidden / 2 : hidden;
    for (int column = static_cast<int>(threadIdx.x); column < width; column += static_cast<int>(blockDim.x)) {
        float x = 0.0f, y = 0.0f;
        for (int route = begin; route < end; ++route) {
            const auto source = order[route];
            const auto row = positions[source];
            if constexpr (kPacked) {
                const auto v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(values)[row * width + column]);
                x += v.x * weights[source];
                y += v.y * weights[source];
            } else {
                x += __bfloat162float(values[row * width + column]) * weights[source];
            }
        }
        const auto target = static_cast<std::size_t>(token) * width + column;
        if constexpr (kPacked) {
            reinterpret_cast<__nv_bfloat162*>(output)[target] = __floats2bfloat162_rn(x, y);
        } else {
            output[target] = __float2bfloat16_rn(x);
        }
    }
}

__global__ void scale_bf16_rows(__nv_bfloat162* rows, const float* row_weights, int hidden_pairs) {
    const int row = static_cast<int>(blockIdx.x);
    const float weight = row_weights[row];
    auto* row_data = rows + static_cast<std::size_t>(row) * hidden_pairs;
    for (int column = static_cast<int>(threadIdx.x); column < hidden_pairs; column += static_cast<int>(blockDim.x)) {
        if (weight == 0.0f) {
            row_data[column] = __float2bfloat162_rn(0.0f);
            continue;
        }
        const float2 value = __bfloat1622float2(row_data[column]);
        row_data[column] = __floats2bfloat162_rn(value.x * weight, value.y * weight);
    }
}

template <bool kWeighted>
__global__ void precombine_bf16_rows(int4* transport_rows,
                                     const int4* exec_rows,
                                     const float* exec_route_weight,
                                     const int* recv_route_rows,
                                     const int* recv_count,
                                     int hidden_int4) {
    __shared__ int route_rows[8];
    __shared__ float route_weights[8];

    const int num_rows = *recv_count;
    for (int row = static_cast<int>(blockIdx.x); row < num_rows; row += static_cast<int>(gridDim.x)) {
        if (threadIdx.x < 8) {
            const int exec_row = recv_route_rows[row * 8 + threadIdx.x];
            route_rows[threadIdx.x] = exec_row;
            if constexpr (kWeighted)
                route_weights[threadIdx.x] = exec_row < 0 ? 0.0f : exec_route_weight[exec_row];
        }
        __syncthreads();

        unsigned route_mask = 0;
#pragma unroll
        for (int route = 0; route < 8; ++route)
            route_mask |= static_cast<unsigned>(route_rows[route] >= 0) << route;
        const int active_routes = __popc(route_mask);
        const int single_route = __ffs(route_mask) - 1;

        auto* output = transport_rows + static_cast<std::size_t>(row) * hidden_int4;
        if (active_routes == 1) {
            const int exec_row = route_rows[single_route];
            float weight = 1.0f;
            if constexpr (kWeighted)
                weight = route_weights[single_route];
            for (int column = static_cast<int>(threadIdx.x); column < hidden_int4; column += static_cast<int>(blockDim.x)) {
                const int4 packed = exec_rows[static_cast<std::size_t>(exec_row) * hidden_int4 + column];
                if constexpr (kWeighted) {
                    int4 packed_output;
                    const auto* values = reinterpret_cast<const __nv_bfloat162*>(&packed);
                    auto* results = reinterpret_cast<__nv_bfloat162*>(&packed_output);
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const float2 value = __bfloat1622float2(values[pair]);
                        results[pair] = __floats2bfloat162_rn(value.x * weight, value.y * weight);
                    }
                    output[column] = packed_output;
                } else {
                    output[column] = packed;
                }
            }
        } else {
            for (int column = static_cast<int>(threadIdx.x); column < hidden_int4; column += static_cast<int>(blockDim.x)) {
                float2 sums[4];
#pragma unroll
                for (int pair = 0; pair < 4; ++pair)
                    sums[pair] = make_float2(0.0f, 0.0f);
                unsigned remaining = route_mask;
                while (remaining != 0) {
                    const int route = __ffs(remaining) - 1;
                    const int exec_row = route_rows[route];
                    const int4 packed = exec_rows[static_cast<std::size_t>(exec_row) * hidden_int4 + column];
                    const auto* values = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const float2 value = __bfloat1622float2(values[pair]);
                        if constexpr (kWeighted) {
                            const float route_weight = route_weights[route];
                            sums[pair].x = fmaf(value.x, route_weight, sums[pair].x);
                            sums[pair].y = fmaf(value.y, route_weight, sums[pair].y);
                        } else {
                            sums[pair].x += value.x;
                            sums[pair].y += value.y;
                        }
                    }
                    remaining &= remaining - 1;
                }
                int4 packed_output;
                auto* results = reinterpret_cast<__nv_bfloat162*>(&packed_output);
#pragma unroll
                for (int pair = 0; pair < 4; ++pair)
                    results[pair] = __floats2bfloat162_rn(sums[pair].x, sums[pair].y);
                output[column] = packed_output;
            }
        }
        __syncthreads();
    }
}

__global__ void finalize_combine_bf16_kernel(const float* __restrict__ combined_acc,
                                             const float* __restrict__ local_acc,
                                             __nv_bfloat16* __restrict__ combined_x,
                                             int num_packed) {
    const int packed_idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (packed_idx >= num_packed)
        return;
    int4 packed_output;
    auto* output = reinterpret_cast<__nv_bfloat162*>(&packed_output);
    const int first_pair = packed_idx * 4;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int input = (first_pair + pair) * 2;
        output[pair] = __floats2bfloat162_rn(combined_acc[input] + local_acc[input], combined_acc[input + 1] + local_acc[input + 1]);
    }
    reinterpret_cast<int4*>(combined_x)[packed_idx] = packed_output;
}

__global__ void finalize_combine_bf16_direct_kernel(const int4* __restrict__ combined_acc,
                                                    const int4* __restrict__ local_acc,
                                                    int4* __restrict__ combined_x,
                                                    int num_packed) {
    const int packed_idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (packed_idx >= num_packed)
        return;
    const int4 remote = combined_acc[packed_idx];
    const int4 local = local_acc[packed_idx];
    const auto* remote_values = reinterpret_cast<const __nv_bfloat162*>(&remote);
    const auto* local_values = reinterpret_cast<const __nv_bfloat162*>(&local);
    int4 packed_output;
    auto* output = reinterpret_cast<__nv_bfloat162*>(&packed_output);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float2 r = __bfloat1622float2(remote_values[pair]);
        const float2 l = __bfloat1622float2(local_values[pair]);
        output[pair] = __floats2bfloat162_rn(r.x + l.x, r.y + l.y);
    }
    combined_x[packed_idx] = packed_output;
}

}  // namespace

void launch_bf16_route_weight_scale(void* exec_rows, const float* exec_route_weight, int num_rows, int hidden, cudaStream_t stream) {
    constexpr int kNumThreads = 256;
    scale_bf16_rows<<<num_rows, kNumThreads, 0, stream>>>(static_cast<__nv_bfloat162*>(exec_rows), exec_route_weight, hidden / 2);
}

void launch_precombine_bf16(void* transport_rows,
                            const void* exec_rows,
                            const float* exec_route_weight,
                            const int* recv_route_rows,
                            const int* recv_count,
                            int hidden,
                            int max_transport_rows,
                            cudaStream_t stream) {
    constexpr int kNumThreads = 256;
    constexpr int kMinBlocks = 32;
    constexpr int kMaxBlocks = 512;
    // Each row ends with a CTA barrier. Keep roughly sixteen rows per CTA so
    // the full 4096-token path retains the original 512-block schedule while
    // smaller planner/smoke cases avoid launching mostly idle blocks.
    constexpr int kTargetRowsPerBlock = 16;
    const int blocks_for_rows = (max_transport_rows + kTargetRowsPerBlock - 1) / kTargetRowsPerBlock;
    int kNumBlocks = blocks_for_rows;
    if (kNumBlocks < kMinBlocks)
        kNumBlocks = kMinBlocks;
    if (kNumBlocks > kMaxBlocks)
        kNumBlocks = kMaxBlocks;
    if (exec_route_weight == nullptr) {
        precombine_bf16_rows<false><<<kNumBlocks, kNumThreads, 0, stream>>>(
            static_cast<int4*>(transport_rows), static_cast<const int4*>(exec_rows), nullptr, recv_route_rows, recv_count, hidden / 8);
    } else {
        precombine_bf16_rows<true><<<kNumBlocks, kNumThreads, 0, stream>>>(static_cast<int4*>(transport_rows),
                                                                           static_cast<const int4*>(exec_rows),
                                                                           exec_route_weight,
                                                                           recv_route_rows,
                                                                           recv_count,
                                                                           hidden / 8);
    }
}

void launch_finalize_combine_bf16(
    const float* combined_acc, const float* local_acc, void* combined_x, int num_tokens, int hidden, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int num_packed = num_tokens * hidden / 8;
    const int num_blocks = (num_packed + kThreads - 1) / kThreads;
    finalize_combine_bf16_kernel<<<num_blocks, kThreads, 0, stream>>>(
        combined_acc, local_acc, static_cast<__nv_bfloat16*>(combined_x), num_packed);
}

void launch_finalize_combine_bf16_direct(
    const void* combined_acc, const void* local_acc, void* combined_x, int num_tokens, int hidden, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int num_packed = num_tokens * hidden / 8;
    const int num_blocks = (num_packed + kThreads - 1) / kThreads;
    finalize_combine_bf16_direct_kernel<<<num_blocks, kThreads, 0, stream>>>(
        static_cast<const int4*>(combined_acc), static_cast<const int4*>(local_acc), static_cast<int4*>(combined_x), num_packed);
}

void launch_masked_dequant_bf16(const void* input,
                                const float* scales,
                                const int* counts,
                                void* output,
                                int experts,
                                int capacity,
                                int hidden,
                                int64_t scale_expert_stride,
                                int64_t scale_row_stride,
                                int64_t scale_column_stride,
                                cudaStream_t stream) {
    masked_dequant_bf16_kernel<<<dim3(32, experts), 256, 0, stream>>>(static_cast<const unsigned char*>(input),
                                                                      scales,
                                                                      counts,
                                                                      static_cast<__nv_bfloat16*>(output),
                                                                      capacity,
                                                                      hidden,
                                                                      scale_expert_stride,
                                                                      scale_row_stride,
                                                                      scale_column_stride);
}

void launch_masked_swiglu_bf16(void* gate, const void* up, const int* counts, int experts, int capacity, int hidden, cudaStream_t stream) {
    constexpr int kThreads = 128;
    constexpr int kRowsPerBlock = 4;
    const dim3 grid(((hidden + 1) / 2 + kThreads - 1) / kThreads, (capacity + kRowsPerBlock - 1) / kRowsPerBlock, experts);
    masked_swiglu_bf16_kernel<kRowsPerBlock>
        <<<grid, kThreads, 0, stream>>>(static_cast<__nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up), counts, capacity, hidden);
}

void launch_masked_swiglu_bf16_packed(
    const void* gate_up, void* output, const int* counts, int experts, int capacity, int hidden, cudaStream_t stream) {
    constexpr int kThreads = 128;
    constexpr int kRowsPerBlock = 4;
    const dim3 grid(((hidden + 1) / 2 + kThreads - 1) / kThreads, (capacity + kRowsPerBlock - 1) / kRowsPerBlock, experts);
    masked_swiglu_bf16_packed_kernel<kRowsPerBlock><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up), static_cast<__nv_bfloat16*>(output), counts, capacity, hidden);
}

void launch_route_reduce(const float* route_values,
                         const std::int64_t* route_order,
                         const int* route_offsets,
                         float* reduced,
                         int num_tokens,
                         int hidden,
                         cudaStream_t stream) {
    route_reduce_kernel<<<num_tokens, 256, 0, stream>>>(route_values, route_order, route_offsets, reduced, hidden);
}

void launch_route_reduce_bf16(const void* route_values,
                              const float* route_weights,
                              const std::int64_t* route_order,
                              const int* route_offsets,
                              float* reduced,
                              int num_tokens,
                              int hidden,
                              cudaStream_t stream) {
    if (hidden % 2 == 0) {
        route_reduce_bf16_packed_kernel<<<num_tokens, 256, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(route_values), route_weights, route_order, route_offsets, reduced, hidden / 2);
    } else {
        route_reduce_bf16_kernel<<<num_tokens, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(route_values), route_weights, route_order, route_offsets, reduced, hidden);
    }
}

void launch_route_reduce_bf16_out(const void* route_values,
                                  const float* route_weights,
                                  const std::int64_t* route_order,
                                  const int* route_offsets,
                                  void* reduced,
                                  int num_tokens,
                                  int hidden,
                                  cudaStream_t stream) {
    if (hidden % 2 == 0) {
        route_reduce_bf16_out_packed_kernel<<<num_tokens, 256, 0, stream>>>(static_cast<const __nv_bfloat162*>(route_values),
                                                                            route_weights,
                                                                            route_order,
                                                                            route_offsets,
                                                                            static_cast<__nv_bfloat162*>(reduced),
                                                                            hidden / 2);
    } else {
        route_reduce_bf16_out_kernel<<<num_tokens, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(route_values),
                                                                     route_weights,
                                                                     route_order,
                                                                     route_offsets,
                                                                     static_cast<__nv_bfloat16*>(reduced),
                                                                     hidden);
    }
}

void launch_route_reduce_padded_bf16(const void* values,
                                     const float* weights,
                                     const std::int64_t* positions,
                                     const std::int64_t* order,
                                     const int* offsets,
                                     void* output,
                                     int num_tokens,
                                     int hidden,
                                     cudaStream_t stream) {
    if (num_tokens == 0)
        return;
    if (hidden % 2 == 0) {
        route_reduce_padded_bf16_kernel<true><<<num_tokens, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(values), weights, positions, order, offsets, static_cast<__nv_bfloat16*>(output), hidden);
    } else {
        route_reduce_padded_bf16_kernel<false><<<num_tokens, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(values), weights, positions, order, offsets, static_cast<__nv_bfloat16*>(output), hidden);
    }
}

void launch_pack_indexed_bf16(const void* input,
                              void* output,
                              const std::int64_t* sources,
                              const std::int64_t* positions,
                              int routes,
                              int hidden,
                              cudaStream_t stream) {
    if (routes == 0)
        return;
    if (hidden % 8 == 0 && reinterpret_cast<std::uintptr_t>(input) % 16 == 0 && reinterpret_cast<std::uintptr_t>(output) % 16 == 0) {
        pack_indexed_rows_kernel<<<routes, 256, 0, stream>>>(
            static_cast<const int4*>(input), static_cast<int4*>(output), sources, positions, hidden / 8);
    } else {
        pack_indexed_rows_kernel<<<routes, 256, 0, stream>>>(
            static_cast<const std::uint16_t*>(input), static_cast<std::uint16_t*>(output), sources, positions, hidden);
    }
}

}  // namespace deep_ep::internode
