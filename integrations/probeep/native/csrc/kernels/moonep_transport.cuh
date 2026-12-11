#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace deep_ep::moonep {
struct ProbeLocalState;
struct IpcPlanReserve;
struct WeightShardDescriptor;
}  // namespace deep_ep::moonep

namespace deep_ep::internode {

void launch_pack_indexed_bf16(const void* input,
                              void* output,
                              const std::int64_t* sources,
                              const std::int64_t* positions,
                              int routes,
                              int hidden,
                              cudaStream_t stream);

struct BalancedExpertTransportContext {
    const std::int64_t* seed_rows = nullptr;
    const std::int64_t* seed_rail_bytes = nullptr;
    const int* gathered_counts = nullptr;
    const std::int64_t* gathered_observations = nullptr;
    const std::int64_t* gathered_dispatch_bytes = nullptr;
    const std::int64_t* gathered_network_bytes = nullptr;
    const std::int64_t* seed_summary = nullptr;
    const std::int64_t* seed_control = nullptr;
    // Non-null only for the production fused Dispatch path. The existing
    // Token sender/coordinator warps refill server-local replica slots while
    // the forwarder coordinator warps submit cross-server Weight.
    const int* expert_slot = nullptr;
    void* const* peer_ipc_base_ptrs = nullptr;
    const moonep::WeightShardDescriptor* shard_descriptors = nullptr;
    int num_shards = 0;
    std::uint8_t* symmetric_runtime = nullptr;
    int expert_bank = -1;
    int weight_slot = -1;
    std::uint64_t plan_generation = 0;
    std::uint64_t transport_epoch = 0;
    std::int64_t* telemetry = nullptr;
    moonep::ProbeLocalState* probe_state = nullptr;
    int probe_kind = -1;
    std::uint64_t probe_generation = 0;
    int qp_base = 0;
};

// Compatibility path for tests and callers that stage Weight after Dispatch.
// The fused production path passes the same context into balanced_dispatch and
// executes these workers in that kernel's otherwise-idle forwarder warps.
void launch_balanced_expert_transport(const BalancedExpertTransportContext& context, int rank, int num_channels, cudaStream_t stream);

// Publish a causal completion ACK after the destination has materialized the
// RX ring slot into its replica bank. The ACK uses an inline RDMA write, so it
// has no local payload lifetime and is reaped when this ring slot is reused.
void launch_balanced_expert_ack(const BalancedExpertTransportContext& context, int rank, int num_channels, cudaStream_t stream);

// Topology-specialized balanced transport. All shapes are capacities in
// persistent CUDA buffers; recv_count and recv_rdma_count are device scalars.
// In-place combine-backward post-processing.  balanced_dispatch can move a
// BF16 token gradient with num_scales == 0 directly into grouped execution
// rows; this kernel then applies the saved forward gate for each row.
void launch_bf16_route_weight_scale(void* exec_rows, const float* exec_route_weight, int num_rows, int hidden, cudaStream_t stream);

// Convert expert-grouped output into one contiguous row per received token.
// A wide persistent grid performs the local K-way reduction before the
// 12-SM DeepEP sender, leaving the sender as a pure TMA/network stage.
void launch_precombine_bf16(void* transport_rows,
                            const void* exec_rows,
                            const float* exec_route_weight,
                            const int* recv_route_rows,
                            const int* recv_count,
                            int hidden,
                            int max_transport_rows,
                            cudaStream_t stream);

// Convert the persistent FP32 accumulation target directly into the fixed
// BF16 output slot. Keeping this as a kernel avoids an iteration-sized
// torch::Tensor allocation and a framework dtype-conversion launch in the
// MUSA combine path.
void launch_finalize_combine_bf16(
    const float* combined_acc, const float* local_acc, void* combined_x, int num_tokens, int hidden, cudaStream_t stream);
void launch_finalize_combine_bf16_direct(
    const void* combined_acc, const void* local_acc, void* combined_x, int num_tokens, int hidden, cudaStream_t stream);

// Reduce route-major FP32 rows after the expert FFN. `route_order` groups
// route rows by destination token and `route_offsets` describes those groups.
// Keep this as an explicit candidate until the target MUSA path is validated.
void launch_route_reduce(const float* route_values,
                         const std::int64_t* route_order,
                         const int* route_offsets,
                         float* reduced,
                         int num_tokens,
                         int hidden,
                         cudaStream_t stream);

void launch_route_reduce_bf16(const void* route_values,
                              const float* route_weights,
                              const std::int64_t* route_order,
                              const int* route_offsets,
                              float* reduced,
                              int num_tokens,
                              int hidden,
                              cudaStream_t stream);

void launch_route_reduce_bf16_out(const void* route_values,
                                  const float* route_weights,
                                  const std::int64_t* route_order,
                                  const int* route_offsets,
                                  void* reduced,
                                  int num_tokens,
                                  int hidden,
                                  cudaStream_t stream);

// positions maps compact routes to padded FFN rows; output is ready for combine.
void launch_route_reduce_padded_bf16(const void* values,
                                     const float* weights,
                                     const std::int64_t* positions,
                                     const std::int64_t* order,
                                     const int* offsets,
                                     void* output,
                                     int num_tokens,
                                     int hidden,
                                     cudaStream_t stream);

// Publish the compact expert histogram plus the two A/M observations over the
// same private IBGDA primitive and same-lane synchronization used by DeepEP.
// The received pair is fanned out through CUDA IPC for the device planner.
void balanced_publish_paired_state(const int* local_counts,
                                   const moonep::ProbeLocalState* local_probe_state,
                                   moonep::IpcPlanReserve* symmetric_plan,
                                   int* gathered_counts,
                                   std::uint64_t* gathered_observations,
                                   std::uint64_t* gathered_dispatch_bytes,
                                   std::uint64_t* gathered_network_bytes,
                                   void** buffer_ptrs,
                                   std::int64_t plan_reserve_offset,
                                   std::int64_t plan_barrier_offset,
                                   std::uint64_t publication_epoch,
                                   int rank,
                                   cudaStream_t stream);

// Exchange only rank counts, build the same four prefix objects consumed by
// the normal DeepEP queue engine, and publish receive totals on the device.
void balanced_notify_dispatch(const int* num_tokens_per_rank,
                              const int* num_tokens_per_rdma_rank,
                              int* recv_count,
                              int* recv_rdma_count,
                              const bool* is_token_in_rank,
                              int num_tokens,
                              int num_channels,
                              int hidden_int4,
                              int num_scales,
                              int* rdma_channel_prefix_matrix,
                              int* recv_rdma_rank_prefix_sum,
                              int* gbl_channel_prefix_matrix,
                              int* recv_gbl_rank_prefix_sum,
                              void* rdma_buffer_ptr,
                              int num_max_rdma_chunked_recv_tokens,
                              void** buffer_ptrs,
                              int num_max_nvl_chunked_recv_tokens,
                              int** barrier_signal_ptrs,
                              int rank,
                              cudaStream_t stream,
                              std::int64_t num_rdma_bytes,
                              std::int64_t num_nvl_bytes,
                              moonep::ProbeLocalState* probe_state,
                              int probe_kind,
                              std::uint64_t probe_generation,
                              int dispatch_bytes_per_token);

// route_dst is source-token-major int32 [S, 8], encoded as
// exec_rank * nvs + exec_row.  One transport row is sent per destination rank;
// the receiver fans it directly into grouped execution rows without an
// intermediate receive tensor or permutation.  x and exec_x are opaque byte
// rows sized by hidden_int4; with num_scales == 0 the two scale pointers may be
// null, which is the BF16 combine-backward path.
void balanced_dispatch(void* exec_x,
                       float* exec_x_scales,
                       float* exec_route_weight,
                       int* recv_route_rows,
                       void* recv_src_meta,
                       const void* x,
                       const float* x_scales,
                       const int* route_dst,
                       const float* route_weight,
                       int* send_rdma_head,
                       int* send_nvl_head,
                       int* recv_rdma_channel_prefix_matrix,
                       int* recv_gbl_channel_prefix_matrix,
                       const int* rdma_channel_prefix_matrix,
                       const int* recv_rdma_rank_prefix_sum,
                       const int* gbl_channel_prefix_matrix,
                       const int* recv_gbl_rank_prefix_sum,
                       const bool* is_token_in_rank,
                       int num_tokens,
                       int hidden_int4,
                       int num_scales,
                       int scale_token_stride,
                       int scale_hidden_stride,
                       int nvs,
                       void* rdma_buffer_ptr,
                       int num_max_rdma_chunked_send_tokens,
                       int num_max_rdma_chunked_recv_tokens,
                       void** buffer_ptrs,
                       int num_max_nvl_chunked_send_tokens,
                       int num_max_nvl_chunked_recv_tokens,
                       int rank,
                       cudaStream_t stream,
                       int num_channels,
                       const BalancedExpertTransportContext& expert_context);

// Replay combine backward through the saved forward plan.  This performs the
// cached-dispatch barrier/queue cleanup and then moves BF16 grad_out rows
// directly into their original grouped execution rows.  Saved execution-row
// weights remain untouched for launch_bf16_route_weight_scale.
void balanced_cached_dispatch(void* exec_x,
                              const void* grad_out,
                              const int* route_dst,
                              const int* rdma_channel_prefix_matrix,
                              const int* recv_rdma_rank_prefix_sum,
                              const int* gbl_channel_prefix_matrix,
                              const int* recv_gbl_rank_prefix_sum,
                              const bool* is_token_in_rank,
                              int num_tokens,
                              int hidden_int4,
                              int nvs,
                              void* rdma_buffer_ptr,
                              int num_max_rdma_chunked_send_tokens,
                              int num_max_rdma_chunked_recv_tokens,
                              void** buffer_ptrs,
                              int num_max_nvl_chunked_send_tokens,
                              int num_max_nvl_chunked_recv_tokens,
                              int** barrier_signal_ptrs,
                              int rank,
                              cudaStream_t stream,
                              int num_channels,
                              std::int64_t num_rdma_bytes,
                              std::int64_t num_nvl_bytes);

// recv_route_rows maps each received transport row to its local grouped rows.
// The NVL sender performs the BF16 local reduction in place, after which the
// original DeepEP NVL/RDMA reverse path produces [S, H].  Passing a null
// exec_route_weight selects an unweighted reduction (dispatch backward).
void balanced_combine(void* combined_x,
                      const bool* is_combined_token_in_rank,
                      const void* exec_y,
                      const float* exec_route_weight,
                      const int* recv_route_rows,
                      const int* recv_count,
                      const int* combined_rdma_head,
                      const int* combined_nvl_head,
                      const void* src_meta,
                      const int* rdma_channel_prefix_matrix,
                      const int* rdma_rank_prefix_sum,
                      const int* gbl_channel_prefix_matrix,
                      int num_combined_tokens,
                      int hidden,
                      int nvs,
                      void* rdma_buffer_ptr,
                      int num_max_rdma_chunked_send_tokens,
                      int num_max_rdma_chunked_recv_tokens,
                      void** buffer_ptrs,
                      int num_max_nvl_chunked_send_tokens,
                      int num_max_nvl_chunked_recv_tokens,
                      int rank,
                      cudaStream_t stream,
                      int num_channels);

// MUSA single-server route-major dispatch over existing intranode IPC buffers.
// One hidden is sent per destination rank that owns at least one replica
// route; the receiver fans it into every local exec_row (dest*nvs+row).
void balance_route_dispatch(void* exec_x,
                            float* exec_x_scales,
                            float* exec_route_weight,
                            int* recv_route_rows,
                            int* recv_count,
                            int* recv_src_meta,
                            const void* x,
                            const float* x_scales,
                            const int* route_dst,
                            const float* route_weight,
                            const bool* is_token_in_rank,
                            int num_tokens,
                            int hidden_int4,
                            int num_scales,
                            int scale_token_stride,
                            int scale_hidden_stride,
                            int nvs,
                            void** buffer_ptrs,
                            int rank,
                            int num_ranks,
                            cudaStream_t stream,
                            int num_sms,
                            int num_max_send_tokens,
                            int num_recv_buffer_tokens);

// Reverse IPC of precombined bf16 hiddens. recv_src_meta is packed as
// [src_rank, src_token] int32 pairs written by balance_route_dispatch.
void balance_route_combine(void* combined_acc,
                           void* local_acc,
                           const void* transport_y,
                           const int* recv_src_meta,
                           const int* recv_count,
                           int num_tokens,
                           int hidden_int4,
                           void** buffer_ptrs,
                           int rank,
                           int num_ranks,
                           cudaStream_t stream,
                           int num_sms,
                           int num_max_send_tokens,
                           int num_recv_buffer_tokens,
                           std::int64_t direct_acc_offset = 0);

void balance_local_scatter(const int* route_dst,
                           const float* route_weight,
                           const void* x,
                           const float* x_scales,
                           float* exec_route_weight,
                           void* exec_x,
                           void* exec_x_scales,
                           int* recv_route_rows,
                           int* recv_count,
                           int* recv_src_meta,
                           int num_tokens,
                           int hidden_int4,
                           int num_scales,
                           int scale_token_stride,
                           int scale_row_stride,
                           int nvs,
                           int rank,
                           cudaStream_t stream);

void balanced_publish_paired_state_local(const int* local_counts,
                                         const moonep::ProbeLocalState* local_probe_state,
                                         moonep::IpcPlanReserve* symmetric_plan,
                                         int* gathered_counts,
                                         std::uint64_t* gathered_observations,
                                         std::uint64_t* gathered_dispatch_bytes,
                                         std::uint64_t* gathered_network_bytes,
                                         void** buffer_ptrs,
                                         std::int64_t plan_reserve_offset,
                                         std::int64_t plan_barrier_offset,
                                         std::uint64_t publication_epoch,
                                         int rank,
                                         cudaStream_t stream);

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
                                cudaStream_t stream);

void launch_masked_swiglu_bf16(void* gate, const void* up, const int* counts, int experts, int capacity, int hidden, cudaStream_t stream);

void launch_masked_swiglu_bf16_packed(
    const void* gate_up, void* output, const int* counts, int experts, int capacity, int hidden, cudaStream_t stream);

}  // namespace deep_ep::internode
