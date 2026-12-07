#pragma once

#include <cuda_runtime.h>
#include <torch/types.h>

namespace deep_ep::moonep {

struct ProbeLocalState;

struct ServerLocalPlan {
    torch::Tensor route_dst;
    torch::Tensor exec_rank;
    torch::Tensor exec_slot;
    torch::Tensor is_token_in_rank;
    torch::Tensor slot_count;
    torch::Tensor slot_begin;
    torch::Tensor replica_expert;
    torch::Tensor slot_expert;
    torch::Tensor num_tokens_per_rank;
    torch::Tensor num_tokens_per_rdma_rank;
    torch::Tensor num_tokens_per_exec_expert;
    int nvs;
};

struct ServerLocalPlanWorkspace {
    int* local_histogram;
    int* local_ordinal;
    int* tokens_per_expert_prefix;
    int* alloc_prefix;
    int* initial_alloc;
    int* expert_slot;
};

void launch_cached_execution_routes(
    const int64_t* topk, int tokens, int source, const ServerLocalPlanWorkspace& workspace, int64_t* routed, cudaStream_t stream);

struct CrossServerSeedPlan {
    torch::Tensor seeds;
    torch::Tensor rail_bytes;
    torch::Tensor assigned_tx_bytes;
    torch::Tensor assigned_rx_bytes;
    torch::Tensor summary;
};

struct ObservedCrossServerSeedPlan {
    CrossServerSeedPlan seed_plan;
    torch::Tensor tx_headroom_bytes;
    torch::Tensor rx_headroom_bytes;
    torch::Tensor control;
};

void launch_cross_server_seed_plan(const int* expert_counts,
                                   const int64_t* tx_headroom_bytes,
                                   const int64_t* rx_headroom_bytes,
                                   int64_t expert_weight_bytes,
                                   int64_t admission_chunk_bytes,
                                   int max_seeds,
                                   int64_t* seeds,
                                   int64_t* rail_bytes,
                                   int64_t* assigned_tx_bytes,
                                   int64_t* assigned_rx_bytes,
                                   int64_t* summary,
                                   cudaStream_t stream);

void launch_observed_cross_server_seed_plan(const int* expert_counts,
                                            const int64_t* observations,
                                            const int64_t* dispatch_bytes,
                                            int observation_fields,
                                            int compute_kind,
                                            int rho_numerator,
                                            int rho_denominator,
                                            int64_t path_bytes_per_ns,
                                            int64_t max_headroom_bytes,
                                            int64_t expert_weight_bytes,
                                            int64_t admission_chunk_bytes,
                                            int max_seeds,
                                            int64_t* tx_headroom_bytes,
                                            int64_t* rx_headroom_bytes,
                                            int64_t* seeds,
                                            int64_t* rail_bytes,
                                            int64_t* assigned_tx_bytes,
                                            int64_t* assigned_rx_bytes,
                                            int64_t* summary,
                                            int64_t* control,
                                            cudaStream_t stream);

void launch_observed_cross_server_seed_plan_with_network(const int* expert_counts,
                                                         const int* source_expert_prefix,
                                                         const int64_t* observations,
                                                         const int64_t* dispatch_bytes,
                                                         const int64_t* network_bytes,
                                                         int observation_fields,
                                                         int compute_kind,
                                                         int rho_numerator,
                                                         int rho_denominator,
                                                         int64_t path_bytes_per_ns,
                                                         int64_t max_headroom_bytes,
                                                         int64_t expert_weight_bytes,
                                                         int64_t admission_chunk_bytes,
                                                         int max_seeds,
                                                         int64_t* tx_headroom_bytes,
                                                         int64_t* rx_headroom_bytes,
                                                         int64_t* seeds,
                                                         int64_t* rail_bytes,
                                                         int64_t* assigned_tx_bytes,
                                                         int64_t* assigned_rx_bytes,
                                                         int64_t* summary,
                                                         int64_t* control,
                                                         cudaStream_t stream);

CrossServerSeedPlan plan_cross_server_seeds_cuda(const torch::Tensor& expert_counts,
                                                 const torch::Tensor& tx_headroom_bytes,
                                                 const torch::Tensor& rx_headroom_bytes,
                                                 int64_t expert_weight_bytes,
                                                 int64_t admission_chunk_bytes,
                                                 int max_seeds);

ObservedCrossServerSeedPlan plan_cross_server_seeds_from_observations_cuda(const torch::Tensor& expert_counts,
                                                                           const torch::Tensor& observations,
                                                                           const torch::Tensor& dispatch_bytes,
                                                                           int compute_kind,
                                                                           int rho_numerator,
                                                                           int rho_denominator,
                                                                           int64_t path_bytes_per_ns,
                                                                           int64_t max_headroom_bytes,
                                                                           int64_t expert_weight_bytes,
                                                                           int64_t admission_chunk_bytes,
                                                                           int max_seeds);

torch::Tensor count_live_routes(const torch::Tensor& ids, cudaStream_t stream);

void launch_local_histogram_and_ordinal(
    const int64_t* local_topk_idx, int num_tokens, int* local_histogram, int* local_ordinal, cudaStream_t stream);

// Rebuild only the per-route ordinal scratch after an external layout gate
// already produced the local expert histogram. This avoids recomputing the
// same histogram on the hot planner path.
void launch_local_ordinal(const int64_t* local_topk_idx, int num_tokens, int* local_ordinal, cudaStream_t stream);

void launch_gather_expert_totals_from_ipc(void** buffer_ptrs, int64_t plan_reserve_offset, int* expert_totals, cudaStream_t stream);

// Diagnostics-only entrypoint for timing the fused controller and placement
// kernel after Gate counts and probe observations are available. It does not
// launch token route materialization or any data-plane work.
void launch_observed_server_local_planner_only_from_counts(const int* global_counts,
                                                           int source_rank,
                                                           int token_padding,
                                                           const ServerLocalPlanWorkspace& workspace,
                                                           int* slot_count,
                                                           int* slot_begin,
                                                           int* replica_expert,
                                                           int* slot_expert,
                                                           int* num_tokens_per_rank,
                                                           int* num_tokens_per_rdma_rank,
                                                           int* num_tokens_per_exec_expert,
                                                           int64_t* cross_server_seeds,
                                                           int64_t* cross_server_seed_rail_bytes,
                                                           int64_t* cross_server_assigned_tx_bytes,
                                                           int64_t* cross_server_assigned_rx_bytes,
                                                           int64_t* cross_server_seed_summary,
                                                           const int64_t* cross_server_observations,
                                                           const int64_t* cross_server_dispatch_bytes,
                                                           const int64_t* cross_server_network_bytes,
                                                           int cross_server_compute_kind,
                                                           int cross_server_rho_numerator,
                                                           int cross_server_rho_denominator,
                                                           int64_t cross_server_path_bytes_per_ns,
                                                           int64_t cross_server_max_headroom_bytes,
                                                           int64_t cross_server_expert_weight_bytes,
                                                           int64_t cross_server_admission_chunk_bytes,
                                                           int cross_server_max_seeds,
                                                           int64_t* cross_server_tx_headroom_bytes,
                                                           int64_t* cross_server_rx_headroom_bytes,
                                                           int64_t* cross_server_seed_control,
                                                           cudaStream_t stream);

void launch_server_local_plan_from_counts(const int64_t* local_topk_idx,
                                          const int* global_counts,
                                          int source_rank,
                                          int num_tokens,
                                          int token_padding,
                                          const ServerLocalPlanWorkspace& workspace,
                                          int* route_dst,
                                          int* exec_rank,
                                          int* exec_slot,
                                          bool* is_token_in_rank,
                                          int* slot_count,
                                          int* slot_begin,
                                          int* replica_expert,
                                          int* slot_expert,
                                          int* num_tokens_per_rank,
                                          int* num_tokens_per_rdma_rank,
                                          int* num_tokens_per_exec_expert,
                                          cudaStream_t stream,
                                          bool materialize_routes = true,
                                          int64_t* cross_server_seeds = nullptr,
                                          int64_t* cross_server_seed_rail_bytes = nullptr,
                                          int64_t* cross_server_assigned_tx_bytes = nullptr,
                                          int64_t* cross_server_assigned_rx_bytes = nullptr,
                                          int64_t* cross_server_seed_summary = nullptr,
                                          float group_copy_rows = 0.f,
                                          float group_fixed_rows = 0.f,
                                          int group_alignment = 256,
                                          int resident_prefix = 0);

void launch_observed_server_local_plan_from_counts(const int64_t* local_topk_idx,
                                                   const int* global_counts,
                                                   int source_rank,
                                                   int num_tokens,
                                                   int token_padding,
                                                   const ServerLocalPlanWorkspace& workspace,
                                                   int* route_dst,
                                                   int* exec_rank,
                                                   int* exec_slot,
                                                   bool* is_token_in_rank,
                                                   int* slot_count,
                                                   int* slot_begin,
                                                   int* grouped_mm_offsets,
                                                   int* replica_expert,
                                                   int* slot_expert,
                                                   int* num_tokens_per_rank,
                                                   int* num_tokens_per_rdma_rank,
                                                   int* num_tokens_per_exec_expert,
                                                   int64_t* cross_server_seeds,
                                                   int64_t* cross_server_seed_rail_bytes,
                                                   int64_t* cross_server_assigned_tx_bytes,
                                                   int64_t* cross_server_assigned_rx_bytes,
                                                   int64_t* cross_server_seed_summary,
                                                   const int64_t* cross_server_observations,
                                                   const int64_t* cross_server_dispatch_bytes,
                                                   const int64_t* cross_server_network_bytes,
                                                   int cross_server_compute_kind,
                                                   int cross_server_rho_numerator,
                                                   int cross_server_rho_denominator,
                                                   int64_t cross_server_path_bytes_per_ns,
                                                   int64_t cross_server_max_headroom_bytes,
                                                   int64_t cross_server_expert_weight_bytes,
                                                   int64_t cross_server_admission_chunk_bytes,
                                                   int cross_server_max_seeds,
                                                   int64_t* cross_server_tx_headroom_bytes,
                                                   int64_t* cross_server_rx_headroom_bytes,
                                                   int64_t* cross_server_seed_control,
                                                   ProbeLocalState* probe_state,
                                                   float* exec_route_weight,
                                                   cudaStream_t stream);

void launch_server_local_plan(const int64_t* local_topk_idx,
                              const int* global_counts,
                              int source_rank,
                              int num_tokens,
                              int token_padding,
                              const ServerLocalPlanWorkspace& workspace,
                              int* route_dst,
                              int* exec_rank,
                              int* exec_slot,
                              bool* is_token_in_rank,
                              int* slot_count,
                              int* slot_begin,
                              int* replica_expert,
                              int* slot_expert,
                              int* num_tokens_per_rank,
                              int* num_tokens_per_rdma_rank,
                              int* num_tokens_per_exec_expert,
                              cudaStream_t stream);

ServerLocalPlan plan_server_local_cuda(
    const torch::Tensor& topk_idx, int ranks_per_server, int local_experts, int replica_slots, int token_padding);

}  // namespace deep_ep::moonep
