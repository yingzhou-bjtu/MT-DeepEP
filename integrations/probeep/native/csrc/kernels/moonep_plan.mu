#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

#include "../moonep_runtime.hpp"
#include "moonep_plan.cuh"

namespace deep_ep::moonep {

namespace {

constexpr int kNumRanks = kWorldSize;
constexpr int kNumSlots = kExecutionSlots;
constexpr int kProductionObservationFields = kProbeObservationFields;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
#if defined(PROBEEP_MUSA_BUILD)
// Cover 8192-token TopK8 prefill without serializing its second half in one CTA.
constexpr int kHistogramMaxBlocks = 256;
#else
constexpr int kHistogramMaxBlocks = 128;
#endif
constexpr int kHistogramSegmentRoutes = 256;
constexpr int kPackedOrdinalBits = 16;
constexpr int kPackedOrdinalMask = (1 << kPackedOrdinalBits) - 1;
constexpr int kRouteBinarySearchSteps = 7;
constexpr int kMaxCrossServerSeeds = kProbeMaxCrossServerSeeds;
constexpr int kSeedFields = 5;
constexpr int kSeedSummaryFields = kProbeSeedSummaryFields;
constexpr int kSeedControlFields = kProbeSeedControlFields;
constexpr int kSeedSummaryAfterOffset = kNumServers;
constexpr int kSeedSummaryCount = 2 * kNumServers;
constexpr int kSeedSummaryEvaluations = kSeedSummaryCount + 1;
constexpr int kSeedSummaryStopReason = kSeedSummaryCount + 2;
constexpr int kSeedSummaryDeferredExpert = kSeedSummaryCount + 3;

enum SeedStopReason : int64_t {
    kSeedBalanced = 0,
    kSeedNoCandidate = 1,
    kSeedNoMarginalGain = 2,
    kSeedEndpointBudget = 3,
    kSeedLimit = 4,
    kSeedNoRankGain = 5,
    kSeedRemoteSlotCapacity = 6,
    kSeedPlacementFailure = 7,
};

__device__ __forceinline__ bool better_seed_candidate(int right_count, int right_id, int left_count, int left_id) {
    return right_count > left_count || (right_count == left_count && right_id < left_id);
}

// The planner consumes only the count prefix, but it shares the publication
// ABI directly so directional observation growth cannot desynchronize views.
using IpcPlanSourceView = PlanSourceState;
using IpcPlanReserveView = IpcPlanReserve;

struct CrossServerSeedWorkspace {
    int counts[kNumExperts];
    int candidate_counts[kWarps];
    int candidate_ids[kWarps];
    int used[kNumExperts];
    int64_t assigned_tx[kNumRanks];
    int64_t assigned_rx[kNumRanks];
    int64_t trial_tx[kNumRanks];
    int64_t trial_rx[kNumRanks];
    int64_t trial_rail[kRanksPerServer];
    int64_t residual[kRanksPerServer];
    int64_t available_slots[kRanksPerServer];
    int64_t assigned_chunks[kRanksPerServer];
    int64_t server_load[kNumServers];
    int64_t derived_tx[kNumRanks];
    int64_t derived_rx[kNumRanks];
    int64_t observation_generation;
    int seed_count;
    int candidate_evaluations;
    int stop_reason;
    int deferred_expert;
    int active;
    int donor_server;
    int receiver_server;
    int64_t target_move;
    int observation_coherent;
    int effective_max_seeds;
    int has_weight_sample;
    int64_t global_compute_ns;
    int64_t observed_global_compute_ns;
    int64_t observed_compute_routes;
    int64_t current_compute_routes;
    int64_t fallback_weight_network_ns;
    int64_t fallback_weight_bytes;
};

template <bool kDeriveHeadroom>
__device__ __forceinline__ bool pair_fits_one_expert(int source_server,
                                                     int destination_server,
                                                     const int64_t* tx_headroom_bytes,
                                                     const int64_t* rx_headroom_bytes,
                                                     const int64_t* derived_tx,
                                                     const int64_t* derived_rx,
                                                     const int64_t* assigned_tx,
                                                     const int64_t* assigned_rx,
                                                     int64_t expert_weight_bytes,
                                                     int64_t admission_chunk_bytes) {
    const int64_t full_chunks = expert_weight_bytes / admission_chunk_bytes;
    const int64_t tail = expert_weight_bytes % admission_chunk_bytes;
    for (int tail_rail = tail > 0 ? 0 : -1; tail_rail < (tail > 0 ? kRanksPerServer : 0); ++tail_rail) {
        int64_t available_chunks = 0;
        bool tail_fits = tail == 0;
        for (int rail = 0; rail < kRanksPerServer; ++rail) {
            const int source = source_server * kRanksPerServer + rail;
            const int destination = destination_server * kRanksPerServer + rail;
            const int64_t tx_capacity = kDeriveHeadroom ? derived_tx[source] : tx_headroom_bytes[source];
            const int64_t rx_capacity = kDeriveHeadroom ? derived_rx[destination] : rx_headroom_bytes[destination];
            const int64_t tx_residual = tx_capacity - assigned_tx[source];
            const int64_t rx_residual = rx_capacity - assigned_rx[destination];
            int64_t residual = tx_residual < rx_residual ? tx_residual : rx_residual;
            if (rail == tail_rail) {
                tail_fits = residual >= tail;
                residual -= tail;
            }
            if (residual > 0)
                available_chunks += residual / admission_chunk_bytes;
        }
        if (tail_fits && available_chunks >= full_chunks)
            return true;
    }
    return false;
}

template <bool kDeriveHeadroom>
__device__ void build_cross_server_seed_plan_device(const int* expert_counts,
                                                    const int* source_expert_prefix,
                                                    const int64_t* tx_headroom_bytes,
                                                    const int64_t* rx_headroom_bytes,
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
                                                    int64_t* derived_tx_headroom_bytes,
                                                    int64_t* derived_rx_headroom_bytes,
                                                    int64_t* seeds,
                                                    int64_t* rail_bytes,
                                                    int64_t* assigned_tx_bytes,
                                                    int64_t* assigned_rx_bytes,
                                                    int64_t* summary,
                                                    int64_t* control,
                                                    ProbeLocalState* probe_state,
                                                    CrossServerSeedWorkspace& workspace) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int active_warps = static_cast<int>(blockDim.x) / 32;
    auto* counts = workspace.counts;
    auto* candidate_counts = workspace.candidate_counts;
    auto* candidate_ids = workspace.candidate_ids;
    auto* used = workspace.used;
    auto* assigned_tx = workspace.assigned_tx;
    auto* assigned_rx = workspace.assigned_rx;
    auto* trial_tx = workspace.trial_tx;
    auto* trial_rx = workspace.trial_rx;
    auto* trial_rail = workspace.trial_rail;
    auto* residual = workspace.residual;
    auto* available_slots = workspace.available_slots;
    auto* assigned_chunks = workspace.assigned_chunks;
    auto* server_load = workspace.server_load;
    auto* derived_tx = workspace.derived_tx;
    auto* derived_rx = workspace.derived_rx;
    auto& observation_generation = workspace.observation_generation;
    auto& seed_count = workspace.seed_count;
    auto& candidate_evaluations = workspace.candidate_evaluations;
    auto& stop_reason = workspace.stop_reason;
    auto& deferred_expert = workspace.deferred_expert;
    auto& active = workspace.active;
    auto& donor_server = workspace.donor_server;
    auto& receiver_server = workspace.receiver_server;
    auto& target_move = workspace.target_move;
    auto& observation_coherent = workspace.observation_coherent;
    auto& effective_max_seeds = workspace.effective_max_seeds;
    auto& has_weight_sample = workspace.has_weight_sample;
    auto& global_compute_ns = workspace.global_compute_ns;
    auto& observed_global_compute_ns = workspace.observed_global_compute_ns;
    auto& observed_compute_routes = workspace.observed_compute_routes;
    auto& current_compute_routes = workspace.current_compute_routes;
    auto& fallback_weight_network_ns = workspace.fallback_weight_network_ns;
    auto& fallback_weight_bytes = workspace.fallback_weight_bytes;

    if (tid < kNumExperts) {
        counts[tid] = expert_counts[tid];
        used[tid] = 0;
    }
    for (int i = tid; i < kMaxCrossServerSeeds * kSeedFields; i += blockDim.x)
        seeds[i] = -1;
    for (int i = tid; i < kMaxCrossServerSeeds * kRanksPerServer; i += blockDim.x)
        rail_bytes[i] = 0;
    if (tid < kNumRanks) {
        assigned_tx[tid] = 0;
        assigned_rx[tid] = 0;
    }
    if (tid < kSeedSummaryFields)
        summary[tid] = -1;
    if (tid == 0) {
        effective_max_seeds = max_seeds;
        has_weight_sample = 0;
    }
    __syncthreads();

    if constexpr (kDeriveHeadroom) {
        if (tid == 0) {
            const int64_t* first = observations + compute_kind * observation_fields;
            observation_generation = first[2];
            observation_coherent = observation_generation > 0 ? 1 : 0;
            global_compute_ns = 0;
            observed_global_compute_ns = 0;
            observed_compute_routes = 0;
            current_compute_routes = 0;
            fallback_weight_network_ns = 0;
            fallback_weight_bytes = 0;
        }
        __syncthreads();
        if (tid < kNumRanks) {
            const int server = tid / kRanksPerServer;
            const int rail = tid % kRanksPerServer;
            const int64_t* own = observations + (tid * kNumProbeKinds + compute_kind) * observation_fields;
            int64_t tx_bytes = 0;
            int64_t rx_bytes = 0;
            for (int remote_server = 0; remote_server < kNumServers; ++remote_server) {
                if (remote_server == server)
                    continue;
                tx_bytes += dispatch_bytes[(tid * kNumProbeKinds + compute_kind) * kNumServers + remote_server];
                const int source_rank = remote_server * kRanksPerServer + rail;
                rx_bytes += dispatch_bytes[(source_rank * kNumProbeKinds + compute_kind) * kNumServers + server];
            }
            const bool joint_network_sample = network_bytes != dispatch_bytes;
            const int64_t directional_bytes = tx_bytes > rx_bytes ? tx_bytes : rx_bytes;
            const int64_t reported_network_bytes = joint_network_sample ? network_bytes[tid * kNumProbeKinds + compute_kind] : 0;
            const int64_t own_network_bytes = reported_network_bytes > directional_bytes ? reported_network_bytes : directional_bytes;
            if (own[0] <= 0 || own[1] <= 0 || own[2] != observation_generation || own[3] != 3 || tx_bytes < 0 || rx_bytes < 0 ||
                own_network_bytes <= 0 || (tx_bytes <= 0 && rx_bytes <= 0))
                atomicExch(&observation_coherent, 0);
            const bool persistent_weight_sample = observation_fields >= kProductionObservationFields && own[4] > 0 && own[5] > 0;
            const bool current_weight_sample_valid = observation_fields < kProductionObservationFields ||
                ((own[6] == 0 && own[7] == 0) || (own[6] > 0 && own[7] > 0 && own[6] <= own[1]));
            if (!current_weight_sample_valid)
                atomicExch(&observation_coherent, 0);
            const bool inline_weight_sample = observation_fields == 4 && own_network_bytes > (tx_bytes > rx_bytes ? tx_bytes : rx_bytes);
            if (persistent_weight_sample || inline_weight_sample)
                atomicExch(&has_weight_sample, 1);
        }
        __syncthreads();
        if (tid == 0 && observation_coherent) {
            for (int rank = 0; rank < kNumRanks; ++rank) {
                const int64_t* sample = observations + (rank * kNumProbeKinds + compute_kind) * observation_fields;
                observed_global_compute_ns = sample[0] > observed_global_compute_ns ? sample[0] : observed_global_compute_ns;
                if (observation_fields >= kProductionObservationFields && compute_kind == kMoeProbe) {
                    if (sample[8] <= 0 || (observed_compute_routes > 0 && sample[8] != observed_compute_routes)) {
                        observation_coherent = 0;
                    } else {
                        observed_compute_routes = sample[8];
                    }
                }
                if (observation_fields >= kProductionObservationFields && sample[4] > 0 && sample[5] > 0 &&
                    (fallback_weight_bytes == 0 || sample[5] * fallback_weight_network_ns < fallback_weight_bytes * sample[4])) {
                    fallback_weight_network_ns = sample[4];
                    fallback_weight_bytes = sample[5];
                }
            }
            current_compute_routes =
                probe_state != nullptr && compute_kind == kMoeProbe ? static_cast<int64_t>(probe_state->pending_moe_compute_routes) : 0;
            if (compute_kind == kMoeProbe && probe_state != nullptr && current_compute_routes <= 0)
                observation_coherent = 0;
            global_compute_ns = observed_global_compute_ns;
            if (observation_coherent && compute_kind == kMoeProbe && current_compute_routes > 0 && observed_compute_routes > 0) {
                global_compute_ns = observed_global_compute_ns * current_compute_routes / observed_compute_routes;
            }
        }
        __syncthreads();
        if (tid == 0) {
            if (!observation_coherent)
                effective_max_seeds = 0;
            else if (network_bytes != dispatch_bytes && !has_weight_sample)
                effective_max_seeds = max_seeds < 1 ? max_seeds : 1;
        }
        __syncthreads();
        if (tid < kNumRanks) {
            int64_t tx_capacity = 0;
            int64_t rx_capacity = 0;
            if (observation_coherent) {
                const int64_t* own = observations + (tid * kNumProbeKinds + compute_kind) * observation_fields;
                const bool production_sample = observation_fields >= kProductionObservationFields;
                const bool global_weight_history =
                    production_sample && has_weight_sample && fallback_weight_network_ns > 0 && fallback_weight_bytes > 0;
                if (global_weight_history) {
                    const int64_t overlap_target_ns = global_compute_ns * rho_numerator / rho_denominator;
                    const bool own_weight_history = own[4] > 0 && own[5] > 0;
                    const int64_t weight_network_ns = own_weight_history ? own[4] : fallback_weight_network_ns;
                    const int64_t weight_bytes = own_weight_history ? own[5] : fallback_weight_bytes;
                    const int64_t current_weight_bytes = own[7] > 0 ? own[7] : 0;
                    const int64_t signed_slack_ns = overlap_target_ns - own[1];
                    const int64_t measured_delta = signed_slack_ns * weight_bytes / weight_network_ns;
                    const int64_t path_delta = signed_slack_ns * path_bytes_per_ns;
                    const int64_t bounded_delta = signed_slack_ns >= 0 ? (measured_delta < path_delta ? measured_delta : path_delta)
                                                                       : (measured_delta > path_delta ? measured_delta : path_delta);
                    const int64_t target = current_weight_bytes + bounded_delta;
                    tx_capacity = target;
                    rx_capacity = target;
                } else if (!has_weight_sample) {
                    // The full network sample includes fused planning, packing,
                    // forwarding and barriers, so its bytes/time is not Weight
                    // throughput. Bootstrap one bounded seed from the remaining
                    // endpoint time, then close the loop with its real sample.
                    const int64_t overlap_target_ns = global_compute_ns * rho_numerator / rho_denominator;
                    const int64_t signed_slack_ns = overlap_target_ns - own[1];
                    const int64_t bootstrap_capacity = signed_slack_ns > 0 ? signed_slack_ns * path_bytes_per_ns : 0;
                    tx_capacity = bootstrap_capacity;
                    rx_capacity = bootstrap_capacity;
                }
                tx_capacity = tx_capacity > 0 ? tx_capacity : 0;
                rx_capacity = rx_capacity > 0 ? rx_capacity : 0;
                tx_capacity = tx_capacity < max_headroom_bytes ? tx_capacity : max_headroom_bytes;
                rx_capacity = rx_capacity < max_headroom_bytes ? rx_capacity : max_headroom_bytes;
            }
            derived_tx[tid] = tx_capacity;
            derived_rx[tid] = rx_capacity;
            derived_tx_headroom_bytes[tid] = tx_capacity;
            derived_rx_headroom_bytes[tid] = rx_capacity;
        }
        if (tid < kSeedControlFields) {
            const int64_t values[kSeedControlFields] = {
                compute_kind,
                observation_coherent ? observation_generation : 0,
                observation_coherent ? kNumRanks : 0,
                rho_numerator,
                -1,
                -1,
                -1,
                -1,
                observation_coherent ? global_compute_ns : 0,
                observation_coherent ? observed_global_compute_ns : 0,
                observation_coherent ? current_compute_routes : 0,
                observation_coherent ? observed_compute_routes : 0,
            };
            control[tid] = values[tid];
        }
        __syncthreads();
    }

    if (tid < kNumServers) {
        int64_t load = 0;
        const int expert_begin = tid * kNumExperts / kNumServers;
        const int expert_end = (tid + 1) * kNumExperts / kNumServers;
        for (int expert = expert_begin; expert < expert_end; ++expert)
            load += counts[expert];
        server_load[tid] = load;
        summary[tid] = load;
    }
    if (tid == 0) {
        seed_count = 0;
        candidate_evaluations = 0;
        stop_reason = kDeriveHeadroom && !observation_coherent ? kSeedEndpointBudget : -1;
        deferred_expert = -1;
    }
    __syncthreads();

    for (int iteration = 0; iteration < kMaxCrossServerSeeds; ++iteration) {
        if (tid == 0) {
            active = stop_reason < 0 && iteration < effective_max_seeds;
            if (active) {
                donor_server = 0;
                receiver_server = 0;
                for (int server = 1; server < kNumServers; ++server) {
                    if (server_load[server] > server_load[donor_server] ||
                        (server_load[server] == server_load[donor_server] && server < donor_server))
                        donor_server = server;
                    if (server_load[server] < server_load[receiver_server] ||
                        (server_load[server] == server_load[receiver_server] && server < receiver_server))
                        receiver_server = server;
                }
                const int64_t gap = server_load[donor_server] - server_load[receiver_server];
                if (gap <= 1) {
                    stop_reason = kSeedBalanced;
                    active = 0;
                } else {
                    if (!pair_fits_one_expert<kDeriveHeadroom>(donor_server,
                                                               receiver_server,
                                                               tx_headroom_bytes,
                                                               rx_headroom_bytes,
                                                               derived_tx,
                                                               derived_rx,
                                                               assigned_tx,
                                                               assigned_rx,
                                                               expert_weight_bytes,
                                                               admission_chunk_bytes)) {
                        int fallback_donor = -1;
                        int fallback_receiver = -1;
                        int64_t fallback_gap = 0;
                        for (int source = 0; source < kNumServers; ++source) {
                            for (int destination = 0; destination < kNumServers; ++destination) {
                                const int64_t candidate_gap = server_load[source] - server_load[destination];
                                if (source == destination || candidate_gap <= fallback_gap ||
                                    !pair_fits_one_expert<kDeriveHeadroom>(source,
                                                                           destination,
                                                                           tx_headroom_bytes,
                                                                           rx_headroom_bytes,
                                                                           derived_tx,
                                                                           derived_rx,
                                                                           assigned_tx,
                                                                           assigned_rx,
                                                                           expert_weight_bytes,
                                                                           admission_chunk_bytes))
                                    continue;
                                fallback_donor = source;
                                fallback_receiver = destination;
                                fallback_gap = candidate_gap;
                            }
                        }
                        if (fallback_donor < 0) {
                            stop_reason = kSeedEndpointBudget;
                            active = 0;
                        } else {
                            donor_server = fallback_donor;
                            receiver_server = fallback_receiver;
                        }
                    }
                    const int64_t selected_gap = server_load[donor_server] - server_load[receiver_server];
                    target_move = selected_gap / 2;
                    if constexpr (kDeriveHeadroom) {
                        if (active && seed_count == 0 && observation_coherent && global_compute_ns > 0) {
                            const int64_t donor_load = server_load[donor_server];
                            const int64_t predicted_compute_gain_ns = global_compute_ns * target_move / donor_load;
                            if (predicted_compute_gain_ns < kProbeMinPredictedComputeGainNs) {
                                stop_reason = kSeedNoMarginalGain;
                                active = 0;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (!active)
            break;

        int receiver_local_count = tid < kNumExperts ? counts[tid] : 0;
        if (tid < kNumExperts && source_expert_prefix != nullptr) {
            const int receiver_begin_rank = receiver_server * kRanksPerServer;
            const int receiver_end_rank = receiver_begin_rank + kRanksPerServer - 1;
            const int receiver_end = source_expert_prefix[receiver_end_rank * kNumExperts + tid];
            const int receiver_begin = receiver_begin_rank == 0 ? 0 : source_expert_prefix[(receiver_begin_rank - 1) * kNumExperts + tid];
            receiver_local_count = receiver_end - receiver_begin;
        }
        const bool candidate = tid < kNumExperts && tid / (kNumExperts / kNumServers) == donor_server && !used[tid] && counts[tid] > 0;
        int candidate_count = candidate ? 3 * counts[tid] + receiver_local_count : -1;
        int candidate_id = tid;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const int right_count = __shfl_down_sync(0xffffffffu, candidate_count, offset);
            const int right_id = __shfl_down_sync(0xffffffffu, candidate_id, offset);
            if (lane + offset < 32 && better_seed_candidate(right_count, right_id, candidate_count, candidate_id)) {
                candidate_count = right_count;
                candidate_id = right_id;
            }
        }
        if (lane == 0) {
            candidate_counts[warp] = candidate_count;
            candidate_ids[warp] = candidate_id;
        }
        __syncthreads();
        if (warp == 0) {
            candidate_count = lane < active_warps ? candidate_counts[lane] : -1;
            candidate_id = lane < active_warps ? candidate_ids[lane] : kNumExperts;
            for (int offset = 16; offset > 0; offset >>= 1) {
                const int right_count = __shfl_down_sync(0xffffffffu, candidate_count, offset);
                const int right_id = __shfl_down_sync(0xffffffffu, candidate_id, offset);
                if (lane + offset < 32 && better_seed_candidate(right_count, right_id, candidate_count, candidate_id)) {
                    candidate_count = right_count;
                    candidate_id = right_id;
                }
            }
            if (lane == 0) {
                candidate_counts[0] = candidate_count;
                candidate_ids[0] = candidate_id;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const int score = candidate_counts[0];
            const int expert = candidate_ids[0];
            const int count = score >= 0 && expert >= 0 && expert < kNumExperts ? counts[expert] : -1;
            if (count <= 0) {
                stop_reason = kSeedNoCandidate;
            } else {
                ++candidate_evaluations;
                const int64_t moved_routes = count < target_move ? count : target_move;
                const int64_t projected_donor = server_load[donor_server] - moved_routes;
                const int64_t projected_receiver = server_load[receiver_server] + moved_routes;
                int64_t previous_max = server_load[0];
                int64_t previous_min = server_load[0];
                int64_t previous_sumsq = 0;
                int64_t projected_max = 0;
                int64_t projected_min = INT64_MAX;
                int64_t projected_sumsq = 0;
                for (int server = 0; server < kNumServers; ++server) {
                    const int64_t previous = server_load[server];
                    const int64_t projected =
                        server == donor_server ? projected_donor : (server == receiver_server ? projected_receiver : previous);
                    previous_max = previous > previous_max ? previous : previous_max;
                    previous_min = previous < previous_min ? previous : previous_min;
                    previous_sumsq += previous * previous;
                    projected_max = projected > projected_max ? projected : projected_max;
                    projected_min = projected < projected_min ? projected : projected_min;
                    projected_sumsq += projected * projected;
                }
                const bool objective_improves = projected_max < previous_max ||
                    (projected_max == previous_max &&
                     (projected_max - projected_min < previous_max - previous_min ||
                      (projected_max - projected_min == previous_max - previous_min && projected_sumsq < previous_sumsq)));
                if (moved_routes <= 0 || !objective_improves) {
                    stop_reason = kSeedNoMarginalGain;
                } else {
                    for (int rank = 0; rank < kNumRanks; ++rank) {
                        trial_tx[rank] = assigned_tx[rank];
                        trial_rx[rank] = assigned_rx[rank];
                    }
                    for (int rail = 0; rail < kRanksPerServer; ++rail)
                        trial_rail[rail] = 0;

                    bool admitted = true;
                    for (int rail = 0; rail < kRanksPerServer; ++rail) {
                        const int source = donor_server * kRanksPerServer + rail;
                        const int destination = receiver_server * kRanksPerServer + rail;
                        const int64_t tx_capacity = kDeriveHeadroom ? derived_tx[source] : tx_headroom_bytes[source];
                        const int64_t rx_capacity = kDeriveHeadroom ? derived_rx[destination] : rx_headroom_bytes[destination];
                        const int64_t tx_residual = tx_capacity - trial_tx[source];
                        const int64_t rx_residual = rx_capacity - trial_rx[destination];
                        residual[rail] = tx_residual < rx_residual ? tx_residual : rx_residual;
                    }
                    const int64_t full_chunks = expert_weight_bytes / admission_chunk_bytes;
                    const int64_t tail = expert_weight_bytes % admission_chunk_bytes;

                    if (tail > 0) {
                        int best_rail = -1;
                        int64_t best_utilization_numerator = 0;
                        int64_t best_utilization_denominator = 1;
                        for (int rail = 0; rail < kRanksPerServer; ++rail) {
                            if (residual[rail] < tail)
                                continue;
                            int64_t remaining_slots = 0;
                            for (int candidate = 0; candidate < kRanksPerServer; ++candidate) {
                                remaining_slots += (residual[candidate] - (candidate == rail ? tail : 0)) / admission_chunk_bytes;
                            }
                            if (remaining_slots < full_chunks)
                                continue;
                            const int source = donor_server * kRanksPerServer + rail;
                            const int destination = receiver_server * kRanksPerServer + rail;
                            const int64_t projected_tx = trial_tx[source] + tail;
                            const int64_t projected_rx = trial_rx[destination] + tail;
                            int64_t utilization_numerator = projected_tx;
                            const int64_t tx_capacity = kDeriveHeadroom ? derived_tx[source] : tx_headroom_bytes[source];
                            const int64_t rx_capacity = kDeriveHeadroom ? derived_rx[destination] : rx_headroom_bytes[destination];
                            int64_t utilization_denominator = tx_capacity;
                            if (projected_rx * utilization_denominator > utilization_numerator * rx_capacity) {
                                utilization_numerator = projected_rx;
                                utilization_denominator = rx_capacity;
                            }
                            const int64_t left = utilization_numerator * best_utilization_denominator;
                            const int64_t right = best_utilization_numerator * utilization_denominator;
                            if (best_rail < 0 || left < right || (left == right && rail < best_rail)) {
                                best_rail = rail;
                                best_utilization_numerator = utilization_numerator;
                                best_utilization_denominator = utilization_denominator;
                            }
                        }
                        if (best_rail < 0) {
                            admitted = false;
                        } else {
                            const int source = donor_server * kRanksPerServer + best_rail;
                            const int destination = receiver_server * kRanksPerServer + best_rail;
                            trial_tx[source] += tail;
                            trial_rx[destination] += tail;
                            trial_rail[best_rail] += tail;
                            residual[best_rail] -= tail;
                        }
                    }

                    int64_t total_slots = 0;
                    for (int rail = 0; rail < kRanksPerServer; ++rail) {
                        available_slots[rail] = residual[rail] / admission_chunk_bytes;
                        total_slots += available_slots[rail];
                    }
                    if (admitted && total_slots < full_chunks)
                        admitted = false;
                    int64_t assigned_full_chunks = 0;
                    if (admitted) {
                        for (int rail = 0; rail < kRanksPerServer; ++rail) {
                            assigned_chunks[rail] = full_chunks > 0 ? full_chunks * available_slots[rail] / total_slots : 0;
                            assigned_full_chunks += assigned_chunks[rail];
                            const int64_t amount = assigned_chunks[rail] * admission_chunk_bytes;
                            const int source = donor_server * kRanksPerServer + rail;
                            const int destination = receiver_server * kRanksPerServer + rail;
                            trial_tx[source] += amount;
                            trial_rx[destination] += amount;
                            trial_rail[rail] += amount;
                        }
                    }

                    int64_t remaining_chunks = full_chunks - assigned_full_chunks;
                    while (admitted && remaining_chunks > 0) {
                        int best_rail = -1;
                        int64_t best_utilization_numerator = 0;
                        int64_t best_utilization_denominator = 1;
                        int64_t best_rail_bytes = 0;
                        for (int rail = 0; rail < kRanksPerServer; ++rail) {
                            if (assigned_chunks[rail] >= available_slots[rail])
                                continue;
                            const int source = donor_server * kRanksPerServer + rail;
                            const int destination = receiver_server * kRanksPerServer + rail;
                            const int64_t projected_tx = trial_tx[source] + admission_chunk_bytes;
                            const int64_t projected_rx = trial_rx[destination] + admission_chunk_bytes;
                            int64_t utilization_numerator = projected_tx;
                            const int64_t tx_capacity = kDeriveHeadroom ? derived_tx[source] : tx_headroom_bytes[source];
                            const int64_t rx_capacity = kDeriveHeadroom ? derived_rx[destination] : rx_headroom_bytes[destination];
                            int64_t utilization_denominator = tx_capacity;
                            if (projected_rx * utilization_denominator > utilization_numerator * rx_capacity) {
                                utilization_numerator = projected_rx;
                                utilization_denominator = rx_capacity;
                            }
                            const int64_t projected_rail_bytes = trial_rail[rail] + admission_chunk_bytes;
                            const int64_t left = utilization_numerator * best_utilization_denominator;
                            const int64_t right = best_utilization_numerator * utilization_denominator;
                            if (best_rail < 0 || left < right ||
                                (left == right &&
                                 (projected_rail_bytes < best_rail_bytes ||
                                  (projected_rail_bytes == best_rail_bytes && rail < best_rail)))) {
                                best_rail = rail;
                                best_utilization_numerator = utilization_numerator;
                                best_utilization_denominator = utilization_denominator;
                                best_rail_bytes = projected_rail_bytes;
                            }
                        }
                        if (best_rail < 0) {
                            admitted = false;
                            break;
                        }
                        const int source = donor_server * kRanksPerServer + best_rail;
                        const int destination = receiver_server * kRanksPerServer + best_rail;
                        trial_tx[source] += admission_chunk_bytes;
                        trial_rx[destination] += admission_chunk_bytes;
                        trial_rail[best_rail] += admission_chunk_bytes;
                        ++assigned_chunks[best_rail];
                        --remaining_chunks;
                    }

                    if (!admitted) {
                        deferred_expert = expert;
                        stop_reason = kSeedEndpointBudget;
                    } else {
                        for (int rank = 0; rank < kNumRanks; ++rank) {
                            assigned_tx[rank] = trial_tx[rank];
                            assigned_rx[rank] = trial_rx[rank];
                        }
                        const int row = seed_count++;
                        seeds[row * kSeedFields + 0] = expert;
                        seeds[row * kSeedFields + 1] = donor_server;
                        seeds[row * kSeedFields + 2] = receiver_server;
                        seeds[row * kSeedFields + 3] = moved_routes;
                        seeds[row * kSeedFields + 4] = expert_weight_bytes;
                        for (int rail = 0; rail < kRanksPerServer; ++rail)
                            rail_bytes[row * kRanksPerServer + rail] = trial_rail[rail];
                        used[expert] = 1;
                        server_load[donor_server] = projected_donor;
                        server_load[receiver_server] = projected_receiver;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (stop_reason < 0)
            stop_reason = kSeedLimit;
        for (int server = 0; server < kNumServers; ++server)
            summary[kSeedSummaryAfterOffset + server] = server_load[server];
        summary[kSeedSummaryCount] = seed_count;
        summary[kSeedSummaryEvaluations] = candidate_evaluations;
        summary[kSeedSummaryStopReason] = stop_reason;
        summary[kSeedSummaryDeferredExpert] = deferred_expert;
    }
    if (tid < kNumRanks) {
        assigned_tx_bytes[tid] = assigned_tx[tid];
        assigned_rx_bytes[tid] = assigned_rx[tid];
    }
}

template <bool kDeriveHeadroom>
__global__ void build_cross_server_seed_plan(const int* expert_counts,
                                             const int64_t* tx_headroom_bytes,
                                             const int64_t* rx_headroom_bytes,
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
                                             int64_t* derived_tx_headroom_bytes,
                                             int64_t* derived_rx_headroom_bytes,
                                             int64_t* seeds,
                                             int64_t* rail_bytes,
                                             int64_t* assigned_tx_bytes,
                                             int64_t* assigned_rx_bytes,
                                             int64_t* summary,
                                             int64_t* control) {
    __shared__ CrossServerSeedWorkspace workspace;
    build_cross_server_seed_plan_device<kDeriveHeadroom>(expert_counts,
                                                         nullptr,
                                                         tx_headroom_bytes,
                                                         rx_headroom_bytes,
                                                         observations,
                                                         dispatch_bytes,
                                                         network_bytes,
                                                         observation_fields,
                                                         compute_kind,
                                                         rho_numerator,
                                                         rho_denominator,
                                                         path_bytes_per_ns,
                                                         max_headroom_bytes,
                                                         expert_weight_bytes,
                                                         admission_chunk_bytes,
                                                         max_seeds,
                                                         derived_tx_headroom_bytes,
                                                         derived_rx_headroom_bytes,
                                                         seeds,
                                                         rail_bytes,
                                                         assigned_tx_bytes,
                                                         assigned_rx_bytes,
                                                         summary,
                                                         control,
                                                         nullptr,
                                                         workspace);
}

// Diagnostics-only form of the observed controller. Production fuses this
// device routine into build_server_local_plan and supplies the source prefix;
// keep the same input here without adding placement or materialization work.
__global__ void build_observed_cross_server_seed_plan_from_snapshot(const int* expert_counts,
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
                                                                    int64_t* derived_tx_headroom_bytes,
                                                                    int64_t* derived_rx_headroom_bytes,
                                                                    int64_t* seeds,
                                                                    int64_t* rail_bytes,
                                                                    int64_t* assigned_tx_bytes,
                                                                    int64_t* assigned_rx_bytes,
                                                                    int64_t* summary,
                                                                    int64_t* control) {
    __shared__ CrossServerSeedWorkspace workspace;
    build_cross_server_seed_plan_device<true>(expert_counts,
                                              source_expert_prefix,
                                              nullptr,
                                              nullptr,
                                              observations,
                                              dispatch_bytes,
                                              network_bytes,
                                              observation_fields,
                                              compute_kind,
                                              rho_numerator,
                                              rho_denominator,
                                              path_bytes_per_ns,
                                              max_headroom_bytes,
                                              expert_weight_bytes,
                                              admission_chunk_bytes,
                                              max_seeds,
                                              derived_tx_headroom_bytes,
                                              derived_rx_headroom_bytes,
                                              seeds,
                                              rail_bytes,
                                              assigned_tx_bytes,
                                              assigned_rx_bytes,
                                              summary,
                                              control,
                                              nullptr,
                                              workspace);
}

// Each block counts a disjoint set of live routes. A short input needs
// only one block, which writes every output bin (including the empty case).
// Longer inputs merge one subtotal per nonempty bin and block.
template <typename Id>
__global__ void live_counts_kernel(const Id* ids, int routes, int* output) {
    __shared__ int bins[kNumExperts];
    for (int e = threadIdx.x; e < kNumExperts; e += blockDim.x)
        bins[e] = 0;
    __syncthreads();
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < routes; i += gridDim.x * blockDim.x) {
        const Id id = ids[i];
        // Check in the caller's width: e.g. int64(2**32) is not expert 0.
        if (id >= 0 && id < kNumExperts)
            atomicAdd(&bins[static_cast<int>(id)], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kNumExperts; e += blockDim.x) {
        const int count = bins[e];
        if (gridDim.x == 1)
            output[e] = count;
        else if (count != 0)
            atomicAdd(output + e, count);
    }
}

template <bool WriteHistogram>
__global__ void serial_histogram_and_ordinal(
    const int64_t* topk_idx, int* tokens_per_expert, int* local_ordinal, int routes_per_rank, int input_source_stride) {
    const int input_src = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int running[kNumExperts];
    __shared__ int warp_counts[kWarps][kNumExperts];

    for (int e = tid; e < kNumExperts; e += kThreads)
        running[e] = 0;
    __syncthreads();

    const auto* src_topk = topk_idx + static_cast<int64_t>(input_src) * input_source_stride;
    auto* src_ordinal = local_ordinal + static_cast<int64_t>(input_src) * routes_per_rank;

    for (int chunk = 0; chunk < routes_per_rank; chunk += kThreads) {
        for (int i = tid; i < kWarps * kNumExperts; i += kThreads)
            reinterpret_cast<int*>(warp_counts)[i] = 0;
        __syncthreads();

        const int route_idx = chunk + tid;
        const unsigned active = __ballot_sync(0xffffffffu, route_idx < routes_per_rank);
        int expert = -1;
        unsigned peers = 0;
        int within_warp = 0;
        if (route_idx < routes_per_rank) {
            expert = static_cast<int>(src_topk[route_idx]);
            peers = __match_any_sync(active, expert);
            const unsigned lanes_before = lane == 0 ? 0u : ((1u << lane) - 1u);
            within_warp = __popc(peers & lanes_before);
            if (within_warp == 0 && expert >= 0 && expert < kNumExperts)
                atomicAdd(&warp_counts[warp][expert], __popc(peers));
        }
        __syncthreads();

        if (route_idx < routes_per_rank && expert >= 0 && expert < kNumExperts) {
            int ordinal = running[expert] + within_warp;
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
                ordinal += w < warp ? warp_counts[w][expert] : 0;
            src_ordinal[route_idx] = ordinal;
        } else if (route_idx < routes_per_rank) {
            src_ordinal[route_idx] = 0;
        }
        __syncthreads();

        if (tid < kNumExperts) {
            int count = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
                count += warp_counts[w][tid];
            running[tid] += count;
        }
        __syncthreads();
    }

    if constexpr (WriteHistogram) {
        for (int e = tid; e < kNumExperts; e += kThreads)
            tokens_per_expert[input_src * kNumExperts + e] = running[e];
    }
}

// Each source is split into contiguous route intervals. The first kNumExperts
// ordinal words of an interval temporarily carry both that interval's count
// and the original within-interval ordinal.  The interval owns those words,
// so this needs neither atomics nor a separate O(blocks * experts) workspace.
template <bool WriteHistogram>
__global__ void segmented_histogram_and_ordinal(
    const int64_t* topk_idx, int* local_ordinal, int routes_per_rank, int input_source_stride, int histogram_blocks) {
    const int segment = static_cast<int>(blockIdx.x);
    const int input_src = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int segment_begin = segment * kHistogramSegmentRoutes;
    const int segment_end = segment + 1 == histogram_blocks ? routes_per_rank : segment_begin + kHistogramSegmentRoutes;

    __shared__ int running[kNumExperts];
    __shared__ int warp_counts[kWarps][kNumExperts];

    if (tid < kNumExperts)
        running[tid] = 0;
    __syncthreads();

    const auto* src_topk = topk_idx + static_cast<int64_t>(input_src) * input_source_stride;
    auto* src_ordinal = local_ordinal + static_cast<int64_t>(input_src) * routes_per_rank;

    for (int chunk = segment_begin; chunk < segment_end; chunk += kThreads) {
        for (int i = tid; i < kWarps * kNumExperts; i += kThreads)
            reinterpret_cast<int*>(warp_counts)[i] = 0;
        __syncthreads();

        const int route_idx = chunk + tid;
        const unsigned active = __ballot_sync(0xffffffffu, route_idx < segment_end);
        int expert = -1;
        unsigned peers = 0;
        int within_warp = 0;
        if (route_idx < segment_end) {
            expert = static_cast<int>(src_topk[route_idx]);
            peers = __match_any_sync(active, expert);
            const unsigned lanes_before = lane == 0 ? 0u : ((1u << lane) - 1u);
            within_warp = __popc(peers & lanes_before);
            if (within_warp == 0 && expert >= 0 && expert < kNumExperts)
                atomicAdd(&warp_counts[warp][expert], __popc(peers));
        }
        __syncthreads();

        if (route_idx < segment_end && expert >= 0 && expert < kNumExperts) {
            int ordinal = running[expert] + within_warp;
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
                ordinal += w < warp ? warp_counts[w][expert] : 0;
            src_ordinal[route_idx] = ordinal;
        } else if (route_idx < segment_end) {
            src_ordinal[route_idx] = 0;
        }
        __syncthreads();

        if (tid < kNumExperts) {
            int count = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
                count += warp_counts[w][tid];
            running[tid] += count;
        }
        __syncthreads();
    }

    if (tid < kNumExperts) {
        const int scratch_route = segment_begin + tid;
        src_ordinal[scratch_route] =
            (static_cast<uint32_t>(running[tid]) << kPackedOrdinalBits) | (src_ordinal[scratch_route] & kPackedOrdinalMask);
    }
}

template <bool WriteHistogram>
__global__ void prefix_segment_histograms(int* tokens_per_expert, int* local_ordinal, int routes_per_rank, int histogram_blocks) {
    const int input_src = static_cast<int>(blockIdx.x);
    const int expert = static_cast<int>(threadIdx.x);
    auto* src_ordinal = local_ordinal + static_cast<int64_t>(input_src) * routes_per_rank;

    int prefix = 0;
    for (int segment = 0; segment < histogram_blocks; ++segment) {
        const int segment_begin = segment * kHistogramSegmentRoutes;
        const uint32_t packed = static_cast<uint32_t>(src_ordinal[segment_begin + expert]);
        src_ordinal[segment_begin + expert] = (static_cast<uint32_t>(prefix) << kPackedOrdinalBits) | (packed & kPackedOrdinalMask);
        prefix += packed >> kPackedOrdinalBits;
    }
    if constexpr (WriteHistogram)
        tokens_per_expert[input_src * kNumExperts + expert] = prefix;
}

void launch_histogram_and_ordinal(const int64_t* topk_idx,
                                  int num_sources,
                                  int* tokens_per_expert,
                                  int* local_ordinal,
                                  int routes_per_rank,
                                  int input_source_stride,
                                  cudaStream_t stream) {
    const int available_blocks = routes_per_rank / kHistogramSegmentRoutes;
    const int histogram_blocks = available_blocks < kHistogramMaxBlocks ? available_blocks : kHistogramMaxBlocks;
    if (histogram_blocks <= 1) {
        serial_histogram_and_ordinal<true>
            <<<num_sources, kThreads, 0, stream>>>(topk_idx, tokens_per_expert, local_ordinal, routes_per_rank, input_source_stride);
        return;
    }

    const dim3 segmented_grid(histogram_blocks, num_sources);
    segmented_histogram_and_ordinal<true>
        <<<segmented_grid, kThreads, 0, stream>>>(topk_idx, local_ordinal, routes_per_rank, input_source_stride, histogram_blocks);
    prefix_segment_histograms<true>
        <<<num_sources, kNumExperts, 0, stream>>>(tokens_per_expert, local_ordinal, routes_per_rank, histogram_blocks);
}

void launch_local_ordinal_impl(const int64_t* local_topk_idx, int num_tokens, int* local_ordinal, cudaStream_t stream) {
    const int routes_per_rank = num_tokens * kTopK;
    const int available_blocks = routes_per_rank / kHistogramSegmentRoutes;
    const int histogram_blocks = available_blocks < kHistogramMaxBlocks ? available_blocks : kHistogramMaxBlocks;
    if (histogram_blocks <= 1) {
        serial_histogram_and_ordinal<false>
            <<<1, kThreads, 0, stream>>>(local_topk_idx, nullptr, local_ordinal, routes_per_rank, routes_per_rank);
        return;
    }

    const dim3 segmented_grid(histogram_blocks, 1);
    segmented_histogram_and_ordinal<false>
        <<<segmented_grid, kThreads, 0, stream>>>(local_topk_idx, local_ordinal, routes_per_rank, routes_per_rank, histogram_blocks);
    prefix_segment_histograms<false><<<1, kNumExperts, 0, stream>>>(nullptr, local_ordinal, routes_per_rank, histogram_blocks);
}

__global__ void gather_expert_totals_from_ipc(void** count_buffer_ptrs, int64_t plan_reserve_offset, int* expert_totals) {
    const int expert = static_cast<int>(threadIdx.x);
    int total = 0;
    for (int src = 0; src < kNumRanks; ++src) {
        const int source_lane = src % kRanksPerServer;
        const int source_server = src / kRanksPerServer;
        const auto* reserve =
            reinterpret_cast<const IpcPlanReserveView*>(static_cast<const uint8_t*>(count_buffer_ptrs[source_lane]) + plan_reserve_offset);
        total += reserve->sources[source_server].counts[expert];
    }
    expert_totals[expert] = total;
}

__device__ void initialize_final_server_placement(const int* expert_total,
                                                  const int64_t* cross_server_seeds,
                                                  bool apply_cross_server_seeds,
                                                  int* alloc_prefix,
                                                  int* group_tokens,
                                                  int& seed_move_valid,
                                                  int& waterfill_valid) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kNumExperts * kNumRanks; i += blockDim.x)
        alloc_prefix[i] = 0;
    // Every warp must finish clearing the shared placement before rank lanes
    // publish home allocations into the same array. Without this barrier a
    // late clearing warp can erase an already-published expert row.
    __syncthreads();
    if (tid < kNumRanks) {
        int load = 0;
        for (int local = 0; local < kLocalExperts; ++local) {
            const int expert = tid * kLocalExperts + local;
            const int rows = expert_total[expert];
            alloc_prefix[expert * kNumRanks + tid] = rows;
            load += rows;
        }
        group_tokens[tid] = load;
    }
    if (tid == 0) {
        seed_move_valid = apply_cross_server_seeds ? 0 : 1;
        waterfill_valid = 1;
    }
    __syncthreads();

    if (tid == 0 && apply_cross_server_seeds) {
        for (int seed = 0; seed < kMaxCrossServerSeeds; ++seed) {
            const auto* row = cross_server_seeds + seed * kSeedFields;
            const int expert = static_cast<int>(row[0]);
            const int source_server = static_cast<int>(row[1]);
            const int destination_server = static_cast<int>(row[2]);
            int moved = static_cast<int>(row[3]);
            if (expert < 0)
                break;
            if (moved <= 0 || source_server < 0 || source_server >= kNumServers || destination_server < 0 ||
                destination_server >= kNumServers || source_server == destination_server ||
                expert / (kLocalExperts * kRanksPerServer) != source_server) {
                waterfill_valid = 0;
                continue;
            }
            const int source_rank = expert / kLocalExperts;
            const int destination_rank = destination_server * kRanksPerServer + expert % kRanksPerServer;
            const int available = alloc_prefix[expert * kNumRanks + source_rank];
            moved = moved < available ? moved : available;
            if (moved <= 0) {
                waterfill_valid = 0;
                continue;
            }
            alloc_prefix[expert * kNumRanks + source_rank] -= moved;
            alloc_prefix[expert * kNumRanks + destination_rank] += moved;
            group_tokens[source_rank] -= moved;
            group_tokens[destination_rank] += moved;
            seed_move_valid = 1;
        }
    }
    __syncthreads();
}

__device__ void balance_final_server_placement(int* alloc_prefix,
                                               int* group_tokens,
                                               int* balance,
                                               int* migration,
                                               int* initial_alloc,
                                               int* incoming_alloc,
                                               int* waterfill_steps_per_rank,
                                               bool apply_cross_server_seeds,
                                               int& waterfill_valid) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kNumRanks * kNumRanks; i += blockDim.x)
        migration[i] = 0;
    for (int i = tid; i < kNumExperts * kNumRanks; i += blockDim.x)
        initial_alloc[i] = alloc_prefix[i];
    if (tid < kNumRanks)
        waterfill_steps_per_rank[tid] = 0;
    __syncthreads();

    if (!apply_cross_server_seeds) {
        // This is MoonEP's original receiver-first waterfill. Keep the
        // no-seed path byte-for-byte equivalent at the placement boundary;
        // the generalized path below is only needed for imported experts.
        // Each server owns disjoint balance and migration rows.
        if (tid < kNumServers) {
            const int server = tid;
            const int rank_begin = server * kRanksPerServer;
            int server_tokens = 0;
            for (int local = 0; local < kRanksPerServer; ++local)
                server_tokens += group_tokens[rank_begin + local];
            const int capacity = server_tokens / kRanksPerServer;
            const int remainder = server_tokens - capacity * kRanksPerServer;
            for (int local = 0; local < kRanksPerServer; ++local) {
                const int rank = rank_begin + local;
                balance[rank] = group_tokens[rank] - capacity - (local < remainder ? 1 : 0);
            }

            while (true) {
                int donor = -1;
                int surplus = 0;
                int receiver = -1;
                int deficit = 0;
                for (int local = 0; local < kRanksPerServer; ++local) {
                    const int rank = rank_begin + local;
                    if (balance[rank] > surplus || (balance[rank] == surplus && balance[rank] > 0 && rank < donor)) {
                        donor = rank;
                        surplus = balance[rank];
                    }
                    if (balance[rank] < deficit || (balance[rank] == deficit && balance[rank] < 0 && rank < receiver)) {
                        receiver = rank;
                        deficit = balance[rank];
                    }
                }
                if (surplus <= 0)
                    break;
                const int move = -deficit;
                migration[donor * kNumRanks + receiver] += move;
                balance[donor] -= move;
                balance[receiver] = 0;
            }
        }
        __syncthreads();

        // The migration matrix has one independent row per owner. Keep the
        // exact receiver-first greedy policy within each row, but process all
        // owners in parallel instead of serializing them on thread 0.
        if (tid < kNumRanks) {
            const int owner = tid;
            const int rank_begin = (owner / kRanksPerServer) * kRanksPerServer;
            int quotas[kRanksPerServer];
            int remaining[kLocalExperts];
            for (int target_local = 0; target_local < kRanksPerServer; ++target_local)
                quotas[target_local] = migration[owner * kNumRanks + rank_begin + target_local];
            for (int local_expert = 0; local_expert < kLocalExperts; ++local_expert) {
                const int expert = owner * kLocalExperts + local_expert;
                remaining[local_expert] = initial_alloc[expert * kNumRanks + owner];
            }

            while (true) {
                int target_local = -1;
                int max_quota = 0;
                for (int candidate = 0; candidate < kRanksPerServer; ++candidate) {
                    if (quotas[candidate] > max_quota ||
                        (quotas[candidate] == max_quota && quotas[candidate] > 0 && candidate < target_local)) {
                        target_local = candidate;
                        max_quota = quotas[candidate];
                    }
                }
                if (max_quota <= 0)
                    break;

                int selected_local_expert = -1;
                int max_remaining = 0;
                for (int local_expert = 0; local_expert < kLocalExperts; ++local_expert) {
                    if (remaining[local_expert] > max_remaining ||
                        (remaining[local_expert] == max_remaining && remaining[local_expert] > 0 && local_expert < selected_local_expert)) {
                        selected_local_expert = local_expert;
                        max_remaining = remaining[local_expert];
                    }
                }
                if (selected_local_expert < 0) {
                    atomicExch(&waterfill_valid, 0);
                    break;
                }

                const int move = max_remaining < max_quota ? max_remaining : max_quota;
                const int expert = owner * kLocalExperts + selected_local_expert;
                const int target = rank_begin + target_local;
                alloc_prefix[expert * kNumRanks + target] += move;
                alloc_prefix[expert * kNumRanks + owner] -= move;
                remaining[selected_local_expert] -= move;
                quotas[target_local] -= move;
                ++waterfill_steps_per_rank[owner];
            }
        }
        __syncthreads();

        if (tid < kNumRanks) {
            int load = 0;
            for (int expert = 0; expert < kNumExperts; ++expert)
                load += alloc_prefix[expert * kNumRanks + tid];
            group_tokens[tid] = load;
        }
        __syncthreads();
        return;
    }

    // Imported experts change the values, not the server-local ownership of
    // these rows; build all server quota matrices concurrently as well.
    if (tid < kNumServers) {
        const int server = tid;
        const int rank_begin = server * kRanksPerServer;
        int server_tokens = 0;
        for (int local = 0; local < kRanksPerServer; ++local)
            server_tokens += group_tokens[rank_begin + local];
        const int capacity = server_tokens / kRanksPerServer;
        const int remainder = server_tokens % kRanksPerServer;
        for (int local = 0; local < kRanksPerServer; ++local) {
            const int rank = rank_begin + local;
            balance[rank] = group_tokens[rank] - capacity - (local < remainder ? 1 : 0);
        }
        while (true) {
            int donor = -1;
            int receiver = -1;
            int surplus = 0;
            int deficit = 0;
            for (int local = 0; local < kRanksPerServer; ++local) {
                const int rank = rank_begin + local;
                if (balance[rank] > surplus || (balance[rank] == surplus && surplus > 0 && rank < donor)) {
                    donor = rank;
                    surplus = balance[rank];
                }
                if (balance[rank] < deficit || (balance[rank] == deficit && deficit < 0 && rank < receiver)) {
                    receiver = rank;
                    deficit = balance[rank];
                }
            }
            if (donor < 0 || receiver < 0 || surplus <= 0 || deficit >= 0)
                break;
            const int move = surplus < -deficit ? surplus : -deficit;
            migration[donor * kNumRanks + receiver] += move;
            balance[donor] -= move;
            balance[receiver] += move;
        }
    }
    __syncthreads();

    // Donor decisions must read a stable owner column. Applying incoming rows
    // directly to alloc_prefix races the target owner's scan and makes an
    // otherwise identical plan depend on warp scheduling across GPUs. Collect
    // incoming rows separately and merge them after every donor is finished.
    for (int i = tid; i < kNumExperts * kNumRanks; i += blockDim.x)
        incoming_alloc[i] = 0;
    __syncthreads();

    if (tid < kNumRanks) {
        const int owner = tid;
        const int rank_begin = (owner / kRanksPerServer) * kRanksPerServer;
        const int rank_end = rank_begin + kRanksPerServer;
        int steps = 0;
        while (true) {
            int target = -1;
            int max_quota = 0;
            // Migration quotas are constructed independently per NVLink
            // domain, so columns belonging to other servers are always zero.
            for (int candidate = rank_begin; candidate < rank_end; ++candidate) {
                const int quota = migration[owner * kNumRanks + candidate];
                if (quota > max_quota || (quota == max_quota && quota > 0 && candidate < target)) {
                    target = candidate;
                    max_quota = quota;
                }
            }
            if (target < 0 || max_quota <= 0)
                break;
            if (++steps > kNumExperts * kRanksPerServer) {
                atomicExch(&waterfill_valid, 0);
                break;
            }

            int selected_expert = -1;
            int selected_rows = 0;
            bool selected_reuses_slot = false;
            for (int expert = 0; expert < kNumExperts; ++expert) {
                const int rows = alloc_prefix[expert * kNumRanks + owner];
                if (rows <= 0)
                    continue;
                const bool target_has = initial_alloc[expert * kNumRanks + target] > 0;
                if ((target_has && !selected_reuses_slot) ||
                    (target_has == selected_reuses_slot &&
                     (rows > selected_rows || (rows == selected_rows && rows > 0 && expert < selected_expert)))) {
                    selected_expert = expert;
                    selected_rows = rows;
                    selected_reuses_slot = target_has;
                }
            }
            if (selected_expert < 0) {
                atomicExch(&waterfill_valid, 0);
                break;
            }
            const int move = selected_rows < max_quota ? selected_rows : max_quota;
            alloc_prefix[selected_expert * kNumRanks + owner] -= move;
            atomicAdd(&incoming_alloc[target * kNumExperts + selected_expert], move);
            migration[owner * kNumRanks + target] -= move;
        }
        waterfill_steps_per_rank[owner] = steps;
    }
    __syncthreads();

    for (int i = tid; i < kNumExperts * kNumRanks; i += blockDim.x) {
        const int rank = i / kNumExperts;
        const int expert = i % kNumExperts;
        alloc_prefix[expert * kNumRanks + rank] += incoming_alloc[i];
        incoming_alloc[i] = -1;
    }
    __syncthreads();

    if (tid < kNumRanks) {
        int load = 0;
        for (int expert = 0; expert < kNumExperts; ++expert)
            load += alloc_prefix[expert * kNumRanks + tid];
        group_tokens[tid] = load;
    }
    __syncthreads();
}

template <bool kCountsFromIpc>
__global__ void build_server_local_plan(const int* tokens_per_expert,
                                        void** count_buffer_ptrs,
                                        int64_t plan_reserve_offset,
                                        int* tokens_per_expert_prefix,
                                        int* alloc_prefix,
                                        int* initial_alloc,
                                        int* expert_slot,
                                        int* slot_count,
                                        int* slot_begin,
                                        int* grouped_mm_offsets,
                                        int* replica_expert,
                                        int* slot_expert,
                                        int* num_tokens_per_rank,
                                        int* num_tokens_per_rdma_rank,
                                        int* num_tokens_per_exec_expert,
                                        int num_sources,
                                        int source_rank_base,
                                        int token_padding,
                                        int64_t* cross_server_seeds,
                                        int64_t* cross_server_seed_rail_bytes,
                                        int64_t* cross_server_assigned_tx_bytes,
                                        int64_t* cross_server_assigned_rx_bytes,
                                        int64_t* cross_server_seed_summary,
                                        const int64_t* cross_server_observations,
                                        const int64_t* cross_server_dispatch_bytes,
                                        const int64_t* cross_server_network_bytes,
                                        int cross_server_observation_fields,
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
                                        float group_copy_rows = 0.f,
                                        float group_fixed_rows = 0.f,
                                        int group_alignment = 256,
                                        int resident_prefix = 0) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int expert_total[kNumExperts];
    __shared__ int group_tokens[kNumRanks];
    __shared__ int balance[kNumRanks];
    __shared__ int migration[kNumRanks][kNumRanks];
    __shared__ int pre_seed_max_rank_load;
    __shared__ int remote_slot_count[kNumRanks];
    __shared__ int waterfill_steps_per_rank[kNumRanks];
    __shared__ int seed_move_valid;
    __shared__ int waterfill_valid;
    __shared__ int has_seed_candidate;
    __shared__ int seed_admitted;
    __shared__ int seed_pre_rejected;
    __shared__ CrossServerSeedWorkspace cross_server_workspace;

    if (tid < kNumExperts) {
        int prefix = 0;
        for (int src = 0; src < kNumRanks; ++src) {
            int count;
            count = tokens_per_expert[src * kNumExperts + tid];
            prefix += count;
            tokens_per_expert_prefix[src * kNumExperts + tid] = prefix;
        }
        expert_total[tid] = prefix;
    }

    for (int i = tid; i < kNumRanks * kNumExperts; i += blockDim.x)
        expert_slot[i] = -1;
    for (int i = tid; i < kNumRanks * kNumSlots; i += blockDim.x)
        slot_expert[i] = -1;
    for (int i = tid; i < kNumRanks * kReplicaSlots; i += blockDim.x)
        replica_expert[i] = -1;
    for (int i = tid; i < num_sources * kNumRanks; i += blockDim.x)
        num_tokens_per_rank[i] = 0;
    for (int i = tid; i < num_sources * kNumServers; i += blockDim.x)
        num_tokens_per_rdma_rank[i] = 0;
    for (int i = tid; i < num_sources * kNumRanks * kNumSlots; i += blockDim.x)
        num_tokens_per_exec_expert[i] = 0;
    __syncthreads();

    if constexpr (kCountsFromIpc) {
        build_cross_server_seed_plan_device<true>(expert_total,
                                                  tokens_per_expert_prefix,
                                                  nullptr,
                                                  nullptr,
                                                  cross_server_observations,
                                                  cross_server_dispatch_bytes,
                                                  cross_server_network_bytes,
                                                  cross_server_observation_fields,
                                                  cross_server_compute_kind,
                                                  cross_server_rho_numerator,
                                                  cross_server_rho_denominator,
                                                  cross_server_path_bytes_per_ns,
                                                  cross_server_max_headroom_bytes,
                                                  cross_server_expert_weight_bytes,
                                                  cross_server_admission_chunk_bytes,
                                                  cross_server_max_seeds,
                                                  cross_server_tx_headroom_bytes,
                                                  cross_server_rx_headroom_bytes,
                                                  cross_server_seeds,
                                                  cross_server_seed_rail_bytes,
                                                  cross_server_assigned_tx_bytes,
                                                  cross_server_assigned_rx_bytes,
                                                  cross_server_seed_summary,
                                                  cross_server_seed_control,
                                                  probe_state,
                                                  cross_server_workspace);
    }
    __syncthreads();

    if (tid < kNumRanks) {
        for (int local = 0; local < kLocalExperts; ++local) {
            const int expert = tid * kLocalExperts + local;
            slot_expert[tid * kNumSlots + local] = expert;
        }
    }
    if (tid == 0) {
        pre_seed_max_rank_load = 0;
        for (int server = 0; server < kNumServers; ++server) {
            int server_routes = 0;
            const int expert_begin = server * kRanksPerServer * kLocalExperts;
            const int expert_end = expert_begin + kRanksPerServer * kLocalExperts;
            for (int expert = expert_begin; expert < expert_end; ++expert)
                server_routes += expert_total[expert];
            const int rank_ceiling = (server_routes + kRanksPerServer - 1) / kRanksPerServer;
            pre_seed_max_rank_load = rank_ceiling > pre_seed_max_rank_load ? rank_ceiling : pre_seed_max_rank_load;
        }
        has_seed_candidate = 0;
        seed_pre_rejected = 0;
        if (cross_server_seeds != nullptr) {
            for (int seed = 0; seed < kMaxCrossServerSeeds; ++seed) {
                const auto* row = cross_server_seeds + seed * kSeedFields;
                if (row[0] >= 0 && row[3] > 0 && row[4] > 0)
                    has_seed_candidate = 1;
            }
        }
        // Server-local waterfill cannot beat ceil(server_load / 8). Reject a
        // cross-server proposal before placement when even that lower bound
        // cannot reduce rank-max, or cannot amortize the migration threshold.
        // The remaining candidates still pass the exact post-placement checks.
        if constexpr (kCountsFromIpc) {
            if (has_seed_candidate) {
                int proposed_rank_lower_bound = 0;
                for (int server = 0; server < kNumServers; ++server) {
                    const auto load = cross_server_seed_summary[kSeedSummaryAfterOffset + server];
                    const int rank_ceiling = static_cast<int>((load + kRanksPerServer - 1) / kRanksPerServer);
                    proposed_rank_lower_bound = rank_ceiling > proposed_rank_lower_bound ? rank_ceiling : proposed_rank_lower_bound;
                }
                const int64_t predicted_gain_ns = proposed_rank_lower_bound < pre_seed_max_rank_load && pre_seed_max_rank_load > 0
                    ? cross_server_workspace.global_compute_ns * (pre_seed_max_rank_load - proposed_rank_lower_bound) /
                        pre_seed_max_rank_load
                    : 0;
                if (proposed_rank_lower_bound >= pre_seed_max_rank_load || predicted_gain_ns < kProbeMinPredictedComputeGainNs) {
                    seed_pre_rejected = 1;
                    has_seed_candidate = 0;
                    if (cross_server_seed_control != nullptr) {
                        cross_server_seed_control[4] = pre_seed_max_rank_load;
                        cross_server_seed_control[5] = proposed_rank_lower_bound;
                    }
                }
            }
        }
        seed_admitted = 0;
    }
    __syncthreads();

    if (seed_pre_rejected) {
        for (int index = tid; index < kMaxCrossServerSeeds * kSeedFields; index += blockDim.x)
            cross_server_seeds[index] = -1;
        if (cross_server_seed_rail_bytes != nullptr) {
            for (int index = tid; index < kMaxCrossServerSeeds * kRanksPerServer; index += blockDim.x)
                cross_server_seed_rail_bytes[index] = 0;
        }
        if (tid < kNumRanks) {
            cross_server_assigned_tx_bytes[tid] = 0;
            cross_server_assigned_rx_bytes[tid] = 0;
        }
        if (tid < kNumServers)
            cross_server_seed_summary[kSeedSummaryAfterOffset + tid] = cross_server_seed_summary[tid];
        if (tid == 0) {
            cross_server_seed_summary[kSeedSummaryCount] = 0;
            cross_server_seed_summary[kSeedSummaryStopReason] = kSeedNoRankGain;
        }
        __syncthreads();
    }

    initialize_final_server_placement(
        expert_total, cross_server_seeds, has_seed_candidate != 0, alloc_prefix, group_tokens, seed_move_valid, waterfill_valid);
    balance_final_server_placement(alloc_prefix,
                                   group_tokens,
                                   balance,
                                   reinterpret_cast<int*>(migration),
                                   initial_alloc,
                                   expert_slot,
                                   waterfill_steps_per_rank,
                                   has_seed_candidate != 0,
                                   waterfill_valid);

    if (tid < kNumRanks) {
        int remote_slots = 0;
        for (int expert = 0; expert < kNumExperts; ++expert) {
            if (alloc_prefix[expert * kNumRanks + tid] > 0 && expert / kLocalExperts != tid)
                ++remote_slots;
        }
        remote_slot_count[tid] = remote_slots;
    }
    __syncthreads();

    if (tid == 0 && has_seed_candidate) {
        int post_seed_max_rank_load = 0;
        int post_seed_max_remote_slots = 0;
        int max_waterfill_steps = 0;
        for (int rank = 0; rank < kNumRanks; ++rank) {
            post_seed_max_rank_load = group_tokens[rank] > post_seed_max_rank_load ? group_tokens[rank] : post_seed_max_rank_load;
            post_seed_max_remote_slots =
                remote_slot_count[rank] > post_seed_max_remote_slots ? remote_slot_count[rank] : post_seed_max_remote_slots;
            max_waterfill_steps =
                waterfill_steps_per_rank[rank] > max_waterfill_steps ? waterfill_steps_per_rank[rank] : max_waterfill_steps;
        }
        const bool rank_gain = post_seed_max_rank_load < pre_seed_max_rank_load;
        int64_t predicted_rank_gain_ns = 0;
        bool marginal_rank_gain = true;
        if constexpr (kCountsFromIpc) {
            predicted_rank_gain_ns = rank_gain && pre_seed_max_rank_load > 0
                ? cross_server_workspace.global_compute_ns * (pre_seed_max_rank_load - post_seed_max_rank_load) / pre_seed_max_rank_load
                : 0;
            marginal_rank_gain = predicted_rank_gain_ns >= kProbeMinPredictedComputeGainNs;
        }
        const bool replica_capacity = post_seed_max_remote_slots <= kReplicaSlots;
        seed_admitted = seed_move_valid && waterfill_valid && rank_gain && marginal_rank_gain && replica_capacity;
        if (cross_server_seed_control != nullptr) {
            cross_server_seed_control[4] = pre_seed_max_rank_load;
            cross_server_seed_control[5] = post_seed_max_rank_load;
            cross_server_seed_control[6] = post_seed_max_remote_slots;
            cross_server_seed_control[7] = max_waterfill_steps;
        }
        if (!seed_admitted) {
            for (int seed = 0; seed < kMaxCrossServerSeeds; ++seed) {
                auto* row = cross_server_seeds + seed * kSeedFields;
                for (int field = 0; field < kSeedFields; ++field)
                    row[field] = -1;
                if (cross_server_seed_rail_bytes != nullptr)
                    for (int rail = 0; rail < kRanksPerServer; ++rail)
                        cross_server_seed_rail_bytes[seed * kRanksPerServer + rail] = 0;
            }
            if (cross_server_assigned_tx_bytes != nullptr && cross_server_assigned_rx_bytes != nullptr) {
                for (int rank = 0; rank < kNumRanks; ++rank) {
                    cross_server_assigned_tx_bytes[rank] = 0;
                    cross_server_assigned_rx_bytes[rank] = 0;
                }
            }
            if (cross_server_seed_summary != nullptr) {
                for (int server = 0; server < kNumServers; ++server)
                    cross_server_seed_summary[kSeedSummaryAfterOffset + server] = cross_server_seed_summary[server];
                cross_server_seed_summary[kSeedSummaryCount] = 0;
                cross_server_seed_summary[kSeedSummaryStopReason] = (!seed_move_valid || !waterfill_valid)
                    ? kSeedPlacementFailure
                    : (replica_capacity ? kSeedNoRankGain : kSeedRemoteSlotCapacity);
            }
        }
    }
    __syncthreads();

    if (has_seed_candidate && !seed_admitted) {
        initialize_final_server_placement(expert_total, nullptr, false, alloc_prefix, group_tokens, seed_move_valid, waterfill_valid);
        balance_final_server_placement(alloc_prefix,
                                       group_tokens,
                                       balance,
                                       reinterpret_cast<int*>(migration),
                                       initial_alloc,
                                       expert_slot,
                                       waterfill_steps_per_rank,
                                       false,
                                       waterfill_valid);
    }

    if (tid == 0 && cross_server_seed_summary != nullptr) {
        int64_t actual_server_load[kNumServers] = {};
        for (int rank = 0; rank < kNumRanks; ++rank)
            actual_server_load[rank / kRanksPerServer] += group_tokens[rank];
        for (int server = 0; server < kNumServers; ++server)
            cross_server_seed_summary[kSeedSummaryAfterOffset + server] = actual_server_load[server];
    }
    __syncthreads();

    // A BF16 partial belongs to one original home owner. When a hot owner's
    // active experts fit in the replica bank, divide that complete group
    // across idle ranks instead of assigning one expert to each rank.
#if defined(PROBEEP_MUSA_BUILD)
    if (tid < kNumServers && cross_server_rho_numerator == 0) {
        const int first = tid * kRanksPerServer;
        int owner_for_rank[kRanksPerServer], targets[kRanksPerServer];
        int work[kRanksPerServer], active[kRanksPerServer];
        bool eligible = true;
        int active_owners = 0;
        for (int local = 0; local < kRanksPerServer; ++local) {
            const int owner = first + local;
            work[local] = 0;
            active[local] = 0;
            for (int e = owner * kLocalExperts; e < (owner + 1) * kLocalExperts; ++e) {
                work[local] += expert_total[e];
                active[local] += expert_total[e] > 0;
            }
            active_owners += work[local] > 0;
            targets[local] = work[local] > 0 ? 1 : 0;
            owner_for_rank[local] = work[local] > 0 ? owner : -1;
            if (active[local] > kReplicaSlots)
                eligible = false;
        }
        const int paid = kNumServers == 1 && kRanksPerServer == 8 && active_owners == 1 ? resident_prefix : 0;
        if (eligible) {
            for (int local = 0; local < kRanksPerServer; ++local)
                if (work[local] == 0) {
                    int best = -1;
                    for (int owner = 0; owner < kRanksPerServer; ++owner)
                        if (work[owner] > 0) {
                            if (best < 0 ||
                                static_cast<int64_t>(work[owner]) * targets[best] > static_cast<int64_t>(work[best]) * targets[owner])
                                best = owner;
                        }
                    if (best >= 0) {
                        owner_for_rank[local] = first + best;
                        ++targets[best];
                    }
                }
            for (int owner_local = 0; owner_local < kRanksPerServer; ++owner_local) {
                const int owner = first + owner_local;
                if (group_copy_rows > 0.f && targets[owner_local] > 1) {
                    // A whole owner group pays one copy per active expert and
                    // extra destination. Select fanout by padded relief at the
                    // caller's unchanged price, rather than filling every GPU.
                    int best_targets = 1;
                    float best_score = 0.f;
                    int64_t before = 0;
                    for (int e = owner * kLocalExperts; e < (owner + 1) * kLocalExperts; ++e)
                        before += (expert_total[e] + group_alignment - 1) / group_alignment * group_alignment;
                    for (int n = 2; n <= targets[owner_local]; ++n) {
                        int64_t after = 0;
                        for (int e = owner * kLocalExperts; e < (owner + 1) * kLocalExperts; ++e) {
                            const int rows = (expert_total[e] + n - 1) / n;
                            after += (rows + group_alignment - 1) / group_alignment * group_alignment;
                        }
                        const float score = float(before - after) -
                            float(((n - 1 > paid) ? n - 1 - paid : 0) * active[owner_local]) * group_copy_rows - group_fixed_rows;
                        if (score > best_score) {
                            best_score = score;
                            best_targets = n;
                        }
                    }
                    int remaining = best_targets - 1;
                    for (int dst = 0; dst < kRanksPerServer; ++dst)
                        if (dst != owner_local && owner_for_rank[dst] == owner) {
                            if (remaining > 0)
                                --remaining;
                            else
                                owner_for_rank[dst] = -1;
                        }
                    targets[owner_local] = best_targets;
                }
                for (int expert = owner * kLocalExperts; expert < (owner + 1) * kLocalExperts; ++expert) {
                    int ordinal = 0;
                    for (int destination = first; destination < first + kRanksPerServer; ++destination) {
                        int assigned = 0;
                        if (owner_for_rank[destination - first] == owner) {
                            const int count = targets[owner_local];
                            const int total = expert_total[expert];
                            assigned = total / count + (ordinal < total % count);
                            ++ordinal;
                        }
                        alloc_prefix[expert * kNumRanks + destination] = assigned;
                    }
                }
            }
        }
    }
    __syncthreads();
#endif

    // The imported-expert waterfill temporarily uses expert_slot as its
    // transposed incoming-allocation scratch. Rebuild the permanent home map
    // only after the admitted/fallback placement is final; remote mappings are
    // appended below when replica slots are selected.
    if (tid < kNumRanks) {
        for (int local = 0; local < kLocalExperts; ++local) {
            const int expert = tid * kLocalExperts + local;
            expert_slot[tid * kNumExperts + expert] = local;
        }
    }
    __syncthreads();

    if (tid < kNumRanks) {
        const int dest = tid;
        const int local_begin = dest * kLocalExperts;
        const int local_end = local_begin + kLocalExperts;
        for (int b = 0; b < kReplicaSlots; ++b) {
            int best_expert = -1;
            int best_count = 0;
            for (int expert = 0; expert < kNumExperts; ++expert) {
                const int count = alloc_prefix[expert * kNumRanks + dest];
                const bool is_local = expert >= local_begin && expert < local_end;
                const bool already_selected = expert_slot[dest * kNumExperts + expert] >= 0;
                if (!is_local && !already_selected && (count > best_count || (count == best_count && count > 0 && expert > best_expert))) {
                    best_count = count;
                    best_expert = expert;
                }
            }
            if (best_count > 0) {
                const int slot = kLocalExperts + b;
                replica_expert[dest * kReplicaSlots + b] = best_expert;
                slot_expert[dest * kNumSlots + slot] = best_expert;
                expert_slot[dest * kNumExperts + best_expert] = slot;
            } else {
                break;
            }
        }
    }
    __syncthreads();

    // Waterfill can request more distinct experts than the replica bank fits.
    // Preserve admitted slots; unmatched allocations execute at their home.
    if (tid < kNumExperts) {
        const int owner = tid / kLocalExperts;
        int returned = 0;
        for (int dest = 0; dest < kNumRanks; ++dest) {
            if (expert_slot[dest * kNumExperts + tid] < 0) {
                returned += alloc_prefix[tid * kNumRanks + dest];
                alloc_prefix[tid * kNumRanks + dest] = 0;
            }
        }
        alloc_prefix[tid * kNumRanks + owner] += returned;
    }
    __syncthreads();

    if (tid < kNumRanks) {
        const int dest = tid;
        int begin = 0;
        int load = 0;
        for (int slot = 0; slot < kNumSlots; ++slot) {
            const int expert = slot_expert[dest * kNumSlots + slot];
            const int count = expert >= 0 ? alloc_prefix[expert * kNumRanks + dest] : 0;
            load += count;
            slot_begin[dest * kNumSlots + slot] = begin;
            slot_count[dest * kNumSlots + slot] = count;
            if (count > 0)
                begin += ((count + token_padding - 1) / token_padding) * token_padding;
            if (grouped_mm_offsets != nullptr)
                grouped_mm_offsets[dest * kNumSlots + slot] = begin;
        }
        group_tokens[dest] = load;
    }
    __syncthreads();

    if (tid == 0 && probe_state != nullptr && cross_server_compute_kind == kAttentionProbe) {
        int64_t max_rank_routes = 0;
        for (int rank = 0; rank < kNumRanks; ++rank)
            max_rank_routes = group_tokens[rank] > max_rank_routes ? group_tokens[rank] : max_rank_routes;
        probe_state->pending_moe_compute_routes = static_cast<std::uint64_t>(max_rank_routes);
        __threadfence_system();
    }

    if (tid < kNumExperts) {
        for (int input_src = 0; input_src < num_sources; ++input_src) {
            const int src = source_rank_base < 0 ? input_src : source_rank_base;
            const int source_begin = src == 0 ? 0 : tokens_per_expert_prefix[(src - 1) * kNumExperts + tid];
            const int source_end = tokens_per_expert_prefix[src * kNumExperts + tid];
            int destination_begin = 0;
            for (int dest = 0; dest < kNumRanks; ++dest) {
                const int destination_end = destination_begin + alloc_prefix[tid * kNumRanks + dest];
                const int overlap_begin = source_begin > destination_begin ? source_begin : destination_begin;
                const int overlap_end = source_end < destination_end ? source_end : destination_end;
                const int count = overlap_end > overlap_begin ? overlap_end - overlap_begin : 0;
                if (count > 0) {
                    const int slot = expert_slot[dest * kNumExperts + tid];
                    if (slot < 0 || slot >= kNumSlots || slot_expert[dest * kNumSlots + slot] != tid) {
                        printf("ProbeEP invalid expert-slot map: expert=%d destination=%d slot=%d\n", tid, dest, slot);
                        while (1) {
                        }
                    }
                    num_tokens_per_exec_expert[input_src * (kNumRanks * kNumSlots) + dest * kNumSlots + slot] = count;
                }
                destination_begin = destination_end;
            }
        }

        int prefix = 0;
        for (int dest = 0; dest < kNumRanks; ++dest) {
            prefix += alloc_prefix[tid * kNumRanks + dest];
            alloc_prefix[tid * kNumRanks + dest] = prefix;
        }
    }
}

__global__ void cached_execution_routes_kernel(const int64_t* topk,
                                               const int* ordinals,
                                               const int* source_prefix,
                                               const int* allocation_prefix,
                                               const int* expert_slot,
                                               int routes,
                                               int source,
                                               int64_t* routed) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < routes; idx += blockDim.x * gridDim.x) {
        const int expert = static_cast<int>(topk[idx]);
        if (expert < 0 || expert >= kNumExperts) {
            routed[idx] = -1;
            continue;
        }
        const int total = allocation_prefix[expert * kNumRanks + kNumRanks - 1];
        if (total == 0) {
            routed[idx] = (expert / kLocalExperts) * kNumSlots + expert % kLocalExperts;
            continue;
        }
        int ordinal = ordinals[idx];
        const int blocks = min(routes / kHistogramSegmentRoutes, kHistogramMaxBlocks);
        if (blocks > 1) {
            const int segment = min(idx / kHistogramSegmentRoutes, blocks - 1);
            const int begin = segment * kHistogramSegmentRoutes;
            if (idx - begin < kNumExperts)
                ordinal &= kPackedOrdinalMask;
            ordinal += static_cast<uint32_t>(ordinals[begin + expert]) >> kPackedOrdinalBits;
        }
        const int previous = source == 0 ? 0 : source_prefix[(source - 1) * kNumExperts + expert];
        // Keep the admitted placement, not old token identities. New demand
        // cycles through its previous allocation; unseen experts stay home.
        const int position = (previous + ordinal) % total;
        int lo = 0, hi = kNumRanks - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (allocation_prefix[expert * kNumRanks + mid] <= position)
                lo = mid + 1;
            else
                hi = mid;
        }
        routed[idx] = lo * kNumSlots + expert_slot[lo * kNumExperts + expert];
    }
}

template <bool kClearExecWeights, bool kSingleSource>
__global__ void materialize_routes_and_token_layout(const int64_t* topk_idx,
                                                    const int* local_ordinal,
                                                    const int* tokens_per_expert_prefix,
                                                    const int* alloc_prefix,
                                                    const int* expert_slot,
                                                    const int* slot_begin,
                                                    int* route_dst,
                                                    int* exec_rank,
                                                    int* exec_slot,
                                                    bool* is_token_in_rank,
                                                    int* num_tokens_per_rank,
                                                    int* num_tokens_per_rdma_rank,
                                                    float* exec_route_weight,
                                                    int total_routes,
                                                    int routes_per_rank,
                                                    int num_tokens,
                                                    int source_rank_base,
                                                    int nvs) {
    __shared__ int block_rank_counts[kNumRanks];
    __shared__ int block_server_counts[kNumServers];
    if constexpr (kSingleSource) {
        if (threadIdx.x < kNumRanks)
            block_rank_counts[threadIdx.x] = 0;
        if (threadIdx.x < kNumServers)
            block_server_counts[threadIdx.x] = 0;
        __syncthreads();
    }

    if constexpr (kClearExecWeights) {
        for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < nvs; idx += static_cast<int>(blockDim.x * gridDim.x))
            exec_route_weight[idx] = 0.0f;
    }

    for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total_routes;
         idx += static_cast<int>(blockDim.x * gridDim.x)) {
        const int token_idx = idx / kTopK;
        const int input_src = token_idx / num_tokens;
        const int src = source_rank_base < 0 ? input_src : source_rank_base;
        const int input_expert = static_cast<int>(topk_idx[idx]);
        const bool valid = input_expert >= 0 && input_expert < kNumExperts;
        const int expert = valid ? input_expert : 0;
        const int previous_sources = src == 0 ? 0 : tokens_per_expert_prefix[(src - 1) * kNumExperts + expert];
        const int local_route = idx - input_src * routes_per_rank;
        int ordinal = valid ? local_ordinal[idx] : 0;
        const int available_blocks = routes_per_rank / kHistogramSegmentRoutes;
        const int histogram_blocks = available_blocks < kHistogramMaxBlocks ? available_blocks : kHistogramMaxBlocks;
        if (histogram_blocks > 1) {
            int segment = local_route / kHistogramSegmentRoutes;
            segment = segment < histogram_blocks ? segment : histogram_blocks - 1;
            const int segment_begin = segment * kHistogramSegmentRoutes;
            const uint32_t packed_prefix = static_cast<uint32_t>(local_ordinal[input_src * routes_per_rank + segment_begin + expert]);
            if (local_route - segment_begin < kNumExperts)
                ordinal &= kPackedOrdinalMask;
            ordinal += packed_prefix >> kPackedOrdinalBits;
        }
        const int global_ordinal = previous_sources + ordinal;

        int lo = 0;
        int hi = kNumRanks;
#pragma unroll
        for (int step = 0; step < kRouteBinarySearchSteps; ++step) {
            if (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (alloc_prefix[expert * kNumRanks + mid] <= global_ordinal)
                    lo = mid + 1;
                else
                    hi = mid;
            }
        }
        const int dest = valid ? lo : 0;
        const int previous_dest = dest == 0 ? 0 : alloc_prefix[expert * kNumRanks + dest - 1];
        const int slot = valid ? expert_slot[dest * kNumExperts + expert] : 0;
        const int local_offset = slot_begin[dest * kNumSlots + slot] + global_ordinal - previous_dest;
        route_dst[idx] = valid ? dest * nvs + local_offset : -1;
        exec_rank[idx] = dest;
        exec_slot[idx] = slot;

        if constexpr ((kTopK & (kTopK - 1)) != 0)
            continue;

        const unsigned active = __activemask();
        unsigned long long rank_mask = valid ? 1ull << dest : 0;
        rank_mask |= __shfl_down_sync(active, rank_mask, 4, kTopK);
        rank_mask |= __shfl_down_sync(active, rank_mask, 2, kTopK);
        rank_mask |= __shfl_down_sync(active, rank_mask, 1, kTopK);
        rank_mask = __shfl_sync(active, rank_mask, 0, kTopK);

        const int group_lane = threadIdx.x & (kTopK - 1);
        auto* token_layout = is_token_in_rank + static_cast<int64_t>(token_idx) * kNumRanks;
#pragma unroll
        for (int destination = group_lane; destination < kNumRanks; destination += kTopK) {
            const bool selected = (rank_mask & (1ull << destination)) != 0;
            token_layout[destination] = selected;
            if (selected) {
                if constexpr (kSingleSource)
                    atomicAdd(block_rank_counts + destination, 1);
                else
                    atomicAdd(num_tokens_per_rank + input_src * kNumRanks + destination, 1);
            }
        }

        if (group_lane < kNumServers) {
            const unsigned long long server_mask = 0xffull << (group_lane * kRanksPerServer);
            if (rank_mask & server_mask) {
                if constexpr (kSingleSource)
                    atomicAdd(block_server_counts + group_lane, 1);
                else
                    atomicAdd(num_tokens_per_rdma_rank + input_src * kNumServers + group_lane, 1);
            }
        }
    }

    if constexpr (kSingleSource) {
        __syncthreads();
        if (threadIdx.x < kNumRanks and block_rank_counts[threadIdx.x] != 0)
            atomicAdd(num_tokens_per_rank + threadIdx.x, block_rank_counts[threadIdx.x]);
        if (threadIdx.x < kNumServers and block_server_counts[threadIdx.x] != 0)
            atomicAdd(num_tokens_per_rdma_rank + threadIdx.x, block_server_counts[threadIdx.x]);
    }
}

__global__ void materialize_non_power_two_token_layout(
    const int64_t* topk, const int* exec_rank, bool* layout, int* rank_counts, int* server_counts, int tokens) {
    for (int token = blockIdx.x * blockDim.x + threadIdx.x; token < tokens; token += blockDim.x * gridDim.x) {
        unsigned long long mask = 0;
        for (int choice = 0; choice < kTopK; ++choice) {
            const int index = token * kTopK + choice;
            if (topk[index] >= 0 && topk[index] < kNumExperts)
                mask |= 1ull << exec_rank[index];
        }
        for (int dest = 0; dest < kNumRanks; ++dest) {
            const bool selected = (mask & (1ull << dest)) != 0;
            layout[token * kNumRanks + dest] = selected;
            if (selected)
                atomicAdd(rank_counts + dest, 1);
        }
        for (int server = 0; server < kNumServers; ++server) {
            const auto server_mask = ((1ull << kRanksPerServer) - 1) << (server * kRanksPerServer);
            if (mask & server_mask)
                atomicAdd(server_counts + server, 1);
        }
    }
}

}  // namespace

torch::Tensor count_live_routes(const torch::Tensor& ids, cudaStream_t stream) {
    const int routes = static_cast<int>(ids.numel());
    constexpr int routes_per_block = 16 * kThreads;
    const int required = routes == 0 ? 1 : 1 + (routes - 1) / routes_per_block;
    const int blocks = required < kHistogramMaxBlocks ? required : kHistogramMaxBlocks;
    auto counts = torch::empty({kNumExperts}, ids.options().dtype(torch::kInt32));
    if (blocks > 1)
        counts.zero_();
    if (ids.scalar_type() == torch::kInt32)
        live_counts_kernel<<<blocks, kThreads, 0, stream>>>(ids.data_ptr<int32_t>(), routes, counts.data_ptr<int>());
    else
        live_counts_kernel<<<blocks, kThreads, 0, stream>>>(ids.data_ptr<int64_t>(), routes, counts.data_ptr<int>());
    return counts;
}

void launch_local_ordinal(const int64_t* local_topk_idx, int num_tokens, int* local_ordinal, cudaStream_t stream) {
    launch_local_ordinal_impl(local_topk_idx, num_tokens, local_ordinal, stream);
}

void launch_local_histogram_and_ordinal(
    const int64_t* local_topk_idx, int num_tokens, int* local_histogram, int* local_ordinal, cudaStream_t stream) {
    const int routes_per_rank = num_tokens * kTopK;
    launch_histogram_and_ordinal(local_topk_idx, 1, local_histogram, local_ordinal, routes_per_rank, routes_per_rank, stream);
}

void launch_gather_expert_totals_from_ipc(void** buffer_ptrs, int64_t plan_reserve_offset, int* expert_totals, cudaStream_t stream) {
    gather_expert_totals_from_ipc<<<1, kNumExperts, 0, stream>>>(buffer_ptrs, plan_reserve_offset, expert_totals);
}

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
                                                           cudaStream_t stream) {
    build_server_local_plan<true><<<1, kNumExperts, 0, stream>>>(global_counts,
                                                                 nullptr,
                                                                 0,
                                                                 workspace.tokens_per_expert_prefix,
                                                                 workspace.alloc_prefix,
                                                                 workspace.initial_alloc,
                                                                 workspace.expert_slot,
                                                                 slot_count,
                                                                 slot_begin,
                                                                 nullptr,
                                                                 replica_expert,
                                                                 slot_expert,
                                                                 num_tokens_per_rank,
                                                                 num_tokens_per_rdma_rank,
                                                                 num_tokens_per_exec_expert,
                                                                 1,
                                                                 source_rank,
                                                                 token_padding,
                                                                 cross_server_seeds,
                                                                 cross_server_seed_rail_bytes,
                                                                 cross_server_assigned_tx_bytes,
                                                                 cross_server_assigned_rx_bytes,
                                                                 cross_server_seed_summary,
                                                                 cross_server_observations,
                                                                 cross_server_dispatch_bytes,
                                                                 cross_server_network_bytes,
                                                                 kProductionObservationFields,
                                                                 cross_server_compute_kind,
                                                                 cross_server_rho_numerator,
                                                                 cross_server_rho_denominator,
                                                                 cross_server_path_bytes_per_ns,
                                                                 cross_server_max_headroom_bytes,
                                                                 cross_server_expert_weight_bytes,
                                                                 cross_server_admission_chunk_bytes,
                                                                 cross_server_max_seeds,
                                                                 cross_server_tx_headroom_bytes,
                                                                 cross_server_rx_headroom_bytes,
                                                                 cross_server_seed_control,
                                                                 nullptr);
}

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
                                   cudaStream_t stream) {
    build_cross_server_seed_plan<false><<<1, kNumExperts, 0, stream>>>(expert_counts,
                                                                       tx_headroom_bytes,
                                                                       rx_headroom_bytes,
                                                                       nullptr,
                                                                       nullptr,
                                                                       nullptr,
                                                                       4,
                                                                       0,
                                                                       0,
                                                                       1,
                                                                       0,
                                                                       0,
                                                                       expert_weight_bytes,
                                                                       admission_chunk_bytes,
                                                                       max_seeds,
                                                                       nullptr,
                                                                       nullptr,
                                                                       seeds,
                                                                       rail_bytes,
                                                                       assigned_tx_bytes,
                                                                       assigned_rx_bytes,
                                                                       summary,
                                                                       nullptr);
}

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
                                            cudaStream_t stream) {
    build_cross_server_seed_plan<true><<<1, kNumExperts, 0, stream>>>(expert_counts,
                                                                      nullptr,
                                                                      nullptr,
                                                                      observations,
                                                                      dispatch_bytes,
                                                                      dispatch_bytes,
                                                                      observation_fields,
                                                                      compute_kind,
                                                                      rho_numerator,
                                                                      rho_denominator,
                                                                      path_bytes_per_ns,
                                                                      max_headroom_bytes,
                                                                      expert_weight_bytes,
                                                                      admission_chunk_bytes,
                                                                      max_seeds,
                                                                      tx_headroom_bytes,
                                                                      rx_headroom_bytes,
                                                                      seeds,
                                                                      rail_bytes,
                                                                      assigned_tx_bytes,
                                                                      assigned_rx_bytes,
                                                                      summary,
                                                                      control);
}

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
                                                         cudaStream_t stream) {
    build_observed_cross_server_seed_plan_from_snapshot<<<1, kNumExperts, 0, stream>>>(expert_counts,
                                                                                       source_expert_prefix,
                                                                                       observations,
                                                                                       dispatch_bytes,
                                                                                       network_bytes,
                                                                                       observation_fields,
                                                                                       compute_kind,
                                                                                       rho_numerator,
                                                                                       rho_denominator,
                                                                                       path_bytes_per_ns,
                                                                                       max_headroom_bytes,
                                                                                       expert_weight_bytes,
                                                                                       admission_chunk_bytes,
                                                                                       max_seeds,
                                                                                       tx_headroom_bytes,
                                                                                       rx_headroom_bytes,
                                                                                       seeds,
                                                                                       rail_bytes,
                                                                                       assigned_tx_bytes,
                                                                                       assigned_rx_bytes,
                                                                                       summary,
                                                                                       control);
}

CrossServerSeedPlan plan_cross_server_seeds_cuda(const torch::Tensor& expert_counts,
                                                 const torch::Tensor& tx_headroom_bytes,
                                                 const torch::Tensor& rx_headroom_bytes,
                                                 int64_t expert_weight_bytes,
                                                 int64_t admission_chunk_bytes,
                                                 int max_seeds) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(expert_counts) && expert_counts.is_contiguous(),
                "expert_counts must be a contiguous CUDA tensor");
    TORCH_CHECK(expert_counts.scalar_type() == torch::kInt32 && expert_counts.dim() == 1 && expert_counts.numel() == kNumExperts,
                "expert_counts must have shape [E] and dtype int32");
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tx_headroom_bytes) && tx_headroom_bytes.is_contiguous() &&
                    tx_headroom_bytes.scalar_type() == torch::kInt64 && tx_headroom_bytes.dim() == 1 &&
                    tx_headroom_bytes.numel() == kNumRanks,
                "tx_headroom_bytes must have shape [world_size] and dtype int64");
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(rx_headroom_bytes) && rx_headroom_bytes.is_contiguous() &&
                    rx_headroom_bytes.scalar_type() == torch::kInt64 && rx_headroom_bytes.dim() == 1 &&
                    rx_headroom_bytes.numel() == kNumRanks,
                "rx_headroom_bytes must have shape [world_size] and dtype int64");
    TORCH_CHECK(
        expert_counts.get_device() == tx_headroom_bytes.get_device() && expert_counts.get_device() == rx_headroom_bytes.get_device(),
        "seed planner inputs must be on the same CUDA device");
    TORCH_CHECK(expert_weight_bytes > 0 && admission_chunk_bytes > 0, "Weight and chunk sizes must be positive");
    TORCH_CHECK(max_seeds >= 0 && max_seeds <= kMaxCrossServerSeeds, "max_seeds must be in [0, 32]");

    const auto options = expert_counts.options().dtype(torch::kInt64);
    auto seeds = torch::empty({kMaxCrossServerSeeds, kSeedFields}, options);
    auto rail_bytes = torch::empty({kMaxCrossServerSeeds, kRanksPerServer}, options);
    auto assigned_tx_bytes = torch::empty({kNumRanks}, options);
    auto assigned_rx_bytes = torch::empty({kNumRanks}, options);
    auto summary = torch::empty({kSeedSummaryFields}, options);
    const auto stream = at::cuda::getCurrentCUDAStream();
    launch_cross_server_seed_plan(expert_counts.data_ptr<int>(),
                                  tx_headroom_bytes.data_ptr<int64_t>(),
                                  rx_headroom_bytes.data_ptr<int64_t>(),
                                  expert_weight_bytes,
                                  admission_chunk_bytes,
                                  max_seeds,
                                  seeds.data_ptr<int64_t>(),
                                  rail_bytes.data_ptr<int64_t>(),
                                  assigned_tx_bytes.data_ptr<int64_t>(),
                                  assigned_rx_bytes.data_ptr<int64_t>(),
                                  summary.data_ptr<int64_t>(),
                                  stream);
    return {seeds, rail_bytes, assigned_tx_bytes, assigned_rx_bytes, summary};
}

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
                                                                           int max_seeds) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(expert_counts) && expert_counts.is_contiguous() &&
                    expert_counts.scalar_type() == torch::kInt32 && expert_counts.dim() == 1 && expert_counts.numel() == kNumExperts,
                "expert_counts must have shape [E] and dtype int32");
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(observations) && observations.is_contiguous() &&
                    observations.scalar_type() == torch::kInt64 && observations.dim() == 3 && observations.size(0) == kNumRanks &&
                    observations.size(1) == kNumProbeKinds &&
                    (observations.size(2) == 4 || observations.size(2) == kProductionObservationFields),
                "observations must have shape [world_size, 2, 4|9] and dtype int64");
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(dispatch_bytes) && dispatch_bytes.is_contiguous() &&
                    dispatch_bytes.scalar_type() == torch::kInt64 &&
                    dispatch_bytes.sizes() == torch::IntArrayRef({kNumRanks, kNumProbeKinds, kNumServers}),
                "dispatch_bytes must have shape [world_size, 2, num_servers] and dtype int64");
    TORCH_CHECK(expert_counts.get_device() == observations.get_device() && expert_counts.get_device() == dispatch_bytes.get_device(),
                "observed seed planner inputs must be on the same CUDA device");
    TORCH_CHECK(compute_kind >= 0 && compute_kind < 2, "compute_kind must be 0 (Attention) or 1 (MoE)");
    TORCH_CHECK(rho_numerator > 0 && rho_denominator > 0 && rho_numerator <= rho_denominator,
                "rho must be represented by 0 < numerator <= denominator");
    TORCH_CHECK(path_bytes_per_ns > 0 && max_headroom_bytes >= 0, "path bandwidth and headroom cap are invalid");
    TORCH_CHECK(expert_weight_bytes > 0 && admission_chunk_bytes > 0, "Weight and chunk sizes must be positive");
    TORCH_CHECK(max_seeds >= 0 && max_seeds <= kMaxCrossServerSeeds, "max_seeds must be in [0, 32]");

    const auto options = expert_counts.options().dtype(torch::kInt64);
    auto tx_headroom_bytes = torch::empty({kNumRanks}, options);
    auto rx_headroom_bytes = torch::empty({kNumRanks}, options);
    auto seeds = torch::empty({kMaxCrossServerSeeds, kSeedFields}, options);
    auto rail_bytes = torch::empty({kMaxCrossServerSeeds, kRanksPerServer}, options);
    auto assigned_tx_bytes = torch::empty({kNumRanks}, options);
    auto assigned_rx_bytes = torch::empty({kNumRanks}, options);
    auto summary = torch::empty({kSeedSummaryFields}, options);
    auto control = torch::empty({kSeedControlFields}, options);
    const auto stream = at::cuda::getCurrentCUDAStream();
    launch_observed_cross_server_seed_plan(expert_counts.data_ptr<int>(),
                                           observations.data_ptr<int64_t>(),
                                           dispatch_bytes.data_ptr<int64_t>(),
                                           observations.size(2),
                                           compute_kind,
                                           rho_numerator,
                                           rho_denominator,
                                           path_bytes_per_ns,
                                           max_headroom_bytes,
                                           expert_weight_bytes,
                                           admission_chunk_bytes,
                                           max_seeds,
                                           tx_headroom_bytes.data_ptr<int64_t>(),
                                           rx_headroom_bytes.data_ptr<int64_t>(),
                                           seeds.data_ptr<int64_t>(),
                                           rail_bytes.data_ptr<int64_t>(),
                                           assigned_tx_bytes.data_ptr<int64_t>(),
                                           assigned_rx_bytes.data_ptr<int64_t>(),
                                           summary.data_ptr<int64_t>(),
                                           control.data_ptr<int64_t>(),
                                           stream);
    return {
        {seeds, rail_bytes, assigned_tx_bytes, assigned_rx_bytes, summary},
        tx_headroom_bytes,
        rx_headroom_bytes,
        control,
    };
}

void launch_cached_execution_routes(
    const int64_t* topk, int tokens, int source, const ServerLocalPlanWorkspace& workspace, int64_t* routed, cudaStream_t stream) {
    const int routes = tokens * kTopK;
    cached_execution_routes_kernel<<<min((routes + kThreads - 1) / kThreads, 256), kThreads, 0, stream>>>(
        topk,
        workspace.local_ordinal,
        workspace.tokens_per_expert_prefix,
        workspace.alloc_prefix,
        workspace.expert_slot,
        routes,
        source,
        routed);
}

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
                                          bool materialize_routes,
                                          int64_t* cross_server_seeds,
                                          int64_t* cross_server_seed_rail_bytes,
                                          int64_t* cross_server_assigned_tx_bytes,
                                          int64_t* cross_server_assigned_rx_bytes,
                                          int64_t* cross_server_seed_summary,
                                          float group_copy_rows,
                                          float group_fixed_rows,
                                          int group_alignment,
                                          int resident_prefix) {
    const int routes_per_rank = num_tokens * kTopK;
    // All routes in the configured EP world may select experts on the same
    // server.  After balancing across its eight ranks, one execution rank can
    // therefore own two source-ranks' worth of assignments, plus padding for
    // every local/replica slot.
    const int nvs = kNumServers * routes_per_rank + (token_padding - 1) * kNumSlots;

    build_server_local_plan<false><<<1, kNumExperts, 0, stream>>>(global_counts,
                                                                  nullptr,
                                                                  0,
                                                                  workspace.tokens_per_expert_prefix,
                                                                  workspace.alloc_prefix,
                                                                  workspace.initial_alloc,
                                                                  workspace.expert_slot,
                                                                  slot_count,
                                                                  slot_begin,
                                                                  nullptr,
                                                                  replica_expert,
                                                                  slot_expert,
                                                                  num_tokens_per_rank,
                                                                  num_tokens_per_rdma_rank,
                                                                  num_tokens_per_exec_expert,
                                                                  1,
                                                                  source_rank,
                                                                  token_padding,
                                                                  cross_server_seeds,
                                                                  cross_server_seed_rail_bytes,
                                                                  cross_server_assigned_tx_bytes,
                                                                  cross_server_assigned_rx_bytes,
                                                                  cross_server_seed_summary,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  4,
                                                                  0,
                                                                  0,
                                                                  1,
                                                                  0,
                                                                  0,
                                                                  0,
                                                                  0,
                                                                  0,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  group_copy_rows,
                                                                  group_fixed_rows,
                                                                  group_alignment,
                                                                  resident_prefix);

    if (!materialize_routes)
        return;

    const int route_blocks_unbounded = (routes_per_rank + kThreads - 1) / kThreads;
    const int route_blocks = route_blocks_unbounded < 256 ? route_blocks_unbounded : 256;
    materialize_routes_and_token_layout<false, true><<<route_blocks, kThreads, 0, stream>>>(local_topk_idx,
                                                                                            workspace.local_ordinal,
                                                                                            workspace.tokens_per_expert_prefix,
                                                                                            workspace.alloc_prefix,
                                                                                            workspace.expert_slot,
                                                                                            slot_begin,
                                                                                            route_dst,
                                                                                            exec_rank,
                                                                                            exec_slot,
                                                                                            is_token_in_rank,
                                                                                            num_tokens_per_rank,
                                                                                            num_tokens_per_rdma_rank,
                                                                                            nullptr,
                                                                                            routes_per_rank,
                                                                                            routes_per_rank,
                                                                                            num_tokens,
                                                                                            source_rank,
                                                                                            nvs);
    if constexpr ((kTopK & (kTopK - 1)) != 0) {
        materialize_non_power_two_token_layout<<<(num_tokens + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            local_topk_idx, exec_rank, is_token_in_rank, num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens);
    }
}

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
                                                   cudaStream_t stream) {
    const int routes_per_rank = num_tokens * kTopK;
    const int nvs = kNumServers * routes_per_rank + (token_padding - 1) * kNumSlots;

    build_server_local_plan<true><<<1, kNumExperts, 0, stream>>>(global_counts,
                                                                 nullptr,
                                                                 0,
                                                                 workspace.tokens_per_expert_prefix,
                                                                 workspace.alloc_prefix,
                                                                 workspace.initial_alloc,
                                                                 workspace.expert_slot,
                                                                 slot_count,
                                                                 slot_begin,
                                                                 grouped_mm_offsets,
                                                                 replica_expert,
                                                                 slot_expert,
                                                                 num_tokens_per_rank,
                                                                 num_tokens_per_rdma_rank,
                                                                 num_tokens_per_exec_expert,
                                                                 1,
                                                                 source_rank,
                                                                 token_padding,
                                                                 cross_server_seeds,
                                                                 cross_server_seed_rail_bytes,
                                                                 cross_server_assigned_tx_bytes,
                                                                 cross_server_assigned_rx_bytes,
                                                                 cross_server_seed_summary,
                                                                 cross_server_observations,
                                                                 cross_server_dispatch_bytes,
                                                                 cross_server_network_bytes,
                                                                 kProductionObservationFields,
                                                                 cross_server_compute_kind,
                                                                 cross_server_rho_numerator,
                                                                 cross_server_rho_denominator,
                                                                 cross_server_path_bytes_per_ns,
                                                                 cross_server_max_headroom_bytes,
                                                                 cross_server_expert_weight_bytes,
                                                                 cross_server_admission_chunk_bytes,
                                                                 cross_server_max_seeds,
                                                                 cross_server_tx_headroom_bytes,
                                                                 cross_server_rx_headroom_bytes,
                                                                 cross_server_seed_control,
                                                                 probe_state);

    const int route_blocks_unbounded = (routes_per_rank + kThreads - 1) / kThreads;
    const int route_blocks = route_blocks_unbounded < 256 ? route_blocks_unbounded : 256;
    materialize_routes_and_token_layout<true, true><<<route_blocks, kThreads, 0, stream>>>(local_topk_idx,
                                                                                           workspace.local_ordinal,
                                                                                           workspace.tokens_per_expert_prefix,
                                                                                           workspace.alloc_prefix,
                                                                                           workspace.expert_slot,
                                                                                           slot_begin,
                                                                                           route_dst,
                                                                                           exec_rank,
                                                                                           exec_slot,
                                                                                           is_token_in_rank,
                                                                                           num_tokens_per_rank,
                                                                                           num_tokens_per_rdma_rank,
                                                                                           exec_route_weight,
                                                                                           routes_per_rank,
                                                                                           routes_per_rank,
                                                                                           num_tokens,
                                                                                           source_rank,
                                                                                           nvs);
    if constexpr ((kTopK & (kTopK - 1)) != 0) {
        materialize_non_power_two_token_layout<<<(num_tokens + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            local_topk_idx, exec_rank, is_token_in_rank, num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens);
    }
}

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
                              cudaStream_t stream) {
    launch_local_histogram_and_ordinal(local_topk_idx, num_tokens, workspace.local_histogram, workspace.local_ordinal, stream);
    launch_server_local_plan_from_counts(local_topk_idx,
                                         global_counts,
                                         source_rank,
                                         num_tokens,
                                         token_padding,
                                         workspace,
                                         route_dst,
                                         exec_rank,
                                         exec_slot,
                                         is_token_in_rank,
                                         slot_count,
                                         slot_begin,
                                         replica_expert,
                                         slot_expert,
                                         num_tokens_per_rank,
                                         num_tokens_per_rdma_rank,
                                         num_tokens_per_exec_expert,
                                         stream);
}

ServerLocalPlan plan_server_local_cuda(
    const torch::Tensor& topk_idx, int ranks_per_server, int local_experts, int replica_slots, int token_padding) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(topk_idx) && topk_idx.is_contiguous() && topk_idx.scalar_type() == torch::kInt64 &&
                    topk_idx.dim() == 3 && topk_idx.size(0) == kNumRanks && topk_idx.size(2) == kTopK,
                "topk_idx must be contiguous CUDA int64 [world_size, tokens, topk]");
    TORCH_CHECK(topk_idx.size(1) > 0 && topk_idx.size(1) <= kMaxTokensPerRank, "topk_idx tokens exceed the compiled planner capacity");
    TORCH_CHECK(ranks_per_server == kRanksPerServer && local_experts == kLocalExperts && replica_slots == kReplicaSlots &&
                    token_padding == kTokenPadding,
                "planner topology arguments must match compile-time constants");

    const int num_tokens = static_cast<int>(topk_idx.size(1));
    const int routes_per_rank = num_tokens * kTopK;
    const int total_routes = kNumRanks * routes_per_rank;
    const int nvs = kNumServers * routes_per_rank + (token_padding - 1) * kNumSlots;
    const auto int_options = topk_idx.options().dtype(torch::kInt32);
    const auto bool_options = topk_idx.options().dtype(torch::kBool);

    auto tokens_per_home_expert = torch::empty({kNumRanks, kNumExperts}, int_options);
    auto local_ordinal = torch::empty(topk_idx.sizes(), int_options);
    auto tokens_per_expert_prefix = torch::empty({kNumRanks, kNumExperts}, int_options);
    auto alloc_prefix = torch::empty({kNumExperts, kNumRanks}, int_options);
    auto initial_alloc = torch::empty({kNumExperts, kNumRanks}, int_options);
    auto expert_slot = torch::empty({kNumRanks, kNumExperts}, int_options);

    auto route_dst = torch::empty(topk_idx.sizes(), int_options);
    auto exec_rank = torch::empty(topk_idx.sizes(), int_options);
    auto exec_slot = torch::empty(topk_idx.sizes(), int_options);
    auto is_token_in_rank = torch::empty({kNumRanks, num_tokens, kNumRanks}, bool_options);
    auto slot_count = torch::empty({kNumRanks, kNumSlots}, int_options);
    auto slot_begin = torch::empty({kNumRanks, kNumSlots}, int_options);
    auto replica_expert = torch::empty({kNumRanks, kReplicaSlots}, int_options);
    auto slot_expert = torch::empty({kNumRanks, kNumSlots}, int_options);
    auto num_tokens_per_rank = torch::empty({kNumRanks, kNumRanks}, int_options);
    auto num_tokens_per_rdma_rank = torch::empty({kNumRanks, kNumServers}, int_options);
    auto num_tokens_per_exec_expert = torch::empty({kNumRanks, kNumRanks * kNumSlots}, int_options);

    const auto stream = at::cuda::getCurrentCUDAStream();
    launch_histogram_and_ordinal(topk_idx.data_ptr<int64_t>(),
                                 kNumRanks,
                                 tokens_per_home_expert.data_ptr<int>(),
                                 local_ordinal.data_ptr<int>(),
                                 routes_per_rank,
                                 routes_per_rank,
                                 stream);
    build_server_local_plan<false><<<1, kNumExperts, 0, stream>>>(tokens_per_home_expert.data_ptr<int>(),
                                                                  nullptr,
                                                                  0,
                                                                  tokens_per_expert_prefix.data_ptr<int>(),
                                                                  alloc_prefix.data_ptr<int>(),
                                                                  initial_alloc.data_ptr<int>(),
                                                                  expert_slot.data_ptr<int>(),
                                                                  slot_count.data_ptr<int>(),
                                                                  slot_begin.data_ptr<int>(),
                                                                  nullptr,
                                                                  replica_expert.data_ptr<int>(),
                                                                  slot_expert.data_ptr<int>(),
                                                                  num_tokens_per_rank.data_ptr<int>(),
                                                                  num_tokens_per_rdma_rank.data_ptr<int>(),
                                                                  num_tokens_per_exec_expert.data_ptr<int>(),
                                                                  kNumRanks,
                                                                  -1,
                                                                  token_padding,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  4,
                                                                  0,
                                                                  0,
                                                                  1,
                                                                  0,
                                                                  0,
                                                                  0,
                                                                  0,
                                                                  0,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr);

    constexpr int kRouteBlocks = 256;
    materialize_routes_and_token_layout<false, false><<<kRouteBlocks, kThreads, 0, stream>>>(topk_idx.data_ptr<int64_t>(),
                                                                                             local_ordinal.data_ptr<int>(),
                                                                                             tokens_per_expert_prefix.data_ptr<int>(),
                                                                                             alloc_prefix.data_ptr<int>(),
                                                                                             expert_slot.data_ptr<int>(),
                                                                                             slot_begin.data_ptr<int>(),
                                                                                             route_dst.data_ptr<int>(),
                                                                                             exec_rank.data_ptr<int>(),
                                                                                             exec_slot.data_ptr<int>(),
                                                                                             is_token_in_rank.data_ptr<bool>(),
                                                                                             num_tokens_per_rank.data_ptr<int>(),
                                                                                             num_tokens_per_rdma_rank.data_ptr<int>(),
                                                                                             nullptr,
                                                                                             total_routes,
                                                                                             routes_per_rank,
                                                                                             num_tokens,
                                                                                             -1,
                                                                                             nvs);
    if constexpr ((kTopK & (kTopK - 1)) != 0) {
        for (int source = 0; source < kNumRanks; ++source) {
            materialize_non_power_two_token_layout<<<(num_tokens + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                topk_idx.data_ptr<int64_t>() + source * routes_per_rank,
                exec_rank.data_ptr<int>() + source * routes_per_rank,
                is_token_in_rank.data_ptr<bool>() + source * num_tokens * kNumRanks,
                num_tokens_per_rank.data_ptr<int>() + source * kNumRanks,
                num_tokens_per_rdma_rank.data_ptr<int>() + source * kNumServers,
                num_tokens);
        }
    }

    return {
        route_dst,
        exec_rank,
        exec_slot,
        is_token_in_rank,
        slot_count,
        slot_begin,
        replica_expert,
        slot_expert,
        num_tokens_per_rank,
        num_tokens_per_rdma_rank,
        num_tokens_per_exec_expert,
        nvs,
    };
}

}  // namespace deep_ep::moonep
