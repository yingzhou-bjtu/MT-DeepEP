#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace deep_ep::internode {
struct BalancedExpertTransportContext;
}

namespace deep_ep::moonep {

// The balanced data plane is compiled for the requested server count so the
// hot kernels retain constant dimensions.  The experiment launcher sets this
// single parameter from NUM_NODES; every other topology dimension is derived.
#ifndef DEEPEP_BALANCED_NUM_SERVERS
#error "DEEPEP_BALANCED_NUM_SERVERS must be derived from NUM_NODES by setup.py"
#endif
#ifndef DEEPEP_BALANCED_NUM_EXPERTS
#error "DEEPEP_BALANCED_NUM_EXPERTS must be derived from NUM_EXPERTS by setup.py"
#endif
#ifndef DEEPEP_BALANCED_HIDDEN
#error "DEEPEP_BALANCED_HIDDEN must be derived from HIDDEN by setup.py"
#endif
#ifndef DEEPEP_BALANCED_FFN_INTERMEDIATE
#error "DEEPEP_BALANCED_FFN_INTERMEDIATE must be derived from FFN_INTERMEDIATE by setup.py"
#endif
#ifndef DEEPEP_BALANCED_MAX_TOKENS_PER_RANK
#error "DEEPEP_BALANCED_MAX_TOKENS_PER_RANK must be set by setup.py"
#endif
#ifndef DEEPEP_BALANCED_RANKS_PER_SERVER
#define DEEPEP_BALANCED_RANKS_PER_SERVER 8
#endif
#ifndef PROBEEP_MUSA_REPLICA_SLOTS
#define PROBEEP_MUSA_REPLICA_SLOTS 16
#endif
// Deployment topology. The default matches the production NVLink domain; test
// configurations may shrink it to run the same kernels on fewer devices.
constexpr int kRanksPerServer = DEEPEP_BALANCED_RANKS_PER_SERVER;
constexpr int kNumServers = DEEPEP_BALANCED_NUM_SERVERS;
constexpr int kWorldSize = kRanksPerServer * kNumServers;
constexpr int kNumExperts = DEEPEP_BALANCED_NUM_EXPERTS;
constexpr int kLocalExperts = kNumExperts / kWorldSize;
constexpr int kReplicaSlots = PROBEEP_MUSA_REPLICA_SLOTS;
constexpr int kExecutionSlots = kLocalExperts + kReplicaSlots;
#ifndef DEEPEP_BALANCED_TOP_K
#define DEEPEP_BALANCED_TOP_K 8
#endif
constexpr int kTopK = DEEPEP_BALANCED_TOP_K;
constexpr int kMaxTokensPerRank = DEEPEP_BALANCED_MAX_TOKENS_PER_RANK;
// MUSA MATE grouped GEMM accepts the native grouped row counts directly, so
// padding each execution slot only creates holes that must later be compacted.
// Keep the CUDA/Hopper alignment contract unchanged while making the MUSA
// balanced data plane use the exact assignment prefix.
#if defined(PROBEEP_MUSA_BUILD)
constexpr int kTokenPadding = 1;
#else
constexpr int kTokenPadding = 8;
#endif
constexpr int kMaxAssignmentsPerRank = kMaxTokensPerRank * kTopK;
// All routes may legally target one home server.  Server-local balancing then
// gives each of its eight execution ranks R*S*K/G assignments.
constexpr int kMaxAssignmentsPerExecutionRank = kWorldSize * kMaxAssignmentsPerRank / kRanksPerServer;
constexpr int kMaxExecutionRows = kMaxAssignmentsPerExecutionRank + (kTokenPadding - 1) * kExecutionSlots;
// Hidden payloads are deduplicated per destination rank, not per assignment.
// In the worst case every source token selects this rank, hence R*S rows.
constexpr int kMaxTransportRows = kWorldSize * kMaxTokensPerRank;
#if defined(PROBEEP_MUSA_BUILD)
// The MUSA Scheme-B path serializes dispatch/combine and releases each handle
// before the next transaction. One plan slot is therefore sufficient and
// avoids reserving three copies of the large max-token execution buffers.
constexpr int kPlanRingSlots = 1;
#else
constexpr int kPlanRingSlots = 3;
#endif
// Weight transport lifetime is independent of the two replica banks. Reuse
// the execution ring index so three forward transactions may retain their
// RDMA source windows while the NIC completes them asynchronously.
constexpr int kWeightRingSlots = kPlanRingSlots;
constexpr int kExpertBanks = 2;
constexpr int kHidden = DEEPEP_BALANCED_HIDDEN;
constexpr int kExpertIntermediate = DEEPEP_BALANCED_FFN_INTERMEDIATE;
constexpr int kFp8ScaleBlock = 128;
constexpr int kFp8Scales = kHidden / kFp8ScaleBlock;
#ifndef PROBEEP_MUSA_NUM_SMS
#define PROBEEP_MUSA_NUM_SMS 24
#endif
#if defined(PROBEEP_MUSA_BUILD)
constexpr int kNumSms = PROBEEP_MUSA_NUM_SMS;
#else
constexpr int kNumSms = 24;
#endif
constexpr int kNumChannels = kNumSms / 2;
constexpr int kNumProbeKinds = 2;
// Compute can run several layers ahead of the communication stream under the
// cross-layer wavefront. Keep enough transient samples that a new generation
// does not normally recycle an observation whose network half is still live.
constexpr int kProbeRingSlots = 8;
constexpr int kProbeObservationFields = 9;
constexpr int kProbeMaxCrossServerSeeds = 32;
// A migration must buy enough reduction in the observed global MLP tail to
// amortize replica publication and the extra Dispatch work. The test is made
// once per plan before the first seed; it adds no communication or kernel.
constexpr std::int64_t kProbeMinPredictedComputeGainNs = 1'500'000;
constexpr int kProbeSeedFields = 5;
constexpr int kProbeSeedSummaryCountOffset = 2 * kNumServers;
constexpr int kProbeSeedSummaryFields = 2 * kNumServers + 4;
constexpr int kProbeSeedControlFields = 12;
// Overall critical channel (10 fields), its six cumulative phase timestamps,
// then independent source and destination critical paths. A single overall
// channel can be a receiver and must not be used to diagnose source staging.
constexpr int kProbeWeightTelemetryFields = 27;
constexpr std::int64_t kProbeExpertWeightBytes = 3ll * kHidden * kExpertIntermediate * sizeof(std::uint16_t);
// Use the data-plane packet as the admission quantum.  A coarser quantum can
// reject an expert even when aggregate rail headroom is sufficient.
constexpr std::int64_t kProbeTransportChunkBytes = 256ll * 1024;
constexpr std::int64_t kProbeAdmissionChunkBytes = kProbeTransportChunkBytes;
constexpr int kProbeRhoNumerator = 90;
constexpr int kProbeRhoDenominator = 100;
constexpr std::int64_t kProbePathBytesPerNs = 25;
constexpr std::int64_t kProbeMaxHeadroomBytes = 128ll * 1024 * 1024;
constexpr int kDispatchWireBytesPerToken =
    ((kHidden + kFp8Scales * sizeof(float) + sizeof(std::int64_t) + kTopK * sizeof(std::int64_t) + 15) / 16) * 16;

enum ProbeKind : int {
    kAttentionProbe = 0,
    kMoeProbe = 1,
};

enum ProbeValidBit : std::uint32_t {
    kProbeComputeValid = 1u << 0,
    kProbeNetworkValid = 1u << 1,
    kProbeComplete = kProbeComputeValid | kProbeNetworkValid,
};

// One completed sample is the only observation payload consumed by a future
// planner.  The fixed payload stays device-resident and cache-line aligned.
struct alignas(32) ProbeObservation {
    std::uint64_t compute_ns;
    std::uint64_t network_ns;
    std::uint64_t generation;
    std::uint64_t valid;
    std::uint64_t dispatch_bytes[kNumServers];
    std::uint64_t network_bytes;
    std::uint64_t weight_network_ns;
    std::uint64_t weight_bytes;
    std::uint64_t current_weight_network_ns;
    std::uint64_t current_weight_bytes;
    std::uint64_t planned_compute_routes;
};

// Compute and network streams finish independently.  Two slots per A/M chain
// prevent the next generation from overwriting a completed, unpublished one.
struct alignas(32) ProbeSample {
    std::uint64_t compute_start_ns;
    std::uint64_t network_start_ns;
    std::uint64_t compute_ns;
    std::uint64_t network_ns;
    std::uint64_t generation;
    std::uint64_t dispatch_bytes[kNumServers];
    std::uint64_t network_bytes;
    std::uint64_t current_weight_network_ns;
    std::uint64_t current_weight_bytes;
    std::uint64_t planned_compute_routes;
    std::uint32_t valid_mask;
    std::uint32_t reserved;
};

struct alignas(32) ProbeLocalState {
    ProbeSample samples[kNumProbeKinds][kProbeRingSlots];
    // A completed sample outlives the transient ring. The planner reads this
    // O(1) snapshot, while the lock serializes the rare compute/network
    // completion race without involving the host.
    ProbeObservation latest_complete[kNumProbeKinds];
    std::uint64_t latest_generation[kNumProbeKinds];
    std::uint32_t latest_lock[kNumProbeKinds];
    std::uint64_t weight_network_ns[kNumProbeKinds];
    std::uint64_t weight_bytes[kNumProbeKinds];
    // The MB0 planner writes the exact post-placement global rank-max route
    // count. The following MB0 MLP probe binds it to elapsed compute time, and
    // the MB1 planner uses that pair to scale the next M-chain window.
    std::uint64_t pending_moe_compute_routes;
};

// A same-lane RDMA message remains contiguous: the expert-count vector followed by the
// two independent A/M observations.
struct alignas(32) PlanSourceState {
    int counts[kNumExperts];
    ProbeObservation observations[kNumProbeKinds];
    // Published last on the same private IBGDA QP as the payload. Consumers
    // accept a row only when this marker exactly matches their planner call.
    std::uint64_t publication_epoch;
};

// Each CUDA-IPC allocation carries this small control tail.  The normal
// DeepEP kernels still see the original num_nvl_bytes and therefore cannot
// overlap it.  A rank publishes the two source rows belonging to its NVLink
// lane here after the inter-server private-IBGDA exchange.
struct alignas(256) IpcPlanReserve {
    PlanSourceState sources[kNumServers];
};

struct alignas(256) SymmetricPlanState {
    IpcPlanReserve slots[kPlanRingSlots];
};

constexpr std::size_t kIpcPlanStateBytes = ((sizeof(IpcPlanReserve) + 255) / 256) * 256;
constexpr std::size_t kIpcPlanRingBytes = kPlanRingSlots * kIpcPlanStateBytes;
// Planner publication is independent of DeepEP token dispatch/combine. Keep
// one private NVLink-domain barrier row per ring slot so rank skew cannot mix
// planner and token-transport barrier generations.
constexpr std::size_t kIpcPlanBarrierOffset = kIpcPlanRingBytes;
constexpr std::size_t kIpcPlanBarrierStride = 256;
constexpr std::size_t kIpcPlanBarrierBytes = kPlanRingSlots * kIpcPlanBarrierStride;
// Replica publication may overlap token Combine on another CUDA stream.  It
// therefore cannot reuse DeepEP's transport barrier signals.  Keep one private
// NVLink-domain barrier row per PP bank in the IPC control tail of every rank.
constexpr std::size_t kReplicaBankBarrierOffset = kIpcPlanBarrierOffset + kIpcPlanBarrierBytes;
constexpr std::size_t kReplicaBankBarrierStride = 256;
constexpr std::size_t kReplicaBankBarrierPhases = 2;
constexpr std::size_t kReplicaBankBarrierBytes = kExpertBanks * kReplicaBankBarrierPhases * kReplicaBankBarrierStride;
constexpr std::size_t kIpcPlanReserveBytes = kReplicaBankBarrierOffset + kReplicaBankBarrierBytes;
constexpr std::size_t kSymmetricPlanBytes = ((sizeof(SymmetricPlanState) + 255) / 256) * 256;
// One NVSHMEM PE is one physical rail. The controller caps each transaction
// at 128 MiB per endpoint. Independent ring slots keep an old TX window alive
// until its deferred ACK/completion check and keep RX materialization separate
// from the following transactions. Replica-bank selection remains orthogonal.
constexpr std::size_t kSymmetricWeightTxOffset = kSymmetricPlanBytes;
constexpr std::size_t kSymmetricWeightRxOffset = kSymmetricWeightTxOffset + kWeightRingSlots * kProbeMaxHeadroomBytes;
constexpr std::size_t kSymmetricWeightSignalOffset = kSymmetricWeightRxOffset + kWeightRingSlots * kProbeMaxHeadroomBytes;
// Fused Weight and Token workers share DeepEP's channel QPs. The control tail
// carries the direct-peer ready/fingerprint handshake, transfer
// completion, materialization ACK, deferred slot retirement,
// first-Weight-chunk priority release, and phase timestamps for every
// channel/slot. Seven peer-indexed vectors are ready, hash, TX epoch, RX epoch,
// ACK epoch, pending TX, and pending ACK. Twenty scalar vectors include the
// producer state plus eight fused local-copy worker epochs and one local-ready
// epoch. The latter make Weight-before-Token a grid-wide contract without a
// second data-plane kernel.
constexpr std::size_t kSymmetricWeightSignalBytes = kWeightRingSlots * (20 + 7 * kNumServers) * kNumChannels * sizeof(std::uint64_t);
constexpr std::size_t kSymmetricRuntimeBytes = ((kSymmetricWeightSignalOffset + kSymmetricWeightSignalBytes + 255) / 256) * 256;

static_assert(kWorldSize == kRanksPerServer * kNumServers);
static_assert(kNumExperts == kWorldSize * kLocalExperts);
static_assert(kNumServers == 1 || kNumServers == 2 || kNumServers == 4 || kNumServers == 8);
static_assert(kNumExperts % kWorldSize == 0);
static_assert(kNumExperts <= 256 && kNumExperts % 32 == 0, "the fused planner supports 32..256 experts in warp units");
static_assert(kHidden > 0 && kHidden % kFp8ScaleBlock == 0);
static_assert(kExpertIntermediate > 0);
static_assert(kDispatchWireBytesPerToken % 16 == 0);
static_assert(sizeof(ProbeObservation) % 32 == 0);
static_assert(sizeof(ProbeSample) % 32 == 0);
static_assert(sizeof(PlanSourceState) % 32 == 0);
static_assert(sizeof(IpcPlanReserve) % 256 == 0);
static_assert(sizeof(SymmetricPlanState) % 256 == 0);

// All tensors in this structure are allocated once by configure_balanced().
// A handle only copies Tensor references; it never allocates iteration-sized
// device storage.  Receive tensors expose their full fixed capacity and
// recv_count is the device-resident valid prefix consumed by combine.
struct BalancedSlotStorage {
    // Planner scratch and materialized plan.
    torch::Tensor local_histogram;           // [E], int32
    torch::Tensor local_ordinal;             // [S*K], int32
    torch::Tensor gathered_counts;           // [R,E], int32
    torch::Tensor tokens_per_expert_prefix;  // [R,E], int32
    torch::Tensor alloc_prefix;              // [E,R], int32
    torch::Tensor initial_alloc;             // [E,R], int32 planner scratch
    torch::Tensor expert_slot;               // [R,E], int32
    torch::Tensor route_dst;                 // [S,K], int32
    torch::Tensor exec_rank;                 // [S,K], int32
    torch::Tensor exec_slot;                 // [S,K], int32
    torch::Tensor is_token_in_rank;          // [S,R], bool
    torch::Tensor slot_count;                // [R,L+B], int32
    torch::Tensor slot_begin;                // [R,L+B], int32
    torch::Tensor grouped_mm_offsets;        // [R,L+B], int32
    torch::Tensor replica_expert;            // [R,B], int32
    torch::Tensor slot_expert;               // [R,L+B], int32
    torch::Tensor num_tokens_per_rank;       // [R], int32
    torch::Tensor num_tokens_per_rdma_rank;  // [N], int32
    torch::Tensor num_tokens_per_exec_slot;  // [R*(L+B)], int32
    torch::Tensor probe_observations;        // [R,2,9], int64
    torch::Tensor probe_dispatch_bytes;      // [R,2,N], int64
    torch::Tensor probe_network_bytes;       // [R,2], int64
    torch::Tensor probe_tx_headroom;         // [R], int64
    torch::Tensor probe_rx_headroom;         // [R], int64
    torch::Tensor probe_seed_rows;           // [32,5], int64
    torch::Tensor probe_seed_rail_bytes;     // [32,G], int64
    torch::Tensor probe_seed_assigned_tx;    // [R], int64
    torch::Tensor probe_seed_assigned_rx;    // [R], int64
    torch::Tensor probe_seed_summary;        // [2*N+4], int64
    // [kind, generation, valid endpoints, rho numerator, rank max before,
    //  rank max after, remote-slot max, waterfill steps,
    //  effective compute window ns, observed compute max ns,
    //  current planned routes, observed planned routes].
    torch::Tensor probe_seed_control;  // [12], int64
    // [generation, TX bytes, RX bytes, TX ranges, RX ranges,
    //  TX fingerprint, RX fingerprint, completed, stage ns, critical channel,
    //  ready ns, first submit ns, all submitted ns, source complete ns,
    //  receive observed ns, channel complete ns]. Phase timestamps are
    // cumulative for the same critical channel. The fingerprints sample range
    // boundaries; end-to-end MoE validation remains the full payload check.
    torch::Tensor probe_weight_telemetry;  // [27], int64

    // Fixed-capacity grouped execution input and combine output.
    torch::Tensor exec_x;                 // [max_NvS,H], fp8 e4m3
    torch::Tensor exec_x_scales;          // [max_NvS,H/128], fp32
    torch::Tensor exec_weights;           // [max_NvS], fp32
    torch::Tensor exec_y;                 // [max_NvS,H], bf16
    torch::Tensor combined_x;             // [S,H], bf16
    torch::Tensor combined_topk_weights;  // [S,K], fp32

    // Persistent normal-path receive metadata.  A transport row can fan out
    // to up to K execution rows without another full-size pack/unpack pass.
    torch::Tensor recv_route_rows;                  // [R*S,K], int32
    torch::Tensor recv_src_meta;                    // [R*S,source_meta_bytes], uint8
    torch::Tensor rdma_channel_prefix_matrix;       // [N,C], int32
    torch::Tensor recv_rdma_channel_prefix_matrix;  // [N,C], int32
    torch::Tensor recv_rdma_rank_prefix_sum;        // [N], int32
    torch::Tensor gbl_channel_prefix_matrix;        // [R,C], int32
    torch::Tensor recv_gbl_channel_prefix_matrix;   // [R,C], int32
    torch::Tensor recv_gbl_rank_prefix_sum;         // [R], int32
    torch::Tensor send_rdma_head;                   // [S,N], int32
    torch::Tensor send_nvl_head;                    // [R*S,G], int32
    torch::Tensor recv_count;                       // [1], int32
    torch::Tensor recv_rdma_count;                  // [1], int32
};

class BalancedRuntime;

class BalancedHandle {
public:
    BalancedHandle() = default;

    int slot() const { return slot_; }
    std::uint64_t generation() const { return generation_; }
    int num_tokens() const { return num_tokens_; }
    int expert_bank() const {
        if (generation_ == 0 || slot_ < 0)
            return -1;
        return static_cast<int>(((generation_ - 1) * kPlanRingSlots + slot_) % kExpertBanks);
    }
    int weight_slot() const { return slot_; }

    const torch::Tensor& route_dst() const { return storage_->route_dst; }
    const torch::Tensor& exec_rank() const { return storage_->exec_rank; }
    const torch::Tensor& exec_slot() const { return storage_->exec_slot; }
    const torch::Tensor& is_token_in_rank() const { return storage_->is_token_in_rank; }
    const torch::Tensor& slot_count() const { return storage_->slot_count; }
    const torch::Tensor& slot_begin() const { return storage_->slot_begin; }
    const torch::Tensor& grouped_mm_offsets() const { return storage_->grouped_mm_offsets; }
    const torch::Tensor& replica_expert() const { return storage_->replica_expert; }
    const torch::Tensor& slot_expert() const { return storage_->slot_expert; }
    const torch::Tensor& num_tokens_per_rank() const { return storage_->num_tokens_per_rank; }
    const torch::Tensor& num_tokens_per_rdma_rank() const { return storage_->num_tokens_per_rdma_rank; }
    const torch::Tensor& num_tokens_per_exec_slot() const { return storage_->num_tokens_per_exec_slot; }
    const torch::Tensor& exec_x() const { return storage_->exec_x; }
    const torch::Tensor& exec_x_scales() const { return storage_->exec_x_scales; }
    const torch::Tensor& exec_weights() const { return storage_->exec_weights; }
    const torch::Tensor& exec_y() const { return storage_->exec_y; }
    const torch::Tensor& combined_x() const { return storage_->combined_x; }
    const torch::Tensor& recv_count() const { return storage_->recv_count; }
    const torch::Tensor& recv_src_meta() const { return storage_->recv_src_meta; }
    const torch::Tensor& recv_route_rows() const { return storage_->recv_route_rows; }
    const torch::Tensor& probe_observations() const { return storage_->probe_observations; }
    const torch::Tensor& probe_dispatch_bytes() const { return storage_->probe_dispatch_bytes; }
    const torch::Tensor& probe_network_bytes() const { return storage_->probe_network_bytes; }
    const torch::Tensor& probe_tx_headroom() const { return storage_->probe_tx_headroom; }
    const torch::Tensor& probe_rx_headroom() const { return storage_->probe_rx_headroom; }
    const torch::Tensor& probe_seed_rows() const { return storage_->probe_seed_rows; }
    const torch::Tensor& probe_seed_rail_bytes() const { return storage_->probe_seed_rail_bytes; }
    const torch::Tensor& probe_seed_assigned_tx() const { return storage_->probe_seed_assigned_tx; }
    const torch::Tensor& probe_seed_assigned_rx() const { return storage_->probe_seed_assigned_rx; }
    const torch::Tensor& probe_seed_summary() const { return storage_->probe_seed_summary; }
    const torch::Tensor& probe_seed_control() const { return storage_->probe_seed_control; }
    const torch::Tensor& probe_weight_telemetry() const { return storage_->probe_weight_telemetry; }

    // Marks whether the plan must remain live through backward.  Buffer's
    // combine path calls this exactly once: forward-only releases immediately,
    // training records a forward-complete event and grad_reduce releases it.
    void finish(cudaStream_t completion_stream, bool backward_follows) const;

private:
    friend class BalancedRuntime;

    BalancedHandle(
        int slot, std::uint64_t generation, int num_tokens, std::shared_ptr<BalancedSlotStorage> storage, BalancedRuntime* runtime)
        : slot_(slot), generation_(generation), num_tokens_(num_tokens), storage_(std::move(storage)), runtime_(runtime) {}

    int slot_ = -1;
    std::uint64_t generation_ = 0;
    int num_tokens_ = 0;
    std::shared_ptr<BalancedSlotStorage> storage_;
    BalancedRuntime* runtime_ = nullptr;
};

// Owns the persistent topology-specialized execution ring. acquire/release only
// enqueue CUDA event dependencies; neither method queries or synchronizes the
// device.  The release event is recorded by combine for forward-only use and
// by gradient reduction when backward is enabled.
class BalancedRuntime {
public:
    BalancedRuntime() = default;
    ~BalancedRuntime();

    BalancedRuntime(const BalancedRuntime&) = delete;
    BalancedRuntime& operator=(const BalancedRuntime&) = delete;

    void configure(int rank,
                   int device_id,
                   int source_meta_bytes,
                   int64_t transport_nvl_bytes,
                   void* local_nvl_base,
                   void** peer_nvl_bases,
                   int** barrier_signal_ptrs,
                   void* symmetric_plan_base,
                   const at::cuda::CUDAStream& comm_stream,
                   int max_cross_server_seeds,
                   int rho_numerator,
                   int rho_denominator);

    bool is_configured() const { return configured_; }
    int max_cross_server_seeds() const { return max_cross_server_seeds_; }
    int rho_numerator() const { return rho_numerator_; }
    int rho_denominator() const { return rho_denominator_; }
    int64_t ipc_plan_reserve_offset(int slot) const { return transport_nvl_bytes_ + slot * kIpcPlanStateBytes; }
    int64_t ipc_plan_barrier_offset(int slot) const { return transport_nvl_bytes_ + kIpcPlanBarrierOffset + slot * kIpcPlanBarrierStride; }
    IpcPlanReserve* symmetric_plan(int slot) const { return &static_cast<SymmetricPlanState*>(symmetric_plan_base_)->slots[slot]; }
    ProbeLocalState* local_probe_state() const { return reinterpret_cast<ProbeLocalState*>(probe_state_.data_ptr()); }
    const void* weight_descriptors() const {
        if (!weight_descriptors_.defined())
            return nullptr;
        return weight_descriptors_.data_ptr();
    }
    int num_weight_shards() const { return static_cast<int>(home_weight_shards_.size()); }
    void* symmetric_runtime_base() const { return symmetric_plan_base_; }
    torch::Tensor& transport_y() { return transport_y_; }
#if defined(PROBEEP_MUSA_BUILD)
    torch::Tensor& combined_acc() { return combined_acc_; }
    torch::Tensor& local_combined_acc() { return local_combined_acc_; }
#endif

    std::uint64_t begin_compute_probe(int kind, cudaStream_t stream);
    void end_compute_probe(int kind, std::uint64_t generation, cudaStream_t stream);
    void reset_probes(cudaStream_t stream);
    std::uint64_t active_probe_generation(int kind) const;
    void track_network_probe(const BalancedHandle& handle, int kind, std::uint64_t generation);
    void mark_network_probe_enqueued(const BalancedHandle& handle, int kind, std::uint64_t generation);

    BalancedHandle acquire(int num_tokens);
    BalancedSlotStorage& storage(const BalancedHandle& handle);
    const BalancedSlotStorage& storage(const BalancedHandle& handle) const;
    void release(const BalancedHandle& handle, cudaStream_t completion_stream);
    void defer_release(const BalancedHandle& handle, cudaStream_t completion_stream);

    void register_expert_pools(const std::vector<torch::Tensor>& home_weight_shards,
                               const std::vector<torch::Tensor>& replica_weight_shards,
                               const std::vector<torch::Tensor>& home_grad_shards,
                               const std::vector<torch::Tensor>& replica_grad_shards);
    internode::BalancedExpertTransportContext prepare_fused_weight_stage(const BalancedHandle& handle);
    void launch_local_weight_prepare(const BalancedHandle& handle, cudaStream_t stream, bool copy_in_dispatch = false);
    void launch_weight_stage(const BalancedHandle& handle, cudaStream_t stream);
    void launch_weight_commit(const BalancedHandle& handle, cudaStream_t stream);
    void launch_weight_sync(const BalancedHandle& handle, cudaStream_t stream);
    void launch_grad_reduce(const BalancedHandle& handle, cudaStream_t stream);
    void complete_backward(const BalancedHandle& handle, cudaStream_t stream);

private:
    struct RingState {
        std::shared_ptr<BalancedSlotStorage> storage;
        cudaEvent_t reusable_event = nullptr;
        std::uint64_t generation = 0;
        bool release_enqueued = true;
        bool backward_pending = false;
        bool weight_stage_pending = false;
        bool weight_transport_enqueued = false;
        bool network_probe_pending = false;
        int network_probe_kind = -1;
        std::uint64_t network_probe_generation = 0;
    };

    void validate(const BalancedHandle& handle) const;
    internode::BalancedExpertTransportContext make_weight_transport_context(const BalancedHandle& handle,
                                                                            int qp_base,
                                                                            bool include_local_copy = false) const;

    std::array<RingState, kPlanRingSlots> ring_;
    int next_slot_ = 0;
    int rank_ = -1;
    int device_id_ = -1;
    int source_meta_bytes_ = 0;
    int64_t transport_nvl_bytes_ = 0;
    void* local_nvl_base_ = nullptr;
    // These pointer tables are CUDA-resident copies built by Buffer::sync.
    void** peer_nvl_bases_ = nullptr;
    int** barrier_signal_ptrs_ = nullptr;
    void* symmetric_plan_base_ = nullptr;
    cudaStream_t comm_stream_ = nullptr;
    int max_cross_server_seeds_ = kProbeMaxCrossServerSeeds;
    int rho_numerator_ = kProbeRhoNumerator;
    int rho_denominator_ = kProbeRhoDenominator;
    bool configured_ = false;

    // Registration-time tensors retain the framework-owned expert pools and
    // contain device pointer arrays/descriptors consumed by the batched copy
    // and deterministic reduction launchers.
    std::vector<torch::Tensor> home_weight_shards_;
    std::vector<torch::Tensor> replica_weight_shards_;
    std::vector<torch::Tensor> home_grad_shards_;
    std::vector<torch::Tensor> replica_grad_shards_;
    std::vector<torch::Tensor> home_weight_pointer_tables_;
    std::vector<torch::Tensor> home_grad_pointer_tables_;
    torch::Tensor weight_descriptors_;
    torch::Tensor grad_descriptors_;
    // Combine launches are serialized on comm_stream, so all ring slots share
    // one full-card precombine target and two MUSA FP32 accumulation targets
    // instead of allocating iteration-sized temporaries. The local target
    // permits direct stores without racing remote atomic accumulation.
    torch::Tensor transport_y_;
#if defined(PROBEEP_MUSA_BUILD)
    torch::Tensor combined_acc_;
    torch::Tensor local_combined_acc_;
#endif
    torch::Tensor probe_state_;
    std::array<std::uint64_t, kNumProbeKinds> probe_generations_{};
};

}  // namespace deep_ep::moonep
