#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <limits>

#include "admission_search_bindings.hpp"
#include "kernels/moonep_plan.cuh"
#include "kernels/moonep_transport.cuh"
#include "kernels/replica_ipc.cuh"
#include "moonep_runtime.hpp"

namespace {
using namespace deep_ep::moonep;

// Own only planner scratch. Returned tensors are borrowed until the next call.
class CountsPlanner {
    torch::Device device_;
    int tokens_;
    bool has_plan_ = false;
    torch::Tensor histogram_, ordinal_, prefix_, alloc_, initial_, expert_slot_;
    torch::Tensor route_, rank_, slot_, in_rank_, counts_, begins_, replicas_, experts_;
    torch::Tensor per_rank_, per_node_, per_expert_, exec_weights_;
    torch::Tensor seeds_, rail_, tx_, rx_, summary_, tx_headroom_, rx_headroom_, control_;

    void check(const torch::Tensor& t, torch::ScalarType dtype, const std::vector<int64_t>& shape) const {
        TORCH_CHECK(t.device() == device_ && t.is_contiguous() && t.scalar_type() == dtype && t.sizes().vec() == shape,
                    "invalid counts-planner tensor contract");
    }

    ServerLocalPlanWorkspace workspace() const {
        return {histogram_.data_ptr<int>(),
                ordinal_.data_ptr<int>(),
                prefix_.data_ptr<int>(),
                alloc_.data_ptr<int>(),
                initial_.data_ptr<int>(),
                expert_slot_.data_ptr<int>()};
    }

    ServerLocalPlanWorkspace shared_workspace(const pybind11::dict& state) const {
        auto tensor = [&](const char* name) {
            TORCH_CHECK(state.contains(name), "shared planner state is missing ", name);
            return state[name].cast<torch::Tensor>();
        };
        auto prefix = tensor("tokens_per_expert_prefix");
        auto alloc = tensor("alloc_prefix");
        auto initial = tensor("initial_alloc");
        auto expert_slot = tensor("expert_slot");
        check(prefix, torch::kInt32, {kWorldSize, kNumExperts});
        check(alloc, torch::kInt32, {kNumExperts, kWorldSize});
        check(initial, torch::kInt32, {kNumExperts, kWorldSize});
        check(expert_slot, torch::kInt32, {kWorldSize, kNumExperts});
        return {histogram_.data_ptr<int>(),
                ordinal_.data_ptr<int>(),
                prefix.data_ptr<int>(),
                alloc.data_ptr<int>(),
                initial.data_ptr<int>(),
                expert_slot.data_ptr<int>()};
    }

    pybind11::dict result(bool observed) const {
        pybind11::dict out;
        out["exec_rank"] = rank_;
        out["exec_slot"] = slot_;
        out["slot_expert"] = experts_;
        out["replica_expert"] = replicas_;
        out["slot_count"] = counts_;
        out["is_token_in_rank"] = in_rank_;
        if (observed) {
            out["seeds"] = seeds_;
            out["summary"] = summary_;
            out["control"] = control_;
            out["tx_headroom"] = tx_headroom_;
            out["rx_headroom"] = rx_headroom_;
        }
        return out;
    }

public:
    explicit CountsPlanner(const torch::Tensor& topk) : device_(topk.device()), tokens_(0) {
        TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(topk) && topk.dim() == 2 && topk.size(0) > 0 && topk.size(0) <= kMaxTokensPerRank &&
                        topk.size(1) == kTopK && topk.scalar_type() == torch::kInt64 && topk.is_contiguous(),
                    "topk must be accelerator int64 [T,K] within capacity");
        const c10::DeviceGuard guard(device_);
        tokens_ = static_cast<int>(topk.size(0));
        const auto ints = topk.options().dtype(torch::kInt32);
        const auto longs = topk.options();
        histogram_ = torch::empty({kNumExperts}, ints);
        ordinal_ = torch::empty({tokens_, kTopK}, ints);
        prefix_ = torch::empty({kWorldSize, kNumExperts}, ints);
        alloc_ = torch::empty({kNumExperts, kWorldSize}, ints);
        initial_ = torch::empty_like(alloc_);
        expert_slot_ = torch::empty_like(prefix_);
        route_ = torch::empty_like(ordinal_);
        rank_ = torch::empty_like(ordinal_);
        slot_ = torch::empty_like(ordinal_);
        in_rank_ = torch::empty({tokens_, kWorldSize}, topk.options().dtype(torch::kBool));
        counts_ = torch::empty({kWorldSize, kExecutionSlots}, ints);
        begins_ = torch::empty_like(counts_);
        experts_ = torch::empty_like(counts_);
        replicas_ = torch::empty({kWorldSize, kReplicaSlots}, ints);
        per_rank_ = torch::empty({kWorldSize}, ints);
        per_node_ = torch::empty({kNumServers}, ints);
        per_expert_ = torch::empty({kWorldSize * kExecutionSlots}, ints);
        exec_weights_ =
            torch::empty({kNumServers * tokens_ * kTopK + (kTokenPadding - 1) * kExecutionSlots}, topk.options().dtype(torch::kFloat32));
        seeds_ = torch::empty({kProbeMaxCrossServerSeeds, kProbeSeedFields}, longs);
        rail_ = torch::empty({kProbeMaxCrossServerSeeds, kRanksPerServer}, longs);
        tx_ = torch::empty({kWorldSize}, longs);
        rx_ = torch::empty_like(tx_);
        summary_ = torch::empty({kProbeSeedSummaryFields}, longs);
        tx_headroom_ = torch::empty_like(tx_);
        rx_headroom_ = torch::empty_like(tx_);
        control_ = torch::empty({kProbeSeedControlFields}, longs);
    }

    // Unlike histogram(), this is an observation only: do not overwrite
    // either the current planner histogram or cached routing ordinals.
    torch::Tensor live_counts(const torch::Tensor& ids) const {
        TORCH_CHECK(ids.device() == device_ && ids.is_contiguous() && ids.dim() == 2 && ids.size(1) == kTopK && ids.size(0) <= tokens_ &&
                        ids.numel() <= std::numeric_limits<int>::max() &&
                        (ids.scalar_type() == torch::kInt32 || ids.scalar_type() == torch::kInt64),
                    "live counts require contiguous local int32/int64 [<=capacity, topk]");
        const c10::DeviceGuard guard(device_);
        return count_live_routes(ids, at::cuda::getCurrentCUDAStream());
    }

    torch::Tensor histogram(const torch::Tensor& topk) {
        TORCH_CHECK(topk.device() == device_ && topk.is_contiguous() && topk.scalar_type() == torch::kInt64 && topk.dim() == 2 &&
                        topk.size(1) == kTopK && topk.size(0) > 0 && topk.size(0) <= tokens_,
                    "cross-server top-k must be int64 [<=capacity, topk]");
        const c10::DeviceGuard guard(device_);
        launch_local_histogram_and_ordinal(
            topk.data_ptr<int64_t>(), topk.size(0), histogram_.data_ptr<int>(), ordinal_.data_ptr<int>(), at::cuda::getCurrentCUDAStream());
        return histogram_;
    }

    void ordinal(const torch::Tensor& topk) {
        check(topk, torch::kInt64, {tokens_, kTopK});
        const c10::DeviceGuard guard(device_);
        launch_local_ordinal(topk.data_ptr<int64_t>(), tokens_, ordinal_.data_ptr<int>(), at::cuda::getCurrentCUDAStream());
    }

    pybind11::dict plan(const torch::Tensor& topk, const torch::Tensor& global_counts, int source) {
        check(topk, torch::kInt64, {tokens_, kTopK});
        check(global_counts, torch::kInt32, {kWorldSize, kNumExperts});
        TORCH_CHECK(source >= 0 && source < kWorldSize, "invalid source rank");
        const c10::DeviceGuard guard(device_);
        launch_server_local_plan_from_counts(topk.data_ptr<int64_t>(),
                                             global_counts.data_ptr<int>(),
                                             source,
                                             tokens_,
                                             kTokenPadding,
                                             workspace(),
                                             route_.data_ptr<int>(),
                                             rank_.data_ptr<int>(),
                                             slot_.data_ptr<int>(),
                                             in_rank_.data_ptr<bool>(),
                                             counts_.data_ptr<int>(),
                                             begins_.data_ptr<int>(),
                                             replicas_.data_ptr<int>(),
                                             experts_.data_ptr<int>(),
                                             per_rank_.data_ptr<int>(),
                                             per_node_.data_ptr<int>(),
                                             per_expert_.data_ptr<int>(),
                                             at::cuda::getCurrentCUDAStream());
        has_plan_ = true;
        return result(false);
    }

    pybind11::dict plan_counts(const torch::Tensor& global_counts,
                               int source,
                               double group_copy_rows = 0.,
                               double group_fixed_rows = 0.,
                               int group_alignment = 256,
                               int resident_prefix = 0) {
        check(global_counts, torch::kInt32, {kWorldSize, kNumExperts});
        TORCH_CHECK(source >= 0 && source < kWorldSize, "invalid source rank");
        TORCH_CHECK(std::isfinite(group_copy_rows) && group_copy_rows >= 0. && std::isfinite(group_fixed_rows) && group_fixed_rows >= 0. &&
                        group_alignment > 0 && group_alignment <= 4096 && resident_prefix >= 0 && resident_prefix < kWorldSize,
                    "invalid owner-group copy/fixed row prices");
        const c10::DeviceGuard guard(device_);
        launch_server_local_plan_from_counts(nullptr,
                                             global_counts.data_ptr<int>(),
                                             source,
                                             tokens_,
                                             kTokenPadding,
                                             workspace(),
                                             nullptr,
                                             nullptr,
                                             nullptr,
                                             nullptr,
                                             counts_.data_ptr<int>(),
                                             begins_.data_ptr<int>(),
                                             replicas_.data_ptr<int>(),
                                             experts_.data_ptr<int>(),
                                             per_rank_.data_ptr<int>(),
                                             per_node_.data_ptr<int>(),
                                             per_expert_.data_ptr<int>(),
                                             at::cuda::getCurrentCUDAStream(),
                                             false,
                                             nullptr,
                                             nullptr,
                                             nullptr,
                                             nullptr,
                                             nullptr,
                                             static_cast<float>(group_copy_rows),
                                             static_cast<float>(group_fixed_rows),
                                             group_alignment,
                                             resident_prefix);
        has_plan_ = true;
        // No token routes have been materialized by this entry point.
        pybind11::dict out;
        out["slot_expert"] = experts_;
        out["replica_expert"] = replicas_;
        out["slot_count"] = counts_;
        return out;
    }

    pybind11::dict plan_cross_server(const torch::Tensor& topk,
                                     const torch::Tensor& global_counts,
                                     int source,
                                     const torch::Tensor& tx_headroom,
                                     const torch::Tensor& rx_headroom,
                                     int64_t expert_weight_bytes,
                                     int64_t admission_chunk_bytes,
                                     int max_seeds) {
        TORCH_CHECK(topk.scalar_type() == torch::kInt64 && topk.dim() == 2 && topk.size(1) == kTopK && topk.size(0) <= tokens_,
                    "cross-server top-k must be int64 [<=capacity, topk], got ",
                    topk.sizes(),
                    " capacity ",
                    tokens_);
        TORCH_CHECK(global_counts.scalar_type() == torch::kInt32 && global_counts.dim() == 2 && global_counts.size(0) == kWorldSize &&
                        global_counts.size(1) == kNumExperts,
                    "cross-server counts shape ",
                    global_counts.sizes(),
                    " does not match compiled world ",
                    kWorldSize,
                    " and experts ",
                    kNumExperts);
        TORCH_CHECK(tx_headroom.scalar_type() == torch::kInt64 && tx_headroom.numel() == kWorldSize,
                    "cross-server tx headroom must have compiled world ",
                    kWorldSize);
        TORCH_CHECK(rx_headroom.scalar_type() == torch::kInt64 && rx_headroom.numel() == kWorldSize,
                    "cross-server rx headroom must have compiled world ",
                    kWorldSize);
        TORCH_CHECK(source >= 0 && source < kWorldSize, "invalid source rank");
        TORCH_CHECK(tx_headroom.device() == global_counts.device() && rx_headroom.device() == global_counts.device(),
                    "cross-server planner inputs must share one device");
        TORCH_CHECK(expert_weight_bytes > 0 && admission_chunk_bytes > 0, "cross-server Weight sizes must be positive");
        TORCH_CHECK(max_seeds >= 0 && max_seeds <= kProbeMaxCrossServerSeeds, "invalid cross-server seed cap");
        const c10::DeviceGuard guard(device_);
        launch_cross_server_seed_plan(global_counts.data_ptr<int>(),
                                      tx_headroom.data_ptr<int64_t>(),
                                      rx_headroom.data_ptr<int64_t>(),
                                      expert_weight_bytes,
                                      admission_chunk_bytes,
                                      max_seeds,
                                      seeds_.data_ptr<int64_t>(),
                                      rail_.data_ptr<int64_t>(),
                                      tx_.data_ptr<int64_t>(),
                                      rx_.data_ptr<int64_t>(),
                                      summary_.data_ptr<int64_t>(),
                                      at::cuda::getCurrentCUDAStream());
        launch_server_local_plan_from_counts(topk.data_ptr<int64_t>(),
                                             global_counts.data_ptr<int>(),
                                             source,
                                             topk.size(0),
                                             kTokenPadding,
                                             workspace(),
                                             route_.data_ptr<int>(),
                                             rank_.data_ptr<int>(),
                                             slot_.data_ptr<int>(),
                                             in_rank_.data_ptr<bool>(),
                                             counts_.data_ptr<int>(),
                                             begins_.data_ptr<int>(),
                                             replicas_.data_ptr<int>(),
                                             experts_.data_ptr<int>(),
                                             per_rank_.data_ptr<int>(),
                                             per_node_.data_ptr<int>(),
                                             per_expert_.data_ptr<int>(),
                                             at::cuda::getCurrentCUDAStream(),
                                             true,
                                             seeds_.data_ptr<int64_t>(),
                                             rail_.data_ptr<int64_t>(),
                                             tx_.data_ptr<int64_t>(),
                                             rx_.data_ptr<int64_t>(),
                                             summary_.data_ptr<int64_t>());
        has_plan_ = true;
        auto out = result(false);
        out["cross_server_seeds"] = seeds_;
        out["cross_server_seed_rail_bytes"] = rail_;
        out["cross_server_assigned_tx"] = tx_;
        out["cross_server_assigned_rx"] = rx_;
        out["cross_server_summary"] = summary_;
        return out;
    }

    pybind11::dict export_cached_state() const {
        TORCH_CHECK(has_plan_, "shared planner state requires a completed placement plan");
        pybind11::dict out;
        // These tensors are device-resident and intentionally borrowed. The
        // owning planner must stay alive until all consumers finish routing.
        out["tokens"] = tokens_;
        out["tokens_per_expert_prefix"] = prefix_;
        out["alloc_prefix"] = alloc_;
        out["initial_alloc"] = initial_;
        out["expert_slot"] = expert_slot_;
        return out;
    }

    void route_cached(const torch::Tensor& topk, int source, torch::Tensor routed, bool histogram_ready = false) {
        TORCH_CHECK(has_plan_, "cached routing requires a completed placement plan");
        check(topk, torch::kInt64, {tokens_, kTopK});
        check(routed, torch::kInt64, {tokens_, kTopK});
        TORCH_CHECK(source >= 0 && source < kWorldSize, "invalid source rank");
        const c10::DeviceGuard guard(device_);
        // The caller may reuse ordinals computed for this topk on this stream.
        if (!histogram_ready)
            histogram(topk);
        launch_cached_execution_routes(
            topk.data_ptr<int64_t>(), tokens_, source, workspace(), routed.data_ptr<int64_t>(), at::cuda::getCurrentCUDAStream());
    }

    void route_cached_state(
        const torch::Tensor& topk, int source, torch::Tensor routed, const pybind11::dict& state, bool histogram_ready = false) {
        check(topk, torch::kInt64, {tokens_, kTopK});
        check(routed, torch::kInt64, {tokens_, kTopK});
        TORCH_CHECK(source >= 0 && source < kWorldSize, "invalid source rank");
        TORCH_CHECK(state.contains("tokens") && state["tokens"].cast<int>() == tokens_, "shared planner token capacity mismatch");
        const c10::DeviceGuard guard(device_);
        auto shared = shared_workspace(state);
        if (!histogram_ready)
            histogram(topk);
        launch_cached_execution_routes(
            topk.data_ptr<int64_t>(), tokens_, source, shared, routed.data_ptr<int64_t>(), at::cuda::getCurrentCUDAStream());
    }

    pybind11::dict plan_observed(const torch::Tensor& topk,
                                 const torch::Tensor& global_counts,
                                 int source,
                                 const torch::Tensor& observations,
                                 const torch::Tensor& dispatch_bytes,
                                 const torch::Tensor& network_bytes) {
        check(topk, torch::kInt64, {tokens_, kTopK});
        check(global_counts, torch::kInt32, {kWorldSize, kNumExperts});
        check(observations, torch::kInt64, {kWorldSize, kNumProbeKinds, kProbeObservationFields});
        check(dispatch_bytes, torch::kInt64, {kWorldSize, kNumProbeKinds, kNumServers});
        check(network_bytes, torch::kInt64, {kWorldSize, kNumProbeKinds});
        TORCH_CHECK(source >= 0 && source < kWorldSize, "invalid source rank");
        const c10::DeviceGuard guard(device_);
        launch_observed_server_local_plan_from_counts(topk.data_ptr<int64_t>(),
                                                      global_counts.data_ptr<int>(),
                                                      source,
                                                      tokens_,
                                                      kTokenPadding,
                                                      workspace(),
                                                      route_.data_ptr<int>(),
                                                      rank_.data_ptr<int>(),
                                                      slot_.data_ptr<int>(),
                                                      in_rank_.data_ptr<bool>(),
                                                      counts_.data_ptr<int>(),
                                                      begins_.data_ptr<int>(),
                                                      nullptr,
                                                      replicas_.data_ptr<int>(),
                                                      experts_.data_ptr<int>(),
                                                      per_rank_.data_ptr<int>(),
                                                      per_node_.data_ptr<int>(),
                                                      per_expert_.data_ptr<int>(),
                                                      seeds_.data_ptr<int64_t>(),
                                                      rail_.data_ptr<int64_t>(),
                                                      tx_.data_ptr<int64_t>(),
                                                      rx_.data_ptr<int64_t>(),
                                                      summary_.data_ptr<int64_t>(),
                                                      observations.data_ptr<int64_t>(),
                                                      dispatch_bytes.data_ptr<int64_t>(),
                                                      network_bytes.data_ptr<int64_t>(),
                                                      kMoeProbe,
                                                      kProbeRhoNumerator,
                                                      kProbeRhoDenominator,
                                                      kProbePathBytesPerNs,
                                                      kProbeMaxHeadroomBytes,
                                                      kProbeExpertWeightBytes,
                                                      kProbeAdmissionChunkBytes,
                                                      kProbeMaxCrossServerSeeds,
                                                      tx_headroom_.data_ptr<int64_t>(),
                                                      rx_headroom_.data_ptr<int64_t>(),
                                                      control_.data_ptr<int64_t>(),
                                                      nullptr,
                                                      exec_weights_.data_ptr<float>(),
                                                      at::cuda::getCurrentCUDAStream());
        return result(true);
    }
};
}  // namespace

// Register no DeepEP runtime classes, so the official wheel owns the data plane.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    probeep_cpu_score::bind_admission_search(m);
    deep_ep::moonep::register_replica_ipc(m);
    m.def(
        "pack_indexed_bf16",
        [](const torch::Tensor& input, const torch::Tensor& sources, const torch::Tensor& positions, const torch::Tensor& output) {
            for (const auto& tensor : {input, sources, positions, output}) {
                TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tensor) && tensor.is_contiguous(),
                            "packing tensors must be contiguous accelerator tensors");
                TORCH_CHECK(tensor.device() == input.device(), "packing device mismatch");
            }
            TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 && output.dim() == 2 &&
                            output.scalar_type() == torch::kBFloat16 && input.size(1) == output.size(1),
                        "input/output must be bf16 [rows,H]");
            for (const auto& index : {sources, positions}) {
                TORCH_CHECK(index.dim() == 1 && index.scalar_type() == torch::kInt64, "source/destination indices must be int64 [R]");
            }
            TORCH_CHECK(sources.numel() == positions.numel(), "packing route count mismatch");
            TORCH_CHECK(!input.is_alias_of(output), "packing requires distinct input/output storage");
            TORCH_CHECK(
                input.size(1) > 0 && input.size(1) <= std::numeric_limits<int>::max() && sources.numel() <= std::numeric_limits<int>::max(),
                "packing size overflow");
            const c10::DeviceGuard guard(input.device());
            deep_ep::internode::launch_pack_indexed_bf16(input.data_ptr(),
                                                         output.data_ptr(),
                                                         sources.data_ptr<int64_t>(),
                                                         positions.data_ptr<int64_t>(),
                                                         static_cast<int>(sources.numel()),
                                                         static_cast<int>(input.size(1)),
                                                         at::cuda::getCurrentCUDAStream());
        },
        "Copy valid source rows to unique valid destination rows; padding is unchanged.");
    m.def("masked_dequant_bf16_out",
          [](const torch::Tensor& input, const torch::Tensor& scales, const torch::Tensor& counts, torch::Tensor output) {
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(input) && input.dim() == 3 && input.scalar_type() == torch::kFloat8_e4m3fn &&
                              input.is_contiguous(),
                          "input must be contiguous accelerator E4M3FN [experts, capacity, hidden]");
              TORCH_CHECK(input.size(0) > 0 && input.size(1) > 0 && input.size(2) > 0 && input.size(2) % 128 == 0,
                          "invalid masked dequant capacity");
              TORCH_CHECK(output.sizes() == input.sizes() && output.is_contiguous() && output.scalar_type() == torch::kBFloat16 &&
                              output.device() == input.device(),
                          "output must be matching contiguous BF16");
              TORCH_CHECK(scales.dim() == 3 && scales.size(0) == input.size(0) && scales.size(1) == input.size(1) &&
                              scales.size(2) == input.size(2) / 128 && scales.scalar_type() == torch::kFloat32 &&
                              scales.device() == input.device(),
                          "scales must be FP32 [experts, capacity, hidden/128]");
              TORCH_CHECK(counts.dim() == 1 && counts.size(0) == input.size(0) && counts.scalar_type() == torch::kInt32 &&
                              counts.is_contiguous() && counts.device() == input.device(),
                          "counts must be contiguous accelerator int32");
              const c10::DeviceGuard guard(input.device());
              deep_ep::internode::launch_masked_dequant_bf16(input.data_ptr(),
                                                             scales.data_ptr<float>(),
                                                             counts.data_ptr<int>(),
                                                             output.data_ptr(),
                                                             input.size(0),
                                                             input.size(1),
                                                             input.size(2),
                                                             scales.stride(0),
                                                             scales.stride(1),
                                                             scales.stride(2),
                                                             at::cuda::getCurrentCUDAStream());
          });
    m.def("masked_swiglu_bf16", [](const torch::Tensor& gate, const torch::Tensor& up, const torch::Tensor& counts) {
        TORCH_CHECK(
            gate.dim() == 3 && gate.scalar_type() == torch::kBFloat16 && up.sizes() == gate.sizes() && up.scalar_type() == torch::kBFloat16,
            "gate/up must be BF16 [experts, capacity, hidden]");
        TORCH_CHECK(counts.dim() == 1 && counts.size(0) == gate.size(0) && counts.scalar_type() == torch::kInt32,
                    "counts must be int32 [experts]");
        for (const auto& tensor : {gate, up, counts}) {
            TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tensor) && tensor.is_contiguous() && tensor.device() == gate.device(),
                        "activation tensors must share one device and be contiguous");
        }
        for (const auto size : gate.sizes()) {
            TORCH_CHECK(size > 0 && size <= std::numeric_limits<int>::max(), "invalid activation dimensions");
        }
        const c10::DeviceGuard guard(gate.device());
        deep_ep::internode::launch_masked_swiglu_bf16(gate.data_ptr(),
                                                      up.data_ptr(),
                                                      counts.data_ptr<int>(),
                                                      static_cast<int>(gate.size(0)),
                                                      static_cast<int>(gate.size(1)),
                                                      static_cast<int>(gate.size(2)),
                                                      at::cuda::getCurrentCUDAStream());
    });
    m.def("masked_swiglu_bf16_packed", [](const torch::Tensor& gate_up, const torch::Tensor& output, const torch::Tensor& counts) {
        TORCH_CHECK(gate_up.dim() == 3 && gate_up.scalar_type() == torch::kBFloat16 && output.dim() == 3 &&
                        output.scalar_type() == torch::kBFloat16 && output.size(0) == gate_up.size(0) &&
                        output.size(1) == gate_up.size(1) && gate_up.size(2) == output.size(2) * 2,
                    "gate_up must be BF16 [experts, capacity, 2 * hidden] and output [experts, capacity, hidden]");
        TORCH_CHECK(counts.dim() == 1 && counts.size(0) == gate_up.size(0) && counts.scalar_type() == torch::kInt32,
                    "counts must be int32 [experts]");
        for (const auto& tensor : {gate_up, output, counts}) {
            TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tensor) && tensor.is_contiguous() && tensor.device() == gate_up.device(),
                        "packed activation tensors must share one device and be contiguous");
        }
        for (const auto size : output.sizes()) {
            TORCH_CHECK(size > 0 && size <= std::numeric_limits<int>::max(), "invalid activation dimensions");
        }
        const c10::DeviceGuard guard(gate_up.device());
        deep_ep::internode::launch_masked_swiglu_bf16_packed(gate_up.data_ptr(),
                                                             output.data_ptr(),
                                                             counts.data_ptr<int>(),
                                                             static_cast<int>(gate_up.size(0)),
                                                             static_cast<int>(gate_up.size(1)),
                                                             static_cast<int>(output.size(2)),
                                                             at::cuda::getCurrentCUDAStream());
    });
    pybind11::class_<CountsPlanner>(m, "CountsPlanner")
        .def(pybind11::init<const torch::Tensor&>())
        .def("histogram", &CountsPlanner::histogram)
        .def("live_counts", &CountsPlanner::live_counts)
        .def("ordinal", &CountsPlanner::ordinal)
        .def("plan", &CountsPlanner::plan)
        .def("plan_counts",
             &CountsPlanner::plan_counts,
             pybind11::arg("global_counts"),
             pybind11::arg("source"),
             pybind11::arg("group_copy_rows") = 0.,
             pybind11::arg("group_fixed_rows") = 0.,
             pybind11::arg("group_alignment") = 256,
             pybind11::arg("resident_prefix") = 0)
        .def("plan_cross_server", &CountsPlanner::plan_cross_server)
        .def("export_cached_state", &CountsPlanner::export_cached_state)
        .def("route_cached",
             &CountsPlanner::route_cached,
             pybind11::arg("topk"),
             pybind11::arg("source"),
             pybind11::arg("routed"),
             pybind11::arg("histogram_ready") = false)
        .def("route_cached_state",
             &CountsPlanner::route_cached_state,
             pybind11::arg("topk"),
             pybind11::arg("source"),
             pybind11::arg("routed"),
             pybind11::arg("state"),
             pybind11::arg("histogram_ready") = false)
        .def("plan_observed", &CountsPlanner::plan_observed);
    m.def("get_balanced_world_size", []() { return deep_ep::moonep::kWorldSize; });
#if defined(PROBEEP_MUSA_BUILD)
    m.attr("owner_group_costed") = true;
    m.attr("owner_group_split") = pybind11::make_tuple(kWorldSize, kLocalExperts, kReplicaSlots, kRanksPerServer);
#else
    m.attr("owner_group_costed") = false;
    m.attr("owner_group_split") = pybind11::none();
#endif
    m.def("get_planner_config", []() {
        pybind11::dict out;
        out["experts"] = kNumExperts;
        out["topk"] = kTopK;
        out["hidden"] = kHidden;
        out["intermediate"] = kExpertIntermediate;
        out["world"] = kWorldSize;
        out["ranks_per_server"] = kRanksPerServer;
        out["replica_slots"] = kReplicaSlots;
        out["max_tokens"] = kMaxTokensPerRank;
#if defined(PROBEEP_MUSA_BUILD)
        out["owner_group_split"] = true;
#else
        out["owner_group_split"] = false;
#endif
        return out;
    });
    m.def("get_balanced_num_servers", []() { return deep_ep::moonep::kNumServers; });
    m.def(
        "plan_server_local",
        [](const torch::Tensor& topk, int ranks_per_server, int local_experts, int replica_slots, int token_padding) {
            const auto plan = deep_ep::moonep::plan_server_local_cuda(topk, ranks_per_server, local_experts, replica_slots, token_padding);
            pybind11::dict result;
            result["exec_rank"] = plan.exec_rank;
            result["exec_slot"] = plan.exec_slot;
            result["route_dst"] = plan.route_dst;
            result["slot_expert"] = plan.slot_expert;
            result["replica_expert"] = plan.replica_expert;
            result["slot_count"] = plan.slot_count;
            result["slot_begin"] = plan.slot_begin;
            result["is_token_in_rank"] = plan.is_token_in_rank;
            result["num_tokens_per_rank"] = plan.num_tokens_per_rank;
            result["num_tokens_per_rdma_rank"] = plan.num_tokens_per_rdma_rank;
            result["num_tokens_per_exec_expert"] = plan.num_tokens_per_exec_expert;
            result["nvs"] = plan.nvs;
            return result;
        },
        pybind11::arg("topk_idx"),
        pybind11::arg("ranks_per_server"),
        pybind11::arg("local_experts"),
        pybind11::arg("replica_slots") = 16,
        pybind11::arg("token_padding") = 8);
    m.def("reduce_route_bf16_values",
          [](const torch::Tensor& values,
             const torch::Tensor& weights,
             const torch::Tensor& order,
             const torch::Tensor& offsets,
             const torch::Tensor& output) {
              for (const auto& tensor : {values, weights, order, offsets, output}) {
                  TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tensor) && tensor.is_contiguous(),
                              "reduction tensors must be contiguous accelerator tensors");
                  TORCH_CHECK(tensor.device() == values.device(), "reduction device mismatch");
              }
              TORCH_CHECK(values.dim() == 2 && values.scalar_type() == torch::kBFloat16, "values must be bf16 [R,H]");
              TORCH_CHECK(weights.dim() == 1 && weights.scalar_type() == torch::kFloat32 && weights.numel() == values.size(0),
                          "weights must be float32 [R]");
              TORCH_CHECK(order.dim() == 1 && order.scalar_type() == torch::kInt64 && order.numel() == values.size(0),
                          "order must be int64 [R]");
              TORCH_CHECK(output.dim() == 2 && output.scalar_type() == torch::kFloat32 && output.size(1) == values.size(1),
                          "output must be float32 [T,H]");
              TORCH_CHECK(offsets.dim() == 1 && offsets.scalar_type() == torch::kInt32 && offsets.numel() == output.size(0) + 1,
                          "offsets must be int32 [T+1]");
              if (output.size(0) > 0) {
                  deep_ep::internode::launch_route_reduce_bf16(values.data_ptr(),
                                                               weights.data_ptr<float>(),
                                                               order.data_ptr<int64_t>(),
                                                               offsets.data_ptr<int>(),
                                                               output.data_ptr<float>(),
                                                               static_cast<int>(output.size(0)),
                                                               static_cast<int>(output.size(1)),
                                                               at::cuda::getCurrentCUDAStream());
              }
          });
    m.def("reduce_padded_bf16",
          [](const torch::Tensor& values,
             const torch::Tensor& weights,
             const torch::Tensor& positions,
             const torch::Tensor& order,
             const torch::Tensor& offsets,
             const torch::Tensor& output) {
              for (const auto& tensor : {values, weights, positions, order, offsets, output}) {
                  TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tensor) && tensor.is_contiguous(),
                              "reduction tensors must be contiguous accelerator tensors");
                  TORCH_CHECK(tensor.device() == values.device(), "reduction device mismatch");
              }
              TORCH_CHECK(values.dim() == 2 && values.scalar_type() == torch::kBFloat16, "values must be bf16 [padded_rows,H]");
              TORCH_CHECK(weights.dim() == 1 && weights.scalar_type() == torch::kFloat32, "weights must be float32 [R]");
              for (const auto& index : {positions, order}) {
                  TORCH_CHECK(index.dim() == 1 && index.scalar_type() == torch::kInt64 && index.numel() == weights.numel(),
                              "positions/order must be int64 [R]");
              }
              TORCH_CHECK(output.dim() == 2 && output.scalar_type() == torch::kBFloat16 && output.size(1) == values.size(1),
                          "output must be bf16 [T,H]");
              TORCH_CHECK(offsets.dim() == 1 && offsets.scalar_type() == torch::kInt32 && offsets.numel() == output.size(0) + 1,
                          "offsets must be int32 [T+1]");
              TORCH_CHECK(values.size(1) > 0 && values.size(1) <= std::numeric_limits<int>::max() &&
                              output.size(0) <= std::numeric_limits<int>::max() && weights.numel() <= std::numeric_limits<int>::max(),
                          "reduction size overflow");
              // Internal route metadata must contain valid row indices and CSR offsets.
              const c10::DeviceGuard guard(values.device());
              deep_ep::internode::launch_route_reduce_padded_bf16(values.data_ptr(),
                                                                  weights.data_ptr<float>(),
                                                                  positions.data_ptr<int64_t>(),
                                                                  order.data_ptr<int64_t>(),
                                                                  offsets.data_ptr<int>(),
                                                                  output.data_ptr(),
                                                                  static_cast<int>(output.size(0)),
                                                                  static_cast<int>(values.size(1)),
                                                                  at::cuda::getCurrentCUDAStream());
          });
}
