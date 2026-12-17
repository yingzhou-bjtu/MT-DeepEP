#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <limits>
#include <optional>

#include "../moonep_runtime.hpp"
#include "exception.cuh"
#include "replica_ipc.cuh"

namespace deep_ep::moonep {
namespace {

constexpr int kReplicaPullBlocks = 64;
// Admission is launched as one deterministic CTA.  The production FP8
// runtime reserves 16 replica slots; the old workspace only covered two.
constexpr int kMaxAdmissionWorld = 16;
constexpr int kMaxAdmissionHome = 64;
constexpr int kMaxAdmissionReplicas = 16;
constexpr int kMaxAdmissionCandidates = kMaxAdmissionWorld * kMaxAdmissionReplicas;

// One compiled control ABI per backend; MUSA must not instantiate GPU Double.
#if defined(PROBEEP_MUSA_BUILD)
using Control = float;
constexpr auto kControlDtype = torch::kFloat32;
#else
using Control = double;
constexpr auto kControlDtype = torch::kFloat64;
#endif

__host__ __device__ Control control_max(Control a, Control b) {
#if defined(PROBEEP_MUSA_BUILD)
    return fmaxf(a, b);
#else
    return fmax(a, b);
#endif
}

__host__ __device__ Control admission_roundoff(Control scale, int candidates) {
#if defined(PROBEEP_MUSA_BUILD)
    // Each endpoint queue has at most C updates. 8C+64 bounds the rounded
    // operations/conversions on a dependency chain; gamma_n bounds its error.
    // Four accounts for both compared expressions, input/window conversion,
    // and rounding while forming this nonnegative upper bound.
    const Control nu = (8 * candidates + 64) * (0.5f * FLT_EPSILON);
    return control_max(1e-9f, 4 * (nu / (1 - nu)) * scale);
#else
    return 1e-9;
#endif
}

__host__ __device__ Control compute_window(int64_t work, Control row_ms, Control reserve_ms) {
    const Control compute = work * row_ms;
#if defined(PROBEEP_MUSA_BUILD)
    // Lower bound the source window as well as guarding the target deadline.
    // Eight epsilons cover integer/cost conversion, product, cancellation and
    // forming/subtracting the bound, including a source with a large reserve.
    const Control error = 8 * FLT_EPSILON * (compute + reserve_ms);
    if (!isfinite(compute) || !isfinite(error))
        return 0;
    return control_max(0, compute - reserve_ms - error);
#else
    return control_max(0, compute - reserve_ms);
#endif
}

Control control_cost(double value) {
    const Control result = static_cast<Control>(value);
#if defined(PROBEEP_MUSA_BUILD)
    TORCH_CHECK(std::isfinite(result) && (value == 0 || value >= static_cast<double>(std::numeric_limits<Control>::min())),
                "GPU control costs must be finite and representable in the backend dtype");
#endif
    return result;
}

__global__ void publish_replica_ready(int* state) {
    // Prior kernels on this stream have completed every weight/metadata write.
    __threadfence_system();
    atomicExch(state, 1);
}

__global__ void snapshot_replica_ready(const volatile int* residents,
                                       int* state,
                                       int* output,
                                       int replicas,
                                       int rank,
                                       const volatile int* changed,
                                       int* completed_blocks,
                                       int parts) {
    // Observe completion at the GPU consumer position, not at CPU submission.
    // 0: planning, 2: local metadata fixed, 1: all payloads completed.
    const int phase = atomicAdd(state, 0);
    __threadfence_system();
    for (int slot = 0; slot < replicas; ++slot) {
        const int index = rank * replicas + slot;
        bool safe = phase == 1 || (phase == 2 && changed && changed[index] < 0);
        if (phase == 2 && completed_blocks && atomicAdd(completed_blocks + slot, 0) == kReplicaPullBlocks * parts) {
            __threadfence_system();
            safe = true;
        }
        output[slot] = safe ? residents[index] : -1;
    }
    ++state[1];
    if (phase != 1)
        ++state[2];
}

template <bool DeferredCheck>
__global__ void resolve_normal_routes(const int64_t* selected,
                                      const int64_t* routed,
                                      const int64_t* route_map,
                                      int64_t* output,
                                      int64_t count,
                                      int64_t slots,
                                      int* invalid_blocks) {
    __shared__ int invalid;
    if constexpr (DeferredCheck) {
        if (threadIdx.x == 0)
            invalid = 0;
        __syncthreads();
    }
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        if (selected[i] < 0) {
            output[i] = -1;
        } else {
            const int64_t route = routed[i] < 0 ? 0 : routed[i];
            if constexpr (DeferredCheck) {
                if (route >= slots) {
                    atomicOr(&invalid, 1);
                    output[i] = -1;
                    continue;
                }
            } else {
                assert(route < slots);
            }
            output[i] = route_map[route];
        }
    }
    if constexpr (DeferredCheck) {
        __syncthreads();
        if (threadIdx.x == 0)
            invalid_blocks[blockIdx.x] = invalid;
    }
}

// Keep asynchronous bounds failure without attaching assert support to every CTA.
__global__ void validate_normal_routes(const int* invalid_blocks, int blocks) {
    int invalid = 0;
    for (int block = threadIdx.x; block < blocks; block += blockDim.x)
        invalid |= invalid_blocks[block];
    const unsigned failures = __ballot_sync(0xffffffffu, invalid != 0);
    if (threadIdx.x == 0)
        assert(failures == 0);
}

__global__ void route_normal_cross_choices(const int64_t* selected,
                                           const int* choices,
                                           const int64_t* choice_counts,
                                           int64_t* routes,
                                           int rows,
                                           int topk,
                                           int experts,
                                           int width,
                                           int home,
                                           int source) {
    const int size = rows * topk;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < size; index += blockDim.x * gridDim.x) {
        const int64_t expert = selected[index];
        if (expert < 0) {
            routes[index] = -1;
            continue;
        }
        assert(expert < experts);
        const int count = static_cast<int>(choice_counts[expert]);
        assert(count > 0 && count <= width);
        // One home-owner partial must choose one destination independently
        // of the order of that owner's experts in the TopK row.
        const int choice = (index / topk + expert / home + source) % count;
        const int physical = choices[expert * width + choice];
        assert(physical >= 0);
        routes[index] = physical;
    }
}

// ep_gather rounds each execution-rank partial to BF16. Preserve the original
// home-owner groups, including home fallback destinations, before dispatch.
__global__ void guard_normal_route_groups(
    const int64_t* selected, int64_t* routes, int rows, int topk, int home, int slots, int world, int ranks_per_server) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += blockDim.x * gridDim.x) {
        int owner[16], destination[16];
        bool keep[16];
        for (int k = 0; k < topk; ++k) {
            const int64_t expert = selected[row * topk + k];
            const int64_t physical = routes[row * topk + k];
            owner[k] = expert < 0 ? -1 : expert / home;
            destination[k] = expert < 0 ? -1 : physical / slots;
            keep[k] = expert >= 0;
            assert(expert < 0 || (owner[k] < world && physical >= 0 && physical < static_cast<int64_t>(world) * slots));
        }
        for (int k = 0; k < topk; ++k)
            if (owner[k] >= 0) {
                for (int j = 0; j < topk; ++j)
                    if (owner[j] >= 0) {
                        if (owner[j] == owner[k]) {
                            if (destination[j] != destination[k])
                                keep[k] = false;
                        } else {
                            if (destination[j] == destination[k] || owner[j] == destination[k])
                                keep[k] = false;
                            // Moving one of several owner groups across servers changes
                            // the BF16 rounding boundary in native internode combine.
                            if (destination[k] / ranks_per_server != owner[k] / ranks_per_server)
                                keep[k] = false;
                        }
                    }
            }
        for (int k = 0; k < topk; ++k)
            if (owner[k] >= 0 && !keep[k]) {
                const int64_t expert = selected[row * topk + k];
                routes[row * topk + k] = owner[k] * slots + expert % home;
            }
    }
}

// One independent destination per CTA; match ReplicaCache.prepare slot order.
template <bool PublishStable>
__global__ void prepare_replica_cache(const int* requested,
                                      int* residents,
                                      int* changed,
                                      int64_t* route_map,
                                      int world,
                                      int home,
                                      int replicas,
                                      int ranks_per_server,
                                      const bool* admitted,
                                      int* ready_state,
                                      int rank,
                                      int* completed_blocks) {
    if (threadIdx.x != 0)
        return;
    const int dst = blockIdx.x;
    const int slots = home + replicas;
    int bank[64], row[64];
    bool retained[64];
    for (int s = 0; s < replicas; ++s) {
        row[s] = requested[dst * replicas + s];
        assert(row[s] >= -1 && row[s] < world * home);
        assert(row[s] < 0 || row[s] / home / ranks_per_server == dst / ranks_per_server);
        if (admitted) {
            // Admission is per expert, including repeated logical slots.
            for (int j = 0; j < s; ++j)
                if (row[s] >= 0 && row[s] == requested[dst * replicas + j])
                    assert(admitted[dst * replicas + s] == admitted[dst * replicas + j]);
            if (!admitted[dst * replicas + s])
                row[s] = -1;
        }
        bank[s] = residents[dst * replicas + s];
        changed[dst * replicas + s] = -1;
    }
    for (int s = 0; s < replicas; ++s) {
        retained[s] = false;
        for (int j = 0; j < replicas; ++j)
            retained[s] |= bank[s] >= 0 && bank[s] / home != dst && bank[s] == row[j];
    }
    for (int s = 0; s < slots; ++s)
        route_map[dst * slots + s] = dst * slots + s;
    for (int j = 0; j < replicas; ++j) {
        const int expert = requested[dst * replicas + j];
        if (expert < 0)
            continue;
        if (admitted && !admitted[dst * replicas + j]) {
            route_map[dst * slots + home + j] = (expert / home) * slots + expert % home;
            continue;
        }
        if (expert / home == dst) {
            route_map[dst * slots + home + j] = dst * slots + expert % home;
            continue;
        }
        int slot = -1;
        for (int s = 0; s < replicas; ++s)
            if (retained[s] && bank[s] == expert)
                slot = s;
        if (slot < 0) {
            for (int s = 0; s < replicas; ++s)
                if (!retained[s]) {
                    slot = s;
                    break;
                }
            assert(slot >= 0);
            bank[slot] = expert;
            retained[slot] = true;
            changed[dst * replicas + slot] = expert;
        }
        route_map[dst * slots + home + j] = dst * slots + home + slot;
    }
    for (int s = 0; s < replicas; ++s)
        residents[dst * replicas + s] = bank[s];
    if constexpr (PublishStable) {
        if (dst == rank) {
            if (completed_blocks)
                for (int s = 0; s < replicas; ++s)
                    completed_blocks[s] = 0;
            // Only this rank's row is published. The copy kernel follows this
            // entire launch and writes only changed slots; both metadata tables
            // stay immutable until the next consumer-ordered transaction.
            __threadfence_system();
            atomicExch(ready_state, 2);
        }
    }
}

__device__ int64_t padded_rows(int64_t rows, int alignment) {
    if ((alignment & (alignment - 1)) == 0)
        return (rows + alignment - 1) & -int64_t(alignment);
    return (rows + alignment - 1) / alignment * alignment;
}

__device__ void sort_completion(Control* values, int world) {
    for (int i = 1; i < world; ++i) {
        const Control value = values[i];
        int j = i;
        while (j > 0 && values[j - 1] < value) {
            values[j] = values[j - 1];
            --j;
        }
        values[j] = value;
    }
}

__device__ int compare_completion(const Control* a, const Control* b, int world) {
    for (int r = 0; r < world; ++r) {
        if (a[r] < b[r])
            return -1;
        if (a[r] > b[r])
            return 1;
    }
    return 0;
}

// A destination's complete original-owner group is the atomic decision. The
// ordinary per-expert selector can reject every member below the noise margin
// even when the complete group has a profitable critical-path reduction.
template <bool Prefetch, bool ReadyOnly>
__global__ void select_owner_group_admission(const int* requested,
                                             const int* assigned,
                                             const int* counts,
                                             const int* residents,
                                             bool* admitted,
                                             int world,
                                             int home,
                                             int replicas,
                                             int ranks_per_server,
                                             int alignment,
                                             Control row_ms,
                                             Control transfer_ms,
                                             Control control_ms,
                                             Control route_ms,
                                             Control min_gain_ms,
                                             const Control* windows,
                                             Control* benefits) {
    __shared__ int64_t available[1024], loads[16], delta[16], added[16];
    __shared__ Control queued[16], copy_queue[16], current[16], completion[16][16];
    __shared__ Control route_cost[16], finish[16], pair_gain[16], selected_gain[16];
    __shared__ Control initial, margin, best_gain;
    __shared__ int owner[16], cold_copies[16], step[16], winner, best_prefix, invalid;
    __shared__ bool eligible[16];
    const int lane = threadIdx.x, experts = world * home;
    if (lane == 0)
        invalid = 0;
    __syncthreads();
    for (int i = lane; i < world * (home + replicas); i += blockDim.x)
        if (assigned[i] < 0)
            atomicOr(&invalid, 1);
    for (int i = lane; i < world * replicas; i += blockDim.x) {
        if (requested[i] < -1 || requested[i] >= experts || residents[i] < -1 || residents[i] >= experts)
            atomicOr(&invalid, 1);
        admitted[i] = false;
        if constexpr (Prefetch)
            benefits[i] = 0;
    }
    for (int e = lane; e < experts; e += blockDim.x) {
        int64_t total = 0;
        for (int r = 0; r < world; ++r) {
            const int n = counts[r * experts + e];
            if (n < 0)
                atomicOr(&invalid, 1);
            total += n;
        }
        available[e] = total;
        int64_t demand = 0;
        for (int dst = 0; dst < world; ++dst)
            if (dst != e / home)
                for (int s = 0; s < replicas; ++s)
                    if (requested[dst * replicas + s] == e)
                        demand += assigned[dst * (home + replicas) + home + s];
        if (demand > total)
            atomicOr(&invalid, 1);
    }
    if constexpr (Prefetch)
        if (lane < world && (!isfinite(windows[lane]) || windows[lane] < 0))
            atomicOr(&invalid, 1);
    __syncthreads();
    if (invalid) {
        if (lane == 0)
            assert(false && "invalid owner-group admission demand");
        return;
    }
    if (lane < world) {
        const int r = lane;
        loads[r] = 0;
        for (int e = r * home; e < (r + 1) * home; ++e)
            loads[r] += padded_rows(available[e], alignment);
        queued[r] = copy_queue[r] = 0;
        owner[r] = -1;
        cold_copies[r] = 0;
        step[r] = world;
        selected_gain[r] = 0;
        bool valid = true;
        int64_t total_rows = 0;
        for (int s = 0; s < replicas; ++s) {
            const int e = requested[r * replicas + s];
            if (e < 0)
                continue;
            const int source = e / home;
            if (source == r || source / ranks_per_server != r / ranks_per_server)
                valid = false;
            if (owner[r] < 0)
                owner[r] = source;
            if (owner[r] != source)
                valid = false;
            bool duplicate = false;
            for (int before = 0; before < s; ++before)
                duplicate |= requested[r * replicas + before] == e;
            if (duplicate)
                continue;
            bool warm = false;
            for (int cached = 0; cached < replicas; ++cached)
                warm |= residents[r * replicas + cached] == e;
            cold_copies[r] += !warm;
            if constexpr (ReadyOnly)
                if (!warm)
                    valid = false;
            for (int member = s; member < replicas; ++member)
                if (requested[r * replicas + member] == e)
                    total_rows += assigned[r * (home + replicas) + home + member];
        }
        if (!valid || total_rows <= 0)
            owner[r] = -1;
        current[r] = loads[r] * row_ms;
    }
    __syncthreads();
    if (lane == 0) {
        sort_completion(current, world);
        initial = current[0];
        Control scale = control_ms + min_gain_ms;
        for (int r = 0; r < world; ++r)
            scale += loads[r] * (row_ms + route_ms);
        margin = admission_roundoff(scale, world * replicas);
        best_gain = min_gain_ms + margin;
        best_prefix = -1;
    }
    __syncthreads();
    for (int iteration = 0; iteration < world; ++iteration) {
        if (lane < world) {
            const int dst = lane, source = owner[dst];
            eligible[dst] = false;
            if (source >= 0 && step[dst] == world) {
                int64_t reduced = 0, extra = 0, moved = 0;
                bool valid = true;
                for (int s = 0; s < replicas; ++s) {
                    const int e = requested[dst * replicas + s];
                    if (e < 0)
                        continue;
                    bool duplicate = false;
                    for (int before = 0; before < s; ++before)
                        duplicate |= requested[dst * replicas + before] == e;
                    if (duplicate)
                        continue;
                    int64_t n = 0;
                    for (int member = s; member < replicas; ++member)
                        if (requested[dst * replicas + member] == e)
                            n += assigned[dst * (home + replicas) + home + member];
                    if (n > available[e])
                        valid = false;
                    reduced += padded_rows(available[e] - n, alignment) - padded_rows(available[e], alignment);
                    extra += padded_rows(n, alignment);
                    moved += n;
                }
                const Control copy = cold_copies[dst] * transfer_ms;
                finish[dst] = control_max(copy_queue[source], copy_queue[dst]) + copy;
                if constexpr (Prefetch) {
                    const Control deadline_margin =
                        admission_roundoff(control_ms + copy + control_max(windows[source], windows[dst]), world * replicas);
                    if (copy > 0 &&
                        (finish[dst] + control_ms + deadline_margin > windows[source] ||
                         finish[dst] + control_ms + deadline_margin > windows[dst]))
                        valid = false;
                }
                route_cost[dst] = moved * route_ms;
                const Control before = control_max(loads[source] * row_ms + queued[source], loads[dst] * row_ms + queued[dst]);
                const Control after =
                    control_max((loads[source] + reduced) * row_ms + queued[source], (loads[dst] + extra) * row_ms + queued[dst]) +
                    route_cost[dst];
                // Control and the noise margin apply once to the complete
                // transaction below. Smaller positive steps may jointly pay it.
                pair_gain[dst] = before - after;
                if (valid && pair_gain[dst] > margin) {
                    delta[dst] = reduced;
                    added[dst] = extra;
                    for (int r = 0; r < world; ++r) {
                        const int64_t work = loads[r] + (r == source ? reduced : 0) + (r == dst ? extra : 0);
                        const Control waiting =
                            queued[r] + ((r == source || r == dst) ? route_cost[dst] + (Prefetch ? Control(0) : copy) : Control(0));
                        completion[dst][r] = work * row_ms + waiting;
                    }
                    sort_completion(completion[dst], world);
                    eligible[dst] = compare_completion(completion[dst], current, world) < 0;
                }
            }
        }
        __syncthreads();
        if (lane == 0) {
            winner = -1;
            for (int dst = 0; dst < world; ++dst)
                if (eligible[dst])
                    if (winner < 0 || compare_completion(completion[dst], completion[winner], world) < 0)
                        winner = dst;
            if (winner >= 0) {
                const int source = owner[winner];
                loads[source] += delta[winner];
                loads[winner] += added[winner];
                const Control cost = route_cost[winner] + (Prefetch ? Control(0) : cold_copies[winner] * transfer_ms);
                queued[source] += cost;
                queued[winner] += cost;
                copy_queue[source] = copy_queue[winner] = finish[winner];
                for (int s = 0; s < replicas; ++s) {
                    const int e = requested[winner * replicas + s];
                    if (e >= 0)
                        available[e] -= assigned[winner * (home + replicas) + home + s];
                }
                step[winner] = iteration;
                selected_gain[winner] = pair_gain[winner];
                for (int r = 0; r < world; ++r)
                    current[r] = completion[winner][r];
                const Control gain = initial - current[0] - control_ms;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_prefix = iteration;
                }
            }
        }
        __syncthreads();
        if (winner < 0)
            break;
    }
    if (lane < world && step[lane] <= best_prefix) {
        int members = 0;
        for (int s = 0; s < replicas; ++s)
            members += requested[lane * replicas + s] >= 0;
        for (int s = 0; s < replicas; ++s)
            if (requested[lane * replicas + s] >= 0) {
                admitted[lane * replicas + s] = true;
                if constexpr (Prefetch)
                    benefits[lane * replicas + s] = selected_gain[lane] / members;
            }
    }
}

// One lane evaluates each candidate; one CTA keeps the greedy path deterministic.
// Match select_critical_migrations(endpoint), with duplicate requests coalesced.
template <bool Prefetch, bool ReadyOnly = false>
__global__ void select_replica_admission(const int* requested,
                                         const int* assigned,
                                         const int* counts,
                                         const int* residents,
                                         bool* admitted,
                                         int world,
                                         int home,
                                         int replicas,
                                         int ranks_per_server,
                                         int alignment,
                                         Control row_ms,
                                         Control transfer_ms,
                                         Control control_ms,
                                         Control route_ms,
                                         Control min_gain_ms,
                                         const Control* windows,
                                         Control* benefits) {
    __shared__ int64_t available[kMaxAdmissionWorld * kMaxAdmissionHome];

    __shared__ int64_t loads[kMaxAdmissionWorld], rows[kMaxAdmissionCandidates];
    __shared__ Control queued[kMaxAdmissionWorld];
    __shared__ Control completion[kMaxAdmissionCandidates][kMaxAdmissionWorld];
    __shared__ Control current[kMaxAdmissionWorld], initial, best_gain;
    __shared__ int expert[kMaxAdmissionCandidates], step[kMaxAdmissionCandidates];
    __shared__ int source_index[kMaxAdmissionCandidates], candidate_count;
    __shared__ int winner, best_prefix, invalid;
    __shared__ bool has_improving_candidate;
    __shared__ bool warm[kMaxAdmissionCandidates], eligible[kMaxAdmissionCandidates];
    __shared__ bool cannot_improve;
    __shared__ Control roundoff, deadline_roundoff;
    __shared__ Control copy_queue[kMaxAdmissionWorld];
    __shared__ Control pair_gain[kMaxAdmissionCandidates];
    __shared__ Control selected_gain[kMaxAdmissionCandidates];
    const int lane = threadIdx.x, total_candidates = world * replicas, experts = world * home;
    if (lane == 0)
        invalid = 0;
    __syncthreads();
    for (int e = lane; e < experts; e += blockDim.x) {
        int64_t total = 0;
        for (int r = 0; r < world; ++r) {
            const int value = counts[r * experts + e];
            if (value < 0)
                atomicOr(&invalid, 1);
            total += value;
        }
        available[e] = total;
    }
    for (int i = lane; i < world * (home + replicas); i += blockDim.x)
        if (assigned[i] < 0)
            atomicOr(&invalid, 1);
    for (int c = lane; c < total_candidates; c += blockDim.x) {
        const int dst = c / replicas, e = requested[c];
        expert[c] = e;
        admitted[c] = false;
        step[c] = total_candidates;
        source_index[c] = c;
        warm[c] = false;
        rows[c] = 0;
        if constexpr (Prefetch) {
            selected_gain[c] = 0;
            benefits[c] = 0;
        }
        // A candidate whose owner sits on the other machine is inadmissible for
        // this data plane, not malformed input: the IPC bank opens same-node
        // peers only.  Asserting here aborted the whole batch (and the process)
        // whenever the planner asked for a cross-node replica, which the 2p1d
        // planner does whenever a donor and a receiver land on different
        // machines.  Drop the candidate instead; the cross-server publisher
        // prices those slots in its own arm.
        const bool cross_server = e >= 0 && e / home / ranks_per_server != dst / ranks_per_server;
        if (e < -1 || e >= experts)
            atomicOr(&invalid, 1);
        if (cross_server) {
            expert[c] = -1;
            rows[c] = 0;
        }
        const int target = expert[c];
        if (target >= 0) {
            for (int s = 0; s < replicas; ++s) {
                const int cached = residents[dst * replicas + s];
                if (cached < -1 || cached >= experts)
                    atomicOr(&invalid, 1);
                warm[c] |= cached == target;
                if (requested[dst * replicas + s] == target)
                    rows[c] += assigned[dst * (home + replicas) + home + s];
            }
            for (int s = 0; s < c % replicas; ++s)
                if (requested[dst * replicas + s] == target)
                    rows[c] = 0;
        }
        if constexpr (ReadyOnly) {
            // note (Codex): Publication cannot admit an expert absent from the
            // globally completed bank, even when its predicted gain is positive.
            if (!warm[c]) {
                expert[c] = -1;
                rows[c] = 0;
            }
        }
    }
    if (Prefetch && lane < world && (!isfinite(windows[lane]) || windows[lane] < 0))
        atomicOr(&invalid, 1);
    __syncthreads();
    // Reject malformed demand before any expert-indexed load or partial decision.
    for (int e = lane; e < experts; e += blockDim.x) {
        int64_t moved = 0;
        for (int c = 0; c < total_candidates; ++c)
            if (expert[c] == e && c / replicas != e / home)
                moved += rows[c];
        if (moved > available[e])
            atomicOr(&invalid, 1);
    }
    __syncthreads();
    if (invalid) {
        if (lane == 0)
            assert(false && "invalid admission demand");
        return;
    }
    if (lane < world) {
        int64_t total = 0;
        for (int e = lane * home; e < (lane + 1) * home; ++e)
            total += padded_rows(available[e], alignment);
        loads[lane] = total;
        queued[lane] = 0;
        if constexpr (Prefetch)
            copy_queue[lane] = 0;
        current[lane] = total * row_ms;
    }
    __syncthreads();
    if (lane == 0) {
        sort_completion(current, world);
        initial = current[0];
        best_gain = min_gain_ms + control_ms;
        best_prefix = -1;
#if defined(PROBEEP_MUSA_BUILD)
        Control scale = min_gain_ms + control_ms;
        Control deadline_scale = control_ms + total_candidates * transfer_ms;
        int64_t all_padded = 0;
        for (int r = 0; r < world; ++r) {
            all_padded += loads[r];
            if constexpr (Prefetch)
                deadline_scale = control_max(deadline_scale, windows[r]);
        }
        // Padding grows by at most one alignment per migration. Total moved
        // rows cannot exceed initial padded work. Prefetch copies are hidden
        // from completion costs, but still consume their own endpoint deadline.
        scale += (all_padded + int64_t(total_candidates) * alignment) * row_ms + all_padded * route_ms;
        if constexpr (!Prefetch)
            scale += total_candidates * transfer_ms;
        roundoff = admission_roundoff(scale, total_candidates);
        deadline_roundoff = admission_roundoff(deadline_scale, total_candidates);
        if (!isfinite(scale) || !isfinite(roundoff))
            roundoff = INFINITY;
        if (!isfinite(deadline_scale) || !isfinite(deadline_roundoff))
            deadline_roundoff = INFINITY;
#else
        roundoff = admission_roundoff(0, total_candidates);
        deadline_roundoff = 0;
#endif
        // Splitting cannot reduce total padded work; endpoint costs are nonnegative.
        int64_t total = 0;
        for (int r = 0; r < world; ++r)
            total += loads[r];
        const Control lower_bound = ((total + world - 1) / world) * row_ms;
        cannot_improve = initial - lower_bound <= best_gain + roundoff;
    }
    __syncthreads();
    if (cannot_improve)
        return;
    // For the large replica-slot layout, probe the original candidates once
    // before paying the serial compaction pass.  This is the same first greedy
    // eligibility test below, but it lets balanced/no-benefit traffic return
    // after the baseline O(C) candidate evaluation instead of compacting and
    // then evaluating the same candidates again.  Small layouts keep the old
    // path because their O(C^2) greedy loop is already bounded.
    if (total_candidates > 64) {
        for (int c = lane; c < total_candidates; c += blockDim.x) {
            const int dst = c / replicas, e = expert[c];
            eligible[c] = e >= 0 && e / home != dst && rows[c] > 0;
            if (eligible[c]) {
                const int owner = e / home;
                const int64_t n = rows[c];
                const int64_t owner_delta = padded_rows(available[e] - n, alignment) - padded_rows(available[e], alignment);
                const Control copy = warm[c] ? Control(0) : transfer_ms;
                const Control copy_finish = Prefetch ? control_max(copy_queue[owner], copy_queue[dst]) + copy : Control(0);
                if (Prefetch && !warm[c] &&
                    (copy_finish + control_ms + deadline_roundoff > windows[owner] ||
                     copy_finish + control_ms + deadline_roundoff > windows[dst]))
                    eligible[c] = false;
                if constexpr (Prefetch) {
                    const Control pair_before = control_max(loads[owner] * row_ms + queued[owner], loads[dst] * row_ms + queued[dst]);
                    const Control pair_after = control_max((loads[owner] + owner_delta) * row_ms + queued[owner],
                                                           (loads[dst] + padded_rows(n, alignment)) * row_ms + queued[dst]) +
                        n * route_ms;
                    pair_gain[c] = pair_before - pair_after - control_ms;
                    if (pair_gain[c] <= min_gain_ms + roundoff)
                        eligible[c] = false;
                }
                for (int r = 0; r < world; ++r) {
                    const int64_t work = loads[r] + (r == owner ? owner_delta : 0) + (r == dst ? padded_rows(n, alignment) : 0);
                    Control waiting = queued[r];
                    if (r == owner || r == dst) {
                        waiting += n * route_ms;
                        waiting += Prefetch ? Control(0) : copy;
                    }
                    completion[c][r] = work * row_ms + waiting;
                }
                sort_completion(completion[c], world);
                eligible[c] &= compare_completion(completion[c], current, world) < 0;
            }
        }
        __syncthreads();
        if (lane == 0) {
            has_improving_candidate = false;
            for (int c = 0; c < total_candidates; ++c) {
                if (eligible[c]) {
                    has_improving_candidate = true;
                    break;
                }
            }
        }
        __syncthreads();
        if (!has_improving_candidate)
            return;
    } else if (lane == 0) {
        candidate_count = total_candidates;
    }
    // Replica slots are a capacity bound; sparse layouts often leave most
    // slots empty. Compact movable positive-demand candidates only after the
    // lower-bound gate above. Balanced/no-benefit traffic therefore pays no
    // serial compaction pass. The source-order pass preserves deterministic
    // tie-breaking for the remaining greedy candidates.
    if (total_candidates > 64) {
        if (lane == 0) {
            int compacted = 0;
            for (int c = 0; c < total_candidates; ++c) {
                const int dst = c / replicas, e = expert[c];
                if (e < 0 || e / home == dst || rows[c] <= 0)
                    continue;
                expert[compacted] = e;
                rows[compacted] = rows[c];
                warm[compacted] = warm[c];
                source_index[compacted] = c;
                if constexpr (Prefetch)
                    selected_gain[compacted] = 0;
                step[compacted] = total_candidates;
                ++compacted;
            }
            candidate_count = compacted;
        }
    } else if (lane == 0) {
        candidate_count = total_candidates;
    }
    __syncthreads();
    const int candidates = candidate_count;
    if (candidates == 0)
        return;
    for (int iteration = 0; iteration < candidates; ++iteration) {
        for (int c = lane; c < candidates; c += blockDim.x) {
            const int dst = source_index[c] / replicas, e = expert[c];
            eligible[c] = e >= 0 && e / home != dst && rows[c] > 0 && step[c] == total_candidates;
            if (eligible[c]) {
                const int owner = e / home;
                const int64_t n = rows[c];
                const int64_t owner_delta = padded_rows(available[e] - n, alignment) - padded_rows(available[e], alignment);
                const Control copy = warm[c] ? Control(0) : transfer_ms;
                // Ordered endpoint estimate: a copy starts only when both
                // endpoints are available. Readiness still guards actual IPC.
                const Control copy_finish = Prefetch ? control_max(copy_queue[owner], copy_queue[dst]) + copy : Control(0);
                if (Prefetch && !warm[c] &&
                    (copy_finish + control_ms + deadline_roundoff > windows[owner] ||
                     copy_finish + control_ms + deadline_roundoff > windows[dst])) {
                    eligible[c] = false;
                }
                if constexpr (Prefetch) {
                    const Control pair_before = control_max(loads[owner] * row_ms + queued[owner], loads[dst] * row_ms + queued[dst]);
                    const Control pair_after = control_max((loads[owner] + owner_delta) * row_ms + queued[owner],
                                                           (loads[dst] + padded_rows(n, alignment)) * row_ms + queued[dst]) +
                        n * route_ms;
                    pair_gain[c] = pair_before - pair_after - control_ms;
                    if (pair_gain[c] <= min_gain_ms + roundoff)
                        eligible[c] = false;
                }
                for (int r = 0; r < world; ++r) {
                    const int64_t work = loads[r] + (r == owner ? owner_delta : 0) + (r == dst ? padded_rows(n, alignment) : 0);
                    Control waiting = queued[r];
                    if (r == owner || r == dst) {
                        waiting += n * route_ms;
                        waiting += Prefetch ? Control(0) : copy;
                    }
                    completion[c][r] = work * row_ms + waiting;
                }
                sort_completion(completion[c], world);
                eligible[c] &= compare_completion(completion[c], current, world) < 0;
            }
        }
        __syncthreads();
        if (lane == 0) {
            winner = -1;
            for (int c = 0; c < candidates; ++c) {
                if (!eligible[c])
                    continue;
                const int order = winner < 0 ? -1 : compare_completion(completion[c], completion[winner], world);
                if (order < 0 ||
                    (order == 0 &&
                     (warm[c] > warm[winner] ||
                      (warm[c] == warm[winner] &&
                       (source_index[c] / replicas < source_index[winner] / replicas ||
                        (source_index[c] / replicas == source_index[winner] / replicas && expert[c] < expert[winner]))))))
                    winner = c;
            }
            if (winner >= 0) {
                const int dst = source_index[winner] / replicas, e = expert[winner], owner = e / home;
                const int64_t n = rows[winner];
                loads[owner] += padded_rows(available[e] - n, alignment) - padded_rows(available[e], alignment);
                available[e] -= n;
                loads[dst] += padded_rows(n, alignment);
                queued[owner] += n * route_ms;
                queued[dst] += n * route_ms;
                const Control copy = warm[winner] ? Control(0) : transfer_ms;
                queued[owner] += Prefetch ? Control(0) : copy;
                queued[dst] += Prefetch ? Control(0) : copy;
                if constexpr (Prefetch) {
                    if (!warm[winner]) {
                        const Control finish = control_max(copy_queue[owner], copy_queue[dst]) + copy;
                        copy_queue[owner] = copy_queue[dst] = finish;
                    }
                    selected_gain[winner] = pair_gain[winner];
                }
                step[winner] = iteration;
                for (int r = 0; r < world; ++r)
                    current[r] = completion[winner][r];
                const Control gain = initial - current[0];
                if (gain > best_gain + roundoff) {
                    best_gain = gain;
                    best_prefix = iteration;
                }
            }
        }
        __syncthreads();
        if (winner < 0)
            break;
    }
    for (int c = lane; c < candidates; c += blockDim.x) {
        if (expert[c] < 0)
            continue;
        const int original = source_index[c], dst = original / replicas;
        for (int s = 0; s < replicas; ++s) {
            if (requested[dst * replicas + s] == expert[c] && step[c] <= best_prefix) {
                admitted[dst * replicas + s] = true;
                if constexpr (Prefetch)
                    benefits[dst * replicas + s] = selected_gain[c];
            }
        }
    }
}

__device__ void publish_completed_replica_slot(
    const int* changed, const int64_t* sources, int rank, int home, int world, int replicas, int parts, int slot, int* completed_blocks) {
    const int expert = changed[rank * replicas + slot];
    if (expert < 0 || expert / home >= world)
        return;
    for (int part = 0; part < parts; ++part)
        if (sources[(expert / home) * parts + part] == 0)
            return;
    // The preceding single-slot copy has completed all writers on this stream.
    // Invalid imports stay unpublished and the trailing validator reports them.
    __threadfence_system();
    atomicExch(completed_blocks + slot, kReplicaPullBlocks * parts);
}

__global__ void validate_replica_sources(
    const int* changed, const int64_t* sources, int rank, int home, int world, int replicas, int parts, int* completed_blocks) {
    bool invalid = false;
    for (int i = threadIdx.x; i < replicas * parts; i += blockDim.x) {
        const int expert = changed[rank * replicas + i / parts];
        if (expert >= 0) {
            const int owner = expert / home;
            invalid |= owner >= world || sources[owner * parts + i % parts] == 0;
        }
    }
    const unsigned failures = __ballot_sync(0xffffffffu, invalid);
    if (threadIdx.x == 0) {
        assert(failures == 0);
        if (failures == 0 && completed_blocks)
            publish_completed_replica_slot(changed, sources, rank, home, world, replicas, parts, replicas - 1, completed_blocks);
    }
}

// Pointers refer to retained official IPC imports with peer access enabled.
template <bool SeparateCheck, bool PublishPrevious = false>
__global__ void pull_replica_weights(const int* changed,
                                     const int64_t* sources,
                                     const int64_t* destinations,
                                     const int64_t* sizes,
                                     int rank,
                                     int home,
                                     int world,
                                     int replicas,
                                     int parts,
                                     int first_slot,
                                     int* completed_blocks) {
    if constexpr (PublishPrevious) {
        // The preceding slot kernel is complete. Publish it from the next
        // copy launch; the existing validator publishes the final slot.
        if (first_slot > 0 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            publish_completed_replica_slot(changed, sources, rank, home, world, replicas, parts, first_slot - 1, completed_blocks);
    }
    const int slot = (PublishPrevious ? first_slot : 0) + blockIdx.y / parts;
    const int part = blockIdx.y % parts;
    const int expert = changed[rank * replicas + slot];
    if (expert < 0)
        return;
    const int owner = expert / home;
    if constexpr (SeparateCheck) {
        if (owner >= world)
            return;
    }
    const int64_t bytes = sizes[part];
    const int64_t pointer = sources[owner * parts + part];
    if constexpr (SeparateCheck) {
        // The trailing validator reports failure; never dereference a null import.
        if (pointer == 0)
            return;
    } else {
        assert(pointer != 0);
    }
    const auto* source = reinterpret_cast<const uint4*>(pointer + (expert % home) * bytes);
    auto* destination = reinterpret_cast<uint4*>(destinations[part] + slot * bytes);
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16; i += gridDim.x * blockDim.x)
        destination[i] = source[i];
}

// Count physical expert work after rejected routes have returned home. Padding
// belongs to the merged physical expert, not each logical planner slot.
__device__ int64_t physical_rank_work(const int* assigned, const int64_t* route_map, int rank, int world, int slots, int alignment) {
    int64_t work = 0;
    for (int slot = 0; slot < slots; ++slot) {
        int64_t rows = 0;
        for (int logical = 0; logical < world * slots; ++logical)
            if (route_map[logical] == rank * slots + slot)
                rows += assigned[logical];
        work += padded_rows(rows, alignment);
    }
    return work;
}

template <bool Linear>
__global__ void estimate_layout_compute_windows(const int* assigned,
                                                const int64_t* route_map,
                                                Control* windows,
                                                int world,
                                                int slots,
                                                int alignment,
                                                Control row_ms,
                                                Control reserve_ms,
                                                const int* slot_expert = nullptr,
                                                const int* origin_counts = nullptr,
                                                int experts = 0) {
    __shared__ Control own[16];
    if constexpr (Linear) {
        __shared__ unsigned long long physical_rows[16 * 66];
        const int count = world * slots;
        for (int i = threadIdx.x; i < count; i += blockDim.x)
            physical_rows[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            const int n = assigned[i];
            const int64_t mapped = route_map[i];
            assert(n >= 0 && mapped >= 0 && mapped < count);
            if (n >= 0 && mapped >= 0 && mapped < count)
                atomicAdd(physical_rows + mapped, static_cast<unsigned long long>(n));
        }
        __syncthreads();
        if (threadIdx.x < world) {
            int64_t work = 0;
            for (int slot = 0; slot < slots; ++slot)
                work += padded_rows(physical_rows[threadIdx.x * slots + slot], alignment);
            own[threadIdx.x] = compute_window(work, row_ms, reserve_ms);
            if (origin_counts == nullptr)
                windows[threadIdx.x] = own[threadIdx.x];
        }
    } else {
        if (origin_counts != nullptr) {
            // Reference scan mode uses one CTA too: every rank's completion
            // bound must exist before any origin can reduce its dependencies.
            if (threadIdx.x < world)
                own[threadIdx.x] =
                    compute_window(physical_rank_work(assigned, route_map, threadIdx.x, world, slots, alignment), row_ms, reserve_ms);
        } else {
            __shared__ int64_t padded[32];
            const int lane = threadIdx.x, rank = blockIdx.x;
            int64_t work = 0;
            for (int slot = lane; slot < slots; slot += blockDim.x) {
                int64_t rows = 0;
                const int physical = rank * slots + slot;
                for (int logical = 0; logical < world * slots; ++logical) {
                    const int n = assigned[logical];
                    const int64_t mapped = route_map[logical];
                    assert(n >= 0 && mapped >= 0 && mapped < world * slots);
                    if (mapped == physical)
                        rows += n;
                }
                work += padded_rows(rows, alignment);
            }
            padded[lane] = work;
            __syncthreads();
            if (lane == 0) {
                int64_t total = 0;
                for (int i = 0; i < 32; ++i)
                    total += padded[i];
                windows[rank] = compute_window(total, row_ms, reserve_ms);
            }
        }
    }
    if (origin_counts == nullptr)
        return;
    __syncthreads();

    __shared__ Control earliest[kMaxAdmissionWorld * kMaxAdmissionHome];
    for (int expert = threadIdx.x; expert < experts; expert += blockDim.x) {
        Control first = INFINITY;
        for (int logical = 0; logical < world * slots; ++logical) {
            if (assigned[logical] <= 0 || slot_expert[logical] != expert)
                continue;
            const int64_t physical = route_map[logical];
            assert(physical >= 0 && physical < world * slots);
            if (physical >= 0 && physical < world * slots) {
                const Control bound = own[physical / slots];
                first = bound < first ? bound : first;
            }
        }
        earliest[expert] = first;
    }
    __syncthreads();
    if (threadIdx.x < world) {
        const int origin = threadIdx.x;
        Control bound = own[origin];
        bool known = true;
        for (int expert = 0; expert < experts; ++expert) {
            const int count = origin_counts[origin * experts + expert];
            if (count < 0 || (count > 0 && !isfinite(earliest[expert])))
                known = false;
            if (count > 0 && isfinite(earliest[expert]))
                bound = control_max(bound, earliest[expert]);
        }
        // A demanded expert absent from the actual active placement cannot
        // acquire an infinite or fabricated deadline.
        windows[origin] = known ? bound : Control(0);
    }
}

void check_tensor(const torch::Tensor& t, const torch::Tensor& anchor, torch::ScalarType dtype, std::vector<int64_t> shape) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(t) && t.device() == anchor.device() && t.is_contiguous() && t.scalar_type() == dtype &&
                    t.sizes().vec() == shape,
                "invalid GPU replica cache tensor contract");
}

}  // namespace

void register_replica_ipc(pybind11::module_& m) {
    m.def(
        "estimate_layout_compute_windows",
        [](const torch::Tensor& assigned,
           const torch::Tensor& route_map,
           torch::Tensor windows,
           int alignment,
           double row_ms,
           double reserve_ms,
           bool linear,
           const std::optional<torch::Tensor>& slot_expert,
           const std::optional<torch::Tensor>& origin_counts) {
            TORCH_CHECK(assigned.dim() == 2 && assigned.size(0) > 0 && assigned.size(0) <= 16 && assigned.size(1) > 0 &&
                            assigned.size(1) <= 66 && alignment > 0 && alignment <= 65536,
                        "invalid source layout dimensions");
            TORCH_CHECK(std::isfinite(row_ms) && row_ms > 0 && std::isfinite(reserve_ms) && reserve_ms >= 0,
                        "invalid source compute window costs");
            check_tensor(assigned, assigned, torch::kInt32, assigned.sizes().vec());
            check_tensor(route_map, assigned, torch::kInt64, {assigned.numel()});
            check_tensor(windows, assigned, kControlDtype, {assigned.size(0)});
            TORCH_CHECK(!windows.is_alias_of(assigned) && !windows.is_alias_of(route_map), "compute windows must not alias source layout");
            TORCH_CHECK(slot_expert.has_value() == origin_counts.has_value(),
                        "dependency windows require both slot experts and origin counts");
            int experts = 0;
            if (origin_counts) {
                const int world = assigned.size(0);
                TORCH_CHECK(origin_counts->dim() == 2 && origin_counts->size(0) == world && origin_counts->size(1) > 0 &&
                                origin_counts->size(1) % world == 0 && origin_counts->size(1) / world <= kMaxAdmissionHome,
                            "invalid source dependency dimensions");
                experts = origin_counts->size(1);
                check_tensor(*slot_expert, assigned, torch::kInt32, assigned.sizes().vec());
                check_tensor(*origin_counts, assigned, torch::kInt32, {world, experts});
                TORCH_CHECK(!windows.is_alias_of(*slot_expert) && !windows.is_alias_of(*origin_counts),
                            "dependency windows must not alias source metadata");
            }
            const c10::DeviceGuard guard(assigned.device());
            if (linear) {
                estimate_layout_compute_windows<true>
                    <<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(assigned.data_ptr<int>(),
                                                                      route_map.data_ptr<int64_t>(),
                                                                      windows.data_ptr<Control>(),
                                                                      assigned.size(0),
                                                                      assigned.size(1),
                                                                      alignment,
                                                                      control_cost(row_ms),
                                                                      control_cost(reserve_ms),
                                                                      slot_expert ? slot_expert->data_ptr<int>() : nullptr,
                                                                      origin_counts ? origin_counts->data_ptr<int>() : nullptr,
                                                                      experts);
            } else {
                const int blocks = origin_counts ? 1 : assigned.size(0);
                estimate_layout_compute_windows<false>
                    <<<blocks, 32, 0, at::cuda::getCurrentCUDAStream()>>>(assigned.data_ptr<int>(),
                                                                          route_map.data_ptr<int64_t>(),
                                                                          windows.data_ptr<Control>(),
                                                                          assigned.size(0),
                                                                          assigned.size(1),
                                                                          alignment,
                                                                          control_cost(row_ms),
                                                                          control_cost(reserve_ms),
                                                                          slot_expert ? slot_expert->data_ptr<int>() : nullptr,
                                                                          origin_counts ? origin_counts->data_ptr<int>() : nullptr,
                                                                          experts);
            }
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("assigned"),
        pybind11::arg("route_map"),
        pybind11::arg("windows"),
        pybind11::arg("alignment"),
        pybind11::arg("row_ms"),
        pybind11::arg("reserve_ms"),
        pybind11::arg("linear") = true,
        pybind11::arg("slot_expert") = std::nullopt,
        pybind11::arg("origin_counts") = std::nullopt);
    m.def("publish_replica_ready", [](torch::Tensor state) {
        check_tensor(state, state, torch::kInt32, {3});
        const c10::DeviceGuard guard(state.device());
        publish_replica_ready<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(state.data_ptr<int>());
        CUDA_CHECK(cudaGetLastError());
    });
    m.def(
        "snapshot_replica_ready",
        [](const torch::Tensor& residents,
           torch::Tensor state,
           torch::Tensor output,
           int rank,
           const std::optional<torch::Tensor>& changed,
           const std::optional<torch::Tensor>& completed_blocks,
           int parts) {
            TORCH_CHECK(residents.dim() == 2 && rank >= 0 && rank < residents.size(0) && residents.size(1) > 0 && residents.size(1) <= 64,
                        "invalid replica ready snapshot dimensions");
            check_tensor(residents, residents, torch::kInt32, residents.sizes().vec());
            check_tensor(state, residents, torch::kInt32, {3});
            check_tensor(output, residents, torch::kInt32, {residents.size(1)});
            TORCH_CHECK(!output.is_alias_of(residents) && !output.is_alias_of(state) && !state.is_alias_of(residents),
                        "replica readiness requires separate buffers");
            if (changed.has_value()) {
                check_tensor(*changed, residents, torch::kInt32, residents.sizes().vec());
                for (const auto& t : {residents, state, output})
                    TORCH_CHECK(!changed->is_alias_of(t), "replica readiness requires separate changed slots");
            }
            TORCH_CHECK(completed_blocks.has_value() ? (changed.has_value() && parts > 0 && parts <= 8) : parts == 0,
                        "slot readiness requires changed metadata and the exact payload part count");
            if (completed_blocks.has_value()) {
                check_tensor(*completed_blocks, residents, torch::kInt32, {residents.size(1)});
                for (const auto& t : {residents, state, output, *changed})
                    TORCH_CHECK(!completed_blocks->is_alias_of(t), "slot counts require separate storage");
            }
            const c10::DeviceGuard guard(residents.device());
            snapshot_replica_ready<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
                residents.data_ptr<int>(),
                state.data_ptr<int>(),
                output.data_ptr<int>(),
                residents.size(1),
                rank,
                changed.has_value() ? changed->data_ptr<int>() : nullptr,
                completed_blocks.has_value() ? completed_blocks->data_ptr<int>() : nullptr,
                parts);
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("residents"),
        pybind11::arg("state"),
        pybind11::arg("output"),
        pybind11::arg("rank"),
        pybind11::arg("changed") = std::nullopt,
        pybind11::arg("completed_blocks") = std::nullopt,
        pybind11::arg("parts") = 0);
    m.def(
        "select_replica_admission",
        [](const torch::Tensor& requested,
           const torch::Tensor& assigned,
           const torch::Tensor& counts,
           const torch::Tensor& residents,
           torch::Tensor admitted,
           int home,
           int ranks_per_server,
           int alignment,
           double row_ms,
           double transfer_ms,
           double control_ms,
           double route_ms,
           double min_gain_ms,
           const std::optional<torch::Tensor>& windows,
           const std::optional<torch::Tensor>& benefits,
           bool ready_only,
           bool owner_groups) {
            TORCH_CHECK(requested.dim() == 2 && requested.size(0) > 0 && requested.size(0) <= 16 && requested.size(1) > 0 &&
                            requested.size(1) <= kMaxAdmissionReplicas && home > 0 && home <= kMaxAdmissionHome && ranks_per_server > 0 &&
                            requested.size(0) % ranks_per_server == 0 && alignment > 0 && alignment <= 65536,
                        "GPU admission supports up to16 ranks,64 home experts,16 replica slots");
            TORCH_CHECK(std::isfinite(row_ms) && row_ms > 0 && std::isfinite(transfer_ms) && transfer_ms >= 0 &&
                            std::isfinite(control_ms) && control_ms >= 0 && std::isfinite(route_ms) && route_ms >= 0 &&
                            std::isfinite(min_gain_ms) && min_gain_ms >= 0,
                        "invalid GPU admission costs");
            const int world = requested.size(0), replicas = requested.size(1);
            check_tensor(requested, requested, torch::kInt32, {world, replicas});
            check_tensor(residents, requested, torch::kInt32, {world, replicas});
            check_tensor(assigned, requested, torch::kInt32, {world, home + replicas});
            check_tensor(counts, requested, torch::kInt32, {world, world * home});
            check_tensor(admitted, requested, torch::kBool, {world, replicas});
            for (const auto& input : {requested, assigned, counts, residents})
                TORCH_CHECK(!admitted.is_alias_of(input), "GPU admission output must not alias inputs");
            TORCH_CHECK(windows.has_value() == benefits.has_value(), "prefetch requires both endpoint windows and benefit outputs");
            TORCH_CHECK(!ready_only || !windows, "ready-only publication cannot enqueue speculative copies");
            if (windows) {
                check_tensor(*windows, requested, kControlDtype, {world});
                check_tensor(*benefits, requested, kControlDtype, {world, replicas});
                TORCH_CHECK(!admitted.is_alias_of(*windows), "prefetch windows must not alias admission output");
                for (const auto& input : {requested, assigned, counts, residents, admitted, *windows})
                    TORCH_CHECK(!benefits->is_alias_of(input), "prefetch benefits must not alias inputs");
            }
            const c10::DeviceGuard guard(requested.device());
            if (owner_groups) {
#define COHORT_LAUNCH(prefetch, ready, window_ptr, benefit_ptr)                                                               \
    select_owner_group_admission<prefetch, ready><<<1, 128, 0, at::cuda::getCurrentCUDAStream()>>>(requested.data_ptr<int>(), \
                                                                                                   assigned.data_ptr<int>(),  \
                                                                                                   counts.data_ptr<int>(),    \
                                                                                                   residents.data_ptr<int>(), \
                                                                                                   admitted.data_ptr<bool>(), \
                                                                                                   world,                     \
                                                                                                   home,                      \
                                                                                                   replicas,                  \
                                                                                                   ranks_per_server,          \
                                                                                                   alignment,                 \
                                                                                                   control_cost(row_ms),      \
                                                                                                   control_cost(transfer_ms), \
                                                                                                   control_cost(control_ms),  \
                                                                                                   control_cost(route_ms),    \
                                                                                                   control_cost(min_gain_ms), \
                                                                                                   window_ptr,                \
                                                                                                   benefit_ptr)
                if (windows) {
                    COHORT_LAUNCH(true, false, windows->data_ptr<Control>(), benefits->data_ptr<Control>());
                } else if (ready_only) {
                    COHORT_LAUNCH(false, true, nullptr, nullptr);
                } else {
                    COHORT_LAUNCH(false, false, nullptr, nullptr);
                }
#undef COHORT_LAUNCH
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (windows) {
                select_replica_admission<true><<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(requested.data_ptr<int>(),
                                                                                               assigned.data_ptr<int>(),
                                                                                               counts.data_ptr<int>(),
                                                                                               residents.data_ptr<int>(),
                                                                                               admitted.data_ptr<bool>(),
                                                                                               world,
                                                                                               home,
                                                                                               replicas,
                                                                                               ranks_per_server,
                                                                                               alignment,
                                                                                               control_cost(row_ms),
                                                                                               control_cost(transfer_ms),
                                                                                               control_cost(control_ms),
                                                                                               control_cost(route_ms),
                                                                                               control_cost(min_gain_ms),
                                                                                               windows->data_ptr<Control>(),
                                                                                               benefits->data_ptr<Control>());
            } else if (ready_only) {
                select_replica_admission<false, true><<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(requested.data_ptr<int>(),
                                                                                                      assigned.data_ptr<int>(),
                                                                                                      counts.data_ptr<int>(),
                                                                                                      residents.data_ptr<int>(),
                                                                                                      admitted.data_ptr<bool>(),
                                                                                                      world,
                                                                                                      home,
                                                                                                      replicas,
                                                                                                      ranks_per_server,
                                                                                                      alignment,
                                                                                                      control_cost(row_ms),
                                                                                                      control_cost(transfer_ms),
                                                                                                      control_cost(control_ms),
                                                                                                      control_cost(route_ms),
                                                                                                      control_cost(min_gain_ms),
                                                                                                      nullptr,
                                                                                                      nullptr);
            } else {
                select_replica_admission<false><<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(requested.data_ptr<int>(),
                                                                                                assigned.data_ptr<int>(),
                                                                                                counts.data_ptr<int>(),
                                                                                                residents.data_ptr<int>(),
                                                                                                admitted.data_ptr<bool>(),
                                                                                                world,
                                                                                                home,
                                                                                                replicas,
                                                                                                ranks_per_server,
                                                                                                alignment,
                                                                                                control_cost(row_ms),
                                                                                                control_cost(transfer_ms),
                                                                                                control_cost(control_ms),
                                                                                                control_cost(route_ms),
                                                                                                control_cost(min_gain_ms),
                                                                                                nullptr,
                                                                                                nullptr);
            }
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("requested"),
        pybind11::arg("assigned"),
        pybind11::arg("counts"),
        pybind11::arg("residents"),
        pybind11::arg("admitted"),
        pybind11::arg("home"),
        pybind11::arg("ranks_per_server"),
        pybind11::arg("alignment"),
        pybind11::arg("row_ms"),
        pybind11::arg("transfer_ms"),
        pybind11::arg("control_ms"),
        pybind11::arg("route_ms"),
        pybind11::arg("min_gain_ms"),
        pybind11::arg("windows") = std::nullopt,
        pybind11::arg("benefits") = std::nullopt,
        pybind11::arg("ready_only") = false,
        pybind11::arg("owner_groups") = false);
    m.def(
        "resolve_normal_routes",
        [](const torch::Tensor& selected,
           const torch::Tensor& routed,
           const torch::Tensor& route_map,
           torch::Tensor output,
           const std::optional<torch::Tensor>& invalid_scratch) {
            TORCH_CHECK(selected.dim() == 2 && route_map.dim() == 1 && route_map.numel() > 0,
                        "normal routes require matrices and a nonempty route map");
            for (const auto& t : {selected, routed, output})
                check_tensor(t, selected, torch::kInt64, selected.sizes().vec());
            check_tensor(route_map, selected, torch::kInt64, {route_map.numel()});
            TORCH_CHECK(!output.is_alias_of(selected) && !output.is_alias_of(routed) && !output.is_alias_of(route_map),
                        "normal route output must not alias inputs");
            if (selected.numel() == 0)
                return;
            const c10::DeviceGuard guard(selected.device());
            const int blocks = std::min<int64_t>((selected.numel() + 255) / 256, 1024);
            const auto stream = at::cuda::getCurrentCUDAStream();
#if defined(PROBEEP_MUSA_BUILD)
            auto invalid_blocks =
                invalid_scratch.has_value() ? *invalid_scratch : torch::empty({blocks}, selected.options().dtype(torch::kInt32));
            TORCH_CHECK(invalid_blocks.device() == selected.device() && invalid_blocks.scalar_type() == torch::kInt32 &&
                            invalid_blocks.is_contiguous() && invalid_blocks.dim() == 1 && invalid_blocks.numel() >= blocks,
                        "normal route validator scratch is too small");
            for (const auto& t : {selected, routed, route_map, output})
                TORCH_CHECK(!invalid_blocks.is_alias_of(t), "normal route validator scratch must not alias route tensors");
            resolve_normal_routes<true><<<blocks, 256, 0, stream>>>(selected.data_ptr<int64_t>(),
                                                                    routed.data_ptr<int64_t>(),
                                                                    route_map.data_ptr<int64_t>(),
                                                                    output.data_ptr<int64_t>(),
                                                                    selected.numel(),
                                                                    route_map.numel(),
                                                                    invalid_blocks.data_ptr<int>());
            CUDA_CHECK(cudaGetLastError());
            validate_normal_routes<<<1, 32, 0, stream>>>(invalid_blocks.data_ptr<int>(), blocks);
#else
            resolve_normal_routes<false><<<blocks, 256, 0, stream>>>(selected.data_ptr<int64_t>(),
                                                                     routed.data_ptr<int64_t>(),
                                                                     route_map.data_ptr<int64_t>(),
                                                                     output.data_ptr<int64_t>(),
                                                                     selected.numel(),
                                                                     route_map.numel(),
                                                                     nullptr);
#endif
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("selected"),
        pybind11::arg("routed"),
        pybind11::arg("route_map"),
        pybind11::arg("output"),
        pybind11::arg("invalid_scratch") = std::nullopt);
    m.def(
        "route_normal_cross_choices",
        [](const torch::Tensor& selected,
           const torch::Tensor& choices,
           const torch::Tensor& counts,
           int home,
           int source,
           torch::Tensor output) {
            TORCH_CHECK(selected.dim() == 2 && selected.size(1) > 0 && selected.size(1) <= 16 &&
                            selected.numel() <= std::numeric_limits<int>::max(),
                        "cross routes require bounded int64 TopK rows");
            TORCH_CHECK(choices.dim() == 2 && choices.size(0) > 0 && choices.size(1) > 0 && home > 0 && choices.size(0) % home == 0 &&
                            source >= 0 && source < choices.size(0) / home,
                        "invalid cross choice geometry");
            check_tensor(selected, selected, torch::kInt64, selected.sizes().vec());
            check_tensor(choices, selected, torch::kInt32, choices.sizes().vec());
            check_tensor(counts, selected, torch::kInt64, {choices.size(0)});
            check_tensor(output, selected, torch::kInt64, selected.sizes().vec());
            TORCH_CHECK(!output.is_alias_of(selected), "cross route output must not alias logical IDs");
            if (selected.size(0) == 0)
                return;
            const c10::DeviceGuard guard(selected.device());
            const int blocks = std::min<int64_t>((selected.numel() + 255) / 256, 1024);
            route_normal_cross_choices<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(selected.data_ptr<int64_t>(),
                                                                                             choices.data_ptr<int>(),
                                                                                             counts.data_ptr<int64_t>(),
                                                                                             output.data_ptr<int64_t>(),
                                                                                             selected.size(0),
                                                                                             selected.size(1),
                                                                                             choices.size(0),
                                                                                             choices.size(1),
                                                                                             home,
                                                                                             source);
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("selected"),
        pybind11::arg("choices"),
        pybind11::arg("counts"),
        pybind11::arg("home"),
        pybind11::arg("source"),
        pybind11::arg("output"));
    m.def(
        "guard_normal_route_groups",
        [](const torch::Tensor& selected, torch::Tensor routes, int home, int slots, int world, int ranks_per_server) {
            TORCH_CHECK(selected.dim() == 2 && selected.size(1) > 0 && selected.size(1) <= 16,
                        "normal route groups require a bounded TopK matrix");
            TORCH_CHECK(home > 0 && slots >= home && world > 0 && ranks_per_server > 0 && world % ranks_per_server == 0,
                        "invalid normal route group geometry");
            check_tensor(selected, selected, torch::kInt64, selected.sizes().vec());
            check_tensor(routes, selected, torch::kInt64, selected.sizes().vec());
            TORCH_CHECK(!routes.is_alias_of(selected), "guarded routes must not alias logical experts");
            if (selected.size(0) == 0)
                return;
            const c10::DeviceGuard guard(selected.device());
            const int blocks = std::min<int64_t>((selected.size(0) + 255) / 256, 1024);
            guard_normal_route_groups<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(selected.data_ptr<int64_t>(),
                                                                                            routes.data_ptr<int64_t>(),
                                                                                            selected.size(0),
                                                                                            selected.size(1),
                                                                                            home,
                                                                                            slots,
                                                                                            world,
                                                                                            ranks_per_server);
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("selected"),
        pybind11::arg("routes"),
        pybind11::arg("home"),
        pybind11::arg("slots"),
        pybind11::arg("world"),
        pybind11::arg("ranks_per_server"));
    m.def(
        "prepare_replica_cache",
        [](const torch::Tensor& requested,
           torch::Tensor residents,
           torch::Tensor changed,
           torch::Tensor route_map,
           int home,
           int ranks_per_server,
           const std::optional<torch::Tensor>& admitted,
           const std::optional<torch::Tensor>& ready_state,
           int rank,
           const std::optional<torch::Tensor>& completed_blocks) {
            TORCH_CHECK(requested.dim() == 2 && requested.size(0) > 0 && requested.size(0) <= 1024 && requested.size(1) > 0 &&
                            requested.size(1) <= 64 && home > 0 && home <= 65536 && ranks_per_server > 0 &&
                            requested.size(0) % ranks_per_server == 0,
                        "invalid GPU replica cache dimensions");
            const int world = requested.size(0), replicas = requested.size(1);
            for (const auto& t : {requested, residents, changed})
                check_tensor(t, requested, torch::kInt32, {world, replicas});
            check_tensor(route_map, requested, torch::kInt64, {world * (home + replicas)});
            TORCH_CHECK(!requested.is_alias_of(residents) && !requested.is_alias_of(changed) && !residents.is_alias_of(changed) &&
                            !route_map.is_alias_of(requested) && !route_map.is_alias_of(residents) && !route_map.is_alias_of(changed),
                        "GPU replica cache requires separate buffers");
            if (admitted.has_value()) {
                check_tensor(*admitted, requested, torch::kBool, {world, replicas});
                for (const auto& t : {requested, residents, changed, route_map})
                    TORCH_CHECK(!admitted->is_alias_of(t), "GPU admission mask must not alias cache buffers");
            }
            TORCH_CHECK(ready_state.has_value() ? (rank >= 0 && rank < world) : rank == -1,
                        "prefetch preparation requires a readiness state and local rank together");
            if (ready_state.has_value()) {
                check_tensor(*ready_state, requested, torch::kInt32, {3});
                for (const auto& t : {requested, residents, changed, route_map})
                    TORCH_CHECK(!ready_state->is_alias_of(t), "prefetch state must not alias cache buffers");
                TORCH_CHECK(!admitted.has_value() || !ready_state->is_alias_of(*admitted), "prefetch state must not alias admission mask");
            }
            if (completed_blocks.has_value()) {
                TORCH_CHECK(ready_state.has_value(), "slot counts require a prepared readiness state");
                check_tensor(*completed_blocks, requested, torch::kInt32, {replicas});
                for (const auto& t : {requested, residents, changed, route_map, *ready_state})
                    TORCH_CHECK(!completed_blocks->is_alias_of(t), "slot counts require separate storage");
                TORCH_CHECK(!admitted.has_value() || !completed_blocks->is_alias_of(*admitted),
                            "slot counts must not alias admission mask");
            }
            const c10::DeviceGuard guard(requested.device());
            if (ready_state.has_value()) {
                prepare_replica_cache<true><<<world, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
                    requested.data_ptr<int>(),
                    residents.data_ptr<int>(),
                    changed.data_ptr<int>(),
                    route_map.data_ptr<int64_t>(),
                    world,
                    home,
                    replicas,
                    ranks_per_server,
                    admitted.has_value() ? admitted->data_ptr<bool>() : nullptr,
                    ready_state->data_ptr<int>(),
                    rank,
                    completed_blocks.has_value() ? completed_blocks->data_ptr<int>() : nullptr);
            } else {
                prepare_replica_cache<false>
                    <<<world, 32, 0, at::cuda::getCurrentCUDAStream()>>>(requested.data_ptr<int>(),
                                                                         residents.data_ptr<int>(),
                                                                         changed.data_ptr<int>(),
                                                                         route_map.data_ptr<int64_t>(),
                                                                         world,
                                                                         home,
                                                                         replicas,
                                                                         ranks_per_server,
                                                                         admitted.has_value() ? admitted->data_ptr<bool>() : nullptr,
                                                                         nullptr,
                                                                         -1,
                                                                         nullptr);
            }
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("requested"),
        pybind11::arg("residents"),
        pybind11::arg("changed"),
        pybind11::arg("route_map"),
        pybind11::arg("home"),
        pybind11::arg("ranks_per_server"),
        pybind11::arg("admitted") = std::nullopt,
        pybind11::arg("ready_state") = std::nullopt,
        pybind11::arg("rank") = -1,
        pybind11::arg("completed_blocks") = std::nullopt);
    m.def(
        "pull_replica_weights",
        [](const torch::Tensor& changed,
           const torch::Tensor& sources,
           const torch::Tensor& destinations,
           const torch::Tensor& sizes,
           int rank,
           int home,
           bool separate_check,
           const std::optional<torch::Tensor>& completed_blocks) {
            TORCH_CHECK(changed.dim() == 2 && changed.size(0) > 0 && changed.size(1) > 0 && changed.size(1) <= 64 && sources.dim() == 2 &&
                            sources.size(1) > 0 && sources.size(1) <= 8 && rank >= 0 && rank < changed.size(0) && home > 0,
                        "invalid GPU IPC pull dimensions");
            const int world = changed.size(0), replicas = changed.size(1), parts = sources.size(1);
            check_tensor(changed, changed, torch::kInt32, {world, replicas});
            check_tensor(sources, changed, torch::kInt64, {world, parts});
            check_tensor(destinations, changed, torch::kInt64, {parts});
            check_tensor(sizes, changed, torch::kInt64, {parts});
            if (completed_blocks.has_value()) {
                TORCH_CHECK(separate_check, "slot publication requires guarded peer reads");
                check_tensor(*completed_blocks, changed, torch::kInt32, {replicas});
                for (const auto& t : {changed, sources, destinations, sizes})
                    TORCH_CHECK(!completed_blocks->is_alias_of(t), "slot counts require separate storage");
            }
            const c10::DeviceGuard guard(changed.device());
            const auto stream = at::cuda::getCurrentCUDAStream();
            if (separate_check) {
                if (completed_blocks.has_value()) {
                    for (int slot = 0; slot < replicas; ++slot) {
                        pull_replica_weights<true, true>
                            <<<dim3(kReplicaPullBlocks, parts), 256, 0, stream>>>(changed.data_ptr<int>(),
                                                                                  sources.data_ptr<int64_t>(),
                                                                                  destinations.data_ptr<int64_t>(),
                                                                                  sizes.data_ptr<int64_t>(),
                                                                                  rank,
                                                                                  home,
                                                                                  world,
                                                                                  replicas,
                                                                                  parts,
                                                                                  slot,
                                                                                  completed_blocks->data_ptr<int>());
                        CUDA_CHECK(cudaGetLastError());
                    }
                } else {
                    pull_replica_weights<true>
                        <<<dim3(kReplicaPullBlocks, replicas * parts), 256, 0, stream>>>(changed.data_ptr<int>(),
                                                                                         sources.data_ptr<int64_t>(),
                                                                                         destinations.data_ptr<int64_t>(),
                                                                                         sizes.data_ptr<int64_t>(),
                                                                                         rank,
                                                                                         home,
                                                                                         world,
                                                                                         replicas,
                                                                                         parts,
                                                                                         0,
                                                                                         nullptr);
                }
                CUDA_CHECK(cudaGetLastError());
                // Keep the assert last: a failed validator can block a following launch.
                validate_replica_sources<<<1, 32, 0, stream>>>(changed.data_ptr<int>(),
                                                               sources.data_ptr<int64_t>(),
                                                               rank,
                                                               home,
                                                               world,
                                                               replicas,
                                                               parts,
                                                               completed_blocks.has_value() ? completed_blocks->data_ptr<int>() : nullptr);
            } else {
                pull_replica_weights<false>
                    <<<dim3(kReplicaPullBlocks, replicas * parts), 256, 0, stream>>>(changed.data_ptr<int>(),
                                                                                     sources.data_ptr<int64_t>(),
                                                                                     destinations.data_ptr<int64_t>(),
                                                                                     sizes.data_ptr<int64_t>(),
                                                                                     rank,
                                                                                     home,
                                                                                     world,
                                                                                     replicas,
                                                                                     parts,
                                                                                     0,
                                                                                     nullptr);
            }
            CUDA_CHECK(cudaGetLastError());
        },
        pybind11::arg("changed"),
        pybind11::arg("sources"),
        pybind11::arg("destinations"),
        pybind11::arg("sizes"),
        pybind11::arg("rank"),
        pybind11::arg("home"),
        pybind11::arg("separate_check") = false,
        pybind11::arg("completed_blocks") = std::nullopt,
        "Internal aligned IPC pull: caller owns pointer lifetimes, capacity and producer readiness.");
}
}  // namespace deep_ep::moonep
