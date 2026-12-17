#pragma once

#define NUM_MAX_NVL_PEERS 8
#define NUM_MAX_RDMA_PEERS 20
#define NUM_WORKSPACE_BYTES (32 * 1024 * 1024)
#define NUM_MAX_LOCAL_EXPERTS 1024
#define NUM_BUFFER_ALIGNMENT_BYTES 128

#define FINISHED_SUM_TAG 1024
#define NUM_WAIT_NANOSECONDS 500

#if defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)
// mt_31 has no reliable __nanosleep (it never returns); replace with a no-op
// so the divergent spin loops above only rely on their clock64() timeout body.
#define __nanosleep(ns) \
    do {                \
        (void)(ns);     \
    } while (0)
#endif

#ifndef ENABLE_FAST_DEBUG
#define NUM_CPU_TIMEOUT_SECS 100
#define NUM_TIMEOUT_CYCLES 200000000000ull  // 200G cycles ~= 100s
#else
#define NUM_CPU_TIMEOUT_SECS 10
#define NUM_TIMEOUT_CYCLES 20000000000ull  // 20G cycles ~= 10s
#endif

#define LOW_LATENCY_SEND_PHASE 1
#define LOW_LATENCY_RECV_PHASE 2

// Named CTA barriers. The CUDA build keeps the original PTX; MUSA numbers its
// named barriers through the __barrier_sync_count intrinsic.
#if (defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)) && defined(__MUSA_ARCH__)
// Named CTA barriers. Neither of the two vendor routes works on mp_31: the
// `__barrier_sync_count` intrinsic makes the backend spin forever (a tiny
// probe never finishes) and the PTX `bar.sync` mnemonic is rejected with
// "This new pipeline of instruction hasn't been supported for inline asm".
// The rank-group barriers also cannot be mapped onto `__syncthreads()`: each
// rank group runs its own trip count in the dispatch/combine loops, so a
// CTA-wide barrier deadlocks as soon as those counts differ. The port
// therefore implements the same semantics (wait for `count` arrivals at
// barrier `id`) on shared memory. The state is initialised once per kernel
// through EP_BAR_STATE_DECLARE_AND_INIT(), and the macros below use the
// kernel-local `ep_named_barriers` object.
struct EpNamedBarrierState {
    volatile int arrive[16];
    volatile int release[16];
};

__device__ __forceinline__ void ep_named_barrier_init(EpNamedBarrierState* state) {
    for (int i = threadIdx.x; i < 16; i += blockDim.x) {
        state->arrive[i] = 0;
        state->release[i] = 0;
    }
}

__device__ __forceinline__ void ep_named_barrier_sync(EpNamedBarrierState* state, int id, int count) {
    // Warp-aggregated arrival: one atomic per warp instead of one per thread.
    // The rank groups in the dispatch/combine kernels are whole warps, and
    // `count` is a multiple of the warp size, so the per-warp ranges line up
    // with the instance boundaries.
    const unsigned active = __activemask();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int leader = __ffs(static_cast<int>(active)) - 1;
    const int nactive = __popc(active);
    int ticket = 0;
    if (lane == leader)
        ticket = atomicAdd(const_cast<int*>(&state->arrive[id]), nactive);
    ticket = __shfl_sync(active, ticket, leader);
    const int target = (ticket / count + 1) * count;
    if (ticket + nactive == target) {
        // Last arrival of this instance publishes the completion counter.
        // `bar.sync` (what this emulates) only promises CTA-scope ordering, so
        // a block fence is both sufficient and much cheaper than a system one
        // (the system fence dominated the kernel when it ran here).
        __threadfence_block();
        if (lane == leader)
            atomicExch(const_cast<int*>(&state->release[id]), target);
    }
    // Every thread waits *after* the conditional publish. Putting the wait in
    // an `else` branch deadlocks on mp_31: a divergent spin loop can be issued
    // before the publishing branch and then starves it forever. The
    // `clock64()` in the body is what makes the compiler re-issue the volatile
    // load; an empty body is compiled into an infinite loop.
    while (state->release[id] < target) {
        (void)clock64();
    }
    __threadfence_block();
}

#define EP_BAR_SYNC_EXPR(id, count) ep_named_barrier_sync(&ep_named_barriers, (id), (count))
#define EP_BAR_SYNC_ID(id, count) ep_named_barrier_sync(&ep_named_barriers, (id), (count))
#define EP_BAR_STATE_DECLARE_AND_INIT()               \
    __shared__ EpNamedBarrierState ep_named_barriers; \
    ep_named_barrier_init(&ep_named_barriers);        \
    __syncthreads()
#elif defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)
// Host pass of a MUSA translation unit (and any host-only C++ unit that
// includes this header): kernels are not code-generated here and the MUSA
// device builtins used above are not declared, so the barriers compile away.
// The state type still has to exist because kernel signatures and device
// helpers take a reference to it.
struct EpNamedBarrierState {};
#define EP_BAR_SYNC_EXPR(id, count) \
    do {                            \
    } while (false)
#define EP_BAR_SYNC_ID(id, count) \
    do {                          \
    } while (false)
#define EP_BAR_STATE_DECLARE_AND_INIT() EpNamedBarrierState ep_named_barriers
#else
// CUDA keeps the PTX barrier; the state object is an empty placeholder so the
// shared code (device helpers taking `EpNamedBarrierState&`) compiles on both
// backends.
struct EpNamedBarrierState {};
#define EP_BAR_SYNC_EXPR(id, count) asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count))
#define EP_BAR_SYNC_ID(id, count) asm volatile("barrier.sync " #id ", %0;" ::"r"(count))
#define EP_BAR_STATE_DECLARE_AND_INIT() EpNamedBarrierState ep_named_barriers
#endif

// Make CLion CUDA indexing work
#ifdef __CLION_IDE__
#define __CUDA_ARCH__ 900  // NOLINT(*-reserved-identifier)
#define __CUDACC_RDC__     // NOLINT(*-reserved-identifier)
#endif

// Remove Torch restrictions
#ifdef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#endif
#ifdef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_OPERATORS__
#endif
#ifdef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_HALF2_OPERATORS__
#endif
#ifdef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#endif
#ifdef __CUDA_NO_BFLOAT162_OPERATORS__
#undef __CUDA_NO_BFLOAT162_OPERATORS__
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifndef DISABLE_SM90_FEATURES
#include <cuda_fp8.h>
#else
// Ampere does not support FP8 features
#define __NV_E4M3 0
#define __NV_E5M2 1
typedef int __nv_fp8_interpretation_t;
typedef int __nv_fp8x4_e4m3;
typedef uint8_t __nv_fp8_storage_t;
#endif

#ifndef DISABLE_NVSHMEM
#include <device_host_transport/nvshmem_common_ibgda.h>
#include <infiniband/mlx5dv.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#include <non_abi/device/threadgroup/nvshmemi_common_device_defines.cuh>
#endif
