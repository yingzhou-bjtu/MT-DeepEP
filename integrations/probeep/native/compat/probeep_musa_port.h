// Force-included aliases so the CUDA-style ProbeEP sources bind to MUSA.
//
// Scope: only the names these sources actually use. torchada already maps the
// Python side and a few runtime names; this header covers the C++ types and
// torch accelerator API names that the kernels and bindings reference.
#pragma once

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

// Ampere-class MUSA parts have no FP8 support, and pulling in the vendor fp8
// headers makes the host pass reject their inline asm. Use the same stub
// spelling as the reference MUSA port of DeepEP.
#define __NV_E4M3 0
#define __NV_E5M2 1
typedef int __nv_fp8_interpretation_t;
typedef int __nv_fp8x4_e4m3;
typedef std::uint8_t __nv_fp8_storage_t;
typedef std::uint16_t __nv_fp8x2_storage_t;
// The MUSA headers do not expose the CUDA-compatible x2 storage alias used by
// the low-latency internode translation unit. Keep it a POD pair of FP8 bytes.
#ifndef __mt_fp8x2_storage_t
typedef std::uint16_t __mt_fp8x2_storage_t;
#endif
#ifndef __NV_SATFINITE
#define __NV_SATFINITE 0
#endif

// Software E4M3 decode for the dequantise path (vendor fp8 headers unusable).
__host__ __device__ __forceinline__ float probeep_pow2(int exponent) {
    float result = 1.0f;
    const int steps = exponent < 0 ? -exponent : exponent;
    const float factor = exponent < 0 ? 0.5f : 2.0f;
    for (int step = 0; step < steps; ++step) {
        result *= factor;
    }
    return result;
}

// CUDA's FP8 pair conversion is not exported by the MUSA 5.2 headers. This
// E4M3FN encoder matches probeep_fp8_e4m3_to_float() above: exponent 15,
// mantissa 7 is NaN and the finite range saturates at 448.
#if defined(__MUSA_ARCH__)
__device__ __forceinline__ std::uint8_t probeep_encode_e4m3(float value) {
    const std::uint32_t bits = __float_as_uint(value);
    const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 24) & 0x80);
    float magnitude = fabsf(value);
    if (isnan(magnitude))
        return static_cast<std::uint8_t>(sign | 0x7f);
    if (magnitude == 0.0f)
        return sign;
    magnitude = fminf(magnitude, 448.0f);
    int exponent = static_cast<int>(floorf(log2f(magnitude)));
    int encoded_exp = exponent + 7;
    int mantissa;
    if (encoded_exp <= 0) {
        encoded_exp = 0;
        mantissa = static_cast<int>(floorf(magnitude * 512.0f + 0.5f));
    } else {
        encoded_exp = encoded_exp < 15 ? encoded_exp : 15;
        const float base = probeep_pow2(exponent);
        mantissa = static_cast<int>(floorf((magnitude / base - 1.0f) * 8.0f + 0.5f));
    }
    if (mantissa >= 8) {
        mantissa = 0;
        ++encoded_exp;
    }
    if (encoded_exp >= 15) {
        encoded_exp = 15;
        mantissa = mantissa < 6 ? mantissa : 6;
    }
    return static_cast<std::uint8_t>(sign | (encoded_exp << 3) | mantissa);
}
__device__ __forceinline__ std::uint16_t probeep_cvt_float2_to_fp8x2(float2 values, int, int) {
    return static_cast<std::uint16_t>(probeep_encode_e4m3(values.x)) | (static_cast<std::uint16_t>(probeep_encode_e4m3(values.y)) << 8);
}
#else
static inline std::uint16_t probeep_cvt_float2_to_fp8x2(float2, int, int) {
    return 0;
}
#endif
#define __nv_cvt_float2_to_fp8x2 probeep_cvt_float2_to_fp8x2

__device__ __forceinline__ float probeep_fp8_e4m3_to_float(std::uint8_t bits) {
    const int sign = (bits >> 7) & 0x1;
    const int exponent = (bits >> 3) & 0xf;
    const int mantissa = bits & 0x7;
    float magnitude;
    if (exponent == 0) {
        magnitude = (static_cast<float>(mantissa) / 8.0f) * probeep_pow2(-6);
    } else if (exponent == 15 && mantissa == 7) {
        magnitude = __builtin_nanf("");
    } else {
        magnitude = (1.0f + static_cast<float>(mantissa) / 8.0f) * probeep_pow2(exponent - 7);
    }
    return sign ? -magnitude : magnitude;
}

// bf16 constants that CUDA's cuda_bf16.h provides and MUSA does not.
#if defined(PROBEEP_MUSA_BUILD)
// torch_musa exposes the accelerator through PrivateUse1; torch::kCUDA would
// dispatch to a CUDA backend this build does not have.
#define PROBEEP_DEVICE_TYPE torch::kPrivateUse1
#define PROBEEP_DEVICE_TYPE_AT at::kPrivateUse1
#else
#define PROBEEP_DEVICE_TYPE torch::kCUDA
#define PROBEEP_DEVICE_TYPE_AT at::kCUDA
#endif

// Tensor device guard: torch::kCUDA is not the accelerator device in a MUSA build.
#if defined(PROBEEP_MUSA_BUILD)
#define PROBEEP_DEVICE_IS_ACCELERATOR(x) (!(x).device().is_cpu())
#else
#define PROBEEP_DEVICE_IS_ACCELERATOR(x) ((x).is_cuda())
#endif
#define CUDART_ZERO_BF16 __mt_bfloat16(0.0f)
#define CUDART_INF_BF16 __mt_bfloat16(__builtin_huge_valf())
#define CUDART_NAN_BF16 __mt_bfloat16(__builtin_nanf(""))

#ifndef PROBEEP_MUSA_CLOCK_HZ
// MTT S5000 core clock reported by musaDeviceProp.clockRate (1.5 GHz), used to
// convert clock64() cycles into nanoseconds.
#define PROBEEP_MUSA_CLOCK_HZ 1500000000ULL
#endif

// CUDA runtime types.
using cudaStream_t = musaStream_t;
using cudaEvent_t = musaEvent_t;
using cudaError_t = musaError_t;
using cudaDataType_t = musaDataType_t;
using cudaIpcMemHandle_t = musaIpcMemHandle_t;

// CUDA runtime constants and entry points used by the sources.
#define cudaSuccess musaSuccess
#define cudaMemcpyHostToDevice musaMemcpyHostToDevice
#define cudaMemcpyDeviceToHost musaMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice musaMemcpyDeviceToDevice
#define cudaHostAllocMapped musaHostAllocMapped
#define cudaMalloc musaMalloc
#define cudaFree musaFree
#define cudaMallocHost musaMallocHost
#define cudaFreeHost musaFreeHost
#define cudaHostGetDevicePointer musaHostGetDevicePointer
#define cudaMemcpy musaMemcpy
#define cudaMemset musaMemset
#define cudaMemsetAsync musaMemsetAsync
#define cudaDeviceSynchronize musaDeviceSynchronize
#define cudaStreamWaitEvent musaStreamWaitEvent
#define cudaEventRecord musaEventRecord
#define cudaGetErrorString musaGetErrorString
#define cudaIpcOpenMemHandle musaIpcOpenMemHandle
#define cudaLaunchKernelEx musaLaunchKernelEx
#define cudaGetDevice musaGetDevice
#define cudaGetDeviceProperties musaGetDeviceProperties
#define cudaEventCreateWithFlags musaEventCreateWithFlags
#define cudaEventDestroy musaEventDestroy
#define cudaEventDisableTiming musaEventDisableTiming
#define cudaIpcGetMemHandle musaIpcGetMemHandle
#define cudaIpcCloseMemHandle musaIpcCloseMemHandle
#define cudaIpcMemLazyEnablePeerAccess musaIpcMemLazyEnablePeerAccess
#define CUDA_IPC_HANDLE_SIZE MUSA_IPC_HANDLE_SIZE
using cudaDeviceProp = musaDeviceProp;

// Extended launch configuration types and attributes used by the launch macro.
using cudaLaunchConfig_t = musaLaunchConfig_t;
using cudaLaunchAttribute = musaLaunchAttribute;
using cudaLaunchAttributeID = musaLaunchAttributeID;
using cudaLaunchAttributeValue = musaLaunchAttributeValue;
#define cudaLaunchAttributeCooperative musaLaunchAttributeCooperative
#define cudaLaunchAttributeClusterDimension musaLaunchAttributeClusterDimension
#define cudaLaunchAttributeClusterSchedulingPolicyPreference musaLaunchAttributeClusterSchedulingPolicyPreference

// Function attributes and fp8 storage spellings differ by vendor prefix.
#define cudaFuncAttributeMaxDynamicSharedMemorySize musaFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncSetAttribute musaFuncSetAttribute
#define cudaGetLastError musaGetLastError

// mtshmem's quiet is scope-wide with no arguments; the CUDA-side helper takes
// (dst_pe, qp_id). Keep the call sites portable across both backends.
#if defined(__MUSACC__)
#define MOONEP_IBGDA_QUIET(dst_pe, qp_id) nvshmemi_ibgda_quiet<NVSHMEMI_THREADGROUP_WARP>()
#else
#define MOONEP_IBGDA_QUIET(dst_pe, qp_id) nvshmemi_ibgda_quiet((dst_pe), (qp_id))
#endif
#define __nv_fp8_storage_t __mt_fp8_storage_t
#define __nv_fp8x2_storage_t __mt_fp8x2_storage_t
#define __nv_fp8x4_storage_t __mt_fp8x4_storage_t
#define __nv_fp8_e4m3 __mt_fp8_e4m3
#define __nv_fp8_e5m2 __mt_fp8_e5m2
#define CUDA_R_16BF MUSA_R_16BF
#define CUDA_R_16F MUSA_R_16F
#define CUDA_R_32F MUSA_R_32F
#define CUDA_R_64F MUSA_R_64F
#define CUDA_R_8I MUSA_R_8I
#define CUDA_R_32I MUSA_R_32I
// bf16 spelling must be identical in the host and device pass, otherwise a
// dtype-templated kernel is instantiated twice under different names and the
// launch fails with 'invalid device function'. mcc defines __MUSACC__ in both
// passes of a .mu translation unit (probe: host pass prints HOST_MUSACC=1 and
// sizeof(__mt_bfloat16)=2), so the real type is available there. Host-only
// .cpp translation units only use these names for size arithmetic and keep the
// POD alias.
#if defined(__MUSA_ARCH__) || defined(PROBEEP_MUSA_KERNEL_TU)
#define nv_bfloat16 __mt_bfloat16
#define nv_bfloat162 __mt_bfloat162
#else
#define nv_bfloat16 unsigned short
#define nv_bfloat162 unsigned int
#endif
// MUSAContext.h already pulls in the authoritative c10::musa::MUSAStream.
#include <ATen/musa/MUSAContext.h>

namespace at {
namespace musa {
using CUDAStream = MUSAStream;
inline MUSAStream getCurrentCUDAStream(DeviceIndex device_index = -1) {
    return getCurrentMUSAStream(device_index);
}
inline void setCurrentCUDAStream(MUSAStream stream) {
    setCurrentMUSAStream(stream);
}
}  // namespace musa
namespace cuda = musa;
}  // namespace at
