// Minimal force-include for kernel-only translation units: the CUDA-to-MUSA
// runtime mappings plus fp8 stubs, without pulling torch/ATen headers into the
// device compilation.
#pragma once

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

#define __NV_E4M3 0
#define __NV_E5M2 1
typedef int __nv_fp8_interpretation_t;
typedef int __nv_fp8x4_e4m3;
typedef std::uint8_t __nv_fp8_storage_t;
typedef std::uint16_t __nv_fp8x2_storage_t;

using cudaStream_t = musaStream_t;
using cudaError_t = musaError_t;
using cudaDataType_t = musaDataType_t;
#define cudaSuccess musaSuccess
#define cudaMalloc musaMalloc
#define cudaFree musaFree
#define cudaMemcpy musaMemcpy
#define cudaMemset musaMemset
#define cudaMemsetAsync musaMemsetAsync
#define cudaDeviceSynchronize musaDeviceSynchronize
#define cudaGetErrorString musaGetErrorString
#define cudaGetLastError musaGetLastError
#define cudaFuncSetAttribute musaFuncSetAttribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize musaFuncAttributeMaxDynamicSharedMemorySize
using cudaLaunchConfig_t = musaLaunchConfig_t;
using cudaLaunchAttribute = musaLaunchAttribute;
using cudaLaunchAttributeID = musaLaunchAttributeID;
using cudaLaunchAttributeValue = musaLaunchAttributeValue;
#define cudaLaunchKernelEx musaLaunchKernelEx
#define CUDA_R_16BF MUSA_R_16BF
#define CUDA_R_16F MUSA_R_16F
#define CUDA_R_32F MUSA_R_32F
#define CUDA_R_64F MUSA_R_64F
#define CUDA_R_8I MUSA_R_8I
#define CUDA_R_32I MUSA_R_32I
using cudaEvent_t = musaEvent_t;
#define cudaEventRecord musaEventRecord
#define cudaStreamWaitEvent musaStreamWaitEvent
#define cudaEventCreateWithFlags musaEventCreateWithFlags
#define cudaEventDestroy musaEventDestroy
#define cudaEventDisableTiming musaEventDisableTiming

#if defined(__MUSA_ARCH__)
#define nv_bfloat16 __mt_bfloat16
#define nv_bfloat162 __mt_bfloat162
#else
#define nv_bfloat16 unsigned short
#define nv_bfloat162 unsigned int
#endif

// Alias the CUDA-style namespace onto MUSA without pulling ATen headers in
// here; the members come from whatever ATen headers the source includes.
namespace at {
namespace musa {}
namespace cuda = musa;
}  // namespace at
