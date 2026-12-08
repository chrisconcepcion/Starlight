#pragma once

#include <hip/hip_runtime.h>
#include <type_traits>

using cudaError_t    = hipError_t;
using cudaStream_t   = hipStream_t;
using cudaEvent_t    = hipEvent_t;
using cudaDeviceProp = hipDeviceProp_t;

constexpr cudaError_t cudaSuccess                = hipSuccess;
constexpr cudaError_t cudaErrorInvalidValue      = hipErrorInvalidValue;
constexpr cudaError_t cudaErrorInvalidConfiguration = hipErrorInvalidConfiguration;

struct cudaLaunchAttribute {
    hipLaunchAttributeID id;
    hipLaunchAttributeValue val;
};
constexpr hipLaunchAttributeID cudaLaunchAttributeCooperative = hipLaunchAttributeCooperative;
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned numAttrs;
};
template <typename Kernel, typename... Args>
cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config, Kernel kernel, Args... args) {
    (void)config; (void)kernel; (void)(sizeof...(args));
    std::fprintf(stderr,
                 "[hip_shim] cudaLaunchKernelEx: cooperative mma split-K launch routed on the "
                 "HIP lane (this architecture has no mfma; this path is unsupported) — refusing loud.\n");
    return cudaErrorInvalidConfiguration;
}
#define cudaSuccess hipSuccess
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault

#define cudaSetDevice hipSetDevice
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaMalloc hipMalloc
#define cudaFree hipFree
inline hipError_t cudaMallocHost(void** ptr, size_t size) { return hipHostMalloc(ptr, size, 0); }
inline hipError_t cudaFreeHost(void* ptr) { return hipHostFree(ptr); }
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaStreamCreate hipStreamCreate
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpy3DParms hipMemcpy3DParms
#define make_cudaExtent make_hipExtent
#define make_cudaPitchedPtr make_hipPitchedPtr
#define cudaGraphNode_t hipGraphNode_t
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphNodeType hipGraphNodeType
#define cudaGraphNodeTypeKernel hipGraphNodeTypeKernel
#define cudaGraphNodeTypeMemcpy hipGraphNodeTypeMemcpy
inline hipError_t cudaStreamGetCaptureInfo(hipStream_t stream,
                                           hipStreamCaptureStatus* capture_status_out,
                                           unsigned long long* id_out, hipGraph_t* graph_out,
                                           const hipGraphNode_t** dependencies_out,
                                           hipError_t* ,
                                           size_t* num_dependencies_out) {
  return hipStreamGetCaptureInfo_v2(stream, capture_status_out, id_out, graph_out,
                                    dependencies_out, num_dependencies_out);
}
inline hipError_t cudaStreamGetCaptureInfo(hipStream_t stream,
                                           hipStreamCaptureStatus* capture_status_out,
                                           unsigned long long* id_out) {
  return hipStreamGetCaptureInfo(stream, capture_status_out, id_out);
}
inline hipError_t cudaStreamUpdateCaptureDependencies(
    hipStream_t stream, hipGraphNode_t* nodes, const hipGraphNode_t** ,
    size_t numDependencies, hipStreamUpdateCaptureDependenciesFlags mode) {
  return hipStreamUpdateCaptureDependencies(stream, nodes, numDependencies,
                                            static_cast<unsigned int>(mode));
}
#define cudaStreamGetCaptureInfo_v2 hipStreamGetCaptureInfo_v2
#define cudaStreamSetCaptureDependencies hipStreamSetCaptureDependencies
#define cudaGraphAddMemcpyNode hipGraphAddMemcpyNode
#define cudaGraphNodeGetType hipGraphNodeGetType

#if defined(__HIPCC__)
__device__ __forceinline__ void __syncwarp(unsigned mask = 0xffffffffu) {
  (void)mask;
  __builtin_amdgcn_wave_barrier();
}
#endif

#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamCaptureStatusInvalidated hipStreamCaptureStatusInvalidated

using cudaPointerAttributes = hipPointerAttribute_t;
#define cudaPointerGetAttributes hipPointerGetAttributes

template <class T>
inline typename std::enable_if<
    std::is_function<typename std::decay<T>::type>::value ||
    (std::is_pointer<typename std::decay<T>::type>::value &&
     std::is_function<typename std::remove_pointer<typename std::decay<T>::type>::type>::value),
    hipError_t>::type
cudaFuncSetAttribute(T&& func, hipFuncAttribute attr, int value) {
  using FnPtr = typename std::decay<T>::type;
  return hipFuncSetAttribute(reinterpret_cast<const void*>(static_cast<FnPtr>(func)), attr, value);
}
#define cudaFuncAttribute hipFuncAttribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout

#define cudaMemGetInfo hipMemGetInfo
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable

#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaMemset hipMemset
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamQuery hipStreamQuery
#define cudaErrorNotReady hipErrorNotReady
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventDestroy hipEventDestroy
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGetErrorString hipGetErrorString
#define cudaGetErrorName hipGetErrorName

using cudaGraph_t                = hipGraph_t;
using cudaGraphExec_t            = hipGraphExec_t;
struct cudaGraphExecUpdateResultInfo { hipGraphExecUpdateResult result; };
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload
#define cudaGraphExecUpdateSuccess hipGraphExecUpdateSuccess
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaMemsetAsync hipMemsetAsync
#define cudaDeviceGetAttribute hipDeviceGetAttribute

inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                       unsigned long long ) {
  return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
}
inline hipError_t cudaGraphExecUpdate(hipGraphExec_t exec, hipGraph_t graph,
                                      cudaGraphExecUpdateResultInfo* result_info) {
  hipGraphNode_t err_node = nullptr;
  hipGraphExecUpdateResult res = hipGraphExecUpdateSuccess;
  hipError_t err = hipGraphExecUpdate(exec, graph, &err_node, &res);
  if (result_info) { result_info->result = res; }
  return err;
}
#define cudaMemset2DAsync hipMemset2DAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaGetLastError hipGetLastError

using cudaUUID_t = hipUUID;
#define CUDART_VERSION (HIP_VERSION_MAJOR * 1000 + HIP_VERSION_MINOR * 10)
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaDriverGetVersion hipDriverGetVersion


#if defined(__HIPCC__)
__device__ __forceinline__ int __starlight_lane() { return static_cast<int>(threadIdx.x) & (warpSize - 1); }

template <class T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned mask, T val, int laneMask, int width) {
  (void)mask;
  const T got = __shfl_xor(val, laneMask, width);
  const int lane = __starlight_lane();
  const int base = lane / width * width;
  const int src  = lane ^ laneMask;
  const bool in_group = (laneMask < width) && (src >= base) && (src < base + width);
  return in_group ? got : val;
}
template <class T>
__device__ __forceinline__ T __shfl_down_sync(unsigned mask, T val, unsigned delta, int width) {
  (void)mask;
  const T got = __shfl_down(val, delta, width);
  const bool in_group =
      (__starlight_lane() % width) + delta < static_cast<unsigned>(width);
  return in_group ? got : val;
}
template <class T>
__device__ __forceinline__ T __shfl_up_sync(unsigned mask, T val, unsigned delta, int width) {
  (void)mask;
  const T got = __shfl_up(val, delta, width);
  const bool in_group = (__starlight_lane() % width) >= static_cast<int>(delta);
  return in_group ? got : val;
}
template <class T>
__device__ __forceinline__ T __shfl_sync(unsigned mask, T val, int srcLane, int width) {
  (void)mask;
  const T got = __shfl(val, srcLane, width);
  const bool in_group = (srcLane >= 0) && (srcLane < width);
  return in_group ? got : val;
}

template <class T> __device__ __forceinline__ T __shfl_xor_sync(unsigned m, T v, int lm) { return __shfl_xor_sync(m, v, lm, 32); }
template <class T> __device__ __forceinline__ T __shfl_down_sync(unsigned m, T v, unsigned d) { return __shfl_down_sync(m, v, d, 32); }
template <class T> __device__ __forceinline__ T __shfl_up_sync(unsigned m, T v, unsigned d) { return __shfl_up_sync(m, v, d, 32); }
template <class T> __device__ __forceinline__ T __shfl_sync(unsigned m, T v, int src) { return __shfl_sync(m, v, src, 32); }
#endif
