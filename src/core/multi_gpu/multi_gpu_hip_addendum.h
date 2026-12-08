#pragma once

#include <cuda_runtime.h>

#if defined(__HIP__)
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#endif
