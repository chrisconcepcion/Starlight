#pragma once
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>

template <class T>
__device__ __forceinline__ void __pipeline_memcpy_async(T* dst_shared, const T* src_global, size_t size_bytes) {
  switch (size_bytes) {
    case 4: { uint32_t v; __builtin_memcpy(&v, src_global, 4); *reinterpret_cast<uint32_t*>(dst_shared) = v; break; }
    case 8: { uint64_t v; __builtin_memcpy(&v, src_global, 8); *reinterpret_cast<uint64_t*>(dst_shared) = v; break; }
    case 16: {
      uint64_t lo, hi;
      __builtin_memcpy(&lo, reinterpret_cast<const char*>(src_global), 8);
      __builtin_memcpy(&hi, reinterpret_cast<const char*>(src_global) + 8, 8);
      uint64_t* d = reinterpret_cast<uint64_t*>(dst_shared);
      d[0] = lo; d[1] = hi;
      break;
    }
    default: __builtin_memcpy(dst_shared, src_global, size_bytes); break;
  }
}
__device__ __forceinline__ void __pipeline_commit() {}
__device__ __forceinline__ void __pipeline_wait_prior(unsigned) {}
