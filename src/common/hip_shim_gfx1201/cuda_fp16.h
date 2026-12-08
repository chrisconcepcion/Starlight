#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_version.h>

#if HIP_VERSION_MAJOR < 7
inline unsigned short __half_as_ushort(__half h) { __half_raw r{h}; return r.x; }
inline __half __ushort_as_half(unsigned short bits) { __half_raw r; r.x = bits; return __half(r); }
#endif
