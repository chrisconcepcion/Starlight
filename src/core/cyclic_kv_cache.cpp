#if defined(STARLIGHT_USE_HIP)
#include "cyclic_kv_cache_amd.cpp"
#else
#include "cyclic_kv_cache_nv.cpp"
#endif
