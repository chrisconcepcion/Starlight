#if defined(STARLIGHT_USE_HIP)
#include "variant_kernels_amd.cpp"
#else
#include "variant_kernels_nv.cpp"
#endif
