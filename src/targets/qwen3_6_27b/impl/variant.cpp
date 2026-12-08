#if defined(STARLIGHT_USE_HIP)
#include "variant_amd.cpp"
#else
#include "variant_nv.cpp"
#endif
