#if defined(STARLIGHT_USE_HIP)
#include "linear_add_amd.cpp"
#else
#include "linear_add_nv.cpp"
#endif
