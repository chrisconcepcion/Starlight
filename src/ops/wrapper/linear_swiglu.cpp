#if defined(STARLIGHT_USE_HIP)
#include "linear_swiglu_amd.cpp"
#else
#include "linear_swiglu_nv.cpp"
#endif
