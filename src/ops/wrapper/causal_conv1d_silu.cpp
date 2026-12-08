#if defined(STARLIGHT_USE_HIP)
#include "causal_conv1d_silu_amd.cpp"
#else
#include "causal_conv1d_silu_nv.cpp"
#endif
