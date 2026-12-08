#if defined(STARLIGHT_USE_HIP)
#include "visual_scatter_amd.cpp"
#else
#include "visual_scatter_nv.cpp"
#endif
