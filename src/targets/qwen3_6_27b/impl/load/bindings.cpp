#if defined(STARLIGHT_USE_HIP)
#include "bindings_amd.cpp"
#else
#include "bindings_nv.cpp"
#endif
