#if defined(STARLIGHT_USE_HIP)
#include "package_amd.cpp"
#else
#include "package_nv.cpp"
#endif
