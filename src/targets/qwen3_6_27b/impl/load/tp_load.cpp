#if defined(STARLIGHT_USE_HIP)
#include "tp_load_amd.cpp"
#else
#include "tp_load_nv.cpp"
#endif
