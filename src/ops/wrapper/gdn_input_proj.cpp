#if defined(STARLIGHT_USE_HIP)
#include "gdn_input_proj_amd.cpp"
#else
#include "gdn_input_proj_nv.cpp"
#endif
