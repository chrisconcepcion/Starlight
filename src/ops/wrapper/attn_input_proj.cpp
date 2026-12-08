#if defined(STARLIGHT_USE_HIP)
#include "attn_input_proj_amd.cpp"
#else
#include "attn_input_proj_nv.cpp"
#endif
