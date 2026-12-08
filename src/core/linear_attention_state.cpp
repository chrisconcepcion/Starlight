#if defined(STARLIGHT_USE_HIP)
#include "linear_attention_state_amd.cpp"
#else
#include "linear_attention_state_nv.cpp"
#endif
