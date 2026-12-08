#if defined(STARLIGHT_USE_HIP)
#include "gqa_attention_amd.cpp"
#else
#include "gqa_attention_nv.cpp"
#endif
