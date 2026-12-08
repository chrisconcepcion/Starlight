#if defined(STARLIGHT_USE_HIP)
#include "decoder_state_amd.cpp"
#else
#include "decoder_state_nv.cpp"
#endif
