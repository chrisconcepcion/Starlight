#if defined(STARLIGHT_USE_HIP)
#include "round_state_amd.cpp"
#else
#include "round_state_nv.cpp"
#endif
