#if defined(STARLIGHT_USE_HIP)
#include "embedding_amd.cpp"
#else
#include "embedding_nv.cpp"
#endif
