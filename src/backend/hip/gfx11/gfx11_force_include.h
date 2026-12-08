#pragma once

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "wmma_gfx12_compat.h"
#endif
