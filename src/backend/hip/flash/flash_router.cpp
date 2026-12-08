#include "backend/hip/flash/flash_router.h"

extern "C" int r9k_router_gemm(long x, long sx, long w, long sw, long out, long so, int M, int E, int K, int split, int out_bf16,
                               int act_cols, float hc, long stream);
extern "C" int r9k_router_max_m(void);

namespace starlight::flash {

int router_gemm(const RouterGemmArgs& a, hipStream_t stream) noexcept {
    return r9k_router_gemm(reinterpret_cast<long>(a.x), static_cast<long>(a.sx), reinterpret_cast<long>(a.w),
                           static_cast<long>(a.sw), reinterpret_cast<long>(a.out), static_cast<long>(a.so), a.M, a.E, a.K,
                           a.split, a.out_bf16 ? 1 : 0, a.act_cols, a.hc, reinterpret_cast<long>(stream));
}

int router_kernel_max_m() noexcept { return r9k_router_max_m(); }

const char* router_status_name(int rc) noexcept {
    switch (rc) {
        case 0: return "ok";
        case -1: return "M, E or K out of range";
        case -2: return "split not 1 / 2 / 4 / 8";
        case -3: return "K % (8 * split) != 0";
        case -4: return "row stride not a multiple of 8 elements";
        case -5: return "internal split switch";
        case -6: return "launch error";
        case -7: return "act_cols > 0 with hc <= 0";
        default: return "unknown status";
    }
}

}
