#include "ops/linear/q4/q4_rowsplit_gemv.cuh"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "ops/common/math.h"
#include "ops/linear/q4/q4_launch.h"

#include <cstdint>
#include <cstdio>

namespace starlight::ops::detail {
namespace {

template <class Schedule>
void launch_gemv(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t rows = out.ne[0];
    const std::int32_t k    = x.ne[0];
    const dim3 grid(static_cast<unsigned>(div_up(rows, Schedule::kRowsPerCta)), 1u, 1u);
    constexpr dim3 block(static_cast<unsigned>(Schedule::kThreads), 1u, 1u);
    const std::size_t dynamic_shared_bytes =
        Schedule::kActivationAccess == Q4GemvActivationAccess::CtaSharedFullK
            ? static_cast<std::size_t>(k) * sizeof(__nv_bfloat16)
            : 0u;

    q4_rowsplit_gemv_kernel<Schedule><<<grid, block, dynamic_shared_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), nullptr,
        rows, k);
    CUDA_CHECK(cudaGetLastError());
}

}

void launch_q4_gemv_r4_w1_direct(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream) {
    launch_gemv<Q4GemvR4W1DirectSchedule>(x, w, out, stream);
}

void launch_q4_gemv_r1_w8_direct(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream) {
    const std::int32_t rows = out.ne[0];
    const std::int32_t k    = x.ne[0];
    if (k == 5120 && (rows % 4) == 0 && starlight::env_flag("STARLIGHT_Q4_GEMV_R4W1", false)) {
        static const bool r4w1_logged = [] {
            std::fprintf(stderr,
                         "q4_gemv ARM: kK=5120 arm=R4W1/word8-async (STARLIGHT_Q4_GEMV_R4W1=1, "
                         "4 rows/CTA 1 warp/row, PackedWord8 decode_eight)\n");
            return true;
        }();
        (void)r4w1_logged;
        launch_q4_gemv_r4_w1_direct(x, w, out, stream);
        return;
    }
    launch_gemv<Q4GemvR1W8DirectSchedule>(x, w, out, stream);
}

}
