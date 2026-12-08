#include "core/tensor.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q3/q3_mma_launch.h"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_gemv.cuh"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q5/q5_launch.h"
#include "ops/linear_add/q3/q3_linear_add_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace a5e6 {
using namespace starlight;
using namespace starlight::ops::detail;

static inline Tensor mk_tensor(void* p, std::int32_t rows, std::int32_t cols) {
    Tensor t;
    t.data  = p;
    t.dtype = DType::BF16;
    t.ne[0] = rows; t.ne[1] = cols; t.ne[2] = 1; t.ne[3] = 1;
    t.nb[0] = 2;    t.nb[1] = 2LL * rows; t.nb[2] = 0; t.nb[3] = 0;
    return t;
}

extern "C" void arm_q3_served_door(const void* x, const Weight& w, void* out, int T,
                                   cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    q3_dispatch(xt, w, ot, starlight::ops::LinearPolicy::A16Only, s);
}

extern "C" void arm_q3_gemv_t1(const void* x, const Weight& w, void* out, cudaStream_t s) {
    q3_rowsplit_gemv_launch_rows<12288, 5120>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint16_t*>(w.scales), static_cast<__nv_bfloat16*>(out), w.n, s);
}

extern "C" int admits_c128(int n, int k) { return q3_mma_c128_verify_admits(n, k) ? 1 : 0; }
extern "C" int admits_c16(int n, int k)  { return q3_mma_prefill_admits(n, k) ? 1 : 0; }

extern "C" void arm_q3_c128_product(const void* x, const Weight& w, void* out, int T,
                                     cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q3_mma_prefill_c128verify(xt, w, ot, s);
}
extern "C" void arm_q3_c16_product(const void* x, const Weight& w, void* out, int T,
                                    cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q3_mma_prefill_r64c16(xt, w, ot, s);
}

template <class Schedule>
static void twin_mma(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    const auto* xp     = static_cast<const __nv_bfloat16*>(x);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    const std::int32_t rows = w.n, k = static_cast<std::int32_t>(w.k), cols = T;
    const std::int32_t padded_k = static_cast<std::int32_t>(w.padded_shape[1]);
    const bool full = (w.n % Schedule::kBlockRows == 0) &&
                      (cols % Schedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q3RowSplitStorage::kGroupK == 0;
    for_each_token_slice(
        cols, Schedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const dim3 grid(static_cast<unsigned>((rows + Schedule::kBlockRows - 1) /
                                                  Schedule::kBlockRows),
                            static_cast<unsigned>((count + Schedule::kBlockCols - 1) /
                                                  Schedule::kBlockCols),
                            1u);
            const auto* xp2 = xp + static_cast<std::size_t>(offset) * k;
            auto* outp2     = static_cast<__nv_bfloat16*>(out) + static_cast<std::size_t>(offset) * rows;
            if (full) {
                q3_rowsplit_gemm_mma_kernel<Schedule, true, Q3MmaEpilogue::Store>
                    <<<grid, Schedule::kThreads, 0, s>>>(xp2, codes, scales, nullptr, outp2, rows,
                                                         k, count, padded_k);
            } else {
                q3_rowsplit_gemm_mma_kernel<Schedule, false, Q3MmaEpilogue::Store>
                    <<<grid, Schedule::kThreads, 0, s>>>(xp2, codes, scales, nullptr, outp2, rows,
                                                         k, count, padded_k);
            }
        });
}
extern "C" void arm_twin_c16(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    twin_mma<Q3MmaR64C16S2W4>(x, w, out, T, s);
}
extern "C" void arm_twin_c128(const void* x, const Weight& w, void* out, int T,
                              cudaStream_t s) {
    twin_mma<Q3MmaC128VerifyW64N16>(x, w, out, T, s);
}

extern "C" void arm_q4_gemv(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q4_gemv_r1_w8_direct(xt, w, ot, s);
}
extern "C" void arm_q4_c4(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q4_simt_r8_c4(xt, w, ot, s);
}
extern "C" void arm_q4_c5(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q4_simt_r8_c5(xt, w, ot, s);
}
extern "C" void arm_q4_c8(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q4_simt_r8_c8(xt, w, ot, s);
}
extern "C" void arm_q5_c4(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q5_simt_r8_c4(xt, w, ot, s);
}
extern "C" void arm_q5_c8(const void* x, const Weight& w, void* out, int T, cudaStream_t s) {
    Tensor xt = mk_tensor(const_cast<void*>(x), static_cast<int>(w.k), T);
    Tensor ot = mk_tensor(out, w.n, T);
    launch_q5_simt_r8_c8(xt, w, ot, s);
}

extern "C" int threads_c16()    { return Q3MmaR64C16S2W4::kThreads; }
extern "C" int threads_c128()   { return Q3MmaC128VerifyW64N16::kThreads; }
extern "C" int blockrows_c16()  { return Q3MmaR64C16S2W4::kBlockRows; }
extern "C" int blockcols_c16()  { return Q3MmaR64C16S2W4::kBlockCols; }
extern "C" int blockrows_c128() { return Q3MmaC128VerifyW64N16::kBlockRows; }
extern "C" int blockcols_c128() { return Q3MmaC128VerifyW64N16::kBlockCols; }

}
