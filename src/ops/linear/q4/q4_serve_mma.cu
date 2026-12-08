#include "ops/linear/q4/q4_launch.h"

#include "core/device.h"
#include "ops/linear/q4/q4_serve_mma.cuh"

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {

namespace {

constexpr int kServeK = 5120;

template <class Sched, int ActiveCols>
void launch_exact(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if ((out.ne[0] % Sched::kRowsPerCta) != 0) {
        throw std::invalid_argument("q4 serve mma: n is not a multiple of the variant's rows per CTA");
    }
    const int blocks = out.ne[0] / Sched::kRowsPerCta;
    const Q4SmallTMmaRuntimeRowsEpilogue epilogue{static_cast<__nv_bfloat16*>(out.data),
                                                  static_cast<std::int64_t>(out.ne[0])};
    q4_serve_mma_kernel<Sched, kServeK, ActiveCols><<<blocks, Sched::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <class Sched>
void launch_by_cols(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 2: launch_exact<Sched, 2>(x, w, out, stream); break;
    case 3: launch_exact<Sched, 3>(x, w, out, stream); break;
    case 4: launch_exact<Sched, 4>(x, w, out, stream); break;
    case 5: launch_exact<Sched, 5>(x, w, out, stream); break;
    case 6: launch_exact<Sched, 6>(x, w, out, stream); break;
    case 7: launch_exact<Sched, 7>(x, w, out, stream); break;
    case 8: launch_exact<Sched, 8>(x, w, out, stream); break;
    case 9: launch_exact<Sched, 9>(x, w, out, stream); break;
    case 10: launch_exact<Sched, 10>(x, w, out, stream); break;
    case 11: launch_exact<Sched, 11>(x, w, out, stream); break;
    case 12: launch_exact<Sched, 12>(x, w, out, stream); break;
    case 13: launch_exact<Sched, 13>(x, w, out, stream); break;
    case 14: launch_exact<Sched, 14>(x, w, out, stream); break;
    case 15: launch_exact<Sched, 15>(x, w, out, stream); break;
    case 16: launch_exact<Sched, 16>(x, w, out, stream); break;
    default: throw std::invalid_argument("q4 serve mma: T outside the [2,16] band");
    }
}

using R16S1 = Q4ServeSchedule<16, 1, 4>;
using R16S2 = Q4ServeSchedule<16, 2, 3>;
using R32S1 = Q4ServeSchedule<32, 1, 3>;
using R32S2 = Q4ServeSchedule<32, 2, 2>;

template <int K, int ActiveCols>
void launch_wide_exact(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    using Sched = R16S1;
    if ((out.ne[0] % Sched::kRowsPerCta) != 0) {
        throw std::invalid_argument("q4 serve mma wide: n is not a multiple of 16 rows per CTA");
    }
    const int blocks = out.ne[0] / Sched::kRowsPerCta;
    const Q4SmallTMmaRuntimeRowsEpilogue epilogue{static_cast<__nv_bfloat16*>(out.data),
                                                  static_cast<std::int64_t>(out.ne[0])};
    q4_serve_mma_kernel<Sched, K, ActiveCols><<<blocks, Sched::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_wide_for_k(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 17: launch_wide_exact<K, 17>(x, w, out, stream); break;
    case 18: launch_wide_exact<K, 18>(x, w, out, stream); break;
    case 19: launch_wide_exact<K, 19>(x, w, out, stream); break;
    case 20: launch_wide_exact<K, 20>(x, w, out, stream); break;
    case 21: launch_wide_exact<K, 21>(x, w, out, stream); break;
    case 22: launch_wide_exact<K, 22>(x, w, out, stream); break;
    case 23: launch_wide_exact<K, 23>(x, w, out, stream); break;
    case 24: launch_wide_exact<K, 24>(x, w, out, stream); break;
    default: throw std::invalid_argument("q4 serve mma wide: T outside the [17,24] drafter band");
    }
}

}

void launch_q4_serve_mma_wide(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    switch (x.ne[0]) {
    case 4096: launch_wide_for_k<4096>(x, w, out, stream); break;
    case 5120: launch_wide_for_k<5120>(x, w, out, stream); break;
    case 17408: launch_wide_for_k<17408>(x, w, out, stream); break;
    case 25600: launch_wide_for_k<25600>(x, w, out, stream); break;
    default: throw std::invalid_argument("q4 serve mma wide: k outside the drafter catalog {4096, 5120, 17408, 25600}");
    }
}

void launch_q4_serve_mma_variant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                 int rows_per_cta, int stages) {
    if (rows_per_cta == 16 && stages == 1) {
        launch_by_cols<R16S1>(x, w, out, stream);
    } else if (rows_per_cta == 16 && stages == 2) {
        launch_by_cols<R16S2>(x, w, out, stream);
    } else if (rows_per_cta == 32 && stages == 1) {
        launch_by_cols<R32S1>(x, w, out, stream);
    } else if (rows_per_cta == 32 && stages == 2) {
        launch_by_cols<R32S2>(x, w, out, stream);
    } else {
        throw std::invalid_argument("q4 serve mma variant: unsupported (rows_per_cta, stages)");
    }
}

Q4ServeMmaVariant q4_serve_mma_variant(int n, int t) noexcept {
    (void)t;
    return (n % 32) == 0 ? Q4ServeMmaVariant{32, 2} : Q4ServeMmaVariant{16, 1};
}

void launch_q4_serve_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const Q4ServeMmaVariant v = q4_serve_mma_variant(out.ne[0], x.ne[1]);
    launch_q4_serve_mma_variant(x, w, out, stream, v.rows, v.stages);
}

}
