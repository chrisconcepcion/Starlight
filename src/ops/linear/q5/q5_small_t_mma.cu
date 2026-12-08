#include "ops/linear/q5/q5_launch.h"

#include "core/device.h"
#include "ops/linear/q5/q5_small_t_mma.cuh"

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

template <class Sched, int ActiveCols>
void launch_exact(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int blocks = out.ne[0] / Sched::kRowsPerCta;
    const Q5SmallTMmaEpilogue epilogue{static_cast<__nv_bfloat16*>(out.data),
                                       static_cast<std::int64_t>(out.ne[0])};
    q5_small_t_mma_kernel<Sched, ActiveCols><<<blocks, Sched::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.qhigh), static_cast<const std::uint8_t*>(w.scales),
        epilogue, x.ne[0]);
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
    default: throw std::invalid_argument("q5 small-t serve: T outside the [2,16] band");
    }
}

using R16S1 = Q5SmallTSchedule<16, 1, 4>;
using R16S2 = Q5SmallTSchedule<16, 2, 3>;
using R32S1 = Q5SmallTSchedule<32, 1, 3>;
using R32S2 = Q5SmallTSchedule<32, 2, 2>;

}

void launch_q5_small_t_variant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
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
        throw std::invalid_argument("q5 small-t variant: unsupported (rows_per_cta, stages)");
    }
}

namespace {

int device_sm_count() noexcept {
    static const int sms = [] {
        int v = 36;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
            cudaGetLastError();
            v = 36;
        }
        return v > 0 ? v : 36;
    }();
    return sms;
}

}

Q5SmallTVariant q5_small_t_serve_variant(int n) noexcept {
    struct Cand {
        int rows, stages, resident;
    };
    static constexpr Cand kCands[] = {{16, 2, 3}, {16, 1, 4}, {32, 1, 3}, {32, 2, 2}};
    const int sms = device_sm_count();
    Q5SmallTVariant best{16, 2};
    long long best_cost = -1;
    for (const Cand& c : kCands) {
        if ((n % c.rows) != 0) { continue; }
        const long long ctas = n / c.rows;
        const long long cap = static_cast<long long>(sms) * c.resident;
        const long long waves = (ctas + cap - 1) / cap;
        const long long cost = waves * c.rows;
        if (best_cost < 0 || cost < best_cost) {
            best_cost = cost;
            best = {c.rows, c.stages};
        }
    }
    return best;
}

void launch_q5_small_t_serve(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const Q5SmallTVariant v = q5_small_t_serve_variant(out.ne[0]);
    launch_q5_small_t_variant(x, w, out, stream, v.rows, v.stages);
}

}
