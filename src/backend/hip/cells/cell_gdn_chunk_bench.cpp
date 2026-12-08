#include "backend/hip/gated_delta_net_recurrent.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace cell;

namespace starlight::ops::detail::gated_delta_net {
namespace k17bench {

struct Set {
    std::uint16_t *q, *k, *v, *out, *out2, *ut, *vt, *vtr;
    float *g, *beta, *state, *state0;
    void* ws;
    ChunkedLayout layout;
};

float gauss(Rng& r) {
    float s = 0.0f;
    for (int i = 0; i < 12; ++i) { s += r.uni(); }
    return s - 6.0f;
}

void fill_unit_rows(std::vector<std::uint16_t>& dst, int rows, Rng& r) {
    dst.resize(static_cast<std::size_t>(rows) * D);
    std::vector<float> row(D);
    for (int i = 0; i < rows; ++i) {
        float n2 = 0.0f;
        for (int d = 0; d < D; ++d) { row[d] = gauss(r); n2 += row[d] * row[d]; }
        const float inv = 1.0f / std::sqrt(n2 + 1.0e-6f);
        for (int d = 0; d < D; ++d) { dst[static_cast<std::size_t>(i) * D + d] = f32_to_bf16(row[d] * inv); }
    }
}

__global__ void transpose_u_kernel(const std::uint16_t* __restrict__ U, std::uint16_t* __restrict__ UT, int chunks) {
    const int chunk = static_cast<int>(blockIdx.x), hv = static_cast<int>(blockIdx.y);
    for (int idx = static_cast<int>(threadIdx.x); idx < CHUNK * D; idx += 256) {
        const int t = idx / D, od = idx % D;
        UT[((static_cast<std::int64_t>(chunk) * V_HEADS + hv) * D + od) * CHUNK + t] =
            U[(static_cast<std::int64_t>(chunk * CHUNK + t) * V_HEADS + hv) * D + od];
    }
    (void)chunks;
}

Set make_set(int T, std::uint64_t seed) {
    Rng r(seed * 9973ull + 17);
    std::vector<std::uint16_t> q, k, v;
    fill_unit_rows(q, T * QK_HEADS, r);
    fill_unit_rows(k, T * QK_HEADS, r);
    v.resize(static_cast<std::size_t>(T) * V_HEADS * D);
    for (auto& x : v) { x = f32_to_bf16(gauss(r) * 0.7f); }
    std::vector<float> g(static_cast<std::size_t>(T) * V_HEADS), beta(g.size()), state(static_cast<std::size_t>(V_HEADS) * D * D);
    for (std::size_t i = 0; i < g.size(); ++i) { g[i] = -(0.001f + 0.3f * r.uni()); beta[i] = 0.05f + 0.9f * r.uni(); }
    for (auto& x : state) { x = gauss(r) * 0.3f; }
    Set s{};
    s.q = dev_upload(q); s.k = dev_upload(k); s.v = dev_upload(v); s.g = dev_upload(g); s.beta = dev_upload(beta);
    s.state0 = dev_upload(state);
    CELL_HIP(hipMalloc(&s.state, state.size() * 4));
    CELL_HIP(hipMalloc(&s.out, static_cast<std::size_t>(T) * V_HEADS * D * 2));
    CELL_HIP(hipMalloc(&s.ut, static_cast<std::size_t>(T) * V_HEADS * D * 2));
    CELL_HIP(hipMalloc(&s.vt, static_cast<std::size_t>(T) * V_HEADS * D * 2));
    CELL_HIP(hipMalloc(&s.vtr, static_cast<std::size_t>(T) * V_HEADS * D * 2));
    CELL_HIP(hipMalloc(&s.out2, static_cast<std::size_t>(T) * V_HEADS * D * 2));
    s.layout = chunked_layout(V_HEADS, T);
    CELL_HIP(hipMalloc(&s.ws, s.layout.bytes));
    CELL_HIP(hipMemset(s.ws, 0, s.layout.bytes));
    return s;
}

template <typename F>
float time_median_us(F&& launch, const std::vector<Set>& sets, int iters, int T) {
    hipEvent_t a, b;
    CELL_HIP(hipEventCreate(&a));
    CELL_HIP(hipEventCreate(&b));
    std::vector<float> us;
    const std::size_t state_bytes = static_cast<std::size_t>(V_HEADS) * D * D * 4;
    for (int it = -3; it < iters; ++it) {
        const Set& s = sets[static_cast<std::size_t>((it + 3) % static_cast<int>(sets.size()))];
        CELL_HIP(hipMemcpyAsync(s.state, s.state0, state_bytes, hipMemcpyDeviceToDevice, nullptr));
        CELL_HIP(hipEventRecord(a, nullptr));
        launch(s, T);
        CELL_HIP(hipEventRecord(b, nullptr));
        CELL_HIP(hipEventSynchronize(b));
        float ms = 0.0f;
        CELL_HIP(hipEventElapsedTime(&ms, a, b));
        if (it >= 0) { us.push_back(ms * 1000.0f); }
    }
    std::sort(us.begin(), us.end());
    CELL_HIP(hipEventDestroy(a));
    CELL_HIP(hipEventDestroy(b));
    return us[us.size() / 2];
}

int bench_main() {
    const int T = 1024, chunks = T / CHUNK, iters = 24;
    std::vector<Set> sets;
    for (int i = 0; i < 8; ++i) { sets.push_back(make_set(T, 11 + static_cast<std::uint64_t>(i))); }
    const std::size_t flop_prep = 0;
    (void)flop_prep;
    for (const Set& s : sets) {
        const DeviceSpan backing{s.ws, s.layout.bytes};
        Tensor g_cumsum = s.layout.g_cumsum.bind(backing), W = s.layout.W.bind(backing), U = s.layout.U.bind(backing);
        Tensor v_new = s.layout.v_new.bind(backing), h_chunk = s.layout.h_chunk.bind(backing);
        hipLaunchKernelGGL(gdn_chunk_prepare_kernel, dim3(chunks, V_HEADS), dim3(256), 0, nullptr, s.k, s.v, s.g, s.beta,
                           static_cast<float*>(g_cumsum.data), static_cast<std::uint16_t*>(W.data), static_cast<std::uint16_t*>(U.data), chunks);
        CELL_HIP(hipMemcpy(s.state, s.state0, static_cast<std::size_t>(V_HEADS) * D * D * 4, hipMemcpyDeviceToDevice));
        hipLaunchKernelGGL(gdn_chunk_state_kernel_v2, dim3(V_HEADS), dim3(256), 0, nullptr, s.k, static_cast<const float*>(g_cumsum.data),
                           static_cast<const std::uint16_t*>(W.data), static_cast<const std::uint16_t*>(U.data), s.state,
                           static_cast<std::uint16_t*>(v_new.data), static_cast<std::uint16_t*>(h_chunk.data), chunks);
        hipLaunchKernelGGL(transpose_u_kernel, dim3(chunks, V_HEADS), dim3(256), 0, nullptr, static_cast<const std::uint16_t*>(U.data), s.ut, chunks);
        hipLaunchKernelGGL(transpose_u_kernel, dim3(chunks, V_HEADS), dim3(256), 0, nullptr, static_cast<const std::uint16_t*>(v_new.data), s.vtr, chunks);
        CELL_HIP(hipDeviceSynchronize());
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto binds = [&](const Set& s) {
        const DeviceSpan backing{s.ws, s.layout.bytes};
        struct B { float* gc; std::uint16_t *W, *U, *vn, *hc; } b;
        b.gc = static_cast<float*>(s.layout.g_cumsum.bind(backing).data);
        b.W = static_cast<std::uint16_t*>(s.layout.W.bind(backing).data);
        b.U = static_cast<std::uint16_t*>(s.layout.U.bind(backing).data);
        b.vn = static_cast<std::uint16_t*>(s.layout.v_new.bind(backing).data);
        b.hc = static_cast<std::uint16_t*>(s.layout.h_chunk.bind(backing).data);
        return b;
    };
    std::printf("K17 chunked-prefill GDN stages at the served geometry: %d tokens = %d chunks x %d value heads (us per call, median of %d)\n", T, chunks,
                V_HEADS, iters);

    const float prep_legacy = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        hipLaunchKernelGGL(gdn_chunk_prepare_kernel, dim3(chunks, V_HEADS), dim3(256), 0, nullptr, s.k, s.v, s.g, s.beta, b.gc, b.W, b.U, chunks);
    }, sets, iters, T);
    const float prep_v3 = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        launch_prepare_v3<0>(s.k, s.v, s.g, s.beta, b.gc, b.W, b.U, chunks, nullptr);
    }, sets, iters, T);
    std::printf("  prepare : legacy %9.1f   K17 v3 %9.1f   (%.2fx)\n", prep_legacy, prep_v3, prep_legacy / prep_v3);

    const float st_v1 = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        hipLaunchKernelGGL(gdn_chunk_state_kernel, dim3(V_HEADS), dim3(256), 0, nullptr, s.k, b.gc, b.W, b.U, s.state, b.vn, b.hc, chunks);
    }, sets, iters, T);
    const float st_v2 = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        hipLaunchKernelGGL(gdn_chunk_state_kernel_v2, dim3(V_HEADS), dim3(256), 0, nullptr, s.k, b.gc, b.W, b.U, s.state, b.vn, b.hc, chunks);
    }, sets, iters, T);
    const float st_v3 = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        launch_state_v3<0>(s.k, b.gc, b.W, b.U, s.state, b.vn, b.hc, chunks, nullptr);
    }, sets, iters, T);
    std::printf("  state   : v1 %9.1f   v2 (pre-K17) %9.1f   K17 v3 %9.1f   (%.2fx vs v2)\n", st_v1, st_v2, st_v3, st_v2 / st_v3);
    const float st_w = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        launch_state_wmma(s.k, b.gc, b.W, s.ut, s.state, s.vt, b.hc, chunks, nullptr);
    }, sets, iters, T);
    std::printf("  state   : K29 WMMA %9.1f   (%.2fx vs K17 v3)\n", st_w, st_v3 / st_w);
    {
        const Set& s = sets[0];
        auto b = binds(s);
        const std::size_t nstate = static_cast<std::size_t>(V_HEADS) * D * D;
        const std::size_t nv = static_cast<std::size_t>(T) * V_HEADS * D;
        const std::size_t nh = static_cast<std::size_t>(chunks) * V_HEADS * D * D;
        CELL_HIP(hipMemcpy(s.state, s.state0, nstate * 4, hipMemcpyDeviceToDevice));
        launch_state_v3<0>(s.k, b.gc, b.W, b.U, s.state, b.vn, b.hc, chunks, nullptr);
        CELL_HIP(hipDeviceSynchronize());
        const auto ref_state = dev_download(s.state, nstate);
        const auto ref_v = dev_download(b.vn, nv);
        const auto ref_h = dev_download(b.hc, nh);
        CELL_HIP(hipMemcpy(s.state, s.state0, nstate * 4, hipMemcpyDeviceToDevice));
        launch_state_wmma(s.k, b.gc, b.W, s.ut, s.state, s.vt, b.hc, chunks, nullptr);
        CELL_HIP(hipDeviceSynchronize());
        const auto new_state = dev_download(s.state, nstate);
        const auto new_vt = dev_download(s.vt, nv);
        std::vector<std::uint16_t> new_v(nv);
        for (int ch = 0; ch < chunks; ++ch) {
            for (int hv = 0; hv < V_HEADS; ++hv) {
                for (int od = 0; od < D; ++od) {
                    for (int t = 0; t < CHUNK; ++t) {
                        new_v[(static_cast<std::size_t>(ch * CHUNK + t) * V_HEADS + hv) * D + od] =
                            new_vt[((static_cast<std::size_t>(ch) * V_HEADS + hv) * D + od) * CHUNK + t];
                    }
                }
            }
        }
        const auto new_h = dev_download(b.hc, nh);
        auto bf_stats = [](const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& c, double& frac, int& max_ulp, double& max_abs) {
            std::size_t diff = 0;
            max_ulp = 0;
            max_abs = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (a[i] != c[i]) {
                    ++diff;
                    const bool same_sign = ((a[i] ^ c[i]) & 0x8000) == 0;
                    const int u = same_sign ? std::abs(static_cast<int>(a[i]) - static_cast<int>(c[i])) : 1000;
                    max_ulp = std::max(max_ulp, u);
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(bf16_to_f32(a[i])) - bf16_to_f32(c[i])));
                }
            }
            frac = static_cast<double>(diff) / static_cast<double>(a.size());
        };
        double vf, vabs, hf, habs;
        int vu, hu;
        bf_stats(ref_v, new_v, vf, vu, vabs);
        bf_stats(ref_h, new_h, hf, hu, habs);
        double smax = 0.0, num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < nstate; ++i) {
            const double d = static_cast<double>(new_state[i]) - ref_state[i];
            smax = std::max(smax, std::fabs(d));
            num += d * d;
            den += static_cast<double>(ref_state[i]) * ref_state[i];
        }
        std::printf("  K29 vs K17 v3 (%d chunks): v_new differs in %.4f%% of elements (max %d ulp), h_chunk %.4f%% (max %d ulp), final state max|d| %.3e, relative RMS %.3e\n",
                    chunks, 100.0 * vf, vu, 100.0 * hf, hu, smax, std::sqrt(num / den));
    }

    const float out_v1 = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        hipLaunchKernelGGL(gdn_chunk_output_kernel, dim3(chunks, V_HEADS), dim3(256), 0, nullptr, s.q, s.k, b.gc, b.vn, b.hc, s.out, chunks, scale);
    }, sets, iters, T);
    const float out_v2 = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        hipLaunchKernelGGL(gdn_chunk_output_kernel_v2, dim3(chunks, V_HEADS), dim3(256), D * D * sizeof(std::uint16_t), nullptr, s.q, s.k, b.gc, b.vn,
                           b.hc, s.out, chunks, scale);
    }, sets, iters, T);
    const float out_v3 = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        launch_output_v3<0>(s.q, s.k, b.gc, b.vn, b.hc, s.out, chunks, scale, nullptr);
    }, sets, iters, T);
    std::printf("  output  : v1 (pre-K17) %9.1f   v2 %9.1f   K17 v3 %9.1f   (%.2fx vs v1)\n", out_v1, out_v2, out_v3, out_v1 / out_v3);
    const float out_w = time_median_us([&](const Set& s, int) {
        auto b = binds(s);
        launch_output_wmma(s.q, s.k, b.gc, s.vtr, b.hc, s.out2, chunks, scale, nullptr);
    }, sets, iters, T);
    std::printf("  output  : K29 WMMA %9.1f   (%.2fx vs K17 v3)\n", out_w, out_v3 / out_w);
    {
        const Set& s = sets[0];
        auto b = binds(s);
        const std::size_t nv = static_cast<std::size_t>(T) * V_HEADS * D;
        launch_output_v3<0>(s.q, s.k, b.gc, b.vn, b.hc, s.out, chunks, scale, nullptr);
        launch_output_wmma(s.q, s.k, b.gc, s.vtr, b.hc, s.out2, chunks, scale, nullptr);
        CELL_HIP(hipDeviceSynchronize());
        const auto ref = dev_download(s.out, nv);
        const auto got = dev_download(s.out2, nv);
        std::size_t diff = 0;
        int max_ulp = 0;
        double max_abs = 0.0, num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < nv; ++i) {
            const double a = bf16_to_f32(ref[i]), c = bf16_to_f32(got[i]);
            num += (a - c) * (a - c);
            den += a * a;
            if (ref[i] != got[i]) {
                ++diff;
                const bool same_sign = ((ref[i] ^ got[i]) & 0x8000) == 0;
                max_ulp = std::max(max_ulp, same_sign ? std::abs(static_cast<int>(ref[i]) - static_cast<int>(got[i])) : 1000);
                max_abs = std::max(max_abs, std::fabs(a - c));
            }
        }
        std::printf("  K29 output vs K17 v3: out differs in %.4f%% of elements (max %d ulp, max |d| %.3e), relative RMS %.3e\n",
                    100.0 * static_cast<double>(diff) / static_cast<double>(nv), max_ulp, max_abs, std::sqrt(num / den));
    }

    const float pre = prep_legacy + st_v2 + out_v1, post = prep_v3 + st_v3 + out_v3;
    std::printf("  chunked total (prepare + state + output): pre-K17 %9.1f   K17 %9.1f   (%.2fx)   per 40k prefill (39 calls x 48 layers): %.2f s -> %.2f s\n", pre,
                post, pre / post, pre * 39 * 48 * 1e-6f, post * 39 * 48 * 1e-6f);
    return 0;
}

}
}

int main() { return starlight::ops::detail::gated_delta_net::k17bench::bench_main(); }
