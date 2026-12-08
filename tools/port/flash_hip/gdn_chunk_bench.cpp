#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" int r4d_gdn_kkt_solve_k128_c64_bf16(const void* k, const void* beta, const void* g, void* A, const void* cu, int N, int T, int H, int Hg, int K, int bt, void* stream);
extern "C" int r4d_gdn_chunk_scan_k128_v128_c64_bf16(const void* q, const void* k, const void* v, const void* A, const void* g, const void* beta, const void* h0, void* o, void* ht, const void* cu,
                                                     int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream);

#define CK(x)                                                                                  \
    do {                                                                                       \
        const hipError_t e_ = (x);                                                             \
        if (e_ != hipSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1024, iters = argc > 2 ? std::atoi(argv[2]) : 20;
    const int H = 48, Hg = 16, K = 128, V = 128, BT = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> q(std::size_t(T) * Hg * K), k(q.size()), v(std::size_t(T) * H * V);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hg; ++h) {
            float a[K], b[K], na = 0, nb = 0;
            for (int i = 0; i < K; ++i) a[i] = nd(rng), b[i] = nd(rng), na += a[i] * a[i], nb += b[i] * b[i];
            for (int i = 0; i < K; ++i) {
                q[(std::size_t(t) * Hg + h) * K + i] = bf16(a[i] / std::sqrt(na));
                k[(std::size_t(t) * Hg + h) * K + i] = bf16(b[i] / std::sqrt(nb));
            }
        }
    for (auto& x : v) x = bf16(nd(rng));
    std::vector<float> beta(std::size_t(T) * H), g(std::size_t(T) * H);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            beta[std::size_t(t) * H + h] = 1.f / (1.f + std::exp(-nd(rng)));
            const float step = -0.02f * (1.f + (h % 5));
            g[std::size_t(t) * H + h] = ((t % BT) ? g[std::size_t(t - 1) * H + h] : 0.f) + step;
        }
    std::vector<float> st(std::size_t(H) * V * K);
    for (auto& x : st) x = 0.05f * nd(rng);
    const int cuh[2] = {0, T};

    void *dq, *dk, *dv, *dA, *dg, *db, *dh, *do_, *dcu;
    CK(hipMalloc(&dq, q.size() * 2));
    CK(hipMalloc(&dk, k.size() * 2));
    CK(hipMalloc(&dv, v.size() * 2));
    CK(hipMalloc(&dA, std::size_t(T) * H * BT * 2));
    CK(hipMalloc(&dg, g.size() * 4));
    CK(hipMalloc(&db, beta.size() * 4));
    CK(hipMalloc(&dh, st.size() * 4));
    CK(hipMalloc(&do_, std::size_t(T) * H * V * 2));
    CK(hipMalloc(&dcu, sizeof cuh));
    CK(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dg, g.data(), g.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, beta.data(), beta.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dh, st.data(), st.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dcu, cuh, sizeof cuh, hipMemcpyHostToDevice));
    hipEvent_t e0, e1, e2;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    CK(hipEventCreate(&e2));
    double tk = 0, ts = 0;
    for (int it = -3; it < iters; ++it) {
        CK(hipEventRecord(e0, nullptr));
        int rc = r4d_gdn_kkt_solve_k128_c64_bf16(dk, db, dg, dA, dcu, 1, T, H, Hg, K, BT, nullptr);
        if (rc) { std::fprintf(stderr, "kkt_solve rc=%d\n", rc); return 1; }
        CK(hipEventRecord(e1, nullptr));
        rc = r4d_gdn_chunk_scan_k128_v128_c64_bf16(dq, dk, dv, dA, dg, db, dh, do_, dh, dcu, 1, H, Hg, K, V, BT, 0.08838834764831845f, 0, nullptr);
        if (rc) { std::fprintf(stderr, "chunk_scan rc=%d\n", rc); return 1; }
        CK(hipEventRecord(e2, nullptr));
        CK(hipEventSynchronize(e2));
        float a, b;
        CK(hipEventElapsedTime(&a, e0, e1));
        CK(hipEventElapsedTime(&b, e1, e2));
        if (it >= 0) tk += a, ts += b;
    }
    std::printf("T=%d H=%d Hg=%d: kkt_solve %.1f us  chunk_scan %.1f us  total %.1f us per call (gdn_step_k: ~1,196 us per 1,024 rows)\n", T, H, Hg, 1e3 * tk / iters, 1e3 * ts / iters,
                1e3 * (tk + ts) / iters);
    return 0;
}
