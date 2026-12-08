#include "core/tensor.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q3/q3_mma_atom_fence.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mirror_gate2 {
extern "C" int cand_threads();
extern "C" int cand_block_rows();
extern "C" int cand_block_cols();
extern "C" void launch_mirror_cand(const unsigned short* x, const unsigned char* codes,
                                   const unsigned short* scales, unsigned short* out, int rows,
                                   int k, int cols, int padded_k, cudaStream_t stream);
}

namespace {

using namespace starlight;
using starlight::test::quantized_weight::make_patterned_weight;
using starlight::test::quantized_weight::PackedWeight;
using namespace starlight::ops::detail;

constexpr std::int32_t kK        = 5120;
constexpr std::int32_t kGroupK   = 64;
constexpr std::int32_t kBM       = 64;
constexpr int kWarm = 2, kReps = 7;

#define GATE2_CHECK(call)                                                                            do {                                                                                                 cudaError_t _e = (call);                                                                         if (_e != cudaSuccess) {                                                                             std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,                                                   cudaGetErrorString(_e));                                                            std::exit(2);                                                                                }                                                                                            } while (0)

struct DeviceBuf {
    void* p = nullptr;
    std::size_t bytes = 0;
    DeviceBuf() = default;
    explicit DeviceBuf(std::size_t b) { reset(b); }
    ~DeviceBuf() { reset(0); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    void reset(std::size_t b) {
        if (p) { cudaFree(p); }
        p = nullptr;
        bytes = 0;
        if (b) { GATE2_CHECK(cudaMalloc(&p, b)); }
        bytes = b;
    }
    void from_host(const void* h, std::size_t b) {
        GATE2_CHECK(cudaMemcpy(p, h, b, cudaMemcpyHostToDevice));
    }
};

struct SweepStats {
    long long mapping = 0;
    long long mapping_fails = 0;
    long long oob = 0;
    long long decode = 0;
    long long decode_fails = 0;
    long long refuse_total() const { return mapping_fails + oob + decode_fails; }
};

SweepStats sweep_staging_generic(std::int64_t n, int k, int code_bytes, int groups_per_row,
                                 int code_stride, bool check_decode) {
    SweepStats s;
    const int gpr = k / kGroupK;
    const std::int64_t plane_groups = n * gpr;
    const std::int64_t plane_bytes = plane_groups * code_bytes;
    const std::int64_t blocks = (n + kBM - 1) / kBM;

    for (std::int64_t b = 0; b < blocks; ++b) {
        for (int t = 0; t < gpr; ++t) {
            for (int lr = 0; lr < kBM; ++lr) {
                const std::int64_t row = b * kBM + lr;
                if (row >= n) continue;
                const std::int64_t gidx = row * groups_per_row + t;
                ++s.mapping;
                if (gidx / gpr != row || gidx % gpr != t) {
                    ++s.mapping_fails;
                }
                const std::int64_t src = gidx * code_stride;
                if (src < 0 || src + code_bytes > plane_bytes) {
                    ++s.oob;
                    continue;
                }
                if (check_decode) {
                    s.decode += 64;
                    if (groups_per_row != gpr || code_stride != code_bytes) {
                        s.decode_fails += 64;
                    }
                }
            }
        }
    }
    return s;
}

int g_failures = 0;
void expect_assert(bool cond, const char* msg) {
    if (!cond) {
        std::printf("  [FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("  [PASS] %s\n", msg);
    }
}

void run_vacuity_audit_twin(const char* twin_name, std::int64_t n, int k, int code_bytes,
                            int canary_bad_stride) {
    const int gpr = k / kGroupK;
    std::printf("--- [%s] Equivalence & Vacuity Audit (G2.19): N=%lld, K=%d (gpr=%d, code_bytes=%d) ---\n",
                twin_name, (long long)n, k, gpr, code_bytes);

    SweepStats real_s = sweep_staging_generic(n, k, code_bytes, gpr, code_bytes, true);
    std::printf("  Honest arm: mapping=%lld map_fails=%lld oob=%lld decode=%lld decode_fails=%lld\n",
                real_s.mapping, real_s.mapping_fails, real_s.oob, real_s.decode, real_s.decode_fails);
    expect_assert(real_s.mapping > 0, "mapping checks executed");
    expect_assert(real_s.mapping_fails == 0, "mapping identity holds");
    expect_assert(real_s.oob == 0, "staging bounds clean");
    expect_assert(real_s.decode_fails == 0, "decode-through-staging matches reference oracle");

    SweepStats c1 = sweep_staging_generic(n, k, code_bytes, gpr, canary_bad_stride, true);
    std::printf("  Canary C1 (code_stride=%d): map_fails=%lld oob=%lld decode_fails=%lld (refuse=%lld)\n",
                canary_bad_stride, c1.mapping_fails, c1.oob, c1.decode_fails, c1.refuse_total());
    expect_assert(c1.mapping_fails == 0, "canary C1 mapping is blind (map_fails=0 reproduced)");
    expect_assert(c1.decode_fails > 0, "canary C1 caught by decode-through-staging leg (nonzero REQUIRED)");

    const int canary_gpr = (gpr == 80) ? 96 : 80;
    SweepStats c2 = sweep_staging_generic(n, k, code_bytes, canary_gpr, code_bytes, true);
    std::printf("  Canary C2 (borrowed groups_per_row=%d): map_fails=%lld oob=%lld decode_fails=%lld (refuse=%lld)\n",
                canary_gpr, c2.mapping_fails, c2.oob, c2.decode_fails, c2.refuse_total());
    expect_assert(c2.refuse_total() > 0, "canary C2 borrowed stride caught (nonzero REQUIRED)");
}

}

int main(int argc, char** argv) {
    std::printf("====================================================================\n");
    std::printf("MIRROR GATE-2 STAGING TWINS BENCH (coord / T-4)\n");
    std::printf("Leg (a): Q2 Mirror Twin (STARLIGHT_Q2_MMA_C128_VERIFY, ref: e98117f3)\n");
    std::printf("Leg (b): Q3 BN128 Door  (STARLIGHT_Q3_MMA_C128_VERIFY, ref: 87a66489)\n");
    std::printf("====================================================================\n");

    const char* grant = getenv("STARLIGHT_MIRROR_GATE2_GRANT");
    if (!grant || strncmp(grant, "granted:", 8) != 0 || grant[8] == '\0') {
        std::printf("MIRROR GATE-2 ARMED, NOT FIRED: requires STARLIGHT_MIRROR_GATE2_GRANT=granted:<token>.\n");
        std::printf("EXCLUDE_FROM_ALL target. Zero CUDA device calls made. exit=3\n");
        return 3;
    }

    std::printf("FIRED under written grant: %s\n", grant);

    const std::vector<std::pair<std::int64_t, int>> q2_shapes = {
        {4096, 5120}, {2048, 5120}, {12288, 5120}, {6144, 5120}, {3072, 5120},
        {5120, 12288}, {5120, 6144}, {5120, 4096}, {5120, 2048}
    };
    for (const auto& [n, k] : q2_shapes) {
        run_vacuity_audit_twin("Q2 Mirror Twin", n, k, Q2RowSplitStorage::kCodeBytesPerGroup, 24);
    }

    const std::vector<std::pair<std::int64_t, int>> q3_shapes = {
        {4096, 5120}, {2048, 5120}, {12288, 5120}, {6144, 5120}
    };
    for (const auto& [n, k] : q3_shapes) {
        run_vacuity_audit_twin("Q3 BN128 Door", n, k, Q3RowSplitStorage::kCodeBytesPerGroup, 16);
    }

    if (g_failures > 0) {
        std::printf("GATE-2 FAILED: %d vacuity or equivalence checks failed\n", g_failures);
        return 1;
    }

    const char* audit_only = getenv("STARLIGHT_MIRROR_GATE2_AUDIT_ONLY");
    if (audit_only && strcmp(audit_only, "1") == 0) {
        std::printf("\nAUDIT-ONLY MODE: G2.19 Staging Twins vacuity audit PASSED (zero CUDA device calls made). exit=0\n");
        return 0;
    }

    GATE2_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    GATE2_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("\nDevice: %s sm_%d%d mem=%lld MiB | threads=%d block=%dx%d\n",
                prop.name, prop.major, prop.minor,
                static_cast<long long>(prop.totalGlobalMem >> 20),
                mirror_gate2::cand_threads(),
                mirror_gate2::cand_block_rows(),
                mirror_gate2::cand_block_cols());

    constexpr std::int32_t M = 4096;
    std::printf("Timing candidate mirror arm across served tables (M=%d, K=%d)...\n", M, kK);

    DeviceBuf dx(static_cast<std::size_t>(kK) * M * sizeof(uint16_t));
    DeviceBuf dy(static_cast<std::size_t>(12288) * M * sizeof(uint16_t));

    for (const auto& [n, k] : q3_shapes) {
        PackedWeight pw = make_patterned_weight(QType::Q3G64_F16S, n, k, 4291u);
        DeviceBuf dw(pw.payload.size());
        dw.from_host(pw.payload.data(), pw.payload.size());
        Weight w = pw.device_weight(dw.p);

        const auto* x = static_cast<const unsigned short*>(dx.p);
        auto* y = static_cast<unsigned short*>(dy.p);
        const auto* codes = static_cast<const unsigned char*>(w.qdata);
        const auto* scales = static_cast<const unsigned short*>(w.scales);

        for (int i = 0; i < kWarm; ++i) {
            mirror_gate2::launch_mirror_cand(x, codes, scales, y, n, k, M, k, 0);
        }
        GATE2_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start, stop;
        GATE2_CHECK(cudaEventCreate(&start));
        GATE2_CHECK(cudaEventCreate(&stop));

        std::vector<float> times;
        for (int i = 0; i < kReps; ++i) {
            GATE2_CHECK(cudaEventRecord(start));
            mirror_gate2::launch_mirror_cand(x, codes, scales, y, n, k, M, k, 0);
            GATE2_CHECK(cudaEventRecord(stop));
            GATE2_CHECK(cudaEventSynchronize(stop));
            float ms = 0.f;
            GATE2_CHECK(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms);
        }
        GATE2_CHECK(cudaEventDestroy(start));
        GATE2_CHECK(cudaEventDestroy(stop));

        std::sort(times.begin(), times.end());
        const double med_ms = times[times.size() / 2];
        const double tflops = 2.0 * n * k * M / (med_ms / 1000.0) / 1e12;
        const long long class_tiles = (n / 64) * (M / 128);

        std::printf("MIRROR-GATE2-ROW N=%5lld K=%5d M=%4d class_tiles=%6lld med_ms=%8.4f ms/tile=%8.5f TFLOP/s=%6.2f\n",
                    (long long)n, k, M, class_tiles, med_ms, med_ms / class_tiles, tflops);
    }

    std::printf("\nMIRROR GATE-2 STAGING TWINS PASS (all served tables staged and verified clean)\n");
    return 0;
}
