#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace starlight::ops::detail {
struct Q3Fp8ActScratch {
    std::uint8_t* a = nullptr;
    float* scales   = nullptr;
    std::size_t cap_a = 0;
    std::size_t cap_s = 0;
};
Q3Fp8ActScratch& q3_fp8_act_scratch();
void q3_fp8_ensure_act_scratch(std::size_t need_a, std::size_t need_s);
}

namespace {

int failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("[scratch-retire] FAIL: " __VA_ARGS__);                \
            std::printf("\n");                                                 \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

bool check_bytes(const std::vector<unsigned char>& got, unsigned char want,
                 const char* what) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want) {
            std::printf("[scratch-retire] FAIL: %s byte %zu = 0x%02x, want 0x%02x\n",
                        what, i, got[i], want);
            ++failures;
            return false;
        }
    }
    return true;
}

template <class Ensure, class Pool>
void check_pool(const char* name, Ensure ensure, Pool pool) {
    const std::size_t small_a = 1u << 20;
    const std::size_t small_s = 1024;
    ensure(small_a, small_s);
    auto& s0 = pool();
    CHECK(s0.a != nullptr && s0.scales != nullptr, "%s: small ensure", name);
    if (s0.a == nullptr || s0.scales == nullptr) { return; }
    void* old_a     = s0.a;
    void* old_sc    = s0.scales;
    STARLIGHT_GPU_CHECK(hipMemset(old_a, 0xAB, small_a));
    STARLIGHT_GPU_CHECK(hipMemset(old_sc, 0xAB, small_s));

    const std::size_t big_a = 1u << 22;
    const std::size_t big_s = 4096;
    ensure(big_a, big_s);
    auto& s1 = pool();
    CHECK(s1.a != nullptr && s1.scales != nullptr, "%s: big ensure", name);
    if (s1.a == nullptr || s1.scales == nullptr) { return; }

    STARLIGHT_GPU_CHECK(hipMemset(s1.a, 0xCD, big_a));
    STARLIGHT_GPU_CHECK(hipMemset(s1.scales, 0xCD, big_s));
    STARLIGHT_GPU_CHECK(hipDeviceSynchronize());

    std::vector<unsigned char> back(small_a);
    hipError_t err = hipMemcpy(back.data(), old_a, small_a, hipMemcpyDeviceToHost);
    CHECK(err == hipSuccess, "%s: old act buffer unreadable after grow (err %d)", name,
          static_cast<int>(err));
    if (err == hipSuccess) { check_bytes(back, 0xAB, "old act canary"); }

    std::vector<unsigned char> backs(small_s);
    err = hipMemcpy(backs.data(), old_sc, small_s, hipMemcpyDeviceToHost);
    CHECK(err == hipSuccess, "%s: old scales buffer unreadable after grow (err %d)", name,
          static_cast<int>(err));
    if (err == hipSuccess) { check_bytes(backs, 0xAB, "old scales canary"); }

    std::printf("[scratch-retire] %s: old=%p new=%p %s\n", name, old_a, s1.a,
                failures == 0 ? "OK" : "FAILED");
}

}

int main() {
    using starlight::ops::detail::mxfp4_fp8_act_scratch;
    using starlight::ops::detail::mxfp4_fp8_ensure_act_scratch;
    check_pool("mxfp4_fp8_act", mxfp4_fp8_ensure_act_scratch, mxfp4_fp8_act_scratch);
    check_pool("q3_fp8_act", starlight::ops::detail::q3_fp8_ensure_act_scratch,
               starlight::ops::detail::q3_fp8_act_scratch);
    if (failures == 0) {
        std::printf("[scratch-retire] ALL PASS\n");
        return 0;
    }
    std::printf("[scratch-retire] %d FAILURES\n", failures);
    return 1;
}
