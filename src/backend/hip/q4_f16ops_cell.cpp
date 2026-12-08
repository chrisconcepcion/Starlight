#include "backend/hip/ops/q4g64_gemv.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr int kGroup = 64;

std::uint64_t fnv1a(const void* data, std::size_t n, std::uint64_t h = 1469598103934665603ull) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::vector<std::uint8_t> make_payload(int n, int k, std::mt19937& rng) {
    const std::int64_t groups = k / kGroup;
    const std::int64_t cb = (std::int64_t)n * groups * (kGroup / 2);
    const std::int64_t sb = (std::int64_t)n * groups * 2;
    std::vector<std::uint8_t> payload(static_cast<std::size_t>(cb + sb));
    for (auto& b : payload) b = static_cast<std::uint8_t>(rng() & 0xff);
    for (std::int64_t i = 0; i < sb / 2; ++i) {
        const float s = 0.001f * (1.0f + static_cast<float>(rng() % 200));
        _Float16 h = static_cast<_Float16>(s);
        std::uint16_t bits;
        std::memcpy(&bits, &h, 2);
        std::memcpy(&payload[cb + i * 2], &bits, 2);
    }
    return payload;
}

float bf16_to_f32(std::uint16_t v) {
    const std::uint32_t b = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
}

int run_child(const char* tag) {
    hipStream_t stream;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));
    std::uint64_t fp = 1469598103934665603ull;
    std::string self_dir = ".";
    char self[512];
    if (const ssize_t m = readlink("/proc/self/exe", self, sizeof(self) - 1); m > 0) {
        self[m] = 0;
        self_dir = self;
        const auto slash = self_dir.rfind('/');
        self_dir = slash == std::string::npos ? "." : self_dir.substr(0, slash);
    }
    const std::string dump_path = self_dir + std::string("/q4f16_") + tag + ".bin";
    FILE* dump = std::fopen(dump_path.c_str(), "wb");
    if (dump == nullptr) { std::printf("FAIL q4-f16ops dump-open\n"); return 1; }

    struct Shape { int n; int k; };
    for (Shape sh : {Shape{5120, 5120}, Shape{16384, 5120}, Shape{768, 5120}, Shape{2048, 768}}) {
        std::mt19937 rng(20261110u + sh.n * 31 + sh.k);
        const auto payload = make_payload(sh.n, sh.k, rng);
        const std::int64_t cb = (std::int64_t)sh.n * (sh.k / kGroup) * (kGroup / 2);
        std::uint8_t* d_p = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_p, payload.size()));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_p, payload.data(), payload.size(), hipMemcpyHostToDevice));

        for (int t = 1; t <= 16; ++t) {
            std::vector<std::uint16_t> hx((std::size_t)t * sh.k);
            std::mt19937 xrng(7717u + t);
            for (auto& v : hx) {
                const float f = 0.005f * (1.0f + (float)(xrng() % 400));
                std::uint32_t b; std::memcpy(&b, &f, 4);
                v = static_cast<std::uint16_t>(b >> 16);
            }
            std::uint16_t* d_x = nullptr;
            std::uint16_t* d_o = nullptr;
            STARLIGHT_GPU_CHECK(hipMalloc(&d_x, hx.size() * 2));
            STARLIGHT_GPU_CHECK(hipMalloc(&d_o, (std::size_t)t * sh.n * 2));
            STARLIGHT_GPU_CHECK(hipMemcpy(d_x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
            starlight::hip_backend::ops::q4g64_gemv_batch(
                d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb), d_x, d_o,
                sh.n, sh.k, t, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            std::vector<std::uint16_t> out((std::size_t)t * sh.n);
            STARLIGHT_GPU_CHECK(hipMemcpy(out.data(), d_o, out.size() * 2, hipMemcpyDeviceToHost));
            fp = fnv1a(out.data(), out.size() * 2, fp);
            std::fwrite(out.data(), 2, out.size(), dump);
            STARLIGHT_GPU_CHECK(hipFree(d_x));
            STARLIGHT_GPU_CHECK(hipFree(d_o));
        }
        STARLIGHT_GPU_CHECK(hipFree(d_p));
    }
    std::fclose(dump);

    {
        const int n = 16, k = 128;
        std::uint8_t codes[16 * 64];
        std::uint16_t scales[16 * 2];
        std::uint16_t x[128], got[16];
        std::mt19937 rng(99u);
        for (auto& b : codes) b = static_cast<std::uint8_t>(rng());
        for (auto& s : scales) { _Float16 h = static_cast<_Float16>(0.01f); std::memcpy(&s, &h, 2); }
        const std::uint16_t xq = 0x3e80U;
        for (auto& v : x) v = xq;
        std::uint8_t* d_q = nullptr; std::uint16_t* d_s = nullptr, * d_x = nullptr, * d_o = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_q, sizeof(codes)));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_s, sizeof(scales)));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_x, sizeof(x)));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_o, sizeof(got)));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_q, codes, sizeof(codes), hipMemcpyHostToDevice));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_s, scales, sizeof(scales), hipMemcpyHostToDevice));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_x, x, sizeof(x), hipMemcpyHostToDevice));
        starlight::hip_backend::ops::q4g64_gemv_batch(
            d_q, d_s, d_x, d_o, n, k, 1, stream);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
        STARLIGHT_GPU_CHECK(hipMemcpy(got, d_o, sizeof(got), hipMemcpyDeviceToHost));
        double ref = 0;
        for (int i = 0; i < 128; ++i) {
            const std::int64_t byte = (std::int64_t)(i / 64) * 32 + (i % 64) / 2;
            const int q = (((codes[byte] >> (4 * (i % 2))) & 0xf) ^ 8) - 8;
            ref += q * 0.01 * 0.25;
        }
        const double gotf = bf16_to_f32(got[0]);
        const double bound = std::strcmp(tag, "f16") == 0
                                 ? 0.02 * std::fabs(ref) + 1e-3
                                 : 0.02 * std::fabs(ref) + 1e-3;
        if (std::fabs(gotf - ref) > bound) {
            std::printf("FAIL q4-f16ops oracle arm=%s got=%f ref=%f\n", tag, gotf, ref);
            return 1;
        }
        STARLIGHT_GPU_CHECK(hipFree(d_q)); STARLIGHT_GPU_CHECK(hipFree(d_s));
        STARLIGHT_GPU_CHECK(hipFree(d_x)); STARLIGHT_GPU_CHECK(hipFree(d_o));
    }

    STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));
    std::printf("PASS q4-f16ops arm=%s fp=%016llx\n", tag,
                static_cast<unsigned long long>(fp));
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "child") == 0) {
        const char* v = std::getenv("STARLIGHT_HIP_Q4_F16OPS");
        return run_child(v != nullptr && v[0] == '1' ? "f16" : "bf16");
    }
    char self[512];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) { std::printf("FAIL q4-f16ops self-exe\n"); return 1; }
    self[n] = '\0';
    std::string self_dir = self;
    {
        const auto slash = self_dir.rfind('/');
        self_dir = slash == std::string::npos ? "." : self_dir.substr(0, slash);
    }

    auto spawn = [&](const char* env_val) {
        if (env_val) setenv("STARLIGHT_HIP_Q4_F16OPS", env_val, 1);
        else unsetenv("STARLIGHT_HIP_Q4_F16OPS");
        const pid_t pid = fork();
        if (pid == 0) { execl(self, self, "child", nullptr); _exit(127); }
        int st = 0;
        waitpid(pid, &st, 0);
        return WIFEXITED(st) && WEXITSTATUS(st) == 0;
    };
    if (!spawn("1")) { std::printf("FAIL q4-f16ops (f16 child)\n"); return 1; }
    if (!spawn("0")) { std::printf("FAIL q4-f16ops (bf16 child)\n"); return 1; }

    {
        FILE* a = std::fopen((self_dir + "/q4f16_f16.bin").c_str(), "rb");
        FILE* b = std::fopen((self_dir + "/q4f16_bf16.bin").c_str(), "rb");
        if (a == nullptr || b == nullptr) { std::printf("FAIL q4-f16ops dump-read\n"); return 1; }
        std::uint16_t va, vb;
        std::uint64_t elems = 0, beyond = 0;
        double max_rel = 0.0, max_abs_beyond = 0.0;
        while (std::fread(&va, 2, 1, a) == 1 && std::fread(&vb, 2, 1, b) == 1) {
            ++elems;
            if (va == vb) continue;
            const double fa = bf16_to_f32(va), fb = bf16_to_f32(vb);
            if (std::isnan(fa) || std::isnan(fb)) continue;
            const double den = std::fabs(fa) > 1e-30 ? std::fabs(fa) : 1e-30;
            const double rel = std::fabs(fb - fa) / den;
            if (rel > max_rel) max_rel = rel;
            if (rel > 0.02) {
                ++beyond;
                if (std::fabs(fb - fa) > max_abs_beyond) max_abs_beyond = std::fabs(fb - fa);
            }
        }
        std::fclose(a); std::fclose(b);
        const double frac = (double)beyond / (double)elems;
        if (beyond != 0 && (frac > 0.002 || max_abs_beyond > 1.0)) {
            std::printf("FAIL q4-f16ops bounds: %llu/%llu beyond 2%% (frac %f), max_rel=%f, max_abs_beyond=%f\n",
                        static_cast<unsigned long long>(beyond),
                        static_cast<unsigned long long>(elems), frac, max_rel, max_abs_beyond);
            return 1;
        }
        std::printf("bounds: %llu elems, beyond2%%=%llu, max_rel=%f, max_abs_beyond=%f\n",
                    static_cast<unsigned long long>(elems),
                    static_cast<unsigned long long>(beyond), max_rel, max_abs_beyond);
    }
    std::printf("PASS q4-f16ops\n");
    return 0;
}
