#include "backend/hip/ops/q4g64_gemv.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <unistd.h>
#include <sys/wait.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int kGroup = 64;
std::uint64_t fnv1a(const void* data, std::size_t n, std::uint64_t h = 1469598103934665603ull) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
}

int run_child() {
    hipStream_t stream;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));
    std::uint64_t fp = 1469598103934665603ull;
    const char* arm = "default";
    if (const char* r = std::getenv("STARLIGHT_HIP_Q4_RING")) arm = r;
    bool ok = true;

    struct Shape { int n; int k; };
    for (Shape sh : {Shape{5120, 5120}, Shape{16384, 5120}, Shape{768, 5120}, Shape{2048, 768}}) {
        const std::int64_t groups = sh.k / kGroup;
        const std::int64_t cb = (std::int64_t)sh.n * groups * (kGroup / 2);
        const std::int64_t sb = (std::int64_t)sh.n * groups * 2;
        std::vector<std::uint8_t> payload(static_cast<std::size_t>(cb + sb));
        std::mt19937 rng(20261110u + sh.n * 31 + sh.k);
        for (auto& b : payload) b = static_cast<std::uint8_t>(rng() & 0xff);
        for (std::int64_t i = 0; i < sb / 2; ++i) {
            const float s = 0.001f * (1.0f + static_cast<float>(rng() % 200));
            _Float16 h = static_cast<_Float16>(s);
            std::uint16_t bits;
            std::memcpy(&bits, &h, 2);
            std::memcpy(&payload[cb + i * 2], &bits, 2);
        }
        std::uint8_t* d_p = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_p, payload.size()));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_p, payload.data(), payload.size(), hipMemcpyHostToDevice));

        for (int t = 1; t <= 16; ++t) {
            std::vector<std::uint16_t> hx((std::size_t)t * sh.k);
            std::mt19937 xrng(7717u + t);
            for (auto& v : hx) v = static_cast<std::uint16_t>(xrng() & 0xffff);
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
            STARLIGHT_GPU_CHECK(hipFree(d_x));
            STARLIGHT_GPU_CHECK(hipFree(d_o));
        }
        STARLIGHT_GPU_CHECK(hipFree(d_p));
    }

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
        float ref = 0.f;
        for (int i = 0; i < 128; ++i) {
            const int q = (static_cast<int>((codes[i / 2] >> (4 * (i % 2))) & 0xf) ^ 8) - 8;
            ref += q * 0.01f * 0.25f;
        }
        std::uint32_t gbits = static_cast<std::uint32_t>(got[0]) << 16;
        float gf; std::memcpy(&gf, &gbits, 4);
        const double diff = std::fabs(static_cast<double>(gf) - ref);
        if (!(diff <= 0.02 * std::fabs(ref) + 1e-3)) {
            std::printf("FAIL oracle row0 got=%f ref=%f\n", static_cast<double>(gf), ref);
            ok = false;
        }
        STARLIGHT_GPU_CHECK(hipFree(d_q)); STARLIGHT_GPU_CHECK(hipFree(d_s));
        STARLIGHT_GPU_CHECK(hipFree(d_x)); STARLIGHT_GPU_CHECK(hipFree(d_o));
    }

    STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));
    if (ok) { std::printf("PASS q4-x052-arms arm=%s fp=%016llx\n", arm,
                          static_cast<unsigned long long>(fp)); return 0; }
    return 1;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "child") == 0) return run_child();

    struct Arm { const char* tag; const char* ring; const char* xhalf; };
    const Arm arms[] = {
        {"default", nullptr, nullptr},
        {"ring2", "2", nullptr},
        {"ring4", "4", nullptr},
        {"xhalf", nullptr, "1"},
        {"r2xh", "2", "1"},
        {"r4xh", "4", "1"},
    };
    char self[512];
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) { std::printf("FAIL q4-x052-arms self-exe\n"); return 1; }
    self[n] = '\0';

    char fps[6][64] = {};
    for (int a = 0; a < 6; ++a) {
        if (arms[a].ring) setenv("STARLIGHT_HIP_Q4_RING", arms[a].ring, 1);
        else unsetenv("STARLIGHT_HIP_Q4_RING");
        if (arms[a].xhalf) setenv("STARLIGHT_HIP_Q4_XHALF", arms[a].xhalf, 1);
        else unsetenv("STARLIGHT_HIP_Q4_XHALF");

        int pipefd[2];
        if (pipe(pipefd) != 0) { std::printf("FAIL q4-x052-arms pipe\n"); return 1; }
        const pid_t pid = fork();
        if (pid == 0) {
            dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[0]); close(pipefd[1]);
            execl(self, self, "child", nullptr);
            _exit(127);
        }
        close(pipefd[1]);
        std::string out;
        char buf[256];
        ssize_t r;
        while ((r = read(pipefd[0], buf, sizeof(buf))) > 0) out.append(buf, r);
        close(pipefd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0 ||
            out.find("PASS q4-x052-arms arm=") == std::string::npos) {
            std::printf("FAIL q4-x052-arms arm=%s child rc=%d out=%s\n",
                        arms[a].tag, WEXITSTATUS(st), out.c_str());
            return 1;
        }
        const std::size_t p = out.find("fp=");
        if (p == std::string::npos) { std::printf("FAIL q4-x052-arms no-fp\n"); return 1; }
        std::snprintf(fps[a], sizeof(fps[a]), "%s", out.c_str() + p + 3);
        fps[a][16] = 0;
    }
    for (int a = 1; a < 6; ++a) {
        if (std::strcmp(fps[a], fps[0]) != 0) {
            std::printf("FAIL q4-x052-arms arm=%s fp=%s != default fp=%s\n",
                        arms[a].tag, fps[a], fps[0]);
            return 1;
        }
    }
    std::printf("PASS q4-x052-arms all-arms-bit-exact fp=%s\n", fps[0]);
    return 0;
}
