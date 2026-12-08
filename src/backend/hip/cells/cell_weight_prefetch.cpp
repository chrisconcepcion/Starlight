#include "cell_common.h"

#include "core/tensor.h"
#include "starlight/ops/weight_prefetch.h"

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using namespace starlight;

namespace {

__global__ void consume_kernel(const std::uint32_t* __restrict__ w, std::size_t n, std::uint32_t* __restrict__ out) {
    std::uint32_t acc = 0x9e3779b9u;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        acc = (acc ^ w[i]) * 16777619u;
    }
    atomicXor(out, acc);
}

__global__ void mutant_writing_touch(std::uint8_t* p) { p[blockIdx.x] ^= 0x5a; }

Weight make_weight(void* ptr, std::size_t bytes) {
    Weight w{};
    w.payload       = ptr;
    w.qdata         = ptr;
    w.payload_bytes = bytes;
    w.n             = 1024;
    w.k             = 1024;
    return w;
}

std::uint32_t run_consumer(const void* w, std::size_t bytes, std::uint32_t* d_out, hipStream_t s) {
    CELL_HIP(hipMemsetAsync(d_out, 0, sizeof(std::uint32_t), s));
    hipLaunchKernelGGL(consume_kernel, dim3(64), dim3(256), 0, s, static_cast<const std::uint32_t*>(w),
                       bytes / 4, d_out);
    std::uint32_t h = 0;
    CELL_HIP(hipMemcpyAsync(&h, d_out, sizeof(h), hipMemcpyDeviceToHost, s));
    CELL_HIP(hipStreamSynchronize(s));
    return h;
}

int run_off() {
    std::puts("K9 weight_prefetch cell (gate OFF child)");
    constexpr std::size_t kBytes = 8u << 20;
    void* d = nullptr;
    CELL_HIP(hipMalloc(&d, kBytes));
    hipStream_t s;
    CELL_HIP(hipStreamCreate(&s));
    const Weight w = make_weight(d, kBytes);
    cell::check(!ops::weight_prefetch(w, 4, s), "gate unset: valid decode-band weight is NOT prefetched (default OFF)");
    cell::check(!ops::weight_prefetch(w, 1, s), "gate unset: T=1 is NOT prefetched");
    cell::check(!ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GdnOut), "gate unset: GdnOut site is NOT prefetched");
    cell::check(!ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GqaOut), "gate unset: GqaOut site is NOT prefetched");
    cell::check(!ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GqaMlp), "gate unset: GqaMlp site is NOT prefetched");
    CELL_HIP(hipStreamSynchronize(s));
    CELL_HIP(hipFree(d));
    return cell::g_fail == 0 ? 0 : 1;
}

int run_on_defaults() {
    std::puts("K9 weight_prefetch cell (gate ON, no tuning env)");
    constexpr std::size_t kBytes = 8u << 20;
    void* d = nullptr;
    CELL_HIP(hipMalloc(&d, kBytes));
    hipStream_t s;
    CELL_HIP(hipStreamCreate(&s));
    const Weight w = make_weight(d, kBytes);
    cell::check(ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GdnOut), "defaults: GdnOut site prefetches the whole payload");
    cell::check(ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GqaOut), "defaults: GqaOut site prefetches the whole payload");
    cell::check(!ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GqaMlp), "defaults: the opt-in GqaMlp prefix site stays OFF");
    CELL_HIP(hipStreamSynchronize(s));
    CELL_HIP(hipFree(d));
    return cell::g_fail == 0 ? 0 : 1;
}

int run_sites() {
    std::puts("K9 weight_prefetch cell (SITES=2: GqaOut only)");
    constexpr std::size_t kBytes = 8u << 20;
    void* d = nullptr;
    CELL_HIP(hipMalloc(&d, kBytes));
    hipStream_t s;
    CELL_HIP(hipStreamCreate(&s));
    const Weight w = make_weight(d, kBytes);
    cell::check(!ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GdnOut), "SITES=2: GdnOut site masked out");
    cell::check(ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GqaOut), "SITES=2: GqaOut site fires");
    cell::check(!ops::weight_prefetch(w, 4, s, ops::PrefetchSite::GqaMlp), "SITES=2: GqaMlp masked out despite MLP_MB=2");
    cell::check(ops::weight_prefetch(w, 4, s, std::size_t{2} << 20), "SITES=2: the explicit-bytes overload is not masked");
    CELL_HIP(hipStreamSynchronize(s));
    CELL_HIP(hipFree(d));
    return cell::g_fail == 0 ? 0 : 1;
}

}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--sites") == 0) {
        const int rc = run_sites();
        std::puts(rc == 0 ? "PASS" : "FAIL");
        return rc;
    }
    if (argc > 1 && std::strcmp(argv[1], "--off") == 0) {
        const int rc = run_off();
        std::puts(rc == 0 ? "PASS" : "FAIL");
        return rc;
    }
    if (argc > 1 && std::strcmp(argv[1], "--on-defaults") == 0) {
        const int rc = run_on_defaults();
        std::puts(rc == 0 ? "PASS" : "FAIL");
        return rc;
    }
    setenv("STARLIGHT_HIP_WEIGHT_PREFETCH", "1", 1);
    setenv("STARLIGHT_HIP_WEIGHT_PREFETCH_GDN_MB", "4", 1);
    setenv("STARLIGHT_HIP_WEIGHT_PREFETCH_MLP_MB", "2", 1);
    std::puts("K9 weight_prefetch cell (gate ON)");

    constexpr std::size_t kBytes = 16u << 20;
    std::vector<std::uint32_t> host(kBytes / 4);
    cell::Rng rng(9);
    for (auto& v : host) { v = rng.next(); }
    void* d_w = cell::dev_upload(host);
    std::uint32_t* d_out = nullptr;
    CELL_HIP(hipMalloc(&d_out, sizeof(std::uint32_t)));
    hipStream_t s;
    CELL_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));

    const Weight good = make_weight(d_w, kBytes);

    cell::check(ops::weight_prefetch(good, 4, s), "ON: valid whole-payload weight, T=4 -> touch queued");
    cell::check(ops::weight_prefetch(good, 32, s), "ON: T=32 (top of the decode band) -> touch queued");
    cell::check(!ops::weight_prefetch(good, 33, s), "ON: T=33 (prefill-sized) -> refused");
    cell::check(!ops::weight_prefetch(good, 4096, s), "ON: T=4096 -> refused");
    {
        Weight view = good;
        view.qdata  = static_cast<const std::uint8_t*>(d_w) + 4096;
        cell::check(!ops::weight_prefetch(view, 4, s), "ON: qdata != payload (row view) -> refused");
        Weight nul = good;
        nul.payload = nullptr;
        cell::check(!ops::weight_prefetch(nul, 4, s), "ON: null payload -> refused");
        Weight zero = good;
        zero.payload_bytes = 0;
        cell::check(!ops::weight_prefetch(zero, 4, s), "ON: zero payload bytes -> refused");
        Weight small = make_weight(d_w, 512u << 10);
        cell::check(!ops::weight_prefetch(small, 4, s), "ON: payload below the 1 MiB floor -> refused");
        Weight mis = make_weight(static_cast<std::uint8_t*>(d_w) + 8, kBytes - 64);
        cell::check(!ops::weight_prefetch(mis, 4, s), "ON: 16 B-misaligned payload -> refused");
    }
    cell::check(ops::weight_prefetch(good, 4, s, ops::PrefetchSite::GdnOut), "ON: GdnOut site (4 MiB cap) -> touch queued");
    cell::check(ops::weight_prefetch(good, 4, s, ops::PrefetchSite::GqaOut), "ON: GqaOut site (whole payload) -> touch queued");
    cell::check(ops::weight_prefetch(good, 4, s, ops::PrefetchSite::GqaMlp), "ON: GqaMlp site (2 MiB prefix, opt-in via env) -> touch queued");
    cell::check(!ops::weight_prefetch(good, 33, s, ops::PrefetchSite::GdnOut), "ON: site overload refuses prefill-sized T too");
    cell::check(ops::weight_prefetch(good, 4, s, 2u << 20), "ON: max_bytes cap 2 MiB -> touch queued");
    cell::check(!ops::weight_prefetch(good, 4, s, 4096), "ON: max_bytes cap below the 1 MiB floor -> refused");
    {
        hipStream_t cs;
        CELL_HIP(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking));
        CELL_HIP(hipStreamBeginCapture(cs, hipStreamCaptureModeThreadLocal));
        CELL_HIP(hipMemsetAsync(d_out, 0, sizeof(std::uint32_t), cs));
        const bool in_capture = ops::weight_prefetch(good, 4, cs);
        hipGraph_t g = nullptr;
        CELL_HIP(hipStreamEndCapture(cs, &g));
        if (g != nullptr) { (void)hipGraphDestroy(g); }
        cell::check(!in_capture, "ON: capturing stream -> refused (the fork would have to be joined into the graph)");
        CELL_HIP(hipStreamDestroy(cs));
    }
    CELL_HIP(hipDeviceSynchronize());

    const std::uint32_t ref = run_consumer(d_w, kBytes, d_out, s);
    std::size_t out_mismatch = 0;
    for (int it = 0; it < 64; ++it) {
        (void)ops::weight_prefetch(good, 4, s, (it % 3 == 0) ? 0 : (4u << 20));
        const std::uint32_t got = run_consumer(d_w, kBytes, d_out, s);
        if (got != ref) { ++out_mismatch; }
    }
    CELL_HIP(hipDeviceSynchronize());
    cell::check(out_mismatch == 0, "64 prefetch+consumer iterations: consumer output bit-identical to the no-prefetch reference");
    const std::vector<std::uint32_t> after = cell::dev_download(static_cast<const std::uint32_t*>(d_w), host.size());
    cell::check(cell::diff_count(host, after) == 0, "weight bytes unchanged after 64 prefetches + consumers (read-only)");

    {
        hipStream_t side;
        CELL_HIP(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
        hipLaunchKernelGGL(mutant_writing_touch, dim3(8), dim3(1), 0, side, static_cast<std::uint8_t*>(d_w));
        CELL_HIP(hipStreamSynchronize(side));
        const std::vector<std::uint32_t> mut = cell::dev_download(static_cast<const std::uint32_t*>(d_w), host.size());
        cell::check(cell::diff_count(host, mut) != 0, "WITNESS: a writing side-stream touch IS caught by the read-only predicate");
        const std::uint32_t got = run_consumer(d_w, kBytes, d_out, s);
        cell::check(got != ref, "WITNESS: the consumer checksum moves when the weight bytes move (the A/B can see a difference)");
        CELL_HIP(hipStreamDestroy(side));
    }

    cell::dfree(d_w);
    cell::dfree(d_out);
    CELL_HIP(hipStreamDestroy(s));

    std::fflush(stdout);
    char self[4096];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n > 0) {
        self[n] = '\0';
        const std::string clean = "env -u STARLIGHT_HIP_WEIGHT_PREFETCH -u STARLIGHT_HIP_WEIGHT_PREFETCH_GDN_MB "
                                  "-u STARLIGHT_HIP_WEIGHT_PREFETCH_GQA_MB -u STARLIGHT_HIP_WEIGHT_PREFETCH_MLP_MB "
                                  "-u STARLIGHT_HIP_WEIGHT_PREFETCH_SITES ";
        int rc = std::system((clean + "'" + self + "' --off").c_str());
        cell::check(rc == 0, "default-OFF child process (gate unset) passed");
        std::fflush(stdout);
        rc = std::system((clean + "STARLIGHT_HIP_WEIGHT_PREFETCH=1 '" + self + "' --on-defaults").c_str());
        cell::check(rc == 0, "gate-ON / no-tuning child process passed (MLP prefix site stays off)");
        std::fflush(stdout);
        rc = std::system((clean + "-u STARLIGHT_HIP_WEIGHT_PREFETCH_SITES STARLIGHT_HIP_WEIGHT_PREFETCH=1 "
                                  "STARLIGHT_HIP_WEIGHT_PREFETCH_SITES=2 STARLIGHT_HIP_WEIGHT_PREFETCH_MLP_MB=2 '" +
                          std::string(self) + "' --sites").c_str());
        cell::check(rc == 0, "SITES=2 child process passed (site mask honoured, explicit-bytes overload unmasked)");
    } else {
        cell::check(false, "could not resolve /proc/self/exe for the child processes");
    }

    std::puts(cell::g_fail == 0 ? "PASS" : "FAIL");
    return cell::g_fail == 0 ? 0 : 1;
}
