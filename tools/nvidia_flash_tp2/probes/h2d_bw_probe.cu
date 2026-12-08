#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

struct Card {
    int dev = 0;
    void* host = nullptr;
    void* dst = nullptr;
    std::size_t span = 0;
    cudaStream_t s[8];
};

static double run_cards(std::vector<Card*>& cs, std::size_t piece, int iters, int outstanding, double* per_card = nullptr) {
    std::vector<double> t(cs.size(), 0.0);
    std::atomic<int> arrived{0};
    auto work = [&](int i) {
        Card& c = *cs[i];
        CK(cudaSetDevice(c.dev));
        const std::size_t slots = c.span / piece;
        for (int pass = 0; pass < 2; ++pass) {
            const int m = pass == 0 ? 16 : iters;
            if (pass == 1) {
                arrived.fetch_add(1);
                while (arrived.load() < static_cast<int>(cs.size())) { }
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < m; ++k) {
                const int q = k % outstanding;
                CK(cudaMemcpyAsync(c.dst, (char*)c.host + (std::size_t)(k % slots) * piece, piece, cudaMemcpyHostToDevice, c.s[q]));
            }
            for (int q = 0; q < outstanding; ++q) CK(cudaStreamSynchronize(c.s[q]));
            if (pass == 1) t[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    };
    std::vector<std::thread> th;
    for (std::size_t i = 0; i < cs.size(); ++i) th.emplace_back(work, (int)i);
    for (auto& x : th) x.join();
    double sum = 0;
    for (std::size_t i = 0; i < cs.size(); ++i) {
        const double g = (double)piece * iters / t[i] / 1e9;
        sum += g;
        if (per_card) per_card[i] = g;
    }
    return sum;
}

int main(int argc, char** argv) {
    std::vector<std::size_t> sizes = {524288, 2097152, 8388608, 67108864};
    int iters = 200, outstanding = 4;
    std::string want_kinds = "pinned,shared,registered";
    std::size_t span_mib = 1024;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--sizes" && i + 1 < argc) {
            sizes.clear();
            std::string v = argv[++i];
            for (std::size_t p = 0; p < v.size();) { const std::size_t q = v.find(',', p); sizes.push_back(std::stoull(v.substr(p, q - p))); if (q == std::string::npos) break; p = q + 1; }
        } else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--outstanding" && i + 1 < argc) outstanding = std::min(8, std::max(1, std::atoi(argv[++i])));
        else if (a == "--kinds" && i + 1 < argc) want_kinds = argv[++i];
        else if (a == "--span-mib" && i + 1 < argc) span_mib = std::max<std::size_t>(64, std::strtoull(argv[++i], nullptr, 10));
    }
    const auto has_kind = [&](const char* k) { return ("," + want_kinds + ",").find(std::string(",") + k + ",") != std::string::npos; };
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    if (nd < 2) { std::fprintf(stderr, "h2d_bw_probe: needs two devices (saw %d)\n", nd); return 2; }
    const std::size_t span = span_mib << 20;
    const std::size_t big = *std::max_element(sizes.begin(), sizes.end());
    Card c[2];
    void* shared = nullptr;
    CK(cudaSetDevice(0));
    if (has_kind("shared")) {
        CK(cudaHostAlloc(&shared, span, cudaHostAllocPortable));
        std::memset(shared, 0x5a, span);
    }
    for (int d = 0; d < 2; ++d) {
        c[d].dev = d;
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&c[d].dst, big));
        for (int q = 0; q < 8; ++q) CK(cudaStreamCreateWithFlags(&c[d].s[q], cudaStreamNonBlocking));
    }
    void* pinned[2] = {nullptr, nullptr};
    void* regd[2] = {nullptr, nullptr};
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        if (has_kind("pinned")) {
            CK(cudaHostAlloc(&pinned[d], span, cudaHostAllocPortable));
            std::memset(pinned[d], 0x33, span);
        }
        if (has_kind("registered")) {
            regd[d] = mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (regd[d] == MAP_FAILED) { std::fprintf(stderr, "mmap failed\n"); return 2; }
            std::memset(regd[d], 0x77, span);
            CK(cudaHostRegister(regd[d], span, cudaHostRegisterPortable));
        }
    }
    struct Kind { const char* name; void* h[2]; };
    const Kind kinds[3] = {{"pinned", {pinned[0], pinned[1]}}, {"shared", {shared, shared}}, {"registered", {regd[0], regd[1]}}};
    for (const Kind& k : kinds) {
        if (!has_kind(k.name)) continue;
        for (std::size_t piece : sizes) {
            c[0].host = k.h[0]; c[1].host = k.h[1]; c[0].span = c[1].span = span;
            std::vector<Card*> one0 = {&c[0]}, one1 = {&c[1]}, both = {&c[0], &c[1]};
            const double g0 = run_cards(one0, piece, iters, outstanding);
            const double g1 = run_cards(one1, piece, iters, outstanding);
            double pc[2] = {0, 0};
            const double gb = run_cards(both, piece, iters, outstanding, pc);
            std::printf("{\"kind\":\"%s\",\"piece_bytes\":%zu,\"outstanding\":%d,\"card0_alone_gbs\":%.2f,\"card1_alone_gbs\":%.2f,\"both_sum_gbs\":%.2f,\"both_each_gbs\":%.2f,\"both_card0_gbs\":%.2f,\"both_card1_gbs\":%.2f}\n", k.name, piece, outstanding, g0, g1, gb, gb / 2, pc[0], pc[1]);
            std::fflush(stdout);
        }
    }
    return 0;
}
