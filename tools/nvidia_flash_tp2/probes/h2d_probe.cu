#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static void pin_cpus(const std::string& list) {
    if (list.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    size_t i = 0;
    while (i < list.size()) {
        size_t j = list.find(',', i);
        std::string tok = list.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = tok.find('-');
        int a = std::atoi(tok.c_str()), b = d == std::string::npos ? a : std::atoi(tok.c_str() + d + 1);
        for (int c = a; c <= b; ++c) CPU_SET(c, &set);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    sched_setaffinity(0, sizeof set, &set);
}

struct Result { double gbps_h2d = 0, gbps_d2h = 0; };

static void run_card(int dev, size_t chunk, size_t pinned_bytes, int nstreams, double seconds, const std::string& mode, const std::string& cpus,
                     std::atomic<int>* ready, std::atomic<int>* go, int total_threads, Result* out) {
    pin_cpus(cpus);
    CK(cudaSetDevice(dev));
    void *hp_a = nullptr, *hp_b = nullptr, *dp_a = nullptr, *dp_b = nullptr;
    CK(cudaHostAlloc(&hp_a, pinned_bytes, cudaHostAllocPortable));
    CK(cudaHostAlloc(&hp_b, pinned_bytes, cudaHostAllocPortable));
    std::memset(hp_a, 0x5a, pinned_bytes);
    std::memset(hp_b, 0xa5, pinned_bytes);
    CK(cudaMalloc(&dp_a, pinned_bytes));
    CK(cudaMalloc(&dp_b, pinned_bytes));
    std::vector<cudaStream_t> st(nstreams);
    for (auto& s : st) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const bool do_h2d = mode == "h2d" || mode == "bidir", do_d2h = mode == "d2h" || mode == "bidir";
    auto burst = [&](double secs, size_t* b_h2d, size_t* b_d2h) {
        size_t off_h = 0, off_d = 0, nh = 0, nd = 0;
        auto t0 = std::chrono::steady_clock::now();
        int k = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
            for (int s = 0; s < nstreams; ++s, ++k) {
                bool h2d = (mode == "bidir") ? (k % 2 == 0) : do_h2d;
                if (h2d) {
                    CK(cudaMemcpyAsync((char*)dp_a + off_h, (char*)hp_a + off_h, chunk, cudaMemcpyHostToDevice, st[s]));
                    off_h = (off_h + chunk) % (pinned_bytes - chunk + 1); nh += chunk;
                } else if (do_d2h) {
                    CK(cudaMemcpyAsync((char*)hp_b + off_d, (char*)dp_b + off_d, chunk, cudaMemcpyDeviceToHost, st[s]));
                    off_d = (off_d + chunk) % (pinned_bytes - chunk + 1); nd += chunk;
                }
            }
            for (auto& s : st) CK(cudaStreamSynchronize(s));
        }
        *b_h2d = nh; *b_d2h = nd;
    };
    size_t w1, w2;
    burst(0.4, &w1, &w2);
    ready->fetch_add(1);
    while (go->load() == 0) std::this_thread::yield();
    auto t0 = std::chrono::steady_clock::now();
    size_t nh = 0, nd = 0;
    burst(seconds, &nh, &nd);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out->gbps_h2d = nh / dt / 1e9;
    out->gbps_d2h = nd / dt / 1e9;
    (void)total_threads;
    for (auto& s : st) cudaStreamDestroy(s);
    cudaFree(dp_a); cudaFree(dp_b); cudaFreeHost(hp_a); cudaFreeHost(hp_b);
}

int main(int argc, char** argv) {
    std::string cards = "0", mode = "h2d", cpus;
    double chunk_mib = 2, seconds = 3, pinned_mib = 512;
    int streams = 8;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); } return std::string(argv[++i]); };
        if (a == "--cards") cards = nxt();
        else if (a == "--chunk-mib") chunk_mib = std::atof(nxt().c_str());
        else if (a == "--seconds") seconds = std::atof(nxt().c_str());
        else if (a == "--mode") mode = nxt();
        else if (a == "--pinned-mib") pinned_mib = std::atof(nxt().c_str());
        else if (a == "--streams") streams = std::atoi(nxt().c_str());
        else if (a == "--cpu-list") cpus = nxt();
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    std::vector<int> devs;
    for (size_t i = 0; i < cards.size();) { size_t j = cards.find(',', i); devs.push_back(std::atoi(cards.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str())); if (j == std::string::npos) break; i = j + 1; }
    const size_t chunk = size_t(chunk_mib * 1048576.0), pinned = size_t(pinned_mib * 1048576.0);
    std::atomic<int> ready{0}, go{0};
    std::vector<Result> res(devs.size());
    std::vector<std::thread> th;
    for (size_t i = 0; i < devs.size(); ++i) th.emplace_back(run_card, devs[i], chunk, pinned, streams, seconds, mode, cpus, &ready, &go, (int)devs.size(), &res[i]);
    while (ready.load() < (int)devs.size()) std::this_thread::yield();
    go.store(1);
    for (auto& t : th) t.join();
    double sum_h = 0, sum_d = 0;
    std::printf("{\"mode\":\"%s\",\"chunk_mib\":%.3f,\"streams\":%d,\"seconds\":%.1f,\"cpu_list\":\"%s\",\"cards\":[", mode.c_str(), chunk_mib, streams, seconds, cpus.c_str());
    for (size_t i = 0; i < devs.size(); ++i) {
        std::printf("%s{\"card\":%d,\"h2d_gbps\":%.2f,\"d2h_gbps\":%.2f}", i ? "," : "", devs[i], res[i].gbps_h2d, res[i].gbps_d2h);
        sum_h += res[i].gbps_h2d; sum_d += res[i].gbps_d2h;
    }
    std::printf("],\"sum_h2d_gbps\":%.2f,\"sum_d2h_gbps\":%.2f}\n", sum_h, sum_d);
    return 0;
}
