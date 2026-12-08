#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

__global__ void spin_k(unsigned long long ns) {
    if (threadIdx.x != 0) return;
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (;;) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 >= ns) break;
    }
}

struct Dev {
    int id = 0;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    void* d_scr = nullptr;
    void* pin_slot = nullptr;
    void* pin_burst = nullptr;
    cudaStream_t sx{}, sl{}, sg{};
    cudaEvent_t e_op{}, e_burst{}, e_gate{};
};

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double pct(std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))]; }
static std::vector<std::string> split(const std::string& s) { std::vector<std::string> r; for (size_t p = 0; p < s.size();) { const size_t q = s.find(',', p); r.push_back(s.substr(p, q - p)); if (q == std::string::npos) break; p = q + 1; } return r; }

int main(int argc, char** argv) {
    size_t bytes = 2621440, piece = 1900544, burst_mib = 384, span_mib = 512;
    double pre_us = 1000.0;
    int reps = 60, prio = 1;
    double gate_ms = 0.0;
    std::string ops = "h2d,d2h,p2p01,p2p10,p2pdst01,p2pboth", loads = "none,h2d0,h2d1,h2d01";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--bytes" && more) bytes = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--piece" && more) piece = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--burst-mib" && more) burst_mib = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--pre-us" && more) pre_us = std::atof(argv[++i]);
        else if (a == "--reps" && more) reps = std::atoi(argv[++i]);
        else if (a == "--ops" && more) ops = argv[++i];
        else if (a == "--loads" && more) loads = argv[++i];
        else if (a == "--prio" && more) prio = std::atoi(argv[++i]);
        else if (a == "--gate-ms" && more) gate_ms = std::atof(argv[++i]);
    }
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    if (nd < 2) { std::fprintf(stderr, "ce_hol_probe: needs two devices (saw %d)\n", nd); return 2; }
    const size_t span = span_mib << 20;
    Dev d[2];
    for (int k = 0; k < 2; ++k) {
        d[k].id = k;
        CK(cudaSetDevice(k));
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaMalloc(&d[k].d_src, bytes));
        CK(cudaMalloc(&d[k].d_dst, bytes));
        CK(cudaMalloc(&d[k].d_scr, piece));
        CK(cudaMemset(d[k].d_src, 0x11 * (k + 1), bytes));
        CK(cudaHostAlloc(&d[k].pin_slot, bytes, cudaHostAllocPortable));
        CK(cudaHostAlloc(&d[k].pin_burst, span, cudaHostAllocPortable));
        std::memset(d[k].pin_slot, 0x22, bytes);
        std::memset(d[k].pin_burst, 0x33, span);
        CK(cudaStreamCreateWithPriority(&d[k].sx, cudaStreamNonBlocking, prio ? hi : lo));
        CK(cudaStreamCreateWithFlags(&d[k].sl, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&d[k].sg, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&d[k].e_gate, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&d[k].e_op, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&d[k].e_burst, cudaEventDisableTiming));
    }
    for (int k = 0; k < 2; ++k) {
        CK(cudaSetDevice(k));
        int can = 0;
        CK(cudaDeviceCanAccessPeer(&can, k, 1 - k));
        if (!can) { std::fprintf(stderr, "ce_hol_probe: no peer access %d -> %d\n", k, 1 - k); return 2; }
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - k, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { std::fprintf(stderr, "enable peer %d -> %d: %s\n", k, 1 - k, cudaGetErrorString(e)); return 2; }
        (void)cudaGetLastError();
    }
    const size_t nb = std::max<size_t>(1, (burst_mib << 20) / piece), slots = span / piece;
    const auto start_burst = [&](int k) {
        CK(cudaSetDevice(k));
        if (gate_ms > 0.0) {
            spin_k<<<1, 32, 0, d[k].sg>>>(static_cast<unsigned long long>(gate_ms * 1e6));
            CK(cudaGetLastError());
            CK(cudaEventRecord(d[k].e_gate, d[k].sg));
            CK(cudaStreamWaitEvent(d[k].sl, d[k].e_gate, 0));
        }
        for (size_t j = 0; j < nb; ++j) CK(cudaMemcpyAsync(d[k].d_scr, static_cast<char*>(d[k].pin_burst) + (j % slots) * piece, piece, cudaMemcpyHostToDevice, d[k].sl));
        CK(cudaEventRecord(d[k].e_burst, d[k].sl));
    };
    const auto sync_all = [&]() { for (int k = 0; k < 2; ++k) { CK(cudaSetDevice(k)); CK(cudaDeviceSynchronize()); } };
    struct Pending { cudaEvent_t ev[2]; int n = 0; int dev[2] = {0, 0}; };
    const auto issue = [&](const std::string& op, Pending& p) {
        p.n = 0;
        const auto rec = [&](int k) { CK(cudaSetDevice(k)); CK(cudaEventRecord(d[k].e_op, d[k].sx)); p.ev[p.n] = d[k].e_op; p.dev[p.n++] = k; };
        if (op == "h2d") { CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(d[0].d_dst, d[0].pin_slot, bytes, cudaMemcpyHostToDevice, d[0].sx)); rec(0); }
        else if (op == "d2h") { CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(d[0].pin_slot, d[0].d_src, bytes, cudaMemcpyDeviceToHost, d[0].sx)); rec(0); }
        else if (op == "p2p01") { CK(cudaSetDevice(0)); CK(cudaMemcpyPeerAsync(d[1].d_dst, 1, d[0].d_src, 0, bytes, d[0].sx)); rec(0); }
        else if (op == "p2p10") { CK(cudaSetDevice(1)); CK(cudaMemcpyPeerAsync(d[0].d_dst, 0, d[1].d_src, 1, bytes, d[1].sx)); rec(1); }
        else if (op == "p2pdst01") { CK(cudaSetDevice(1)); CK(cudaMemcpyPeerAsync(d[1].d_dst, 1, d[0].d_src, 0, bytes, d[1].sx)); rec(1); }
        else if (op == "p2pboth") {
            CK(cudaSetDevice(0)); CK(cudaMemcpyPeerAsync(d[1].d_dst, 1, d[0].d_src, 0, bytes, d[0].sx)); rec(0);
            CK(cudaSetDevice(1)); CK(cudaMemcpyPeerAsync(d[0].d_dst, 0, d[1].d_src, 1, bytes, d[1].sx)); rec(1);
        } else { std::fprintf(stderr, "ce_hol_probe: unknown op %s\n", op.c_str()); std::exit(2); }
    };
    sync_all();
    std::printf("{\"probe\":\"ce_hol\",\"bytes\":%zu,\"piece\":%zu,\"burst_mib\":%zu,\"burst_copies\":%zu,\"pre_us\":%.0f,\"reps\":%d,\"prio\":%d,\"gate_ms\":%.1f}\n", bytes, piece, burst_mib, nb, pre_us, reps, prio, gate_ms);
    for (const std::string& load : split(loads)) {
        const bool b0 = load == "h2d0" || load == "h2d01", b1 = load == "h2d1" || load == "h2d01";
        for (const std::string& op : split(ops)) {
            std::vector<double> lat;
            int behind = 0, n_burst_checks = 0;
            for (int r = -3; r < reps; ++r) {
                sync_all();
                if (b0) start_burst(0);
                if (b1) start_burst(1);
                const double t_pre = now_us();
                while (now_us() - t_pre < pre_us) { }
                Pending p;
                const double t0 = now_us();
                issue(op, p);
                for (int i = 0; i < p.n; ++i) { CK(cudaSetDevice(p.dev[i])); while (cudaEventQuery(p.ev[i]) == cudaErrorNotReady) { } }
                const double t1 = now_us();
                bool burst_pending = false;
                for (int k = 0; k < 2; ++k) if ((k == 0 ? b0 : b1)) { CK(cudaSetDevice(k)); if (cudaEventQuery(d[k].e_burst) == cudaErrorNotReady) burst_pending = true; }
                if (r >= 0) {
                    lat.push_back(t1 - t0);
                    if (b0 || b1) { ++n_burst_checks; if (!burst_pending) ++behind; }
                }
            }
            const double p50 = pct(lat, 0.5);
            std::printf("{\"op\":\"%s\",\"load\":\"%s\",\"n\":%zu,\"lat_us_p50\":%.1f,\"lat_us_p90\":%.1f,\"lat_us_max\":%.1f,\"gbs_p50\":%.2f,\"behind_burst_frac\":%.2f}\n", op.c_str(), load.c_str(), lat.size(), p50, pct(lat, 0.9), pct(lat, 1.0),
                        (op == "p2pboth" ? 2.0 : 1.0) * bytes / p50 / 1e3, n_burst_checks ? static_cast<double>(behind) / n_burst_checks : 0.0);
            std::fflush(stdout);
        }
    }
    sync_all();
    return 0;
}
