#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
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

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Stats { double med = 0, p10 = 0, p90 = 0, mean = 0; };
static Stats stats_of(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.med = v[v.size() / 2]; s.p10 = v[v.size() / 10]; s.p90 = v[std::min(v.size() - 1, v.size() * 9 / 10)];
    double t = 0; for (double x : v) t += x; s.mean = t / v.size();
    return s;
}

__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) { uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) { asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

__global__ void pp_kernel(int role, int4* out_buf, uint32_t* out_flag, const int4* in_buf, const uint32_t* in_flag, int n16, int iters, unsigned long long* bad) {
    unsigned int badc = 0;
    for (int it = 0; it < iters; ++it) {
        for (int step = 0; step < 2; ++step) {
            const bool sending = (step == 0) == (role == 0);
            const uint32_t seq = 2u * it + 1u + step;
            if (sending) {
                for (int i = threadIdx.x; i < n16; i += blockDim.x) out_buf[i] = make_int4((int)seq, i, 0, 0);
                __threadfence_system();
                __syncthreads();
                if (threadIdx.x == 0) st_rel(out_flag, seq);
            } else {
                if (threadIdx.x == 0) {
                    long long spin = 0;
                    while (ld_acq(in_flag) != seq) {
                        if (++spin > 4000000LL) { atomicAdd(bad, 1ull << 40); break; }
                    }
                }
                __syncthreads();
                for (int i = threadIdx.x; i < n16; i += blockDim.x) {
                    int4 v = __ldcv(in_buf + i);
                    if (v.x != (int)seq || v.y != i) ++badc;
                }
                __syncthreads();
            }
        }
    }
    if (badc) atomicAdd(bad, (unsigned long long)badc);
}

struct KernelRes { double us_per_hop = 0; unsigned long long bad = 0; bool ok = true; };

static void set_peer(bool on) {
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        cudaError_t e = on ? cudaDeviceEnablePeerAccess(1 - d, 0) : cudaDeviceDisablePeerAccess(1 - d);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled && e != cudaErrorPeerAccessNotEnabled) {
            std::fprintf(stderr, "peer access %s from %d to %d failed: %s\n", on ? "enable" : "disable", d, 1 - d, cudaGetErrorString(e));
            std::exit(2);
        }
        cudaGetLastError();
    }
}

static KernelRes run_kernel_variant(size_t bytes, int iters, const std::string& cpus, bool p2p) {
    KernelRes r;
    const int n16 = (int)std::max<size_t>(1, bytes / 16);
    const size_t buf_bytes = (size_t)n16 * 16;
    int4 *hab = nullptr, *hba = nullptr;
    uint32_t *fab = nullptr, *fba = nullptr, *hflags = nullptr;
    if (!p2p) {
        CK(cudaHostAlloc((void**)&hab, buf_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void**)&hba, buf_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void**)&hflags, 1024, cudaHostAllocMapped | cudaHostAllocPortable));
        fab = hflags;
        fba = hflags + 64;
    } else {
        set_peer(true);
        CK(cudaSetDevice(1)); CK(cudaMalloc((void**)&hab, buf_bytes)); CK(cudaMalloc((void**)&fab, 1024));
        CK(cudaSetDevice(0)); CK(cudaMalloc((void**)&hba, buf_bytes)); CK(cudaMalloc((void**)&fba, 1024));
    }
    unsigned long long* dbad[2] = {nullptr, nullptr};
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc((void**)&dbad[d], sizeof(unsigned long long))); }
    auto pass = [&](int n_iters, double* us) {
        if (!p2p) {
            std::memset(hab, 0, buf_bytes); std::memset(hba, 0, buf_bytes);
            *(volatile uint32_t*)fab = 0; *(volatile uint32_t*)fba = 0;
        } else {
            CK(cudaSetDevice(1)); CK(cudaMemset(hab, 0, buf_bytes)); CK(cudaMemset(fab, 0, 1024)); CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(0)); CK(cudaMemset(hba, 0, buf_bytes)); CK(cudaMemset(fba, 0, 1024)); CK(cudaDeviceSynchronize());
        }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemset(dbad[d], 0, sizeof(unsigned long long))); CK(cudaDeviceSynchronize()); }
        std::atomic<int> ready{0}, go{0};
        double t_begin = 0, t_end = 0;
        std::vector<std::thread> th;
        for (int d = 0; d < 2; ++d) th.emplace_back([&, d]() {
            pin_cpus(cpus);
            CK(cudaSetDevice(d));
            int4 *dab = hab, *dba = hba; uint32_t *dfab = fab, *dfba = fba;
            if (!p2p) {
                CK(cudaHostGetDevicePointer((void**)&dab, hab, 0)); CK(cudaHostGetDevicePointer((void**)&dba, hba, 0));
                CK(cudaHostGetDevicePointer((void**)&dfab, fab, 0)); CK(cudaHostGetDevicePointer((void**)&dfba, fba, 0));
            }
            ready.fetch_add(1);
            while (go.load() == 0) std::this_thread::yield();
            if (d == 0) pp_kernel<<<1, 1024>>>(0, dab, dfab, dba, dfba, n16, n_iters, dbad[0]);
            else        pp_kernel<<<1, 1024>>>(1, dba, dfba, dab, dfab, n16, n_iters, dbad[1]);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
        });
        while (ready.load() < 2) std::this_thread::yield();
        t_begin = now_us();
        go.store(1);
        for (auto& t : th) t.join();
        t_end = now_us();
        *us = (t_end - t_begin) / (2.0 * n_iters);
        unsigned long long b0 = 0, b1 = 0;
        CK(cudaSetDevice(0)); CK(cudaMemcpy(&b0, dbad[0], sizeof b0, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(1)); CK(cudaMemcpy(&b1, dbad[1], sizeof b1, cudaMemcpyDeviceToHost));
        r.bad += b0 + b1;
    };
    double us = 0;
    pass(50, &us);
    r.bad = 0;
    pass(iters, &us);
    r.us_per_hop = us;
    r.ok = r.bad == 0;
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); cudaFree(dbad[d]); }
    if (!p2p) { cudaFreeHost(hab); cudaFreeHost(hba); cudaFreeHost(hflags); }
    else { CK(cudaSetDevice(1)); cudaFree(hab); cudaFree(fab); CK(cudaSetDevice(0)); cudaFree(hba); cudaFree(fba); set_peer(false); }
    return r;
}

__global__ void bw_read(const int4* src, size_t n16, int reps, unsigned long long* sink) {
    unsigned long long acc = 0;
    const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
    for (int r = 0; r < reps; ++r)
        for (size_t i = tid; i < n16; i += stride) { int4 v = __ldcv(src + i); acc += (unsigned)(v.x ^ v.y ^ v.z ^ v.w); }
    if (acc == 0x9e3779b97f4a7c15ull) sink[0] = acc;
}
__global__ void bw_write(int4* dst, size_t n16, int reps) {
    const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
    for (int r = 0; r < reps; ++r)
        for (size_t i = tid; i < n16; i += stride) dst[i] = make_int4(r, (int)i, 7, 9);
}

static double run_bw(const std::string& what, size_t buf_bytes, int blocks, int reps) {
    const size_t n16 = buf_bytes / 16;
    int4 *b0 = nullptr, *b1 = nullptr;
    unsigned long long* sink[2];
    set_peer(what != "local_read");
    CK(cudaSetDevice(0)); CK(cudaMalloc((void**)&b0, buf_bytes)); CK(cudaMemset(b0, 1, buf_bytes)); CK(cudaMalloc((void**)&sink[0], 8));
    CK(cudaSetDevice(1)); CK(cudaMalloc((void**)&b1, buf_bytes)); CK(cudaMemset(b1, 2, buf_bytes)); CK(cudaMalloc((void**)&sink[1], 8));
    cudaEvent_t e0[2], e1[2];
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaEventCreate(&e0[d])); CK(cudaEventCreate(&e1[d])); }
    auto launch = [&](int d) {
        CK(cudaSetDevice(d));
        CK(cudaEventRecord(e0[d]));
        if (what == "local_read") bw_read<<<blocks, 256>>>(d == 0 ? b0 : b1, n16, reps, sink[d]);
        else if (what == "peer_read" || what == "peer_read_both") bw_read<<<blocks, 256>>>(d == 0 ? b1 : b0, n16, reps, sink[d]);
        else bw_write<<<blocks, 256>>>(d == 0 ? b1 : b0, n16, reps);
        CK(cudaEventRecord(e1[d]));
    };
    const bool both = what == "peer_read_both" || what == "peer_write_both";
    for (int warm = 0; warm < 2; ++warm) {
        launch(0); if (both) launch(1);
        CK(cudaSetDevice(0)); CK(cudaDeviceSynchronize()); CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());
    }
    launch(0); if (both) launch(1);
    CK(cudaSetDevice(0)); CK(cudaDeviceSynchronize()); CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());
    float ms0 = 0, ms1 = 0;
    CK(cudaEventElapsedTime(&ms0, e0[0], e1[0]));
    if (both) CK(cudaEventElapsedTime(&ms1, e0[1], e1[1]));
    double gb = (double)buf_bytes * reps / 1e9;
    double gbps = gb / (ms0 / 1e3) + (both ? gb / (ms1 / 1e3) : 0.0);
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); cudaEventDestroy(e0[d]); cudaEventDestroy(e1[d]); cudaFree(sink[d]); }
    CK(cudaSetDevice(0)); cudaFree(b0); CK(cudaSetDevice(1)); cudaFree(b1);
    set_peer(false);
    return gbps;
}

struct Ctx {
    size_t max_bytes = 0;
    void* d[2] = {nullptr, nullptr};
    void* hp = nullptr;
    cudaStream_t s[2];
    std::vector<cudaEvent_t> ev[2];
};

static void ctx_init(Ctx& c, size_t max_bytes, size_t max_pieces) {
    c.max_bytes = max_bytes;
    CK(cudaHostAlloc(&c.hp, max_bytes, cudaHostAllocPortable));
    std::memset(c.hp, 0, max_bytes);
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&c.d[d], max_bytes));
        CK(cudaMemset(c.d[d], 0x3c, max_bytes));
        CK(cudaStreamCreateWithFlags(&c.s[d], cudaStreamNonBlocking));
        c.ev[d].resize(max_pieces);
        for (auto& e : c.ev[d]) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
}

static double hop_memcpy(Ctx& c, const std::string& variant, int src, int dst, size_t n, size_t piece) {
    double t0 = now_us();
    if (variant == "memcpy_sync") {
        CK(cudaSetDevice(src)); CK(cudaMemcpyAsync(c.hp, c.d[src], n, cudaMemcpyDeviceToHost, c.s[src])); CK(cudaStreamSynchronize(c.s[src]));
        CK(cudaSetDevice(dst)); CK(cudaMemcpyAsync(c.d[dst], c.hp, n, cudaMemcpyHostToDevice, c.s[dst])); CK(cudaStreamSynchronize(c.s[dst]));
    } else if (variant == "memcpy_event") {
        CK(cudaSetDevice(src)); CK(cudaMemcpyAsync(c.hp, c.d[src], n, cudaMemcpyDeviceToHost, c.s[src])); CK(cudaEventRecord(c.ev[src][0], c.s[src]));
        CK(cudaSetDevice(dst)); CK(cudaStreamWaitEvent(c.s[dst], c.ev[src][0], 0)); CK(cudaMemcpyAsync(c.d[dst], c.hp, n, cudaMemcpyHostToDevice, c.s[dst])); CK(cudaStreamSynchronize(c.s[dst]));
    } else if (variant == "memcpy_pipe") {
        size_t k = 0;
        for (size_t off = 0; off < n; off += piece, ++k) {
            size_t len = std::min(piece, n - off);
            CK(cudaSetDevice(src)); CK(cudaMemcpyAsync((char*)c.hp + off, (char*)c.d[src] + off, len, cudaMemcpyDeviceToHost, c.s[src])); CK(cudaEventRecord(c.ev[src][k], c.s[src]));
            CK(cudaSetDevice(dst)); CK(cudaStreamWaitEvent(c.s[dst], c.ev[src][k], 0)); CK(cudaMemcpyAsync((char*)c.d[dst] + off, (char*)c.hp + off, len, cudaMemcpyHostToDevice, c.s[dst]));
        }
        CK(cudaSetDevice(dst)); CK(cudaStreamSynchronize(c.s[dst]));
    } else {
        CK(cudaSetDevice(src)); CK(cudaMemcpyPeerAsync(c.d[dst], dst, c.d[src], src, n, c.s[src])); CK(cudaStreamSynchronize(c.s[src]));
    }
    return now_us() - t0;
}

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    size_t i = 0;
    while (i <= s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); if (j > i) v.push_back(s.substr(i, j - i)); i = j + 1; }
    return v;
}

int main(int argc, char** argv) {
    std::string variants = "memcpy_sync,memcpy_event,memcpy_pipe,peer_async,kernel_flag,peer_enabled,p2p_flag,p2p_bw", sizes_s = "4,64,4096,40960,163840,1048576,10485760,41943040";
    std::string sync = "spin", contend_cpus, cpus;
    int contend = 0;
    double pipe_mib = 2.0, iters_scale = 1.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); } return std::string(argv[++i]); };
        if (a == "--variants") variants = nxt();
        else if (a == "--sizes") sizes_s = nxt();
        else if (a == "--sync") sync = nxt();
        else if (a == "--contend") contend = std::atoi(nxt().c_str());
        else if (a == "--contend-cpus") contend_cpus = nxt();
        else if (a == "--cpu-list") cpus = nxt();
        else if (a == "--pipe-mib") pipe_mib = std::atof(nxt().c_str());
        else if (a == "--iters-scale") iters_scale = std::atof(nxt().c_str());
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    pin_cpus(cpus);
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { std::fprintf(stderr, "hop_probe needs two visible CUDA devices (CUDA_VISIBLE_DEVICES=0,1)\n"); return 3; }
    unsigned flag = sync == "spin" ? cudaDeviceScheduleSpin : sync == "yield" ? cudaDeviceScheduleYield : cudaDeviceScheduleBlockingSync;
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaSetDeviceFlags(flag | cudaDeviceMapHost)); }
    int p2p01 = 0, p2p10 = 0;
    CK(cudaDeviceCanAccessPeer(&p2p01, 0, 1)); CK(cudaDeviceCanAccessPeer(&p2p10, 1, 0));
    std::vector<size_t> sizes;
    for (auto& s : split(sizes_s)) sizes.push_back((size_t)std::strtoull(s.c_str(), nullptr, 10));
    size_t max_bytes = *std::max_element(sizes.begin(), sizes.end());
    const size_t piece = (size_t)(pipe_mib * 1048576.0);
    Ctx ctx;
    ctx_init(ctx, max_bytes, max_bytes / std::max<size_t>(piece, 1) + 2);

    std::atomic<bool> stop{false};
    std::vector<std::thread> cth;
    for (int t = 0; t < contend; ++t) cth.emplace_back([&, t]() {
        pin_cpus(contend_cpus);
        const size_t n = 256u << 20;
        char* a = (char*)aligned_alloc(64, n); char* b = (char*)aligned_alloc(64, n);
        std::memset(a, 1, n); std::memset(b, 2, n);
        while (!stop.load()) std::memcpy(b, a, n);
        std::free(a); std::free(b);
    });
    if (contend) std::this_thread::sleep_for(std::chrono::milliseconds(500));

    for (auto& var : split(variants)) {
        if (var == "p2p_bw") {
            const size_t buf = 256u << 20;
            for (const char* what : {"local_read", "peer_read", "peer_write", "peer_read_both", "peer_write_both"}) {
                double g = run_bw(what, buf, 144, 8);
                std::printf("{\"variant\":\"p2p_bw\",\"what\":\"%s\",\"buf_mib\":256,\"blocks\":144,\"gbps\":%.2f,\"contend\":%d}\n", what, g, contend);
            }
            continue;
        }
        for (size_t n : sizes) {
            const double scale = iters_scale;
            int iters = n <= 65536 ? 4000 : n <= (1u << 20) ? 1000 : n <= (10u << 20) ? 200 : 60;
            iters = std::max(8, (int)(iters * scale));
            if (var == "kernel_flag" || var == "p2p_flag") {
                if (n > (1u << 20) && var == "kernel_flag") continue;
                if (n > (4u << 20) && var == "p2p_flag") continue;
                KernelRes r = run_kernel_variant(n, iters, cpus, var == "p2p_flag");
                std::printf("{\"variant\":\"%s\",\"bytes\":%zu,\"iters\":%d,\"sync\":\"%s\",\"contend\":%d,\"hop_us_mean\":%.2f,\"gbps\":%.3f,\"bad_words\":%llu,\"p2p\":[%d,%d]}\n",
                            var.c_str(), n, iters, sync.c_str(), contend, r.us_per_hop, n / r.us_per_hop / 1e3, r.bad, p2p01, p2p10);
                continue;
            }
            const std::string hop_var = var == "peer_enabled" ? "peer_async" : var;
            set_peer(var == "peer_enabled");
            std::vector<double> ab, ba;
            for (int w = 0; w < 20; ++w) { hop_memcpy(ctx, hop_var, 0, 1, n, piece); hop_memcpy(ctx, hop_var, 1, 0, n, piece); }
            for (int it = 0; it < iters; ++it) {
                ab.push_back(hop_memcpy(ctx, hop_var, 0, 1, n, piece));
                ba.push_back(hop_memcpy(ctx, hop_var, 1, 0, n, piece));
            }
            set_peer(false);
            std::vector<double> both(ab);
            both.insert(both.end(), ba.begin(), ba.end());
            Stats s = stats_of(both), sab = stats_of(ab), sba = stats_of(ba);
            std::printf("{\"variant\":\"%s\",\"bytes\":%zu,\"iters\":%d,\"sync\":\"%s\",\"contend\":%d,\"pipe_mib\":%.1f,\"hop_us_med\":%.2f,\"hop_us_p10\":%.2f,\"hop_us_p90\":%.2f,\"ab_us_med\":%.2f,\"ba_us_med\":%.2f,\"gbps_med\":%.3f,\"p2p\":[%d,%d]}\n",
                        var.c_str(), n, iters, sync.c_str(), contend, pipe_mib, s.med, s.p10, s.p90, sab.med, sba.med, n / s.med / 1e3, p2p01, p2p10);
        }
    }
    stop.store(true);
    for (auto& t : cth) t.join();
    return 0;
}
