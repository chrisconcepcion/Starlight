#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sched.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "../../../src/targets/qwen3_8_flash_next/impl/tp_xchg.cuh"

using namespace starlight::flash_next::tpx;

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

__host__ __device__ __forceinline__ float partial_of(int r, uint32_t seq, int i) {
    uint32_t h = seq * 2654435761u ^ (uint32_t)i * 40503u ^ (uint32_t)(r + 1) * 0x9E3779B9u;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    const int e = (int)(h & 15u) - 8;
    const float m = (float)((h >> 4) & 0xFFFFFu) / 1048576.0f - 0.5f;
    return ldexpf(m, e);
}

__global__ void fill_k(float* p, int r, uint32_t seq, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = partial_of(r, seq, i);
}
__global__ void check_k(const float* out, uint32_t seq, int n, unsigned long long* bad) {
    unsigned int b = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float want = partial_of(0, seq, i) + partial_of(1, seq, i);
        if (__float_as_uint(want) != __float_as_uint(out[i])) ++b;
    }
    if (b) atomicAdd(bad, (unsigned long long)b);
}

__host__ __device__ __forceinline__ float half_round(float x) { return __half2float(__float2half_rn(x)); }
__global__ void fill_h_k(uint16_t* p, int r, uint32_t seq, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = __half_as_ushort(__float2half_rn(partial_of(r, seq, i)));
}
__global__ void check_h_k(const float* out, uint32_t seq, int n, unsigned long long* bad) {
    unsigned int b = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float want = half_round(partial_of(0, seq, i)) + half_round(partial_of(1, seq, i));
        if (__float_as_uint(want) != __float_as_uint(out[i])) ++b;
    }
    if (b) atomicAdd(bad, (unsigned long long)b);
}

static cudaError_t xchg(int h16, int fault, const void* mine, float* out, int n, uint32_t seq, int r, const Link& L, cudaStream_t s) {
    if (h16) {
        const uint16_t* m = static_cast<const uint16_t*>(mine);
        return fault == 1 ? tp_xchg_sum_h<1>(m, out, n, seq, r, L, s) : fault == 2 ? tp_xchg_sum_h<2>(m, out, n, seq, r, L, s) : fault == 3 ? tp_xchg_sum_h<3>(m, out, n, seq, r, L, s) : tp_xchg_sum_h<0>(m, out, n, seq, r, L, s);
    }
    const float* m = static_cast<const float*>(mine);
    return fault == 1 ? tp_xchg_sum<1>(m, out, n, seq, r, L, s) : tp_xchg_sum<0>(m, out, n, seq, r, L, s);
}

struct Res { double us = 0; unsigned long long bad[2] = {0, 0}, timeouts = 0; bool ranks_equal = true; };

__global__ void burn_k(float* sink, int iters) {
    float a = 1.0f + (float)threadIdx.x * 1e-6f, b = 0.5f;
    for (int i = 0; i < iters; ++i) { a = fmaf(a, 1.0000001f, b); b = fmaf(b, 0.9999999f, a * 1e-7f); }
    if (a == 12345.678f) sink[blockIdx.x] = a + b;
}
struct Load {
    static constexpr size_t kPiece = 1900544, kRing = 256u << 20;
    static constexpr int kDepth = 64;
    std::atomic<bool> stop{false};
    std::vector<std::thread> th;
    uint8_t* host[2] = {nullptr, nullptr};
    uint8_t* dev[2] = {nullptr, nullptr};
    uint8_t* dev2[2] = {nullptr, nullptr};
    float* sink[2] = {nullptr, nullptr};
    unsigned long long done[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    void start(int bits, int burn_iters) {
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaMalloc((void**)&dev[r], kRing));
            CK(cudaMalloc((void**)&dev2[r], kRing));
            CK(cudaMalloc((void**)&sink[r], sizeof(float) * 4096));
            CK(cudaMemset(dev2[r], 1, kRing));
            if (bits & 1) { CK(cudaMallocHost((void**)&host[r], kRing)); std::memset(host[r], 7, kRing); }
        }
        for (int r = 0; r < 2; ++r) {
            if (bits & 1) th.emplace_back([this, r]() {
                CK(cudaSetDevice(r));
                cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
                cudaEvent_t ev[kDepth];
                for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                size_t off = 0; unsigned long long i = 0;
                while (!stop.load()) {
                    if (i >= (unsigned long long)kDepth) CK(cudaEventSynchronize(ev[i % kDepth]));
                    CK(cudaMemcpyAsync(dev[r] + off, host[r] + off, kPiece, cudaMemcpyHostToDevice, s));
                    CK(cudaEventRecord(ev[i % kDepth], s));
                    off += kPiece; if (off + kPiece > kRing) off = 0;
                    done[0][r] = ++i;
                }
                CK(cudaStreamSynchronize(s));
            });
            if (bits & 2) th.emplace_back([this, r, burn_iters]() {
                CK(cudaSetDevice(r));
                cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
                unsigned long long i = 0;
                while (!stop.load()) {
                    for (int k = 0; k < 8; ++k) { burn_k<<<144, 256, 0, s>>>(sink[r], burn_iters); ++i; }
                    CK(cudaGetLastError());
                    CK(cudaStreamSynchronize(s));
                    done[1][r] = i;
                }
            });
            if (bits & 4) th.emplace_back([this, r]() {
                CK(cudaSetDevice(r));
                cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
                cudaEvent_t ev[kDepth];
                for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                size_t off = 0; unsigned long long i = 0;
                while (!stop.load()) {
                    if (i >= (unsigned long long)kDepth) CK(cudaEventSynchronize(ev[i % kDepth]));
                    CK(cudaMemcpyAsync(dev[r] + off, dev2[r] + (kRing - kPiece - off), kPiece, cudaMemcpyDeviceToDevice, s));
                    CK(cudaEventRecord(ev[i % kDepth], s));
                    off += kPiece; if (off + kPiece > kRing) off = 0;
                    done[2][r] = ++i;
                }
                CK(cudaStreamSynchronize(s));
            });
        }
    }
    void finish() {
        stop.store(true);
        for (auto& t : th) t.join();
        th.clear();
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaDeviceSynchronize()); }
        std::fprintf(stderr, "tp_xchg_probe: load done: uploads %llu/%llu, burn kernels %llu/%llu, d2d copies %llu/%llu (card 0/card 1)\n", done[0][0], done[0][1], done[1][0], done[1][1], done[2][0], done[2][1]);
    }
};

int main(int argc, char** argv) {
    std::string sizes_s = "2560,10240,20480", cpus;
    int checks = 600, iters = 3000, fault = 0, inplace = 0, jitter_us = 150, delay1_ms = 0, hiprio = 0, h16 = 0, split = 0, xblocks = 0, staged = 0, zc = 0, stall1_us = 0, load = 0, burn_iters = 100000, timeout_x = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--sizes") sizes_s = next();
        else if (a == "--load") load = std::atoi(next().c_str());
        else if (a == "--burn-iters") burn_iters = std::atoi(next().c_str());
        else if (a == "--timeout-x") timeout_x = std::max(1, std::atoi(next().c_str()));
        else if (a == "--checks") checks = std::atoi(next().c_str());
        else if (a == "--iters") iters = std::atoi(next().c_str());
        else if (a == "--fault") fault = std::atoi(next().c_str());
        else if (a == "--inplace") inplace = std::atoi(next().c_str());
        else if (a == "--h16") h16 = std::atoi(next().c_str());
        else if (a == "--split") split = std::atoi(next().c_str());
        else if (a == "--staged") staged = std::atoi(next().c_str());
        else if (a == "--zc") zc = std::atoi(next().c_str());
        else if (a == "--stall1-us") stall1_us = std::atoi(next().c_str());
        else if (a == "--xblocks") xblocks = std::atoi(next().c_str());
        else if (a == "--delay1-ms") delay1_ms = std::atoi(next().c_str());
        else if (a == "--hiprio") hiprio = std::atoi(next().c_str());
        else if (a == "--jitter-us") jitter_us = std::atoi(next().c_str());
        else if (a == "--cpu-list") cpus = next();
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (fault < 0 || fault > 3) { std::fprintf(stderr, "--fault must be 0, 1, 2 or 3\n"); return 2; }
    if (fault >= 2 && !staged) { std::fprintf(stderr, "--fault %d is a staged form's RED arm: it needs --staged 1\n", fault); return 2; }
    if (stall1_us > 0 && !staged) { std::fprintf(stderr, "--stall1-us delays the staged forms' read: it needs --staged 1\n"); return 2; }
    if (zc && !staged) { std::fprintf(stderr, "--zc 1 is the staged form's zero-copy sum: it needs --staged 1\n"); return 2; }
    if (staged && !h16) { std::fprintf(stderr, "--staged 1 is the fp16 form: it needs --h16 1\n"); return 2; }
    if (staged && split) { std::fprintf(stderr, "--staged 1 has its own launch form: --split must be 0\n"); return 2; }
    if (h16 && inplace) { std::fprintf(stderr, "--h16 has no in-place form (the sum is fp32, the partial fp16)\n"); return 2; }
    std::vector<int> sizes;
    for (size_t i = 0; i < sizes_s.size();) {
        size_t j = sizes_s.find(',', i);
        sizes.push_back(std::atoi(sizes_s.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { std::fprintf(stderr, "tp_xchg_probe: needs two devices (CUDA_VISIBLE_DEVICES=0,1), sees %d\n", ndev); return 2; }
    const int maxn = *std::max_element(sizes.begin(), sizes.end());
    Channel ch;
    std::string why;
    ch.staged_bulk = staged;
    ch.staged_zc_req = zc;
    ch.read_stall_ns = stall1_us * 1000;
    if (!ch.init(0, 1, h16 ? (maxn + 1) / 2 : maxn, &why)) { std::fprintf(stderr, "tp_xchg_probe: peer access unavailable: %s\n", why.c_str()); return 2; }
    ch.timeout_cycles = kTimeoutCycles * timeout_x;
    ch.split = split;
    if (staged) {
        if (!ch.host_buf[0] || !ch.host_buf[1]) { std::fprintf(stderr, "tp_xchg_probe: the pinned host slots of the staged form could not be allocated\n"); return 2; }
        ch.staged = 1;
        ch.staged_min = 0;
        if (zc) {
            if (!ch.host_peer_dev[0] || !ch.host_peer_dev[1]) { std::fprintf(stderr, "tp_xchg_probe: the pinned host slots cannot be addressed by the devices: no zero-copy form\n"); return 2; }
            ch.staged_zc = 1;
        }
    }
    if (xblocks > 0) ch.xblocks = std::max(1, std::min(kMaxBlocks, xblocks));
    else if (split) ch.xblocks = ch.xblocks_bulk;

    void* part[2]; float* outb[2]; unsigned long long* dbad[2]; cudaStream_t st[2]; cudaEvent_t ev0[2], ev1[2];
    const size_t esz = h16 ? sizeof(uint16_t) : sizeof(float);
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMalloc(&part[r], esz * maxn));
        CK(cudaMalloc((void**)&outb[r], sizeof(float) * maxn));
        CK(cudaMalloc((void**)&dbad[r], sizeof(unsigned long long)));
        if (hiprio) { int lo = 0, hi = 0; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi)); CK(cudaStreamCreateWithPriority(&st[r], cudaStreamNonBlocking, hi)); }
        else CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
        CK(cudaEventCreate(&ev0[r]));
        CK(cudaEventCreate(&ev1[r]));
    }
    auto fill = [&](int r, uint32_t seq, int n, cudaStream_t s) {
        if (h16) fill_h_k<<<(n + 255) / 256, 256, 0, s>>>(static_cast<uint16_t*>(part[r]), r, seq, n);
        else fill_k<<<(n + 255) / 256, 256, 0, s>>>(static_cast<float*>(part[r]), r, seq, n);
    };
    auto check = [&](const float* out, uint32_t seq, int n, unsigned long long* bad, cudaStream_t s) {
        if (h16) check_h_k<<<(n + 255) / 256, 256, 0, s>>>(out, seq, n, bad);
        else check_k<<<(n + 255) / 256, 256, 0, s>>>(out, seq, n, bad);
    };
    auto host_want = [&](uint32_t seq, int i) { return h16 ? half_round(partial_of(0, seq, i)) + half_round(partial_of(1, seq, i)) : partial_of(0, seq, i) + partial_of(1, seq, i); };
    const int quantum = h16 ? 8 : 4;

    uint32_t seq_base = 0;
    int rc = 0;
    Load ld;
    if (load) ld.start(load, burn_iters);
    for (int n : sizes) {
        if (n % 8 || n > maxn || n % quantum) { std::fprintf(stderr, "bad size %d\n", n); return 2; }
        Res res;
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaMemset(dbad[r], 0, sizeof(unsigned long long))); CK(cudaMemset(ch.err[r], 0, 4)); CK(cudaDeviceSynchronize()); }
        {
            std::atomic<int> ready{0}, go{0};
            std::vector<std::thread> th;
            for (int r = 0; r < 2; ++r) th.emplace_back([&, r]() {
                pin_cpus(cpus);
                CK(cudaSetDevice(r));
                std::mt19937 rng(1234u + (unsigned)r * 77u + (unsigned)n);
                const Link L = ch.link(r);
                ready.fetch_add(1);
                while (go.load() == 0) std::this_thread::yield();
                if (r == 1 && delay1_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay1_ms));
                for (int k = 1; k <= checks; ++k) {
                    const uint32_t seq = seq_base + (uint32_t)k;
                    if (jitter_us > 0) { const int j = (int)(rng() % (unsigned)(jitter_us + 1)); if (j) usleep((useconds_t)j); }
                    fill(r, seq, n, st[r]);
                    if (inplace) {
                        CK(xchg(h16, fault, part[r], static_cast<float*>(part[r]), n, seq, r, L, st[r]));
                        check(static_cast<const float*>(part[r]), seq, n, dbad[r], st[r]);
                    } else {
                        CK(xchg(h16, fault, part[r], outb[r], n, seq, r, L, st[r]));
                        check(outb[r], seq, n, dbad[r], st[r]);
                    }
                }
                CK(cudaStreamSynchronize(st[r]));
            });
            while (ready.load() < 2) std::this_thread::yield();
            go.store(1);
            for (auto& t : th) t.join();
        }
        {
            std::vector<float> a(n), b(n);
            CK(cudaSetDevice(0)); CK(cudaMemcpy(a.data(), inplace ? static_cast<float*>(part[0]) : outb[0], sizeof(float) * n, cudaMemcpyDeviceToHost));
            CK(cudaSetDevice(1)); CK(cudaMemcpy(b.data(), inplace ? static_cast<float*>(part[1]) : outb[1], sizeof(float) * n, cudaMemcpyDeviceToHost));
            res.ranks_equal = std::memcmp(a.data(), b.data(), sizeof(float) * n) == 0;
            const uint32_t last = seq_base + (uint32_t)checks;
            for (int i = 0; i < n && res.ranks_equal; ++i) {
                const float want = host_want(last, i);
                uint32_t wu, au; std::memcpy(&wu, &want, 4); std::memcpy(&au, &a[i], 4);
                if (wu != au) res.ranks_equal = false;
            }
        }
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaMemcpy(&res.bad[r], dbad[r], sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            uint32_t e = 0; CK(cudaMemcpy(&e, ch.err[r], 4, cudaMemcpyDeviceToHost));
            if (e & 1u) res.timeouts += 1;
        }
        seq_base += (uint32_t)checks;
        if (!fault && res.timeouts == 0 && stall1_us == 0) {
            for (int pass = 0; pass < 2; ++pass) {
                std::atomic<int> ready{0}, go{0};
                std::vector<std::thread> th;
                float ms[2] = {0, 0};
                const int m = pass == 0 ? 200 : iters;
                const uint32_t base = seq_base;
                for (int r = 0; r < 2; ++r) th.emplace_back([&, r]() {
                    pin_cpus(cpus);
                    CK(cudaSetDevice(r));
                    const Link L = ch.link(r);
                    CK(cudaMemsetAsync(part[r], 0, esz * n, st[r]));
                    CK(cudaStreamSynchronize(st[r]));
                    ready.fetch_add(1);
                    while (go.load() == 0) std::this_thread::yield();
                    CK(cudaEventRecord(ev0[r], st[r]));
                    for (int k = 1; k <= m; ++k) CK(xchg(h16, 0, part[r], inplace ? static_cast<float*>(part[r]) : outb[r], n, base + (uint32_t)k, r, L, st[r]));
                    CK(cudaEventRecord(ev1[r], st[r]));
                    CK(cudaStreamSynchronize(st[r]));
                    CK(cudaEventElapsedTime(&ms[r], ev0[r], ev1[r]));
                });
                while (ready.load() < 2) std::this_thread::yield();
                go.store(1);
                for (auto& t : th) t.join();
                seq_base += (uint32_t)m;
                if (pass == 1) res.us = 1000.0 * 0.5 * (ms[0] + ms[1]) / m;
            }
        }
        const unsigned long long bad = res.bad[0] + res.bad[1];
        std::printf("{\"cell\":\"tp_xchg\",\"form\":\"%s%s%s\",\"elements\":%d,\"bytes\":%zu,\"checks\":%d,\"fault\":%d,\"inplace\":%d,\"jitter_us\":%d,\"stall_us\":%d,\"load\":%d,\"blocks\":%d,\"bad_words\":[%llu,%llu],\"timeouts\":%llu,\"ranks_equal\":%s,\"us_per_exchange\":%.2f}\n",
                    h16 ? "h16" : "f32", staged ? (zc ? (stall1_us ? "_staged_zc_stall" : "_staged_zc") : (stall1_us ? "_staged_stall" : "_staged")) : split ? "_split" : "_fused", load ? "_load" : "", n, esz * n, checks, fault, inplace, jitter_us, stall1_us, load, ch.xblocks, res.bad[0], res.bad[1], res.timeouts, res.ranks_equal ? "true" : "false", res.us);
        std::fflush(stdout);
        if (fault == 0 && (bad != 0 || res.timeouts != 0 || !res.ranks_equal)) rc = 1;
        if (fault != 0 && bad == 0) { std::fprintf(stderr, "tp_xchg_probe: --fault %d was NOT detected at %d elements (bad_words 0): the cell cannot see this defect\n", fault, n); rc = 1; }
        if (fault != 0 && bad != 0) std::fprintf(stderr, "tp_xchg_probe: RED CAPTURED at %d elements: %llu wrong words\n", n, bad);
    }
    if (load) ld.finish();
    if (rc == 0) std::fprintf(stderr, "tp_xchg_probe: %s\n", fault ? "RED CAPTURED at every size (sabotage seen)" : "GREEN: every exchange delivered fl(p0 + p1) to both ranks, bit-identical");
    return rc;
}
