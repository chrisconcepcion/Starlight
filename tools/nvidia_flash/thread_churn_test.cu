#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "thread_churn_test: %s failed: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

__global__ void bump_k(unsigned* p, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] += 1u;
}

struct Batch {
    cudaEvent_t ev = nullptr;
    bool issued = false;
    int id = -1;
};

struct Prefetch {
    static constexpr int kRing = 32, kBatches = 4;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ring[kRing] = {};
    long ring_rec[kRing];
    long ring_n = 0;
    Batch batch[kBatches];
    std::mutex mu;
    std::condition_variable cv, cv_done;
    std::deque<int> work;
    bool stop = false;
    std::thread th;
    unsigned char* src;
    unsigned char* dst;
    std::size_t bytes;

    Prefetch(unsigned char* s, unsigned char* d, std::size_t n) : src(s), dst(d), bytes(n) {
        CK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        for (auto& b : batch) CK(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming));
        for (auto& e : ring) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        for (long& r : ring_rec) r = -1;
        th = std::thread([this] { run(); });
    }
    void run() {
        CK(cudaSetDevice(0));
        for (;;) {
            int bi;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !work.empty(); });
                if (work.empty()) return;
                bi = work.front();
                work.pop_front();
            }
            Batch& b = batch[bi];
            for (int r = 0; r < 6; ++r) {
                if (ring_n >= 8) {
                    const long wn = ring_n - 8;
                    if (ring_rec[wn % kRing] == wn) (void)cudaEventSynchronize(ring[wn % kRing]);
                }
                CK(cudaMemcpyAsync(dst + std::size_t(r) * (bytes / 6), src + std::size_t(r) * (bytes / 6), bytes / 6, cudaMemcpyHostToDevice, copy_stream));
                (void)cudaEventRecord(ring[ring_n % kRing], copy_stream);
                ring_rec[ring_n % kRing] = ring_n;
                ++ring_n;
            }
            CK(cudaEventRecord(b.ev, copy_stream));
            {
                std::lock_guard<std::mutex> lk(mu);
                b.issued = true;
            }
            cv_done.notify_all();
        }
    }
    void submit(int bi) {
        {
            std::lock_guard<std::mutex> lk(mu);
            batch[bi].issued = false;
            work.push_back(bi);
        }
        cv.notify_one();
    }
    void wait_issued(int bi) {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return batch[bi].issued; });
    }
    ~Prefetch() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        for (auto& b : batch)
            if (b.ev) cudaEventDestroy(b.ev);
        for (auto& e : ring)
            if (e) cudaEventDestroy(e);
        if (copy_stream) cudaStreamDestroy(copy_stream);
    }
};

int main(int argc, char** argv) {
    long iters = 20000;
    std::string mode = "churn";
    int nb = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::atol(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--batches" && i + 1 < argc) nb = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "usage: thread_churn_test [--iters N] [--mode churn|persist|grower] [--batches B]\n"); return 2; }
    }
    if (mode != "churn" && mode != "persist" && mode != "grower") { std::fprintf(stderr, "thread_churn_test: unknown mode %s\n", mode.c_str()); return 2; }
    CK(cudaFree(nullptr));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e_main;
    CK(cudaEventCreateWithFlags(&e_main, cudaEventDisableTiming));
    const std::size_t bytes = 6u << 16;
    unsigned char *hsrc, *ddst;
    unsigned* dcnt;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&hsrc), bytes, cudaHostAllocDefault));
    std::memset(hsrc, 7, bytes);
    CK(cudaMalloc(reinterpret_cast<void**>(&ddst), bytes));
    CK(cudaMalloc(reinterpret_cast<void**>(&dcnt), 4096 * sizeof(unsigned)));
    CK(cudaMemset(dcnt, 0, 4096 * sizeof(unsigned)));

    std::atomic<bool> grow_stop{false};
    std::thread grower;
    if (mode == "grower")
        grower = std::thread([&] {
            cudaSetDevice(0);
            std::vector<void*> held;
            while (!grow_stop.load()) {
                void* p = nullptr;
                if (cudaHostAlloc(&p, 4u << 20, cudaHostAllocDefault) == cudaSuccess) held.push_back(p);
                if (held.size() > 8) { cudaFreeHost(held.front()); held.erase(held.begin()); }
                std::this_thread::sleep_for(std::chrono::microseconds(300));
            }
            for (void* p : held) cudaFreeHost(p);
        });

    std::unique_ptr<Prefetch> pf;
    if (mode == "persist") pf.reset(new Prefetch(hsrc, ddst, bytes));
    const auto t0 = std::chrono::steady_clock::now();
    long launches = 0;
    for (long it = 0; it < iters; ++it) {
        if (mode != "persist") pf.reset(new Prefetch(hsrc, ddst, bytes));
        for (int b = 0; b < nb; ++b) {
            pf->submit(b % Prefetch::kBatches);
            pf->wait_issued(b % Prefetch::kBatches);
            CK(cudaStreamWaitEvent(s, pf->batch[b % Prefetch::kBatches].ev, 0));
            bump_k<<<16, 256, 0, s>>>(dcnt, 4096);
            CK(cudaEventRecord(e_main, s));
            ++launches;
        }
        CK(cudaStreamSynchronize(s));
        if (mode != "persist") { pf.reset(); }
        if ((it & 4095) == 4095) { std::printf("  %ld iterations\n", it + 1); std::fflush(stdout); }
    }
    pf.reset();
    grow_stop = true;
    if (grower.joinable()) grower.join();
    unsigned h[4096];
    CK(cudaMemcpy(h, dcnt, sizeof(h), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < 4096; ++i)
        if (h[i] != static_cast<unsigned>(launches)) { ok = false; break; }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("thread_churn_test: mode=%s iters=%ld launches=%ld %.1f s %s\n", mode.c_str(), iters, launches, sec, ok ? "GREEN" : "RED (the counters disagree)");
    return ok ? 0 : 1;
}
