#include "../../../src/targets/qwen3_8_flash_next/impl/kernels.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

static const int V = 141312, V0 = 70656, V1 = V - V0;
static const char* const kSetName[] = {"normal", "ties", "ties+mask+excl", "all equal", "top64 in rank 1", "top64 in rank 0", "nan, -inf and a mask", "ten candidates", "signed zeros"};
static const int kSets = 9;

struct Data {
    std::vector<float> lg;
    std::vector<unsigned char> valid;
    k::ArgmaxExcl ex;
};

static void make_data(int set, int T, std::mt19937& rng, Data& d) {
    std::normal_distribution<float> nd(0.f, 1.f);
    d.lg.assign(static_cast<std::size_t>(T) * V, 0.f);
    d.valid.clear();
    d.ex = k::ArgmaxExcl{};
    std::vector<int> topA, topB;
    if (set == 1 || set == 2 || set == 8) {
        const int na = set == 8 ? 30 : 20, nb = 200;
        while (static_cast<int>(topA.size()) < na) {
            const int i = static_cast<int>(rng() % V0);
            if (std::find(topA.begin(), topA.end(), i) == topA.end()) topA.push_back(i);
        }
        while (static_cast<int>(topB.size()) < nb) {
            const int i = V0 + static_cast<int>(rng() % V1);
            if (std::find(topB.begin(), topB.end(), i) == topB.end()) topB.push_back(i);
        }
        std::sort(topA.begin(), topA.end());
        std::sort(topB.begin(), topB.end());
    }
    for (int t = 0; t < T; ++t) {
        float* r = d.lg.data() + static_cast<std::size_t>(t) * V;
        for (int i = 0; i < V; ++i) {
            switch (set) {
                case 0: r[i] = 3.f * nd(rng); break;
                case 1:
                case 2: r[i] = -2.f + 0.5f * static_cast<float>(rng() % 8); break;
                case 3: r[i] = 1.f; break;
                case 4:
                case 5: r[i] = 3.f * nd(rng); break;
                case 6: {
                    const unsigned c = rng() % 20;
                    r[i] = c == 0 ? std::numeric_limits<float>::quiet_NaN() : (c == 1 ? -std::numeric_limits<float>::infinity() : 3.f * nd(rng));
                    break;
                }
                case 7: r[i] = 3.f * nd(rng); break;
                case 8: r[i] = i < V0 ? -1.f : ((rng() & 1) ? -0.0f : 0.0f); break;
            }
        }
        for (int i : topA) r[i] = set == 8 ? ((rng() & 1) ? -0.0f : 0.0f) : 2.f;
        for (int i : topB) r[i] = 2.f;
        if (set == 4 || set == 5) {
            const int lo = set == 4 ? V0 : 0, n = set == 4 ? V1 : V0;
            for (int j = 0; j < 70; ++j) r[lo + static_cast<int>(rng() % n)] += 10.f;
        }
    }
    if (set == 2 || set == 6) {
        d.valid.assign(V, 1);
        const unsigned pct = set == 2 ? 70 : 90;
        for (int i = 0; i < V; ++i) d.valid[i] = (rng() % 100) < pct ? 1 : 0;
    }
    if (set == 7) {
        d.valid.assign(V, 0);
        for (int i = V0 - 5; i < V0 + 5; ++i) d.valid[i] = 1;
    }
    if (set == 2) {
        int n = 0;
        for (int i : topA)
            if (n < 4 && d.valid[i]) d.ex.id[n++] = i;
        int nb = 0;
        for (int i : topB)
            if (nb < 4 && d.valid[i]) {
                d.ex.id[n++] = i;
                ++nb;
            }
        d.ex.n = n;
    }
}

template <class T> static T* upload(const void* h, std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T*>(p);
}
template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}

static std::vector<unsigned long long> fetch(const unsigned long long* d, int rows) {
    std::vector<unsigned long long> h(static_cast<std::size_t>(rows) * k::kTopkMax);
    CK(cudaMemcpy(h.data(), d, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    return h;
}

int main(int argc, char** argv) {
    int fault = 0;
    bool timing = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--fault" && i + 1 < argc) fault = std::atoi(argv[++i]);
        else if (a == "--time") timing = true;
        else {
            std::fprintf(stderr, "topk_split_probe: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("topk_split_probe: %s, %d SMs, fault %d\n", prop.name, prop.multiProcessorCount, fault);
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    const int kTs[] = {1, 2, 3, 4, 8}, kKs[] = {1, 2, 5, 20, 63, 64};
    unsigned long long* partW = dalloc<unsigned long long>(static_cast<std::size_t>(k::kMaxT) * k::kTopkBlocks * k::kTopkMax);
    unsigned long long* partA = dalloc<unsigned long long>(static_cast<std::size_t>(k::kMaxT) * k::kTopkBlocks * k::kTopkMax);
    unsigned long long* partB = dalloc<unsigned long long>(static_cast<std::size_t>(k::kMaxT) * k::kTopkBlocks * k::kTopkMax);
    unsigned long long* ref = dalloc<unsigned long long>(static_cast<std::size_t>(k::kMaxT) * k::kTopkMax);
    unsigned long long* keysA = dalloc<unsigned long long>(static_cast<std::size_t>(k::kMaxT) * k::kTopkMax);
    unsigned long long* keysB = dalloc<unsigned long long>(static_cast<std::size_t>(k::kMaxT) * k::kTopkMax);
    unsigned long long* merged = dalloc<unsigned long long>(static_cast<std::size_t>(k::kMaxT) * k::kTopkMax);
    int cells = 0, differs = 0, both = 0, only_a = 0, only_b = 0, shortlists = 0;
    std::mt19937 rng(20261030u);
    for (int set = 0; set < kSets; ++set) {
        for (int T : kTs) {
            Data d;
            make_data(set, T, rng, d);
            std::vector<float> la(static_cast<std::size_t>(T) * V0), lb(static_cast<std::size_t>(T) * V1);
            for (int t = 0; t < T; ++t) {
                std::memcpy(la.data() + static_cast<std::size_t>(t) * V0, d.lg.data() + static_cast<std::size_t>(t) * V, V0 * sizeof(float));
                std::memcpy(lb.data() + static_cast<std::size_t>(t) * V1, d.lg.data() + static_cast<std::size_t>(t) * V + V0, V1 * sizeof(float));
            }
            float* dW = upload<float>(d.lg.data(), d.lg.size());
            float* dA = upload<float>(la.data(), la.size());
            float* dB = upload<float>(lb.data(), lb.size());
            unsigned char* dv = d.valid.empty() ? nullptr : upload<unsigned char>(d.valid.data(), d.valid.size());
            for (int K : kKs) {
                for (int mode = 0; mode < 2; ++mode) {
                    const int row0 = mode == 0 ? 0 : T - 1, rows = mode == 0 ? T : 1;
                    k::topk_rows(dW + static_cast<std::size_t>(row0) * V, rows, V, dv, d.ex, K, partW, ref, s);
                    const int idA = fault == 1 ? V1 : 0, idB = fault == 1 ? 0 : V0;
                    k::topk_rows_part(dA + static_cast<std::size_t>(row0) * V0, rows, V0, idA, dv ? dv + idA : nullptr, d.ex, K, partA, keysA, s);
                    k::ArgmaxExcl exB = d.ex;
                    if (fault == 4) exB = k::ArgmaxExcl{};
                    k::topk_rows_part(dB + static_cast<std::size_t>(row0) * V1, rows, V1, idB, dv ? (fault == 3 ? dv : dv + idB) : nullptr, exB, K, partB, keysB, s);
                    if (fault == 2) CK(cudaMemsetAsync(keysB, 0, static_cast<std::size_t>(rows) * k::kTopkMax * sizeof(unsigned long long), s));
                    k::topk_merge_rows(keysA, keysB, rows, fault == 5 ? std::max(1, K - 1) : K, merged, s);
                    CK(cudaStreamSynchronize(s));
                    const auto hr = fetch(ref, rows), hm = fetch(merged, rows);
                    bool eq = true;
                    int ra = 0, rb = 0, rz = 0;
                    for (int r = 0; r < rows; ++r) {
                        for (int j = 0; j < K; ++j) {
                            const unsigned long long a = hr[static_cast<std::size_t>(r) * k::kTopkMax + j], b = hm[static_cast<std::size_t>(r) * k::kTopkMax + j];
                            if (a != b) eq = false;
                            if (a == 0) {
                                ++rz;
                                continue;
                            }
                            int id;
                            float lgv;
                            if (k::topk_key_decode(a, &id, &lgv)) (id < V0 ? ra : rb)++;
                        }
                    }
                    ++cells;
                    if (ra > 0 && rb > 0) ++both;
                    else if (ra > 0) ++only_a;
                    else if (rb > 0) ++only_b;
                    if (rz > 0) ++shortlists;
                    if (!eq) ++differs;
                    std::printf("  %s set %d T=%d K=%d rows=%d (%s): %d keys from rank 0's ids, %d from rank 1's, %d empty\n", eq ? "equal" : "DIFFERS", set, T, K, rows, kSetName[set], ra, rb, rz);
                }
            }
            if (dv) CK(cudaFree(dv));
            CK(cudaFree(dW));
            CK(cudaFree(dA));
            CK(cudaFree(dB));
        }
    }
    std::printf("cells %d: %d draw candidates from both halves, %d from rank 0 only, %d from rank 1 only, %d have lists shorter than K\n", cells, both, only_a, only_b, shortlists);
    if (timing) {
        std::printf("us per call (T = 1, 4)\n");
        for (int T : {1, 4}) {
            Data d;
            make_data(0, T, rng, d);
            float* dW = upload<float>(d.lg.data(), d.lg.size());
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            auto timeit = [&](auto&& f) {
                for (int i = 0; i < 20; ++i) f();
                CK(cudaEventRecord(e0, s));
                for (int i = 0; i < 200; ++i) f();
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                return 1000.0 * ms / 200.0;
            };
            const double whole = timeit([&] { k::topk_rows(dW, T, V, nullptr, k::ArgmaxExcl{}, 20, partW, ref, s); });
            const double half = timeit([&] { k::topk_rows_part(dW, T, V0, 0, nullptr, k::ArgmaxExcl{}, 20, partA, keysA, s); });
            const double mrg = timeit([&] { k::topk_merge_rows(keysA, keysB, T, 20, merged, s); });
            std::printf("  T=%d  whole row %.2f  one half %.2f  merge %.2f\n", T, whole, half, mrg);
            CK(cudaFree(dW));
        }
    }
    if (both < 100) {
        std::printf("topk_split_probe: COULD NOT JUDGE (premise: only %d of %d cells draw candidates from both halves; at least 100 are needed)\n", both, cells);
        return 2;
    }
    if (differs > 0) {
        std::printf("topk_split_probe: RED (%d of %d cells differ from topk_rows over the whole row)\n", differs, cells);
        return 1;
    }
    std::printf("topk_split_probe: GREEN (%d cells, every key equal to topk_rows over the whole row; %d of them draw candidates from both halves)\n", cells, both);
    return 0;
}
