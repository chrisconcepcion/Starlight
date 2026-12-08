#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k3v3_pair.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"

using namespace starlight;
using namespace starlight::ops;

namespace {

constexpr int D        = kGqaHeadDim;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int KC       = kKvarnAttnD * kKvarnAttnG * 3 / 8;
constexpr int VC       = kKvarnAttnD * kKvarnAttnG * 3 / 8;
constexpr int SFields  = 1152;
constexpr int NLayers  = 1;
constexpr int Layer    = 0;

#define CK(call)                                                                                                  \
    do {                                                                                                          \
        const cudaError_t e_ = (call);                                                                            \
        if (e_ != cudaSuccess) {                                                                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);         \
            std::exit(1);                                                                                         \
        }                                                                                                         \
    } while (0)

struct Buf {
    void* p = nullptr;
    explicit Buf(std::size_t bytes) { CK(cudaMalloc(&p, std::max<std::size_t>(bytes, 16))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 1) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) * (2.0 / 16777216.0) - 1.0);
    }
    std::uint8_t byte() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint8_t>((s >> 33) & 0xFF);
    }
};

std::vector<int> parse_list(const char* env, const std::vector<int>& fallback) {
    if (env == nullptr || *env == 0) { return fallback; }
    std::vector<int> out;
    std::string s = env;
    std::size_t at = 0;
    while (at < s.size()) {
        std::size_t comma = s.find(',', at);
        if (comma == std::string::npos) { comma = s.size(); }
        out.push_back(std::atoi(s.substr(at, comma - at).c_str()));
        at = comma + 1;
    }
    return out;
}

struct Cache {
    int kvh = 0, keys = 0, pages = 0;
    std::size_t tail_elems = 0;
    Buf kc, vc, scales, bt, tail_k, tail_v;
    Cache(int kvh_, int keys_, int lanes)
        : kvh(kvh_), keys(keys_), pages((keys_ + PageKeys - 1) / PageKeys + 1), tail_elems((std::size_t)kvh_ * PageKeys * D),
          kc((std::size_t)pages * kvh_ * KC), vc((std::size_t)pages * kvh_ * VC), scales((std::size_t)SFields * NLayers * kvh_ * pages * 2),
          bt((std::size_t)pages * 4 * lanes), tail_k(tail_elems * 2 * lanes), tail_v(tail_elems * 2 * lanes) {
        Rng rng(0x5eed1eu + keys_ + 7 * kvh_);
        std::vector<std::uint8_t> kb((std::size_t)pages * kvh * KC), vb((std::size_t)pages * kvh * VC);
        for (auto& b : kb) { b = rng.byte(); }
        for (auto& b : vb) { b = rng.byte(); }
        CK(cudaMemcpy(kc.p, kb.data(), kb.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(vc.p, vb.data(), vb.size(), cudaMemcpyHostToDevice));
        std::vector<__half> sc((std::size_t)SFields * NLayers * kvh * pages, __float2half(0.0f));
        for (int h = 0; h < kvh; ++h) {
            for (int pg = 0; pg < pages; ++pg) {
                __half* T = sc.data() + (std::size_t)SFields * (Layer + NLayers * (h + kvh * pg));
                for (int d2 = 0; d2 < D; ++d2) {
                    T[d2]       = __float2half(0.03f + 0.02f * rng.next());
                    T[256 + d2] = __float2half(0.6f * rng.next());
                    T[576 + d2] = __float2half(1.0f + 0.5f * rng.next());
                }
                for (int g = 0; g < PageKeys; ++g) {
                    T[512 + g]  = __float2half(1.0f + 0.5f * rng.next());
                    T[832 + g]  = __float2half(0.6f * rng.next());
                    T[1088 + g] = __float2half(0.05f + 0.03f * rng.next());
                }
            }
        }
        CK(cudaMemcpy(scales.p, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
        std::vector<std::int32_t> table((std::size_t)pages * lanes);
        for (int l = 0; l < lanes; ++l)
            for (int i = 0; i < pages; ++i) { table[(std::size_t)l * pages + i] = i; }
        CK(cudaMemcpy(bt.p, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> tail(tail_elems * lanes);
        for (auto& x : tail) { x = __float2bfloat16(rng.next() * 0.5f); }
        CK(cudaMemcpy(tail_k.p, tail.data(), tail.size() * 2, cudaMemcpyHostToDevice));
        for (auto& x : tail) { x = __float2bfloat16(rng.next() * 0.5f); }
        CK(cudaMemcpy(tail_v.p, tail.data(), tail.size() * 2, cudaMemcpyHostToDevice));
    }
};

struct Counters {
    long cells = 0, bytes_compared = 0, mismatches = 0, neutral = 0;
    long mutants_detected = 0, mutants_missed = 0;
    long occupancy_fail = 0;
};
Counters g_c;
bool g_mutate = false;
bool g_verbose = false;

struct Suite {
    std::vector<int> windows, splits;
};

template <typename G, int T, bool MB, bool Masked, int Opt>
void check_shape() {
    constexpr int Wnew = kK3WarpsOf<G, T, Opt>;
    constexpr int KVH  = G::KVHeads, QH = G::QHeads;
    auto knew = &gqa_decode_slice6_kvarn_k3v3_pair_kernel<G, T, Wnew, MB, Masked, Opt>;
    auto kold = &gqa_decode_slice6_kvarn_k5v4_kernel<G, T, 4, MB, Masked, 0, 3, 3>;
    constexpr int dyn_new = kK3PairSmemBytes<G, T, Wnew, Opt>;
    constexpr int dyn_old = kKvarnK3V3StageSmemBytes;
    static_assert(dyn_new <= 46080, "2 CTAs/SM need dynamic smem <= 46,080 B (M-ATT-03)");
    CK(cudaFuncSetAttribute(knew, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_new));
    CK(cudaFuncSetAttribute(kold, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_old));
    int occ_new = 0, occ_old = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_new, knew, Wnew * 32, dyn_new));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_old, kold, 4 * 32, dyn_old));
    cudaFuncAttributes fa{};
    CK(cudaFuncGetAttributes(&fa, knew));
    if (occ_new < 2) {
        std::printf("  OCCUPANCY FAIL geo=%dq/%dkv T=%d MB=%d M=%d opt=%d warps=%d dyn=%d: new kernel %d CTA/SM (< 2; old %d)\n", QH, KVH, T, MB, Masked, Opt, Wnew, dyn_new,
                    occ_new, occ_old);
        ++g_c.occupancy_fail;
    }
    if (g_verbose || fa.localSizeBytes != 0) {
        std::printf("  shape geo=%dq/%dkv T=%d MB=%d M=%d opt=%d warps=%d dyn=%d B regs=%d local=%zu B  CTA/SM new=%d old=%d\n", QH, KVH, T, MB, Masked, Opt, Wnew, dyn_new,
                    fa.numRegs, fa.localSizeBytes, occ_new, occ_old);
    }
}

template <typename G, int T, bool MB, bool Masked, int Opt>
void run_shape(Cache& cache, int window, const std::vector<int>& splits, const std::vector<int>& offsets) {
    constexpr int Wnew = kK3WarpsOf<G, T, Opt>;
    constexpr int KVH  = G::KVHeads, QH = G::QHeads;
    auto knew = &gqa_decode_slice6_kvarn_k3v3_pair_kernel<G, T, Wnew, MB, Masked, Opt>;
    auto kold = &gqa_decode_slice6_kvarn_k5v4_kernel<G, T, 4, MB, Masked, 0, 3, 3>;
    constexpr int dyn_new = kK3PairSmemBytes<G, T, Wnew, Opt>;
    constexpr int dyn_old = kKvarnK3V3StageSmemBytes;
    constexpr int lanes = MB ? 2 : 1;
    {
        const int lane_window[2] = {window, window > 37 + 1 ? window - 37 : window};
        for (int off : offsets) {
            for (int S : splits) {
                std::vector<std::int32_t> pos((std::size_t)lanes * T), packed(lanes), tails(lanes);
                for (int l = 0; l < lanes; ++l) {
                    const int newest = lane_window[l] - 1 - off;
                    for (int t = 0; t < T; ++t) { pos[(std::size_t)l * T + t] = newest - (T - 1) + t; }
                    packed[l] = lane_window[l] / PageKeys;
                    tails[l]  = lane_window[l] % PageKeys;
                }
                const int vmodes = Masked ? 3 : 1;
                for (int vmode = 0; vmode < vmodes; ++vmode) {
                    std::vector<std::int32_t> valid(lanes, 0);
                    for (int l = 0; l < lanes; ++l) valid[l] = vmode == 0 ? T : (vmode == 1 ? std::max(T - 1, 0) : 0);
                    const std::size_t acc_n = (std::size_t)D * QH * T * S * lanes, st_n = (std::size_t)QH * T * S * lanes;
                    Buf dq((std::size_t)D * QH * T * lanes * 2), dpos(pos.size() * 4), dvalid(lanes * 4), dpacked(lanes * 4), dtail(lanes * 4);
                    Buf acc_o(acc_n * 2), m_o(st_n * 4), l_o(st_n * 4), acc_n_(acc_n * 2), m_n(st_n * 4), l_n(st_n * 4);
                    Rng rng(0xabcdefu + window + 31 * T + 977 * S + off);
                    std::vector<__nv_bfloat16> act((std::size_t)D * QH * T * lanes);
                    for (auto& x : act) { x = __float2bfloat16(rng.next() * 0.5f); }
                    CK(cudaMemcpy(dq.p, act.data(), act.size() * 2, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dpos.p, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dvalid.p, valid.data(), lanes * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dpacked.p, packed.data(), lanes * 4, cudaMemcpyHostToDevice));
                    const bool publish_tails = ((window + S + T) & 1) != 0;
                    CK(cudaMemcpy(dtail.p, tails.data(), lanes * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemset(acc_o.p, 0xCD, acc_n * 2));
                    CK(cudaMemset(m_o.p, 0xCD, st_n * 4));
                    CK(cudaMemset(l_o.p, 0xCD, st_n * 4));
                    CK(cudaMemset(acc_n_.p, 0xCD, acc_n * 2));
                    CK(cudaMemset(m_n.p, 0xCD, st_n * 4));
                    CK(cudaMemset(l_n.p, 0xCD, st_n * 4));
                    const float* scales_layer = reinterpret_cast<const float*>(static_cast<const __half*>(cache.scales.p) + (std::size_t)Layer * SFields);
                    const int sp = packed[0], st = tails[0];
                    const float scale     = 0.25f;
                    const float scale_new = g_mutate ? std::nextafter(scale, 1e30f) : scale;
                    const dim3 grid(KVH, S, MB ? lanes : 1);
                    std::vector<std::int32_t> rows(lanes);
                    for (int l = 0; l < lanes; ++l) rows[l] = l;
                    Buf drows(lanes * 4);
                    CK(cudaMemcpy(drows.p, rows.data(), lanes * 4, cudaMemcpyHostToDevice));
                    auto launch = [&](auto kern, int warps, int dyn, __nv_bfloat16* pacc, float* pm, float* pl, float sc_) {
                        kern<<<grid, warps * 32, dyn>>>(
                            static_cast<const __nv_bfloat16*>(dq.p), static_cast<const std::int32_t*>(dpos.p), static_cast<const std::uint8_t*>(cache.kc.p),
                            static_cast<const std::uint8_t*>(cache.vc.p), scales_layer, SFields * NLayers, cache.pages,
                            static_cast<const std::int32_t*>(cache.bt.p), Masked ? static_cast<const std::int32_t*>(dvalid.p) : nullptr,
                            MB ? static_cast<const std::int32_t*>(drows.p) : nullptr, cache.pages, T, T, 0, window + 8, sc_,
                            static_cast<const __nv_bfloat16*>(cache.tail_k.p), static_cast<const __nv_bfloat16*>(cache.tail_v.p), sp, st,
                            MB ? static_cast<const std::int32_t*>(dpacked.p) : nullptr,
                            (MB && publish_tails) ? static_cast<const std::int32_t*>(dtail.p) : nullptr, (int)cache.tail_elems, pacc, pm, pl,
                            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), static_cast<std::uint8_t*>(nullptr),
                            static_cast<__nv_bfloat16*>(nullptr), 0, false);
                    };
                    launch(kold, 4, dyn_old, static_cast<__nv_bfloat16*>(acc_o.p), static_cast<float*>(m_o.p), static_cast<float*>(l_o.p), scale);
                    launch(knew, Wnew, dyn_new, static_cast<__nv_bfloat16*>(acc_n_.p), static_cast<float*>(m_n.p), static_cast<float*>(l_n.p), scale_new);
                    CK(cudaGetLastError());
                    CK(cudaDeviceSynchronize());
                    std::vector<std::uint8_t> ao(acc_n * 2), an(acc_n * 2), mo(st_n * 4), mn(st_n * 4), lo(st_n * 4), ln(st_n * 4);
                    CK(cudaMemcpy(ao.data(), acc_o.p, ao.size(), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(an.data(), acc_n_.p, an.size(), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(mo.data(), m_o.p, mo.size(), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(mn.data(), m_n.p, mn.size(), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(lo.data(), l_o.p, lo.size(), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(ln.data(), l_n.p, ln.size(), cudaMemcpyDeviceToHost));
                    const bool da = std::memcmp(ao.data(), an.data(), ao.size()) != 0, dm = std::memcmp(mo.data(), mn.data(), mo.size()) != 0,
                               dl = std::memcmp(lo.data(), ln.data(), lo.size()) != 0;
                    bool any_real = false;
                    for (std::size_t i = 0; i < st_n && !any_real; ++i) {
                        std::uint32_t bits;
                        std::memcpy(&bits, &mo[i * 4], 4);
                        float v;
                        std::memcpy(&v, &mo[i * 4], 4);
                        any_real = bits != 0xCDCDCDCDu && std::isfinite(v);
                    }
                    ++g_c.cells;
                    g_c.bytes_compared += (long)(ao.size() + mo.size() + lo.size());
                    if (!any_real) { ++g_c.neutral; }
                    if (g_mutate) {
                        if (!any_real) continue;
                        if (da || dm || dl) {
                            ++g_c.mutants_detected;
                        } else {
                            ++g_c.mutants_missed;
                            std::printf("  MUTANT SURVIVED geo=%dq/%dkv T=%d MB=%d M=%d opt=%d window=%d off=%d S=%d vmode=%d\n", QH, KVH, T, MB, Masked, Opt, window, off, S, vmode);
                        }
                        continue;
                    }
                    if (da || dm || dl) {
                        ++g_c.mismatches;
                        std::size_t first = 0;
                        for (; first < ao.size() && ao[first] == an[first]; ++first) {}
                        std::printf("  MISMATCH geo=%dq/%dkv T=%d MB=%d M=%d opt=%d window=%d off=%d S=%d vmode=%d : acc=%d m=%d l=%d (first acc byte %zu)\n", QH, KVH, T, MB, Masked,
                                    Opt, window, off, S, vmode, (int)da, (int)dm, (int)dl, first);
                        if (g_c.mismatches > 40) {
                            std::printf("  ... too many mismatches, stopping\n");
                            std::exit(1);
                        }
                    }
                }
            }
        }
    }
}

template <typename G, int T, int Opt>
void run_t_opt(Cache& cache, int window, const Suite& suite, const std::vector<int>& offsets) {
    run_shape<G, T, false, false, Opt>(cache, window, suite.splits, offsets);
    run_shape<G, T, true, false, Opt>(cache, window, suite.splits, offsets);
    run_shape<G, T, false, true, Opt>(cache, window, suite.splits, offsets);
    run_shape<G, T, true, true, Opt>(cache, window, suite.splits, offsets);
}

template <typename G, int T>
inline constexpr bool kRunFourTiles = (T == 1 || T == 4 || T >= 6);

template <typename G, int T>
void run_t(Cache& cache, int window, const Suite& suite, const std::vector<int>& offsets) {
    run_t_opt<G, T, 0>(cache, window, suite, offsets);
    if constexpr (kK3Warps<G, T> == 4) run_t_opt<G, T, kK3FastDequant>(cache, window, suite, offsets);
    if constexpr (kRunFourTiles<G, T>) run_t_opt<G, T, (kK3FastDequant | kK3FourTiles)>(cache, window, suite, offsets);
}

template <typename G, int T, int Opt>
void check_t_opt() {
    check_shape<G, T, false, false, Opt>();
    check_shape<G, T, true, false, Opt>();
    check_shape<G, T, false, true, Opt>();
    check_shape<G, T, true, true, Opt>();
}

template <typename G, int T>
void check_t() {
    check_t_opt<G, T, 0>();
    if constexpr (kK3Warps<G, T> == 4) check_t_opt<G, T, kK3FastDequant>();
    if constexpr (kRunFourTiles<G, T>) check_t_opt<G, T, (kK3FastDequant | kK3FourTiles)>();
}

template <typename G>
void run_geo(const char* name, const Suite& suite, const std::vector<int>& offsets) {
    std::printf("== geometry %s (%dq/%dkv group %d) ==\n", name, G::QHeads, G::KVHeads, G::GroupSize);
    check_t<G, 1>(); check_t<G, 2>(); check_t<G, 3>(); check_t<G, 4>(); check_t<G, 5>(); check_t<G, 6>(); check_t<G, 7>(); check_t<G, 8>();
    long before = g_c.cells;
    for (int window : suite.windows) {
        Cache cache(G::KVHeads, std::max(window, 1) + 8, 2);
        run_t<G, 1>(cache, window, suite, offsets);
        run_t<G, 2>(cache, window, suite, offsets);
        run_t<G, 3>(cache, window, suite, offsets);
        run_t<G, 4>(cache, window, suite, offsets);
        run_t<G, 5>(cache, window, suite, offsets);
        run_t<G, 6>(cache, window, suite, offsets);
        run_t<G, 7>(cache, window, suite, offsets);
        run_t<G, 8>(cache, window, suite, offsets);
    }
    std::printf("   %ld launches compared\n", g_c.cells - before);
}

}

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs == 0) {
        std::printf("no CUDA device: SKIP\n");
        return 77;
    }
    g_mutate  = std::getenv("K3_PAIR_MUTATE") != nullptr && std::atoi(std::getenv("K3_PAIR_MUTATE")) != 0;
    g_verbose = std::getenv("K3_PAIR_VERBOSE") != nullptr;
    const bool is_long = std::getenv("K3_PAIR_LONG") != nullptr && std::atoi(std::getenv("K3_PAIR_LONG")) != 0;
    Suite suite;
    std::vector<int> offsets = {0, 9};
    if (is_long) {
        suite.windows = parse_list(std::getenv("K3_PAIR_WINDOWS"), {110001, 244000});
        suite.splits  = parse_list(std::getenv("K3_PAIR_SPLITS"), {54, 85});
        offsets       = {0};
    } else {
        suite.windows = parse_list(std::getenv("K3_PAIR_WINDOWS"),
                                   {0, 1, 7, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 200, 1000, 4096, 4097, 8191, 10003});
        suite.splits  = parse_list(std::getenv("K3_PAIR_SPLITS"), {1, 3, 17});
    }
    const char* geos_env = std::getenv("K3_PAIR_GEOS");
    const std::string geos = geos_env != nullptr ? geos_env : "tp1,tp2,tp4";
    if (geos.find("tp1") != std::string::npos) run_geo<Gqa27Geometry>("tp1", suite, offsets);
    if (geos.find("tp2") != std::string::npos) run_geo<Gqa27TpGeometry>("tp2", suite, offsets);
    if (geos.find("tp4") != std::string::npos) run_geo<Gqa27Tp4Geometry>("tp4", suite, offsets);
    std::printf("launches=%ld (neutral %ld) bytes_compared=%ld mismatches=%ld occupancy_fail=%ld\n", g_c.cells, g_c.neutral, g_c.bytes_compared, g_c.mismatches,
                g_c.occupancy_fail);
    if (g_mutate) {
        const bool ok = g_c.mutants_missed == 0 && g_c.mutants_detected > 0;
        std::printf("=== MUTATION SELF-CHECK %s: %ld mutants detected, %ld mutants SURVIVED ===\n", ok ? "PASS" : "FAIL", g_c.mutants_detected, g_c.mutants_missed);
        return ok ? 0 : 1;
    }
    const bool ok = g_c.mismatches == 0 && g_c.occupancy_fail == 0 && g_c.cells > 0;
    std::printf("=== K3V3 PAIR IDENTITY %s: %ld launches, %ld bytes compared, %ld mismatches, %ld occupancy failures ===\n", ok ? "PASS" : "FAIL", g_c.cells,
                g_c.bytes_compared, g_c.mismatches, g_c.occupancy_fail);
    return ok ? 0 : 1;
}
