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

#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_decode_slice5_i4.cuh"
#include "ref/gqa_decode_slice5_i4_ref.cuh"

using namespace starlight::ops;

#define CK(call)                                                                                              \
    do {                                                                                                      \
        const cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
            std::exit(2);                                                                                     \
        }                                                                                                     \
    } while (0)

namespace {

constexpr int D        = kGqaHeadDim;
constexpr int PageKeys = 1 << kPagedKVPageShift;
constexpr int CodeRow  = D / 2;
constexpr int Groups   = kGqaKvQuantGroups;

struct Rng {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint32_t>(s >> 33);
    }
    float uni() { return (static_cast<int>(next() & 0xffff) - 32768) / 32768.0f; }
};

__half make_scale(Rng& r) {
    const std::uint32_t k = r.next() % 100;
    float v;
    if (k < 3) { v = 0.0f; }
    else if (k < 8) { v = 6.0e-8f * static_cast<float>(1 + (r.next() % 1000)); }
    else if (k < 14) { v = 1.0e-4f + 1.0e-3f * (r.next() & 0xff) / 255.0f; }
    else if (k < 20) { v = 1.0f + 7.0f * (r.next() & 0xff) / 255.0f; }
    else { v = 0.01f + 0.14f * (r.next() & 0xff) / 255.0f; }
    return __float2half(v);
}

struct Host {
    int pages = 0, batch = 1;
    std::vector<std::uint8_t> ck, cv;
    std::vector<__half> sk, sv;
    std::vector<std::int32_t> table, table_rows, pos, valid;
    std::vector<__nv_bfloat16> q, in_k, in_v;
};

template <typename G>
Host make_host(int T, int window, int batch, int vmode, float qmag, std::uint64_t seed) {
    Host h;
    Rng r{seed * 0x9e3779b97f4a7c15ull + 12345u};
    h.batch = batch;
    h.pages = (window + 8 + PageKeys - 1) / PageKeys + 1;
    const int phys_pages = h.pages * batch;
    const std::size_t code_bytes  = static_cast<std::size_t>(CodeRow) * PageKeys * G::KVHeads * phys_pages;
    const std::size_t scale_elems = static_cast<std::size_t>(Groups) * PageKeys * G::KVHeads * phys_pages;
    h.ck.resize(code_bytes);
    h.cv.resize(code_bytes);
    for (auto& x : h.ck) { x = static_cast<std::uint8_t>(r.next()); }
    for (auto& x : h.cv) { x = static_cast<std::uint8_t>(r.next()); }
    h.sk.resize(scale_elems);
    h.sv.resize(scale_elems);
    for (auto& x : h.sk) { x = make_scale(r); }
    for (auto& x : h.sv) { x = make_scale(r); }
    const std::size_t cols = static_cast<std::size_t>(batch) * T;
    h.q.resize(cols * G::QHeads * D);
    for (auto& x : h.q) { x = __float2bfloat16(qmag * r.uni()); }
    h.in_k.resize(cols * G::KVHeads * D);
    h.in_v.resize(cols * G::KVHeads * D);
    for (auto& x : h.in_k) { x = __float2bfloat16(r.uni()); }
    for (auto& x : h.in_v) { x = __float2bfloat16(r.uni()); }
    h.table.resize(static_cast<std::size_t>(batch) * h.pages);
    h.table_rows.resize(batch);
    for (int b = 0; b < batch; ++b) {
        std::int32_t* row = &h.table[static_cast<std::size_t>(b) * h.pages];
        for (int p = 0; p < h.pages; ++p) { row[p] = p; }
        for (int p = h.pages - 1; p > 0; --p) { std::swap(row[p], row[r.next() % (p + 1)]); }
        for (int p = 0; p < h.pages; ++p) { row[p] += b * h.pages; }
        h.table_rows[b] = b;
    }
    h.pos.resize(cols);
    h.valid.resize(batch);
    for (int b = 0; b < batch; ++b) {
        const int wb = std::max(T + 1, window - 37 * b);
        for (int t = 0; t < T; ++t) { h.pos[static_cast<std::size_t>(b) * T + t] = wb - T + t; }
        int v = T;
        if (b == 0 && vmode == 1) { v = std::max(1, T - 1); }
        if (b == 0 && vmode == 2) { v = 0; }
        h.valid[b] = v;
    }
    return h;
}

struct Dev {
    __nv_bfloat16* q = nullptr; __nv_bfloat16* in_k = nullptr; __nv_bfloat16* in_v = nullptr;
    std::int32_t* pos = nullptr; std::int32_t* valid = nullptr; std::int32_t* table = nullptr; std::int32_t* rows = nullptr;
    std::uint8_t* ck = nullptr; std::uint8_t* cv = nullptr; __half* sk = nullptr; __half* sv = nullptr;
    __nv_bfloat16* pacc = nullptr; float* pm = nullptr; float* pl = nullptr;
    std::size_t code_bytes = 0, scale_elems = 0, acc_elems = 0, stat_elems = 0;
};

template <typename T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <typename G>
Dev make_dev(const Host& h, int T, int splits) {
    Dev d;
    d.q = upload(h.q); d.in_k = upload(h.in_k); d.in_v = upload(h.in_v);
    d.pos = upload(h.pos); d.valid = upload(h.valid); d.table = upload(h.table); d.rows = upload(h.table_rows);
    d.ck = upload(h.ck); d.cv = upload(h.cv); d.sk = upload(h.sk); d.sv = upload(h.sv);
    d.code_bytes = h.ck.size();
    d.scale_elems = h.sk.size();
    d.acc_elems = static_cast<std::size_t>(h.batch) * D * G::QHeads * T * splits;
    d.stat_elems = static_cast<std::size_t>(h.batch) * G::QHeads * T * splits;
    CK(cudaMalloc(&d.pacc, d.acc_elems * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d.pm, d.stat_elems * sizeof(float)));
    CK(cudaMalloc(&d.pl, d.stat_elems * sizeof(float)));
    return d;
}

void free_dev(Dev& d) {
    cudaFree(d.q); cudaFree(d.in_k); cudaFree(d.in_v); cudaFree(d.pos); cudaFree(d.valid); cudaFree(d.table); cudaFree(d.rows);
    cudaFree(d.ck); cudaFree(d.cv); cudaFree(d.sk); cudaFree(d.sv); cudaFree(d.pacc); cudaFree(d.pm); cudaFree(d.pl);
}

void reset_state(const Host& h, const Dev& d) {
    CK(cudaMemcpy(d.ck, h.ck.data(), h.ck.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.cv, h.cv.data(), h.cv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.sk, h.sk.data(), h.sk.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.sv, h.sv.data(), h.sv.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemset(d.pacc, 0xAB, d.acc_elems * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d.pm, 0xAB, d.stat_elems * sizeof(float)));
    CK(cudaMemset(d.pl, 0xAB, d.stat_elems * sizeof(float)));
}

struct Out {
    std::vector<std::uint8_t> acc, m, l, ck, cv, sk, sv;
};

template <typename G, int T, bool MB, bool Masked, bool Live, int Opt, typename Input>
void launch_kernel(const Dev& d, int pages, int batch, int splits, float scale, Input input) {
    const dim3 grid(G::KVHeads, splits, batch);
    const std::int32_t* valid = Masked ? d.valid : nullptr;
    const std::int32_t* rows  = MB ? d.rows : nullptr;
    if constexpr (Live) {
        constexpr int Wc   = kI4Warps<G, T>;
        constexpr int smem = kI4SmemBytes<G, T, Wc>;
        auto kernel = &gqa_decode_slice5_i4_kernel<G, T, Wc, MB, Masked, Input, Opt>;
        static bool configured = false;
        if (!configured) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            configured = true;
        }
        kernel<<<grid, Wc * 32, smem>>>(d.q, input, d.pos, d.ck, d.cv, d.sk, d.sv, d.table, valid, rows, pages, T, T, 0,
                                        pages * PageKeys, scale, d.pacc, d.pm, d.pl, nullptr, nullptr, nullptr);
    } else {
        constexpr int Wc   = 4;
        constexpr int smem = kI4RefSmemBytes<Wc * 16, 32, Wc, kI4StagedPageIds>;
        auto kernel = &gqa_decode_slice5_i4_ref_kernel<G, T, Wc, MB, Masked, Input>;
        static bool configured = false;
        if (!configured) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            configured = true;
        }
        kernel<<<grid, Wc * 32, smem>>>(d.q, input, d.pos, d.ck, d.cv, d.sk, d.sv, d.table, valid, rows, pages, T, T, 0,
                                        pages * PageKeys, scale, d.pacc, d.pm, d.pl, nullptr, nullptr, nullptr);
    }
    CK(cudaGetLastError());
}

template <typename V>
void fetch(std::vector<std::uint8_t>& out, const V* dev, std::size_t elems) {
    out.resize(elems * sizeof(V));
    CK(cudaMemcpy(out.data(), dev, out.size(), cudaMemcpyDeviceToHost));
}

template <typename G, int T, bool MB, bool Masked, bool Append, bool Live, int Opt>
Out run_once(const Host& h, const Dev& d, int splits, float scale) {
    reset_state(h, d);
    if constexpr (Append) {
        launch_kernel<G, T, MB, Masked, Live, Opt>(d, h.pages, h.batch, splits, scale, GqaAppendInput{d.in_k, d.in_v});
    } else {
        launch_kernel<G, T, MB, Masked, Live, Opt>(d, h.pages, h.batch, splits, scale, GqaCachedInput{});
    }
    CK(cudaDeviceSynchronize());
    Out o;
    fetch(o.acc, d.pacc, d.acc_elems);
    fetch(o.m, d.pm, d.stat_elems);
    fetch(o.l, d.pl, d.stat_elems);
    if constexpr (Append) {
        fetch(o.ck, d.ck, d.code_bytes);
        fetch(o.cv, d.cv, d.code_bytes);
        fetch(o.sk, d.sk, d.scale_elems);
        fetch(o.sv, d.sv, d.scale_elems);
    }
    return o;
}

std::size_t count_diff(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b, std::size_t* first) {
    std::size_t n = 0;
    if (a.size() != b.size()) { *first = 0; return a.size() + b.size() + 1; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (n == 0) { *first = i; }
            ++n;
        }
    }
    return n;
}

struct Suite {
    std::vector<int> windows;
    std::vector<int> splits;
    bool two_scales = true;
    bool mutate = false;
};

int g_launches = 0, g_failures = 0, g_cells = 0, g_cells_failed = 0, g_mutants_detected = 0, g_mutants_missed = 0;

template <typename G, int T, bool MB, bool Masked, bool Append, int Opt = kI4DefaultOpt<G, T>>
void cell(const char* geo, const Suite& suite) {
    constexpr int Wc = kI4Warps<G, T>;
    constexpr int Wpm = Wc / kI4RowTiles<G, T>;
    int launches = 0, failures = 0;
    const int batch = MB ? 2 : 1;
    const int vmodes = Masked ? 3 : 1;
    for (int window : suite.windows) {
        const int w = std::max(window, T + 40);
        for (int si = 0; si < (suite.two_scales ? 2 : 1); ++si) {
            const float qmag = si == 0 ? 0.5f : 6.0f;
            const float scale = si == 0 ? 1.0f / 16.0f : 0.5f;
            for (int vmode = 0; vmode < vmodes; ++vmode) {
                const Host h = make_host<G>(T, w, batch, vmode, qmag, 1000003ull * T + 7919ull * w + 17ull * si + vmode);
                for (int splits : suite.splits) {
                    Dev d = make_dev<G>(h, T, splits);
                    const Out a = run_once<G, T, MB, Masked, Append, false, 0>(h, d, splits, scale);
                    const float live_scale = suite.mutate ? std::nextafter(scale, 1e30f) : scale;
                    const Out b = run_once<G, T, MB, Masked, Append, true, Opt>(h, d, splits, live_scale);
                    ++launches;
                    std::size_t first = 0;
                    const std::size_t da = count_diff(a.acc, b.acc, &first);
                    const std::size_t dm = count_diff(a.m, b.m, &first);
                    const std::size_t dl = count_diff(a.l, b.l, &first);
                    const std::size_t dc = Append ? count_diff(a.ck, b.ck, &first) + count_diff(a.cv, b.cv, &first) +
                                                        count_diff(a.sk, b.sk, &first) + count_diff(a.sv, b.sv, &first)
                                                  : 0;
                    bool wrote = false;
                    for (std::uint8_t x : b.acc) { if (x != 0xAB) { wrote = true; break; } }
                    if (suite.mutate) {
                        const bool neutral_only = (vmode == 2 && !MB && Masked);
                        if (!neutral_only) { if (da + dm + dl != 0) { ++g_mutants_detected; } else { ++g_mutants_missed; ++failures; } }
                    } else if (da + dm + dl + dc != 0 || !wrote) {
                        ++failures;
                        if (failures <= 3) {
                            std::fprintf(stderr,
                                         "  MISMATCH %s T=%d mb=%d masked=%d append=%d opt=%d window=%d splits=%d scale=%g vmode=%d: acc %zu m %zu l %zu cache %zu bytes differ%s\n",
                                         geo, T, MB, Masked, Append, Opt, w, splits, scale, vmode, da, dm, dl, dc,
                                         wrote ? "" : " (live kernel wrote NOTHING)");
                        }
                    }
                    free_dev(d);
                }
            }
        }
    }
    ++g_cells;
    g_launches += launches;
    g_failures += failures;
    if (failures != 0) { ++g_cells_failed; }
    std::printf("[%s] %-4s T=%d mb=%d masked=%d append=%d opt=%2d (Wc=%d Wpm=%d smem=%d B): %d launches %s%s\n",
                failures == 0 ? "PASS" : "FAIL", geo, T, MB, Masked, Append, Opt, Wc, Wpm, kI4SmemBytes<G, T, Wc>, launches - failures,
                suite.mutate ? "flagged by the comparison (mutation: scale + 1 ulp)" : "bit-identical to the frozen pre-pairing kernel",
                failures == 0 ? "" : (suite.mutate ? "  <-- A MUTANT SURVIVED: the comparison cannot fail" : "  <-- NOT IDENTICAL"));
    std::fflush(stdout);
}

using Tp1 = Gqa27Geometry;
using Tp2 = Gqa27TpGeometry;
using G35 = Gqa35Geometry;

std::vector<int> env_list(const char* name, std::vector<int> fallback) {
    const char* e = std::getenv(name);
    if (e == nullptr || *e == '\0') { return fallback; }
    std::vector<int> v;
    for (const char* p = e; *p != '\0';) {
        v.push_back(std::atoi(p));
        while (*p != '\0' && *p != ',') { ++p; }
        if (*p == ',') { ++p; }
    }
    return v;
}

}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    const bool long_pass = std::getenv("I4_PAIR_LONG") != nullptr && std::atoi(std::getenv("I4_PAIR_LONG")) != 0;
    const bool mutate = std::getenv("I4_PAIR_MUTATE") != nullptr && std::atoi(std::getenv("I4_PAIR_MUTATE")) != 0;
    std::printf("=== q4_0 decode attention: paired-warp kernel vs frozen pre-pairing kernel (bit identity)%s%s ===\n",
                long_pass ? " [LONG windows]" : "", mutate ? " [MUTATION self-check: the live scale is nudged by one ulp, every launch must be flagged]" : "");

    if (long_pass) {
        Suite s1{env_list("I4_PAIR_WINDOWS", {110001, 244000}), {18}, false, mutate};
        Suite s2{env_list("I4_PAIR_WINDOWS", {110001, 244000}), {170}, false, mutate};
        cell<Tp1, 1, false, false, false>("TP1", s1);
        cell<Tp1, 2, false, false, false>("TP1", s1);
        cell<Tp1, 4, false, false, false>("TP1", s1);
        cell<Tp1, 6, false, false, false>("TP1", s1);
        cell<Tp1, 8, false, false, false>("TP1", s1);
        cell<Tp2, 1, false, false, false>("TP2", s2);
        cell<Tp2, 4, false, false, false>("TP2", s2);
        cell<Tp2, 6, false, false, false>("TP2", s2);
    } else {
        const Suite s{env_list("I4_PAIR_WINDOWS", {0, 63, 64, 65, 129, 1000, 4097, 20001}), env_list("I4_PAIR_SPLITS", {1, 5, 18}), true, mutate};
        cell<Tp1, 1, false, false, false>("TP1", s);
        cell<Tp1, 1, false, true, true>("TP1", s);
        cell<Tp1, 2, false, false, false>("TP1", s);
        cell<Tp1, 2, false, true, true>("TP1", s);
        cell<Tp1, 3, false, false, false>("TP1", s);
        cell<Tp1, 3, false, true, true>("TP1", s);
        cell<Tp1, 4, false, false, false>("TP1", s);
        cell<Tp1, 4, false, true, true>("TP1", s);
        cell<Tp1, 5, false, false, false>("TP1", s);
        cell<Tp1, 5, false, true, true>("TP1", s);
        cell<Tp1, 6, false, false, false>("TP1", s);
        cell<Tp1, 6, false, true, true>("TP1", s);
        cell<Tp1, 7, false, false, false>("TP1", s);
        cell<Tp1, 7, false, true, true>("TP1", s);
        cell<Tp1, 8, false, false, false>("TP1", s);
        cell<Tp1, 8, false, true, true>("TP1", s);
        cell<Tp1, 1, true, false, false>("TP1", s);
        cell<Tp1, 4, true, true, true>("TP1", s);
        cell<Tp1, 6, true, false, false>("TP1", s);
        cell<Tp1, 6, true, true, true>("TP1", s);
        cell<Tp1, 1, false, false, false, 0>("TP1", s);
        cell<Tp1, 1, false, false, false, kI4FastDequant | kI4MaskSkip | kI4AlphaSkip | kI4PStore | kI4PHoist>("TP1", s);
        cell<Tp1, 4, false, false, false, 0>("TP1", s);
        cell<Tp1, 4, false, false, false, kI4FastDequant>("TP1", s);
        cell<Tp1, 4, false, false, false, kI4FastDequant | kI4MaskSkip>("TP1", s);
        cell<Tp1, 4, false, false, false, kI4FastDequant | kI4AlphaSkip>("TP1", s);
        cell<Tp1, 4, false, false, false, kI4FastDequant | kI4PStore>("TP1", s);
        cell<Tp1, 4, false, false, false, kI4FastDequant | kI4MaskSkip | kI4AlphaSkip | kI4PStore | kI4PHoist>("TP1", s);
        cell<Tp1, 4, false, true, true, kI4FastDequant | kI4MaskSkip | kI4AlphaSkip | kI4PStore>("TP1", s);
        cell<Tp1, 6, false, false, false, 0>("TP1", s);
        cell<Tp1, 6, false, false, false, kI4FastDequant | kI4AlphaSkip>("TP1", s);
        cell<Tp1, 6, false, false, false, kI4FastDequant | kI4MaskSkip | kI4AlphaSkip | kI4PStore>("TP1", s);
        cell<Tp2, 1, false, false, false>("TP2", s);
        cell<Tp2, 1, false, true, true>("TP2", s);
        cell<Tp2, 2, false, false, false>("TP2", s);
        cell<Tp2, 3, false, true, true>("TP2", s);
        cell<Tp2, 4, false, false, false>("TP2", s);
        cell<Tp2, 4, false, true, true>("TP2", s);
        cell<Tp2, 5, false, false, false>("TP2", s);
        cell<Tp2, 6, false, false, false>("TP2", s);
        cell<Tp2, 6, false, true, true>("TP2", s);
        cell<Tp2, 4, true, true, true>("TP2", s);
        cell<G35, 1, false, false, false>("G35", s);
        cell<G35, 2, false, false, false>("G35", s);
        cell<G35, 3, false, true, true>("G35", s);
        cell<G35, 4, false, false, false>("G35", s);
        cell<G35, 5, false, true, true>("G35", s);
        cell<G35, 6, false, false, false>("G35", s);
    }
    if (mutate) {
        const bool ok = g_mutants_missed == 0 && g_mutants_detected > 0;
        std::printf("=== %s: %d cells, %d launches, %d mutants detected, %d mutants SURVIVED ===\n", ok ? "MUTATION SELF-CHECK PASS" : "MUTATION SELF-CHECK FAIL", g_cells,
                    g_launches, g_mutants_detected, g_mutants_missed);
        return ok ? 0 : 1;
    }
    std::printf("=== %s: %d cells, %d launches, %d non-identical launches in %d cells ===\n", g_failures == 0 ? "ALL IDENTICAL" : "FAIL",
                g_cells, g_launches, g_failures, g_cells_failed);
    return g_failures == 0 ? 0 : 1;
}
