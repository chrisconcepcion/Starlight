#include "slgguf/kernels/iq_kernels.hpp"
#include "slgguf/kernels/native_mmvq.hpp"
#include "starlight/kernels/trellis.hpp"
#include "starlight/kernels/trellis_internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace starlight::flash_next {
bool moe_wmma_supported(int gu_type, int d_type, std::int64_t n_embd, std::int64_t n_ff);
void moe_wmma_pack_x(const float* h, std::uint16_t* xh, std::size_t n, void* stream);
int moe_wmma_make_tasks(const std::int32_t* gstart, int n_groups, int tpt, bool biggest_first, std::int32_t* out);
void moe_wmma_gate_up(int gu_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t gu_row, std::size_t up_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                      const std::int32_t* ent_tok, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* xh, std::uint16_t* hbuf, void* stream);
void moe_wmma_down(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                   const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* hbuf, float* out, void* stream);
void moe_wmma_tq_rotate_h(std::uint16_t* hbuf, int n_ent, int n_ff, const float* signs_640, void* stream);
}

namespace bk = slgguf::kernels;

struct Q81Block {
    __half2 ds;
    std::int8_t qs[32];
};

__global__ void dequant_q8_1_rows_kernel(const Q81Block* q8, float* out, int rows, int d) {
    const int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || j >= d) return;
    const Q81Block* b = q8 + r * (d / 32) + (j / 32);
    const float scale = __half2float(__low2half(b->ds));
    out[static_cast<std::size_t>(r) * d + j] = scale * static_cast<float>(b->qs[j % 32]);
}

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "trellis_mma_expert_cell: %s: %s\n", #x, cudaGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace {

constexpr int kD = 2560, kFF = 640;
constexpr std::size_t kBlob = 1305600;
constexpr const char* kDefaultFix = "/home/alice/kld_loo/lostrev/gyro/work/fixtures";

template <class T>
T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

double cosine(const float* a, const float* b, int n) {
    long double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na <= 0 || nb <= 0) return 0;
    return static_cast<double>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

double rel_l2(const float* a, const float* b, int n) {
    long double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        const long double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    if (den <= 0) return static_cast<double>(std::sqrt(num));
    return static_cast<double>(std::sqrt(num / den));
}

bool read_f32_file(const std::string& path, std::vector<float>& v, std::size_t n) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    v.resize(n);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    return static_cast<std::size_t>(in.gcount()) == n * sizeof(float);
}

struct EntrySpec {
    int expert;
    int tok;
    int xk;
};

struct Scenario {
    const char* name;
    std::vector<EntrySpec> entries;
    int stride = 1;
};

bool load_signs(const std::string& dir) {
    std::vector<float> s640, s2560;
    if (!read_f32_file(dir + "/signs_640.f32", s640, 640) || !read_f32_file(dir + "/signs_2560.f32", s2560, kD)) return false;
    const int w[2] = {640, kD};
    const float* sp[2] = {s640.data(), s2560.data()};
    starlight::kernels::trellis_set_rotation(128, w, sp, 2);
    return true;
}

bool load_blob(const std::string& dir, int layer, int expert, std::vector<std::uint8_t>& blob) {
    const std::string p = dir + "/expert_L" + std::to_string(layer) + "_E" + std::to_string(expert) + ".bin";
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    blob.resize(kBlob);
    in.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(kBlob));
    return static_cast<std::size_t>(in.gcount()) == kBlob;
}

bool run_mma(const std::string& dir, const std::vector<float> x_tokens[3], const Scenario& sc) {
    if (!starlight::flash_next::moe_wmma_supported(144, 144, kD, kFF)) {
        std::fprintf(stderr, "trellis_mma_expert_cell: moe_wmma_supported false\n");
        return false;
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(144, 144, kD, kFF);
    int T = 0;
    for (const auto& e : sc.entries) T = std::max(T, e.tok + 1);
    std::vector<int> experts;
    for (const auto& e : sc.entries)
        if (experts.empty() || experts.back() != e.expert) experts.push_back(e.expert);
    const int G = static_cast<int>(experts.size()), E = static_cast<int>(sc.entries.size());
    std::vector<std::uint8_t> blobs(std::size_t(G) * L.bytes);
    for (int g = 0; g < G; ++g) {
        std::vector<std::uint8_t> one;
        if (!load_blob(dir, 0, experts[static_cast<std::size_t>(g)], one)) return false;
        std::memcpy(blobs.data() + std::size_t(g) * L.bytes, one.data(), L.bytes);
    }
    std::vector<float> h(std::size_t(T) * kD, 0.f);
    for (const auto& e : sc.entries) std::memcpy(h.data() + std::size_t(e.tok) * kD, x_tokens[e.xk].data(), kD * sizeof(float));

    std::vector<std::int32_t> gstart = {0}, etok, edst;
    int cur = -1;
    for (const auto& e : sc.entries) {
        if (e.expert != cur) {
            if (cur >= 0) gstart.push_back(static_cast<int>(etok.size()));
            cur = e.expert;
        }
        etok.push_back(e.tok);
        edst.push_back(static_cast<int>(edst.size()));
    }
    gstart.push_back(static_cast<int>(etok.size()));

    std::uint8_t* d_blobs = dalloc<std::uint8_t>(blobs.size());
    float* d_h = dalloc<float>(h.size());
    float* d_rot = dalloc<float>(h.size());
    std::uint16_t* d_xh = dalloc<std::uint16_t>(h.size());
    std::uint16_t* d_hbuf = dalloc<std::uint16_t>(std::size_t(E) * kFF);
    float* d_rows = dalloc<float>(std::size_t(E) * kD);
    unsigned long long* d_gp = dalloc<unsigned long long>(G);
    std::int32_t* d_gs = dalloc<std::int32_t>(G + 1);
    std::int32_t* d_tok = dalloc<std::int32_t>(E);
    std::int32_t* d_dst = dalloc<std::int32_t>(E);
    std::int32_t tk_h[256];
    const int ntask = starlight::flash_next::moe_wmma_make_tasks(gstart.data(), G, 0, true, tk_h);
    std::int32_t* d_tasks = dalloc<std::int32_t>(std::size_t(2) * ntask);
    cudaStream_t stream{};
    CK(cudaStreamCreate(&stream));
    CK(cudaMemcpy(d_blobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> gp_d(G);
    for (int g = 0; g < G; ++g) gp_d[static_cast<std::size_t>(g)] = reinterpret_cast<unsigned long long>(d_blobs + std::size_t(g) * L.bytes);
    CK(cudaMemcpy(d_h, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gp, gp_d.data(), gp_d.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gs, gstart.data(), gstart.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, etok.data(), etok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, edst.data(), edst.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tasks, tk_h, std::size_t(2) * ntask * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_rows, 0, std::size_t(E) * kD * sizeof(float)));

    starlight::kernels::trellis_rotate_rows(d_h, d_rot, T, kD, stream);
    starlight::flash_next::moe_wmma_pack_x(d_rot, d_xh, std::size_t(T) * kD, stream);
    starlight::flash_next::moe_wmma_gate_up(144, kD, kFF, L.gu_row, L.up_off, d_gp, d_gs, d_tok, d_tasks, ntask, 0, d_xh, d_hbuf, stream);
    const float* s640 = starlight::kernels::detail::trellis_rotation().signs_640;
    starlight::flash_next::moe_wmma_tq_rotate_h(d_hbuf, E, kFF, s640, stream);
    starlight::flash_next::moe_wmma_down(144, kD, kFF, L.d_row, L.down_off, d_gp, d_gs, d_dst, d_tasks, ntask, 0, d_hbuf, d_rows, stream);
    CK(cudaStreamSynchronize(stream));

    double worst_cs = 1, worst_rl = 0;
    bool ok = true;
    for (int i = 0; i < E; ++i) {
        if (sc.stride > 1 && i % sc.stride != 0 && i < E - 3) continue;
        const auto& e = sc.entries[static_cast<std::size_t>(i)];
        std::vector<float> ref_y(kD), got_y(kD);
        if (!read_f32_file(dir + "/y_rot_L0_E" + std::to_string(e.expert) + "_x" + std::to_string(e.xk) + ".f32", ref_y, kD)) return false;
        CK(cudaMemcpy(got_y.data(), d_rows + std::size_t(i) * kD, kD * sizeof(float), cudaMemcpyDeviceToHost));
        const double cs = cosine(got_y.data(), ref_y.data(), kD);
        const double rl = rel_l2(got_y.data(), ref_y.data(), kD);
        std::printf("  mma entry %d E%d x%d cosine=%.6f rel_l2=%.6g %s\n", i, e.expert, e.xk, cs, rl, (cs >= 0.999 && rl <= 3e-2) ? "ok" : "BAD");
        worst_cs = std::min(worst_cs, cs);
        worst_rl = std::max(worst_rl, rl);
        if (cs < 0.999 || rl > 3e-2) ok = false;
    }
    std::printf("scenario %s MMA %s y_worst cosine=%.6f rel_l2=%.6g\n", sc.name, ok ? "PASS" : "FAIL", worst_cs, worst_rl);

    cudaStreamDestroy(stream);
    cudaFree(d_blobs);
    cudaFree(d_h);
    cudaFree(d_rot);
    cudaFree(d_xh);
    cudaFree(d_hbuf);
    cudaFree(d_rows);
    cudaFree(d_gp);
    cudaFree(d_gs);
    cudaFree(d_tok);
    cudaFree(d_dst);
    cudaFree(d_tasks);
    return ok;
}

}

int main(int argc, char** argv) {
    const char* fix = kDefaultFix;
    if (argc >= 2 && argv[1][0]) fix = argv[1];
    const std::string dir = fix;
    std::ifstream rd(dir + "/READY");
    if (!rd.good()) {
        std::printf("FAIL trellis_mma_expert_cell fixtures_not_ready\n");
        return 1;
    }
    if (!load_signs(dir)) {
        std::printf("FAIL trellis_mma_expert_cell signs\n");
        return 1;
    }
    std::vector<float> x_tokens[3];
    for (int k = 0; k < 3; ++k)
        if (!read_f32_file(dir + "/x_" + std::to_string(k) + ".f32", x_tokens[k], kD)) {
            std::printf("FAIL trellis_mma_expert_cell x_%d\n", k);
            return 1;
        }
    Scenario many{"d_many70000", {}, 997};
    for (int i = 0; i < 70000; ++i) many.entries.push_back({0, i % 3, i % 3});
    const Scenario cases_small[] = {{"a_one_one", {{0, 0, 0}}}, {"b_three_two", {{0, 0, 0}, {0, 1, 1}, {1, 2, 2}}}};
    std::vector<Scenario> cases(std::begin(cases_small), std::end(cases_small));
    cases.push_back(many);
    for (const auto& sc : cases)
        if (!run_mma(dir, x_tokens, sc)) {
            std::printf("FAIL trellis_mma_expert_cell %s\n", sc.name);
            return 1;
        }
    std::printf("PASS trellis_mma_expert_cell\n");
    return 0;
}
