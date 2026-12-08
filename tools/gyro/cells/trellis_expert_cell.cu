#include "slgguf/kernels/iq_kernels.hpp"
#include "slgguf/kernels/native_mmvq.hpp"
#include "starlight/kernels/trellis.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace bk = slgguf::kernels;

namespace {

constexpr int kD = 2560, kFF = 640, kT = 8;
constexpr std::size_t kBlob = 1305600;
constexpr const char* kDefaultFix = "/home/alice/kld_loo/lostrev/gyro/work/fixtures";

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "trellis_expert_cell: %s: %s\n", #x, cudaGetErrorString(e_));                   \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

template <class T>
T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

std::string fix_dir(int argc, char** argv) {
    if (argc >= 2 && argv[1][0]) return argv[1];
    const char* e = std::getenv("STARLIGHT_TRELLIS_FIXTURES");
    return e && e[0] ? e : kDefaultFix;
}

bool read_f32_file(const std::string& path, std::vector<float>& v, std::size_t n) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    v.resize(n);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    return static_cast<std::size_t>(in.gcount()) == n * sizeof(float);
}

bool ready(const std::string& dir) {
    std::ifstream in(dir + "/READY");
    return in.good();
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

void print_stage(const char* tag, const float* got, const float* ref, int n) {
    const double cs = cosine(got, ref, n);
    const double rl = rel_l2(got, ref, n);
    std::printf("  stage %s cosine=%.6f rel_l2=%.6g %s\n", tag, cs, rl, (cs >= 0.999 && rl <= 3e-2) ? "ok" : "BAD");
}

void prepare_routed_q8_device(const float* h, int D, int T, void* q8_out, float* rot_out, int max_rows, cudaStream_t stream) {
    const std::size_t q8_row = std::size_t(D / 32) * 36;
    for (int s0 = 0; s0 < T; s0 += max_rows) {
        const int n = std::min(max_rows, T - s0);
        starlight::kernels::trellis_rotate_rows(h + std::size_t(s0) * D, rot_out, n, D, stream);
        void* out = static_cast<std::uint8_t*>(q8_out) + std::size_t(s0) * q8_row;
        bk::native_quantize_q8_1(rot_out, out, D, n, stream);
    }
}

struct EntrySpec {
    int expert;
    int tok;
    int xk;
};

struct Scenario {
    const char* name;
    std::vector<EntrySpec> entries;
};

bool load_signs_and_register(const std::string& dir) {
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

struct Plan {
    int G = 0, E = 0, T = 0, layer = 0;
    std::vector<int> experts;
    std::vector<unsigned long long> gp;
    std::vector<std::int32_t> gstart, etok, edst;
    std::vector<std::uint8_t> blobs;
    std::vector<float> h;
};

bool build_plan(const std::string& dir, int layer, const Scenario& sc, Plan& p) {
    p.layer = layer;
    p.T = 0;
    for (const auto& e : sc.entries) p.T = std::max(p.T, e.tok + 1);
    for (const auto& e : sc.entries) {
        if (p.experts.empty() || p.experts.back() != e.expert) p.experts.push_back(e.expert);
    }
    p.G = static_cast<int>(p.experts.size());
    p.E = static_cast<int>(sc.entries.size());
    bk::NativeExpertLayout L = bk::native_expert_layout(144, 144, kD, kFF);
    p.blobs.resize(std::size_t(p.G) * L.bytes);
    for (int g = 0; g < p.G; ++g) {
        std::vector<std::uint8_t> one;
        if (!load_blob(dir, layer, p.experts[static_cast<std::size_t>(g)], one)) return false;
        std::memcpy(p.blobs.data() + std::size_t(g) * L.bytes, one.data(), L.bytes);
    }
    p.gp.resize(static_cast<std::size_t>(p.G));
    for (int g = 0; g < p.G; ++g) p.gp[static_cast<std::size_t>(g)] = g * L.bytes;
    p.gstart = {0};
    p.etok.clear();
    p.edst.clear();
    int cur = -1;
    for (const auto& e : sc.entries) {
        if (e.expert != cur) {
            if (cur >= 0) p.gstart.push_back(static_cast<int>(p.etok.size()));
            cur = e.expert;
        }
        p.etok.push_back(e.tok);
        p.edst.push_back(static_cast<int>(p.edst.size()));
    }
    p.gstart.push_back(static_cast<int>(p.etok.size()));
    return true;
}

bool run_scenario(const std::string& dir, const std::vector<float> x_tokens[3], const Scenario& sc, std::string* err) {
    Plan p;
    if (!build_plan(dir, 0, sc, p)) {
        *err = "build_plan";
        return false;
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(144, 144, kD, kFF);
    const std::size_t q8_row = std::size_t(kD / 32) * 36;
    p.h.assign(std::size_t(p.T) * kD, 0.f);
    for (const auto& e : sc.entries) std::memcpy(p.h.data() + std::size_t(e.tok) * kD, x_tokens[e.xk].data(), kD * sizeof(float));

    std::uint8_t* d_blobs = dalloc<std::uint8_t>(p.blobs.size());
    float* d_h = dalloc<float>(p.h.size());
    std::uint8_t* d_q8 = dalloc<std::uint8_t>(q8_row * p.T);
    float* d_rot = dalloc<float>(std::size_t(kD) * kT);
    std::uint8_t* d_scratch = dalloc<std::uint8_t>(bk::native_expert_scratch_bytes(p.E, kFF));
    float* d_rows = dalloc<float>(std::size_t(p.E) * kD);
    unsigned long long* d_gp = dalloc<unsigned long long>(p.G);
    std::int32_t *d_gs = dalloc<std::int32_t>(p.G + 1), *d_ng = dalloc<std::int32_t>(1);
    std::int32_t *d_tok = dalloc<std::int32_t>(p.E), *d_dst = dalloc<std::int32_t>(p.E);
    cudaStream_t stream{};
    CK(cudaStreamCreate(&stream));
    CK(cudaMemcpy(d_blobs, p.blobs.data(), p.blobs.size(), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> gp_d(p.G);
    for (int g = 0; g < p.G; ++g) gp_d[static_cast<std::size_t>(g)] = reinterpret_cast<unsigned long long>(d_blobs + p.gp[static_cast<std::size_t>(g)]);
    CK(cudaMemcpy(d_h, p.h.data(), p.h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gp, gp_d.data(), gp_d.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gs, p.gstart.data(), p.gstart.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &p.G, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, p.etok.data(), p.etok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, p.edst.data(), p.edst.size() * 4, cudaMemcpyHostToDevice));

    auto launch = [&](int phase) {
        bk::native_expert_set_mode(0, phase);
        bk::native_expert_grouped(L, d_gp, d_gs, d_ng, d_dst, d_tok, p.G, p.E, d_q8, d_scratch, d_rows, stream, 0);
        CK(cudaStreamSynchronize(stream));
    };

    const bool verbose = !(p.E > 4 && (std::getenv("TRELLIS_CELL_VERBOSE") == nullptr || std::getenv("TRELLIS_CELL_VERBOSE")[0] == '0'));
    if (verbose) std::printf("scenario %s (E=%d T=%d)\n", sc.name, p.E, p.T);
    bool ok_all = true;
    double worst_cs = 1, worst_rl = 0;
    for (int i = 0; i < p.E; ++i) {
        const auto& e = sc.entries[static_cast<std::size_t>(i)];
        const int layer = 0;
        std::vector<float> ref_xr, ref_g, ref_u, ref_ar, ref_y;
        const std::string pref = dir + "/";
        if (!read_f32_file(pref + "xr_x" + std::to_string(e.xk) + ".f32", ref_xr, kD) ||
            !read_f32_file(pref + "g_L" + std::to_string(layer) + "_E" + std::to_string(e.expert) + "_x" + std::to_string(e.xk) + ".f32", ref_g,
                           kFF) ||
            !read_f32_file(pref + "u_L" + std::to_string(layer) + "_E" + std::to_string(e.expert) + "_x" + std::to_string(e.xk) + ".f32", ref_u,
                           kFF) ||
            !read_f32_file(pref + "ar_L" + std::to_string(layer) + "_E" + std::to_string(e.expert) + "_x" + std::to_string(e.xk) + ".f32", ref_ar,
                           kFF) ||
            !read_f32_file(pref + "y_rot_L" + std::to_string(layer) + "_E" + std::to_string(e.expert) + "_x" + std::to_string(e.xk) + ".f32", ref_y,
                           kD)) {
            *err = "missing stage fixtures";
            ok_all = false;
            break;
        }
        if (verbose) std::printf(" entry %d L%d E%d x%d:\n", i, layer, e.expert, e.xk);
        if (i == 0) {
            prepare_routed_q8_device(d_h + std::size_t(e.tok) * kD, kD, 1, d_q8 + std::size_t(e.tok) * q8_row, d_rot, kT, stream);
            CK(cudaStreamSynchronize(stream));
            std::vector<float> got_xr(kD);
            CK(cudaMemcpy(got_xr.data(), d_rot, kD * sizeof(float), cudaMemcpyDeviceToHost));
            if (verbose) print_stage("xr_rotate", got_xr.data(), ref_xr.data(), kD);
        }

        prepare_routed_q8_device(d_h, kD, p.T, d_q8, d_rot, kT, stream);
        launch(1);
        const std::size_t fa_bytes = ((std::size_t(p.E) * kFF * sizeof(float) + 255) & ~std::size_t(255));
        auto scratch_plane = [&](std::size_t plane) -> float* {
            return reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(d_scratch) + plane * fa_bytes);
        };
        std::vector<float> got_g(kFF), got_u(kFF), got_ar(kFF);
        const float* d_gate = scratch_plane(0) + std::size_t(i) * kFF;
        const float* d_up = scratch_plane(1) + std::size_t(i) * kFF;
        const float* d_ar = scratch_plane(2) + std::size_t(i) * kFF;
        CK(cudaMemcpy(got_g.data(), d_gate, kFF * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_u.data(), d_up, kFF * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_ar.data(), d_ar, kFF * sizeof(float), cudaMemcpyDeviceToHost));
        if (verbose) {
            print_stage("gate", got_g.data(), ref_g.data(), kFF);
            print_stage("up", got_u.data(), ref_u.data(), kFF);
            print_stage("ar_hadamard", got_ar.data(), ref_ar.data(), kFF);
        }

        CK(cudaMemset(d_rows, 0, std::size_t(p.E) * kD * sizeof(float)));
        launch(0);
        std::vector<float> got_y(kD);
        CK(cudaMemcpy(got_y.data(), d_rows + std::size_t(i) * kD, kD * sizeof(float), cudaMemcpyDeviceToHost));
        const double cs = cosine(got_y.data(), ref_y.data(), kD);
        const double rl = rel_l2(got_y.data(), ref_y.data(), kD);
        if (verbose) print_stage("y_final", got_y.data(), ref_y.data(), kD);
        worst_cs = std::min(worst_cs, cs);
        worst_rl = std::max(worst_rl, rl);
        if (cs < 0.999 || rl > 3e-2) {
            *err = std::string(sc.name) + " entry " + std::to_string(i) + " cosine=" + std::to_string(cs) + " rel_l2=" + std::to_string(rl);
            ok_all = false;
        }
    }
    if (ok_all)
        std::printf("scenario %s PASS entries=%d y_worst cosine=%.6f rel_l2=%.6g\n", sc.name, p.E, worst_cs, worst_rl);
    bk::native_expert_set_mode(0, 0);
    cudaStreamDestroy(stream);
    cudaFree(d_blobs);
    cudaFree(d_h);
    cudaFree(d_q8);
    cudaFree(d_rot);
    cudaFree(d_scratch);
    cudaFree(d_rows);
    cudaFree(d_gp);
    cudaFree(d_gs);
    cudaFree(d_ng);
    cudaFree(d_tok);
    cudaFree(d_dst);
    return ok_all;
}

}

int main(int argc, char** argv) {
    const std::string dir = fix_dir(argc, argv);
    if (!ready(dir)) {
        std::printf("FAIL trellis_expert_cell fixtures_not_ready\n");
        return 1;
    }
    if (!load_signs_and_register(dir)) {
        std::printf("FAIL trellis_expert_cell signs_or_x\n");
        return 1;
    }
    std::vector<float> x_tokens[3];
    for (int k = 0; k < 3; ++k)
        if (!read_f32_file(dir + "/x_" + std::to_string(k) + ".f32", x_tokens[k], kD)) {
            std::printf("FAIL trellis_expert_cell x_%d\n", k);
            return 1;
        }
    if (!bk::native_expert_supported(144, 144, kD, kFF)) {
        std::printf("FAIL trellis_expert_cell unsupported\n");
        return 1;
    }

    const Scenario cases[] = {{"a_one_one", {{0, 0, 0}}}, {"b_three_two", {{0, 0, 0}, {0, 1, 1}, {1, 2, 2}}}};
    std::string err;
    for (const auto& sc : cases) {
        if (!run_scenario(dir, x_tokens, sc, &err)) {
            std::printf("FAIL trellis_expert_cell %s\n", err.c_str());
            return 1;
        }
    }
    Scenario chunk{};
    chunk.name = "c_chunk130";
    chunk.entries.reserve(130);
    for (int t = 0; t < 130; ++t) chunk.entries.push_back({0, t, t % 3});
    if (!run_scenario(dir, x_tokens, chunk, &err)) {
        std::printf("FAIL trellis_expert_cell %s\n", err.c_str());
        return 1;
    }
    std::printf("PASS trellis_expert_cell\n");
    return 0;
}
