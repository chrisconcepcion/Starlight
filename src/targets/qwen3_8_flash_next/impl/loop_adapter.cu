#include "loop_adapter.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace starlight::flash_next {

namespace {

#define LA_CUDA_CHECK(call)                                                                                       \
    do {                                                                                                          \
        cudaError_t e_ = (call);                                                                                  \
        if (e_ != cudaSuccess) {                                                                                  \
            throw std::runtime_error(std::string("loop_adapter CUDA error: ") + cudaGetErrorString(e_));          \
        }                                                                                                         \
    } while (0)

struct Gate32 {
    float v[LoopAdapter::kMaxLoraRank];
};

void skip_ws(const std::string& s, std::size_t& pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
}

std::string parse_json_str(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') throw std::runtime_error("JSON: expected string");
    ++pos;
    std::string out;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return out;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case '"': case '\\': case '/': out.push_back(e); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    throw std::runtime_error("JSON: unterminated string");
}

void skip_json_val(const std::string& s, std::size_t& pos);

void skip_json_array_or_obj(const std::string& s, std::size_t& pos, char open, char close) {
    ++pos;
    int depth = 1;
    while (pos < s.size() && depth > 0) {
        if (s[pos] == '"') {
            (void) parse_json_str(s, pos);
            continue;
        }
        if (s[pos] == open) ++depth;
        else if (s[pos] == close) --depth;
        ++pos;
    }
    if (depth != 0) throw std::runtime_error("JSON: unbalanced container");
}

void skip_json_val(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) throw std::runtime_error("JSON: unexpected EOF");
    char c = s[pos];
    if (c == '"') { (void) parse_json_str(s, pos); return; }
    if (c == '{') { skip_json_array_or_obj(s, pos, '{', '}'); return; }
    if (c == '[') { skip_json_array_or_obj(s, pos, '[', ']'); return; }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
}

std::string parse_scalar_token(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    std::size_t start = pos;
    while (pos < s.size() && !std::isspace(static_cast<unsigned char>(s[pos])) &&
           s[pos] != ',' && s[pos] != '}' && s[pos] != ']') {
        ++pos;
    }
    return s.substr(start, pos - start);
}

std::vector<std::uint64_t> parse_u64_array(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') throw std::runtime_error("JSON: expected '['");
    ++pos;
    std::vector<std::uint64_t> vals;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') { ++pos; return vals; }
    while (pos < s.size()) {
        std::string tok = parse_scalar_token(s, pos);
        vals.push_back(std::stoull(tok));
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
        if (pos < s.size() && s[pos] == ']') { ++pos; return vals; }
        throw std::runtime_error("JSON: malformed u64 array");
    }
    throw std::runtime_error("JSON: unterminated u64 array");
}

LoopAdapterConfig parse_adapter_json(const std::string& json_path) {
    std::ifstream ifs(json_path);
    if (!ifs) throw std::runtime_error("LoopAdapter: cannot open config json: " + json_path);
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    LoopAdapterConfig cfg;

    auto find_scalar = [&](const std::string& key, std::string& out) -> bool {
        std::string pat = "\"" + key + "\"";
        std::size_t p = text.find(pat);
        if (p == std::string::npos) return false;
        p = text.find(':', p + pat.size());
        if (p == std::string::npos) return false;
        ++p;
        skip_ws(text, p);
        if (p < text.size() && text[p] == '"') {
            out = parse_json_str(text, p);
        } else {
            out = parse_scalar_token(text, p);
        }
        return true;
    };

    std::string v;
    if (find_scalar("version", v)) cfg.version = std::stoi(v);
    if (find_scalar("arch", v)) cfg.arch = v;
    if (find_scalar("core_start", v)) cfg.core_start = std::stoi(v);
    if (find_scalar("core_end", v)) cfg.core_end = std::stoi(v);
    if (find_scalar("num_passes", v)) cfg.num_passes_default = std::stoi(v);
    if (find_scalar("coda_lora_layers", v)) cfg.coda_lora_layers = std::stoi(v);
    if (find_scalar("lora_rank", v)) cfg.lora_rank = std::stoi(v);
    if (find_scalar("coda_lora_rank", v)) cfg.coda_lora_rank = std::stoi(v);
    if (find_scalar("router_lora_rank", v)) cfg.router_lora_rank = std::stoi(v);
    if (find_scalar("lora_alpha", v)) cfg.lora_alpha = std::stof(v);
    if (find_scalar("mixer_rank", v)) cfg.mixer_rank = std::stoi(v);
    if (find_scalar("entry_rank", v)) cfg.entry_rank = std::stoi(v);
    if (find_scalar("max_passes", v)) cfg.max_passes = std::stoi(v);
    if (find_scalar("t_max", v) && v != "null") cfg.t_max = std::stoi(v);
    if (find_scalar("enable_dflash_bridges", v)) cfg.enable_dflash_bridges = (v == "true");
    return cfg;
}

struct SfEntry {
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t off_start = 0;
    std::uint64_t off_end = 0;
};

struct SfFile {
    std::map<std::string, SfEntry> entries;
    std::uint64_t data_base = 0;
    std::string path;

    std::vector<float> read_f32(const std::string& name, const std::vector<std::uint64_t>& expected_shape) const {
        auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("LoopAdapter: missing tensor " + name);
        const SfEntry& e = it->second;
        if (e.shape != expected_shape) {
            throw std::runtime_error("LoopAdapter: shape mismatch for " + name);
        }
        std::size_t nelem = 1;
        for (auto d : e.shape) nelem *= static_cast<std::size_t>(d);
        std::size_t nbytes = static_cast<std::size_t>(e.off_end - e.off_start);

        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("LoopAdapter: failed to open " + path);
        f.seekg(static_cast<std::streamoff>(data_base + e.off_start));

        std::vector<float> out(nelem);
        if (e.dtype == "F32") {
            if (nbytes != nelem * 4) throw std::runtime_error("LoopAdapter: F32 byte size mismatch on " + name);
            f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
        } else if (e.dtype == "BF16") {
            if (nbytes != nelem * 2) throw std::runtime_error("LoopAdapter: BF16 byte size mismatch on " + name);
            std::vector<std::uint16_t> tmp(nelem);
            f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(nbytes));
            for (std::size_t i = 0; i < nelem; ++i) {
                std::uint32_t u = static_cast<std::uint32_t>(tmp[i]) << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else if (e.dtype == "F16") {
            if (nbytes != nelem * 2) throw std::runtime_error("LoopAdapter: F16 byte size mismatch on " + name);
            std::vector<__half> tmp(nelem);
            f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(nbytes));
            for (std::size_t i = 0; i < nelem; ++i) out[i] = __half2float(tmp[i]);
        } else {
            throw std::runtime_error("LoopAdapter: unsupported dtype " + e.dtype + " for " + name);
        }
        if (!f) throw std::runtime_error("LoopAdapter: read failed on " + name);
        return out;
    }

    bool contains(const std::string& name) const { return entries.find(name) != entries.end(); }
};

SfFile parse_safetensors_header(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("LoopAdapter: cannot open safetensors: " + path);
    std::uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (64ULL << 20)) {
        throw std::runtime_error("LoopAdapter: invalid safetensors header length in " + path);
    }
    std::string hdr(static_cast<std::size_t>(hdr_len), '\0');
    f.read(&hdr[0], static_cast<std::streamsize>(hdr_len));
    if (!f) throw std::runtime_error("LoopAdapter: failed reading safetensors header");

    SfFile sf;
    sf.path = path;
    sf.data_base = 8ULL + hdr_len;

    std::size_t pos = 0;
    skip_ws(hdr, pos);
    if (pos >= hdr.size() || hdr[pos] != '{') throw std::runtime_error("LoopAdapter: bad safetensors JSON object");
    ++pos;
    skip_ws(hdr, pos);
    while (pos < hdr.size() && hdr[pos] != '}') {
        std::string key = parse_json_str(hdr, pos);
        skip_ws(hdr, pos);
        if (pos >= hdr.size() || hdr[pos] != ':') throw std::runtime_error("LoopAdapter: expected ':'");
        ++pos;
        if (key == "__metadata__") {
            skip_json_val(hdr, pos);
        } else {
            skip_ws(hdr, pos);
            if (pos >= hdr.size() || hdr[pos] != '{') throw std::runtime_error("LoopAdapter: expected entry object");
            ++pos;
            SfEntry ent;
            skip_ws(hdr, pos);
            while (pos < hdr.size() && hdr[pos] != '}') {
                std::string ek = parse_json_str(hdr, pos);
                skip_ws(hdr, pos);
                if (pos >= hdr.size() || hdr[pos] != ':') throw std::runtime_error("LoopAdapter: expected ':' in entry");
                ++pos;
                if (ek == "dtype") {
                    ent.dtype = parse_json_str(hdr, pos);
                } else if (ek == "shape") {
                    ent.shape = parse_u64_array(hdr, pos);
                } else if (ek == "data_offsets") {
                    auto offs = parse_u64_array(hdr, pos);
                    if (offs.size() != 2) throw std::runtime_error("LoopAdapter: bad data_offsets");
                    ent.off_start = offs[0];
                    ent.off_end = offs[1];
                } else {
                    skip_json_val(hdr, pos);
                }
                skip_ws(hdr, pos);
                if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                skip_ws(hdr, pos);
            }
            if (pos >= hdr.size() || hdr[pos] != '}') throw std::runtime_error("LoopAdapter: unterminated entry");
            ++pos;
            sf.entries.emplace(std::move(key), std::move(ent));
        }
        skip_ws(hdr, pos);
        if (pos < hdr.size() && hdr[pos] == ',') ++pos;
        skip_ws(hdr, pos);
    }
    return sf;
}

std::vector<float> transpose_2d(const std::vector<float>& src, int rows, int cols) {
    std::vector<float> dst(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        const float* sp = src.data() + static_cast<std::size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            dst[static_cast<std::size_t>(c) * rows + r] = sp[c];
        }
    }
    return dst;
}

std::vector<float> slice_rows(const std::vector<float>& src, int n_cols, int first, int count) {
    std::vector<float> dst(static_cast<std::size_t>(count) * n_cols);
    std::memcpy(dst.data(), src.data() + static_cast<std::size_t>(first) * n_cols,
                static_cast<std::size_t>(count) * n_cols * sizeof(float));
    return dst;
}

std::vector<float> slice_cols(const std::vector<float>& src, int n_rows, int n_cols, int first, int count) {
    std::vector<float> dst(static_cast<std::size_t>(n_rows) * count);
    for (int r = 0; r < n_rows; ++r) {
        std::memcpy(dst.data() + static_cast<std::size_t>(r) * count,
                    src.data() + static_cast<std::size_t>(r) * n_cols + first,
                    static_cast<std::size_t>(count) * sizeof(float));
    }
    return dst;
}

inline int hf_vhead_for_local(int h_local, int hk, int hv, int rank, int world) {
    const int hk_l = hk / world;
    const int reps = hv / hk;
    const int m = h_local / hk_l;
    const int j = h_local % hk_l;
    const int hk_global = rank * hk_l + j;
    return hk_global * reps + m;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* sm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        v = (lane < nw) ? sm[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (threadIdx.x == 0) sm[0] = v;
    __syncthreads();
    return sm[0];
}

__global__ void grouped_rmsnorm_f32_k(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ out, int T, int n_groups, int group_dim,
                                      float eps, int out_stride, int out_col_off) {
    __shared__ float sm[32];
    const int tg = blockIdx.x;
    const int t = tg / n_groups;
    const int g = tg % n_groups;
    const float* xg = x + (static_cast<std::size_t>(t) * n_groups + g) * group_dim;
    const float* wg = w + static_cast<std::size_t>(g) * group_dim;
    float* og = out + static_cast<std::size_t>(t) * out_stride + out_col_off + static_cast<std::size_t>(g) * group_dim;

    float ss = 0.f;
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        float v = xg[i];
        ss += v * v;
    }
    const float total_ss = block_reduce_sum(ss, sm);
    const float inv = 1.0f / sqrtf(total_ss / static_cast<float>(group_dim) + eps);
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        og[i] = xg[i] * inv * wg[i];
    }
}

__global__ void per_stream_rms_k(const float* __restrict__ x, float* __restrict__ rms_out,
                                   int T, int n_groups, int group_dim, float eps) {
    __shared__ float sm[32];
    const int tg = blockIdx.x;
    const float* xg = x + static_cast<std::size_t>(tg) * group_dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        float v = xg[i];
        ss += v * v;
    }
    const float total_ss = block_reduce_sum(ss, sm);
    if (threadIdx.x == 0) {
        rms_out[tg] = sqrtf(total_ss / static_cast<float>(group_dim) + eps);
    }
}

__global__ void workspace_entry_epilogue_k(
    const float* __restrict__ anchor, const float* __restrict__ ns, const float* __restrict__ delta,
    const float* __restrict__ rms_anchor,
    const float* __restrict__ gs_base, const float* __restrict__ gs_pass, const float* __restrict__ gs_rem,
    const float* __restrict__ gm_base, const float* __restrict__ gm_pass, const float* __restrict__ gm_rem,
    float* __restrict__ out, int T, int hc, int D, int ns_stride) {
    const int hc_dim = hc * D;
    const std::size_t total = static_cast<std::size_t>(T) * hc_dim;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / hc_dim);
    const int d = static_cast<int>(idx % hc_dim);
    const int s = d / D;
    const float gs = tanhf(gs_base[d] + gs_pass[d] + gs_rem[d]);
    const float gm = gm_base[d] + gm_pass[d] + gm_rem[d];
    const float a = anchor[idx];
    const float s_hat = ns[static_cast<std::size_t>(t) * ns_stride + d] * rms_anchor[t * hc + s];
    out[idx] = a + gs * (s_hat - a) + gm * delta[idx];
}

__global__ void cross_pass_mixer_epilogue_k(
    float* __restrict__ x, const float* __restrict__ delta,
    const float* __restrict__ gamma, const float* __restrict__ gamma_pass, const float* __restrict__ gamma_rem,
    const float* __restrict__ dk, const float* __restrict__ dk_pass, const float* __restrict__ dk_rem,
    int T, int hc_dim) {
    const std::size_t total = static_cast<std::size_t>(T) * hc_dim;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % hc_dim);
    const float g_eff = gamma[d] + gamma_pass[d] + gamma_rem[d];
    const float dk_eff = dk[d] + dk_pass[d] + dk_rem[d];
    const float xv = x[idx];
    x[idx] = xv + dk_eff * xv + g_eff * delta[idx];
}

__global__ void loop_cd_hidden_k(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                 float* __restrict__ out, float omega, int T, int hc, int D, float eps) {
    __shared__ float sm_c[32], sm_b[32];
    const int tg = blockIdx.x;
    const std::size_t off = static_cast<std::size_t>(tg) * D;
    float ss_c = 0.f, ss_b = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float c = m_cur[off + i];
        const float r = m_ref[off + i];
        const float bv = c + omega * (c - r);
        ss_c += c * c;
        ss_b += bv * bv;
    }
    const float sum_c = block_reduce_sum(ss_c, sm_c);
    const float sum_b = block_reduce_sum(ss_b, sm_b);
    const float scale = sqrtf(sum_c / static_cast<float>(D) + eps) / sqrtf(sum_b / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float c = m_cur[off + i];
        const float r = m_ref[off + i];
        out[off + i] = (c + omega * (c - r)) * scale;
    }
}

__global__ void residual_add_f32_k(float* __restrict__ y, const float* __restrict__ delta, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] += delta[idx];
}

__global__ void swiglu_f32_k(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        out[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

__global__ void reduce_hc_tap_k(const float* __restrict__ x, const float* __restrict__ pend_y,
                                const float* __restrict__ pend_inj, float r_dot_y_dummy,
                                float* __restrict__ out, int T, int HC, int D) {
    (void) r_dot_y_dummy;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * D;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / D);
    const int d = static_cast<int>(idx % D);
    const float* xt = x + static_cast<std::size_t>(t) * HC * D + d;
    float sum = 0.f;
    float inj_sum = 0.f;
    for (int s = 0; s < HC; ++s) {
        sum += xt[static_cast<std::size_t>(s) * D];
        if (pend_inj) inj_sum += pend_inj[t * HC + s];
    }
    if (pend_y && pend_inj) {
        sum += pend_y[idx] * inj_sum;
    }
    out[idx] = sum / static_cast<float>(HC);
}

__global__ void dot_row_abl_k(const float* __restrict__ pend_y, const float* __restrict__ r,
                              float* __restrict__ dots, int T, int D) {
    __shared__ float sm[32];
    const int t = blockIdx.x;
    const float* yt = pend_y + static_cast<std::size_t>(t) * D;
    float acc = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc = fmaf(yt[d], r[d], acc);
    const float sum = block_reduce_sum(acc, sm);
    if (threadIdx.x == 0) dots[t] = sum;
}

__global__ void reduce_hc_tap_abl_k(const float* __restrict__ x, const float* __restrict__ pend_y,
                                    const float* __restrict__ pend_inj, const float* __restrict__ r,
                                    const float* __restrict__ dots, float* __restrict__ out, int T, int HC, int D) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * D;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / D);
    const int d = static_cast<int>(idx % D);
    const float* xt = x + static_cast<std::size_t>(t) * HC * D + d;
    float sum = 0.f, inj_sum = 0.f;
    for (int s = 0; s < HC; ++s) {
        sum += xt[static_cast<std::size_t>(s) * D];
        inj_sum += pend_inj[t * HC + s];
    }
    const float y_eff = pend_y[idx] - r[d] * dots[t];
    out[idx] = (sum + y_eff * inj_sum) / static_cast<float>(HC);
}

template <LoopPrec InP>
__global__ void proj_a_small_t_k(const void* __restrict__ x_ptr, const float* __restrict__ A,
                                 float* __restrict__ z, int T, int K, int R, Gate32 gate) {
    __shared__ float sm[32];
    const int tr = blockIdx.x;
    const int t = tr / R;
    const int r = tr % R;
    const float* Ar = A + static_cast<std::size_t>(r) * K;
    float acc = 0.f;
    if constexpr (InP == LoopPrec::F32) {
        const float* xt = static_cast<const float*>(x_ptr) + static_cast<std::size_t>(t) * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            acc = fmaf(xt[k], Ar[k], acc);
        }
    } else {
        const __half* xt = static_cast<const __half*>(x_ptr) + static_cast<std::size_t>(t) * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            acc = fmaf(__half2float(xt[k]), Ar[k], acc);
        }
    }
    const float sum = block_reduce_sum(acc, sm);
    if (threadIdx.x == 0) {
        z[static_cast<std::size_t>(t) * R + r] = sum * gate.v[r];
    }
}

template <LoopPrec InP>
__global__ void matmul_nt_small_t_k(const void* __restrict__ x_ptr, const float* __restrict__ A,
                                    float* __restrict__ z, int T, int K, int R) {
    __shared__ float sm[32];
    const int tr = blockIdx.x;
    const int t = tr / R;
    const int r = tr % R;
    const float* Ar = A + static_cast<std::size_t>(r) * K;
    float acc = 0.f;
    if constexpr (InP == LoopPrec::F32) {
        const float* xt = static_cast<const float*>(x_ptr) + static_cast<std::size_t>(t) * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) acc = fmaf(xt[k], Ar[k], acc);
    } else {
        const __half* xt = static_cast<const __half*>(x_ptr) + static_cast<std::size_t>(t) * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) acc = fmaf(__half2float(xt[k]), Ar[k], acc);
    }
    const float sum = block_reduce_sum(acc, sm);
    if (threadIdx.x == 0) z[static_cast<std::size_t>(t) * R + r] = sum;
}

template <LoopPrec InP, bool UseGate>
__global__ void matmul_nt_tiled_k(const void* __restrict__ x_ptr, const float* __restrict__ A,
                                  float* __restrict__ z, int M, int N, int K, Gate32 gate) {
    constexpr int BM = 32, BN = 32, BK = 32;
    __shared__ float smX[BM][BK + 1];
    __shared__ float smA[BN][BK + 1];

    const int row = blockIdx.y * BM + threadIdx.y;
    const int col = blockIdx.x * BN + threadIdx.x;
    const int col_base = blockIdx.x * BN;
    const int row_base = blockIdx.y * BM;

    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            const int xr = row_base + threadIdx.y;
            const int xk = k0 + threadIdx.x;
            float val = 0.f;
            if (xr < M && xk < K) {
                if constexpr (InP == LoopPrec::F32) {
                    val = static_cast<const float*>(x_ptr)[static_cast<std::size_t>(xr) * K + xk];
                } else {
                    val = __half2float(static_cast<const __half*>(x_ptr)[static_cast<std::size_t>(xr) * K + xk]);
                }
            }
            smX[threadIdx.y][threadIdx.x] = val;
        }
        {
            const int ar = col_base + threadIdx.y;
            const int ak = k0 + threadIdx.x;
            smA[threadIdx.y][threadIdx.x] =
                (ar < N && ak < K) ? A[static_cast<std::size_t>(ar) * K + ak] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            acc = fmaf(smX[threadIdx.y][k], smA[threadIdx.x][k], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        if constexpr (UseGate) acc *= gate.v[col];
        z[static_cast<std::size_t>(row) * N + col] = acc;
    }
}

template <LoopPrec OutP, bool Accum>
__global__ void proj_b_add_small_t_k(const float* __restrict__ z, const float* __restrict__ b_t,
                                    void* __restrict__ y_ptr, int T, int R, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < R; ++k) {
        const float bk = b_t[static_cast<std::size_t>(k) * N + n];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) acc[t] = fmaf(z[t * R + k], bk, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        const std::size_t idx = static_cast<std::size_t>(t) * N + n;
        if constexpr (OutP == LoopPrec::F32) {
            float* yp = static_cast<float*>(y_ptr);
            yp[idx] = Accum ? (yp[idx] + acc[t]) : acc[t];
        } else {
            __half* yp = static_cast<__half*>(y_ptr);
            float prev = Accum ? __half2float(yp[idx]) : 0.f;
            yp[idx] = __float2half(prev + acc[t]);
        }
    }
}

template <LoopPrec OutP, bool Accum>
__global__ void matmul_nn_tiled_k(const float* __restrict__ z, const float* __restrict__ b_t,
                                  void* __restrict__ y_ptr, int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 32;
    __shared__ float smZ[BM][BK + 1];
    __shared__ float smB[BK][BN + 1];

    const int row = blockIdx.y * BM + threadIdx.y;
    const int col = blockIdx.x * BN + threadIdx.x;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int zk = k0 + threadIdx.x;
        smZ[threadIdx.y][threadIdx.x] =
            (row < M && zk < K) ? z[static_cast<std::size_t>(row) * K + zk] : 0.f;
        const int bk = k0 + threadIdx.y;
        smB[threadIdx.y][threadIdx.x] =
            (bk < K && col < N) ? b_t[static_cast<std::size_t>(bk) * N + col] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            acc = fmaf(smZ[threadIdx.y][k], smB[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        const std::size_t idx = static_cast<std::size_t>(row) * N + col;
        if constexpr (OutP == LoopPrec::F32) {
            float* yp = static_cast<float*>(y_ptr);
            yp[idx] = Accum ? (yp[idx] + acc) : acc;
        } else {
            __half* yp = static_cast<__half*>(y_ptr);
            float prev = Accum ? __half2float(yp[idx]) : 0.f;
            yp[idx] = __float2half(prev + acc);
        }
    }
}

void launch_matmul_nt(const void* x, LoopPrec in_p, const float* a, float* z,
                      int M, int N, int K, const Gate32* gate, cudaStream_t s) {
    if (M <= 8 && gate != nullptr) {
        if (in_p == LoopPrec::F32) {
            proj_a_small_t_k<LoopPrec::F32><<<M * N, 256, 0, s>>>(x, a, z, M, K, N, *gate);
        } else {
            proj_a_small_t_k<LoopPrec::F16><<<M * N, 256, 0, s>>>(x, a, z, M, K, N, *gate);
        }
        return;
    }
    if (M <= 8 && gate == nullptr) {
        if (in_p == LoopPrec::F32) {
            matmul_nt_small_t_k<LoopPrec::F32><<<M * N, 256, 0, s>>>(x, a, z, M, K, N);
        } else {
            matmul_nt_small_t_k<LoopPrec::F16><<<M * N, 256, 0, s>>>(x, a, z, M, K, N);
        }
        return;
    }
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    dim3 block(32, 32);
    Gate32 dummy{};
    if (gate != nullptr) {
        if (in_p == LoopPrec::F32) matmul_nt_tiled_k<LoopPrec::F32, true><<<grid, block, 0, s>>>(x, a, z, M, N, K, *gate);
        else matmul_nt_tiled_k<LoopPrec::F16, true><<<grid, block, 0, s>>>(x, a, z, M, N, K, *gate);
    } else {
        if (in_p == LoopPrec::F32) matmul_nt_tiled_k<LoopPrec::F32, false><<<grid, block, 0, s>>>(x, a, z, M, N, K, dummy);
        else matmul_nt_tiled_k<LoopPrec::F16, false><<<grid, block, 0, s>>>(x, a, z, M, N, K, dummy);
    }
}

void launch_matmul_nn(const float* z, const float* b_t, void* y, LoopPrec out_p, bool accum,
                      int M, int N, int K, cudaStream_t s) {
    if (M <= 8) {
        int gx = (N + 255) / 256;
        if (out_p == LoopPrec::F32) {
            if (accum) proj_b_add_small_t_k<LoopPrec::F32, true><<<gx, 256, 0, s>>>(z, b_t, y, M, K, N);
            else proj_b_add_small_t_k<LoopPrec::F32, false><<<gx, 256, 0, s>>>(z, b_t, y, M, K, N);
        } else {
            if (accum) proj_b_add_small_t_k<LoopPrec::F16, true><<<gx, 256, 0, s>>>(z, b_t, y, M, K, N);
            else proj_b_add_small_t_k<LoopPrec::F16, false><<<gx, 256, 0, s>>>(z, b_t, y, M, K, N);
        }
        return;
    }
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    dim3 block(32, 32);
    if (out_p == LoopPrec::F32) {
        if (accum) matmul_nn_tiled_k<LoopPrec::F32, true><<<grid, block, 0, s>>>(z, b_t, y, M, N, K);
        else matmul_nn_tiled_k<LoopPrec::F32, false><<<grid, block, 0, s>>>(z, b_t, y, M, N, K);
    } else {
        if (accum) matmul_nn_tiled_k<LoopPrec::F16, true><<<grid, block, 0, s>>>(z, b_t, y, M, N, K);
        else matmul_nn_tiled_k<LoopPrec::F16, false><<<grid, block, 0, s>>>(z, b_t, y, M, N, K);
    }
}

}

LoopAdapter::~LoopAdapter() = default;

void LoopAdapter::ensure_scratch(int T, bool need_m_ref) {
    const std::size_t hc_dim = static_cast<std::size_t>(mcfg_.HC) * mcfg_.D;
    const bool grow_cap = (T > scratch_cap_T_);
    const int new_cap = grow_cap ? std::max(T, scratch_cap_T_ == 0 ? 1024 : scratch_cap_T_ * 2) : scratch_cap_T_;
    if (grow_cap) {
        d_anchor_ = DeviceBuffer(static_cast<std::size_t>(new_cap) * hc_dim * sizeof(float));
        d_m_prev_ = DeviceBuffer(static_cast<std::size_t>(new_cap) * hc_dim * sizeof(float));
        const int ws_cap = std::min(new_cap, kTileCapT);
        if (!d_ws1_.data()) {
            d_ws1_ = DeviceBuffer(static_cast<std::size_t>(ws_cap) * 2 * hc_dim * sizeof(float));
            const std::size_t ws2_cols = std::max<std::size_t>(hc_dim + mcfg_.HC, static_cast<std::size_t>(std::max(acfg_.mixer_rank, acfg_.entry_rank)));
            d_ws2_ = DeviceBuffer(static_cast<std::size_t>(ws_cap) * ws2_cols * sizeof(float));
        }
        scratch_cap_T_ = new_cap;
    }
    if (need_m_ref && d_m_ref_.size() < static_cast<std::size_t>(new_cap) * hc_dim * sizeof(float)) {
        d_m_ref_ = DeviceBuffer(static_cast<std::size_t>(new_cap) * hc_dim * sizeof(float));
    }
    scratch_bytes_ = d_anchor_.size() + d_m_prev_.size() + d_m_ref_.size() + d_ws1_.size() + d_ws2_.size();
}

std::pair<int, int> LoopAdapter::compute_pass_rem_indices(int pass, int total_passes, int n_slots) const {
    if (pass < 1 || n_slots <= 0) return {0, 0};
    int max_slot = n_slots - 1;
    if (acfg_.t_max > 0) {
        max_slot = std::min(max_slot, std::max(0, acfg_.t_max - 2));
    }
    int pi = std::max(0, std::min(pass - 1, max_slot));
    int ri = std::max(0, std::min(total_passes - 1 - pass, max_slot));
    return {pi, ri};
}

void LoopAdapter::load(const std::string& safetensors_path, const Config& cfg, const TpShard* tp) {
    mcfg_ = cfg;
    weight_bufs_.clear();
    weight_bytes_ = 0;
    loaded_ = false;

    const int rank = tp ? tp->rank : 0;
    const int world = tp ? tp->world : 1;
    if (world != 1 && world != 2) {
        throw std::runtime_error("LoopAdapter: only world 1 or 2 supported, got " + std::to_string(world));
    }

    std::string json_path = safetensors_path;
    auto dot = json_path.rfind(".safetensors");
    if (dot != std::string::npos) {
        json_path.replace(dot, std::string::npos, ".json");
    } else {
        json_path += ".json";
    }
    {
        std::ifstream chk(json_path);
        if (!chk) {
            auto slash = safetensors_path.rfind('/');
            json_path = (slash == std::string::npos ? "" : safetensors_path.substr(0, slash + 1)) + "ckpt_final.json";
        }
    }
    acfg_ = parse_adapter_json(json_path);
    if (acfg_.version != 3 || acfg_.arch != "qwen4_exp") {
        throw std::runtime_error("LoopAdapter: unsupported version/arch in " + json_path);
    }
    if (acfg_.lora_rank > kMaxLoraRank || acfg_.coda_lora_rank > kMaxLoraRank || acfg_.router_lora_rank > kMaxLoraRank) {
        throw std::runtime_error("LoopAdapter: lora rank exceeds kMaxLoraRank");
    }
    if (acfg_.core_start < 0 || acfg_.core_end > cfg.L || acfg_.core_start >= acfg_.core_end) {
        throw std::runtime_error("LoopAdapter: core band out of model layer bounds");
    }

    const SfFile sf = parse_safetensors_header(safetensors_path);
    auto upload_f32 = [&](const std::vector<float>& host) -> const float* {
        DeviceBuffer db(host.size() * sizeof(float));
        LA_CUDA_CHECK(cudaMemcpy(db.data(), host.data(), db.size(), cudaMemcpyHostToDevice));
        const float* p = db.as<float>();
        weight_bytes_ += db.size();
        weight_bufs_.push_back(std::move(db));
        return p;
    };

    const std::uint64_t hc_dim = static_cast<std::uint64_t>(cfg.HC) * cfg.D;
    const std::uint64_t n_slots = static_cast<std::uint64_t>(std::max(1, acfg_.max_passes - 1));

    {
        auto ea = sf.read_f32("workspace_entry.entry_a", {static_cast<std::uint64_t>(acfg_.entry_rank), 2 * hc_dim});
        auto eb = sf.read_f32("workspace_entry.entry_b", {hc_dim, static_cast<std::uint64_t>(acfg_.entry_rank)});
        auto eb_t = transpose_2d(eb, static_cast<int>(hc_dim), acfg_.entry_rank);
        entry_.present = true;
        entry_.rank = acfg_.entry_rank;
        entry_.n_slots = static_cast<int>(n_slots);
        entry_.d_norm_s = upload_f32(sf.read_f32("workspace_entry.norm_s.weight", {hc_dim}));
        entry_.d_norm_a = upload_f32(sf.read_f32("workspace_entry.norm_a.weight", {hc_dim}));
        entry_.d_entry_a = upload_f32(ea);
        entry_.d_entry_b = upload_f32(eb_t);
        entry_.d_g_state_base = upload_f32(sf.read_f32("workspace_entry.g_state_base", {hc_dim}));
        entry_.d_g_state_pass = upload_f32(sf.read_f32("workspace_entry.g_state_pass", {n_slots, hc_dim}));
        entry_.d_g_state_rem = upload_f32(sf.read_f32("workspace_entry.g_state_rem", {n_slots, hc_dim}));
        entry_.d_g_mix_base = upload_f32(sf.read_f32("workspace_entry.g_mix_base", {hc_dim}));
        entry_.d_g_mix_pass = upload_f32(sf.read_f32("workspace_entry.g_mix_pass", {n_slots, hc_dim}));
        entry_.d_g_mix_rem = upload_f32(sf.read_f32("workspace_entry.g_mix_rem", {n_slots, hc_dim}));
    }

    auto load_lora_common = [&](const std::string& prefix, int in_full, int out_full, int r, bool is_core,
                                const std::vector<float>* a_override, const std::vector<float>* b_override,
                                int in_local, int out_local) -> LoopLoraMat {
        LoopLoraMat m;
        m.present = true;
        m.rank = r;
        m.in_dim = in_local;
        m.out_dim = out_local;
        m.scale = acfg_.lora_alpha / static_cast<float>(r);
        m.has_deltas = is_core;
        m.n_slots = is_core ? static_cast<int>(n_slots) : 0;

        auto a_host = a_override ? *a_override : sf.read_f32(prefix + ".lora_a", {static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(in_full)});
        auto b_host = b_override ? *b_override : sf.read_f32(prefix + ".lora_b", {static_cast<std::uint64_t>(out_full), static_cast<std::uint64_t>(r)});
        auto b_t = transpose_2d(b_host, out_local, r);
        m.d_a = upload_f32(a_host);
        m.d_b = upload_f32(b_t);
        if (is_core) {
            m.h_pass_delta = sf.read_f32(prefix + ".pass_delta", {n_slots, static_cast<std::uint64_t>(r)});
            m.h_rem_delta = sf.read_f32(prefix + ".rem_delta", {n_slots, static_cast<std::uint64_t>(r)});
        }
        return m;
    };

    const int hk = cfg.ssm_Hk, hv = cfg.ssm_Hv, dk = cfg.ssm_dk, dv = cfg.ssm_dv;
    const int hk_l = hk / world, hv_l = hv / world;
    const int key_full = hk * dk, key_l = hk_l * dk;
    const int val_full = hv * dv, val_l = hv_l * dv;

    auto populate_layer_loras = [&](std::vector<LoopLoraMat>& dst, const std::string& pfx, int global_layer, bool is_core, int r_main, int r_gate) {
        dst.assign(static_cast<int>(LoopLoraSlot::Count), LoopLoraMat{});
        if (cfg.is_qsa(global_layer)) {
            const int q_dim = cfg.H * 2 * cfg.hd;
            const int kv_dim = cfg.KV * cfg.hd;
            const int o_in = cfg.H * cfg.hd;
            dst[static_cast<int>(LoopLoraSlot::QsaQ)] = load_lora_common(pfx + "self_attn.q_proj", cfg.D, q_dim, r_main, is_core, nullptr, nullptr, cfg.D, q_dim);
            dst[static_cast<int>(LoopLoraSlot::QsaK)] = load_lora_common(pfx + "self_attn.k_proj", cfg.D, kv_dim, r_main, is_core, nullptr, nullptr, cfg.D, kv_dim);
            dst[static_cast<int>(LoopLoraSlot::QsaV)] = load_lora_common(pfx + "self_attn.v_proj", cfg.D, kv_dim, r_main, is_core, nullptr, nullptr, cfg.D, kv_dim);
            dst[static_cast<int>(LoopLoraSlot::QsaO)] = load_lora_common(pfx + "self_attn.o_proj", o_in, cfg.D, r_main, is_core, nullptr, nullptr, o_in, cfg.D);
            if (tp && tp->world == 2 && tp->attn_shard) {
                auto q_b_full = sf.read_f32(pfx + "self_attn.q_proj.lora_b", {static_cast<std::uint64_t>(q_dim), static_cast<std::uint64_t>(r_main)});
                auto q_b_sh = slice_rows(q_b_full, r_main, rank * (q_dim / 2), q_dim / 2);
                dst[static_cast<int>(LoopLoraSlot::QsaQSharded)] = load_lora_common(pfx + "self_attn.q_proj", cfg.D, q_dim, r_main, is_core, nullptr, &q_b_sh, cfg.D, q_dim / 2);

                auto o_a_full = sf.read_f32(pfx + "self_attn.o_proj.lora_a", {static_cast<std::uint64_t>(r_main), static_cast<std::uint64_t>(o_in)});
                auto o_a_sh = slice_cols(o_a_full, r_main, o_in, rank * (o_in / 2), o_in / 2);
                dst[static_cast<int>(LoopLoraSlot::QsaOSharded)] = load_lora_common(pfx + "self_attn.o_proj", o_in, cfg.D, r_main, is_core, &o_a_sh, nullptr, o_in / 2, cfg.D);
            }
        } else {
            const int qkv_full = 2 * key_full + val_full;
            const int qkv_loc = 2 * key_l + val_l;
            auto qkv_b_full = sf.read_f32(pfx + "linear_attn.in_proj_qkv.lora_b", {static_cast<std::uint64_t>(qkv_full), static_cast<std::uint64_t>(r_main)});
            std::vector<float> qkv_b_loc(static_cast<std::size_t>(qkv_loc) * r_main);
            std::memcpy(qkv_b_loc.data(),
                        qkv_b_full.data() + static_cast<std::size_t>(rank) * key_l * r_main,
                        static_cast<std::size_t>(key_l) * r_main * sizeof(float));
            std::memcpy(qkv_b_loc.data() + static_cast<std::size_t>(key_l) * r_main,
                        qkv_b_full.data() + (static_cast<std::size_t>(key_full) + rank * key_l) * r_main,
                        static_cast<std::size_t>(key_l) * r_main * sizeof(float));
            for (int hl = 0; hl < hv_l; ++hl) {
                int hhf = hf_vhead_for_local(hl, hk, hv, rank, world);
                std::memcpy(qkv_b_loc.data() + (static_cast<std::size_t>(2 * key_l) + hl * dv) * r_main,
                            qkv_b_full.data() + (static_cast<std::size_t>(2 * key_full) + hhf * dv) * r_main,
                            static_cast<std::size_t>(dv) * r_main * sizeof(float));
            }
            dst[static_cast<int>(LoopLoraSlot::GdnQkv)] = load_lora_common(pfx + "linear_attn.in_proj_qkv", cfg.D, qkv_full, r_main, is_core, nullptr, &qkv_b_loc, cfg.D, qkv_loc);

            auto z_b_full = sf.read_f32(pfx + "linear_attn.in_proj_z.lora_b", {static_cast<std::uint64_t>(val_full), static_cast<std::uint64_t>(r_main)});
            std::vector<float> z_b_loc(static_cast<std::size_t>(val_l) * r_main);
            for (int hl = 0; hl < hv_l; ++hl) {
                int hhf = hf_vhead_for_local(hl, hk, hv, rank, world);
                std::memcpy(z_b_loc.data() + static_cast<std::size_t>(hl) * dv * r_main,
                            z_b_full.data() + static_cast<std::size_t>(hhf) * dv * r_main,
                            static_cast<std::size_t>(dv) * r_main * sizeof(float));
            }
            dst[static_cast<int>(LoopLoraSlot::GdnZ)] = load_lora_common(pfx + "linear_attn.in_proj_z", cfg.D, val_full, r_main, is_core, nullptr, &z_b_loc, cfg.D, val_l);

            for (auto [slot, suffix] : std::vector<std::pair<LoopLoraSlot, const char*>>{
                     {LoopLoraSlot::GdnA, "linear_attn.in_proj_a"},
                     {LoopLoraSlot::GdnB, "linear_attn.in_proj_b"}}) {
                auto ab_b_full = sf.read_f32(pfx + suffix + ".lora_b", {static_cast<std::uint64_t>(hv), static_cast<std::uint64_t>(r_main)});
                std::vector<float> ab_b_loc(static_cast<std::size_t>(hv_l) * r_main);
                for (int hl = 0; hl < hv_l; ++hl) {
                    int hhf = hf_vhead_for_local(hl, hk, hv, rank, world);
                    std::memcpy(ab_b_loc.data() + static_cast<std::size_t>(hl) * r_main,
                                ab_b_full.data() + static_cast<std::size_t>(hhf) * r_main,
                                static_cast<std::size_t>(r_main) * sizeof(float));
                }
                dst[static_cast<int>(slot)] = load_lora_common(pfx + suffix, cfg.D, hv, r_main, is_core, nullptr, &ab_b_loc, cfg.D, hv_l);
            }

            auto out_a_full = sf.read_f32(pfx + "linear_attn.out_proj.lora_a", {static_cast<std::uint64_t>(r_main), static_cast<std::uint64_t>(val_full)});
            std::vector<float> out_a_loc(static_cast<std::size_t>(r_main) * val_l);
            for (int k = 0; k < r_main; ++k) {
                for (int hl = 0; hl < hv_l; ++hl) {
                    int hhf = hf_vhead_for_local(hl, hk, hv, rank, world);
                    std::memcpy(out_a_loc.data() + static_cast<std::size_t>(k) * val_l + hl * dv,
                                out_a_full.data() + static_cast<std::size_t>(k) * val_full + hhf * dv,
                                static_cast<std::size_t>(dv) * sizeof(float));
                }
            }
            dst[static_cast<int>(LoopLoraSlot::GdnOut)] = load_lora_common(pfx + "linear_attn.out_proj", val_full, cfg.D, r_main, is_core, &out_a_loc, nullptr, val_l, cfg.D);
        }

        dst[static_cast<int>(LoopLoraSlot::MoeGate)] = load_lora_common(pfx + "mlp.gate", cfg.D, cfg.NE, r_gate, is_core, nullptr, nullptr, cfg.D, cfg.NE);

        const bool sh_split = (tp && tp->world > 1 && tp->shared_split);
        const bool sh_owns_all = (!tp || tp->world == 1 || tp->rank == 0);
        if (sh_split) {
            const int half = cfg.FF / world;
            auto g_b = slice_rows(sf.read_f32(pfx + "mlp.shared_expert.gate_proj.lora_b", {static_cast<std::uint64_t>(cfg.FF), static_cast<std::uint64_t>(r_main)}), r_main, rank * half, half);
            auto u_b = slice_rows(sf.read_f32(pfx + "mlp.shared_expert.up_proj.lora_b", {static_cast<std::uint64_t>(cfg.FF), static_cast<std::uint64_t>(r_main)}), r_main, rank * half, half);
            auto d_a = slice_cols(sf.read_f32(pfx + "mlp.shared_expert.down_proj.lora_a", {static_cast<std::uint64_t>(r_main), static_cast<std::uint64_t>(cfg.FF)}), r_main, cfg.FF, rank * half, half);
            dst[static_cast<int>(LoopLoraSlot::ShGate)] = load_lora_common(pfx + "mlp.shared_expert.gate_proj", cfg.D, cfg.FF, r_main, is_core, nullptr, &g_b, cfg.D, half);
            dst[static_cast<int>(LoopLoraSlot::ShUp)] = load_lora_common(pfx + "mlp.shared_expert.up_proj", cfg.D, cfg.FF, r_main, is_core, nullptr, &u_b, cfg.D, half);
            dst[static_cast<int>(LoopLoraSlot::ShDown)] = load_lora_common(pfx + "mlp.shared_expert.down_proj", cfg.FF, cfg.D, r_main, is_core, &d_a, nullptr, half, cfg.D);
        } else if (sh_owns_all) {
            dst[static_cast<int>(LoopLoraSlot::ShGate)] = load_lora_common(pfx + "mlp.shared_expert.gate_proj", cfg.D, cfg.FF, r_main, is_core, nullptr, nullptr, cfg.D, cfg.FF);
            dst[static_cast<int>(LoopLoraSlot::ShUp)] = load_lora_common(pfx + "mlp.shared_expert.up_proj", cfg.D, cfg.FF, r_main, is_core, nullptr, nullptr, cfg.D, cfg.FF);
            dst[static_cast<int>(LoopLoraSlot::ShDown)] = load_lora_common(pfx + "mlp.shared_expert.down_proj", cfg.FF, cfg.D, r_main, is_core, nullptr, nullptr, cfg.FF, cfg.D);
        }
    };

    const int n_core = acfg_.core_end - acfg_.core_start;
    mixers_.resize(n_core);
    core_loras_.resize(n_core);
    for (int step = 0; step < n_core; ++step) {
        const std::string mp = "core_steps." + std::to_string(step) + ".mixer.";
        auto ma = sf.read_f32(mp + "mix_a", {static_cast<std::uint64_t>(acfg_.mixer_rank), hc_dim});
        auto mb = sf.read_f32(mp + "mix_b", {hc_dim, static_cast<std::uint64_t>(acfg_.mixer_rank)});
        auto mb_t = transpose_2d(mb, static_cast<int>(hc_dim), acfg_.mixer_rank);
        LoopMixerParams& mx = mixers_[step];
        mx.present = true;
        mx.rank = acfg_.mixer_rank;
        mx.n_slots = static_cast<int>(n_slots);
        mx.d_norm = upload_f32(sf.read_f32(mp + "norm.weight", {hc_dim}));
        mx.d_mix_a = upload_f32(ma);
        mx.d_mix_b = upload_f32(mb_t);
        mx.d_gamma = upload_f32(sf.read_f32(mp + "gamma", {hc_dim}));
        mx.d_gamma_pass = upload_f32(sf.read_f32(mp + "gamma_pass", {n_slots, hc_dim}));
        mx.d_gamma_rem = upload_f32(sf.read_f32(mp + "gamma_rem", {n_slots, hc_dim}));
        mx.d_dkappa = upload_f32(sf.read_f32(mp + "delta_kappa", {hc_dim}));
        mx.d_dkappa_pass = upload_f32(sf.read_f32(mp + "dkappa_pass", {n_slots, hc_dim}));
        mx.d_dkappa_rem = upload_f32(sf.read_f32(mp + "dkappa_rem", {n_slots, hc_dim}));

        const std::string lp = "core_steps." + std::to_string(step) + ".layer.";
        populate_layer_loras(core_loras_[step], lp, acfg_.core_start + step, true, acfg_.lora_rank, acfg_.router_lora_rank);
    }

    coda_loras_.resize(acfg_.coda_lora_layers);
    for (int ci = 0; ci < acfg_.coda_lora_layers; ++ci) {
        const std::string cp = "coda." + std::to_string(ci) + ".";
        populate_layer_loras(coda_loras_[ci], cp, acfg_.core_end + ci, false, acfg_.coda_lora_rank, acfg_.coda_lora_rank);
    }

    bridges_.assign(cfg.L, LoopBridgeParams{});
    if (acfg_.enable_dflash_bridges) {
        for (int l = 0; l < cfg.L; ++l) {
            const std::string bp = "dflash_bridges.layer_" + std::to_string(l) + ".";
            if (!sf.contains(bp + "norm.weight")) continue;
            LoopBridgeParams& b = bridges_[l];
            b.present = true;
            b.rank = 64;
            b.d_norm = upload_f32(sf.read_f32(bp + "norm.weight", {static_cast<std::uint64_t>(cfg.D)}));
            b.d_proj_a = upload_f32(sf.read_f32(bp + "proj_a", {64ULL, static_cast<std::uint64_t>(cfg.D)}));
            auto pb = sf.read_f32(bp + "proj_b", {static_cast<std::uint64_t>(cfg.D), 64ULL});
            b.d_proj_b = upload_f32(transpose_2d(pb, cfg.D, 64));
        }
    }

    ensure_scratch(1024, false);
    loaded_ = true;
}

const LoopLoraMat* LoopAdapter::find_lora(int layer, int pass, LoopLoraSlot slot) const {
    if (!loaded_) return nullptr;
    const int si = static_cast<int>(slot);
    if (si < 0 || si >= static_cast<int>(LoopLoraSlot::Count)) return nullptr;
    if (layer >= acfg_.core_start && layer < acfg_.core_end) {
        const LoopLoraMat& m = core_loras_[layer - acfg_.core_start][si];
        return m.present ? &m : nullptr;
    }
    if (pass == 0 && layer >= acfg_.core_end && layer < acfg_.core_end + acfg_.coda_lora_layers) {
        const LoopLoraMat& m = coda_loras_[layer - acfg_.core_end][si];
        return m.present ? &m : nullptr;
    }
    return nullptr;
}

bool LoopAdapter::has_lora(int layer, int pass, LoopLoraSlot slot) const {
    return find_lora(layer, pass, slot) != nullptr;
}

bool LoopAdapter::has_dflash_bridge(int layer) const {
    return loaded_ && layer >= 0 && layer < static_cast<int>(bridges_.size()) && bridges_[layer].present;
}

void LoopAdapter::save_anchor(const float* x, int T, cudaStream_t s) {
    ensure_scratch(T);
    const std::size_t n = static_cast<std::size_t>(T) * mcfg_.HC * mcfg_.D;
    LA_CUDA_CHECK(cudaMemcpyAsync(d_anchor_.data(), x, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
}

void LoopAdapter::save_m_prev(const float* x, int T, cudaStream_t s) {
    ensure_scratch(T);
    const std::size_t n = static_cast<std::size_t>(T) * mcfg_.HC * mcfg_.D;
    LA_CUDA_CHECK(cudaMemcpyAsync(d_m_prev_.data(), x, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
}

void LoopAdapter::save_m_ref(const float* x, int T, cudaStream_t s) {
    ensure_scratch(T, true);
    const std::size_t n = static_cast<std::size_t>(T) * mcfg_.HC * mcfg_.D;
    LA_CUDA_CHECK(cudaMemcpyAsync(d_m_ref_.data(), x, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
}

void LoopAdapter::apply_workspace_entry(float* x, int pass, int total_passes, int T, cudaStream_t s) {
    debug_workspace_entry(d_anchor_.as<float>(), d_m_prev_.as<float>(), x, pass, total_passes, T, s);
}

void LoopAdapter::debug_workspace_entry(const float* anchor, const float* m_prev, float* out,
                                        int pass, int total_passes, int T, cudaStream_t s) {
    if (!loaded_ || !entry_.present || pass < 1 || T <= 0) return;
    ensure_scratch(T);
    const int hc = mcfg_.HC, D = mcfg_.D, hc_dim = hc * D;
    const auto [pi, ri] = compute_pass_rem_indices(pass, total_passes, entry_.n_slots);

    for (int t0 = 0; t0 < T; t0 += kTileCapT) {
        const int Tc = std::min(kTileCapT, T - t0);
        const std::size_t off = static_cast<std::size_t>(t0) * hc_dim;
        const float* a_t = anchor + off;
        const float* mp_t = m_prev + off;
        float* out_t = out + off;

        float* cat = d_ws1_.as<float>();
        grouped_rmsnorm_f32_k<<<Tc * hc, 256, 0, s>>>(mp_t, entry_.d_norm_s, cat, Tc, hc, D, mcfg_.eps, 2 * hc_dim, 0);
        grouped_rmsnorm_f32_k<<<Tc * hc, 256, 0, s>>>(a_t, entry_.d_norm_a, cat, Tc, hc, D, mcfg_.eps, 2 * hc_dim, hc_dim);

        float* delta = d_ws2_.as<float>();
        launch_matmul_nt(cat, LoopPrec::F32, entry_.d_entry_a, out_t, Tc, entry_.rank, 2 * hc_dim, nullptr, s);
        launch_matmul_nn(out_t, entry_.d_entry_b, delta, LoopPrec::F32, false, Tc, hc_dim, entry_.rank, s);

        float* rms_a = d_ws2_.as<float>() + static_cast<std::size_t>(Tc) * hc_dim;
        per_stream_rms_k<<<Tc * hc, 256, 0, s>>>(a_t, rms_a, Tc, hc, D, mcfg_.eps);

        const std::size_t n_elem = static_cast<std::size_t>(Tc) * hc_dim;
        const int grid = static_cast<int>((n_elem + 255) / 256);
        workspace_entry_epilogue_k<<<grid, 256, 0, s>>>(
            a_t, cat, delta, rms_a,
            entry_.d_g_state_base, entry_.d_g_state_pass + static_cast<std::size_t>(pi) * hc_dim, entry_.d_g_state_rem + static_cast<std::size_t>(ri) * hc_dim,
            entry_.d_g_mix_base, entry_.d_g_mix_pass + static_cast<std::size_t>(pi) * hc_dim, entry_.d_g_mix_rem + static_cast<std::size_t>(ri) * hc_dim,
            out_t, Tc, hc, D, 2 * hc_dim);
    }
}

void LoopAdapter::apply_cross_pass_mixer(int layer, int pass, int total_passes, float* x, int T, cudaStream_t s) {
    if (!is_core_layer(layer) || pass < 1 || T <= 0) return;
    debug_cross_pass_mixer(layer - acfg_.core_start, x, d_m_prev_.as<float>(), x, pass, total_passes, T, s);
}

void LoopAdapter::debug_cross_pass_mixer(int step_idx, const float* x, const float* m_prev, float* out,
                                         int pass, int total_passes, int T, cudaStream_t s) {
    if (!loaded_ || step_idx < 0 || step_idx >= static_cast<int>(mixers_.size()) || pass < 1 || T <= 0) return;
    const LoopMixerParams& mx = mixers_[step_idx];
    if (!mx.present) return;
    ensure_scratch(T);
    const int hc = mcfg_.HC, D = mcfg_.D, hc_dim = hc * D;
    const auto [pi, ri] = compute_pass_rem_indices(pass, total_passes, mx.n_slots);

    for (int t0 = 0; t0 < T; t0 += kTileCapT) {
        const int Tc = std::min(kTileCapT, T - t0);
        const std::size_t off = static_cast<std::size_t>(t0) * hc_dim;
        const float* x_t = x + off;
        const float* mp_t = m_prev + off;
        float* out_t = out + off;

        float* u = d_ws1_.as<float>();
        float* hidden = u + static_cast<std::size_t>(Tc) * hc_dim;
        float* delta = d_ws2_.as<float>();

        grouped_rmsnorm_f32_k<<<Tc * hc, 256, 0, s>>>(mp_t, mx.d_norm, u, Tc, hc, D, mcfg_.eps, hc_dim, 0);
        launch_matmul_nt(u, LoopPrec::F32, mx.d_mix_a, hidden, Tc, mx.rank, hc_dim, nullptr, s);
        launch_matmul_nn(hidden, mx.d_mix_b, delta, LoopPrec::F32, false, Tc, hc_dim, mx.rank, s);

        if (out_t != x_t) {
            LA_CUDA_CHECK(cudaMemcpyAsync(out_t, x_t, static_cast<std::size_t>(Tc) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        const std::size_t n_elem = static_cast<std::size_t>(Tc) * hc_dim;
        const int grid = static_cast<int>((n_elem + 255) / 256);
        cross_pass_mixer_epilogue_k<<<grid, 256, 0, s>>>(
            out_t, delta,
            mx.d_gamma, mx.d_gamma_pass + static_cast<std::size_t>(pi) * hc_dim, mx.d_gamma_rem + static_cast<std::size_t>(ri) * hc_dim,
            mx.d_dkappa, mx.d_dkappa_pass + static_cast<std::size_t>(pi) * hc_dim, mx.d_dkappa_rem + static_cast<std::size_t>(ri) * hc_dim,
            Tc, hc_dim);
    }
}

void LoopAdapter::apply_loop_cd(float* x, float omega, int T, cudaStream_t s) {
    if (!loaded_ || omega == 0.f || T <= 0) return;
    ensure_scratch(T, true);
    const int hc_dim = mcfg_.HC * mcfg_.D;
    for (int t0 = 0; t0 < T; t0 += kTileCapT) {
        const int Tc = std::min(kTileCapT, T - t0);
        const std::size_t off = static_cast<std::size_t>(t0) * hc_dim;
        float* tmp = d_ws2_.as<float>();
        debug_loop_cd(x + off, d_m_ref_.as<float>() + off, tmp, omega, Tc, s);
        LA_CUDA_CHECK(cudaMemcpyAsync(x + off, tmp, static_cast<std::size_t>(Tc) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
}

void LoopAdapter::debug_loop_cd(const float* m_cur, const float* m_ref, float* out, float omega, int T, cudaStream_t s) {
    if (T <= 0) return;
    if (omega == 0.f) {
        if (out != m_cur) {
            const std::size_t n = static_cast<std::size_t>(T) * mcfg_.HC * mcfg_.D;
            LA_CUDA_CHECK(cudaMemcpyAsync(out, m_cur, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        return;
    }
    loop_cd_hidden_k<<<T * mcfg_.HC, 256, 0, s>>>(m_cur, m_ref, out, omega, T, mcfg_.HC, mcfg_.D, mcfg_.eps);
}

void LoopAdapter::add_lora(int layer, int pass, int total_passes, LoopLoraSlot slot,
                           const void* x, LoopPrec in_prec, void* y, LoopPrec out_prec, int T, cudaStream_t s) {
    if (T <= 0) return;
    const LoopLoraMat* m = find_lora(layer, pass, slot);
    if (!m) return;
    ensure_scratch(T);

    Gate32 gate{};
    const auto [pi, ri] = compute_pass_rem_indices(pass, total_passes, m->n_slots);
    for (int r = 0; r < m->rank; ++r) {
        float g = 1.0f;
        if (m->has_deltas && pass >= 1 && m->n_slots > 0) {
            g += m->h_pass_delta[static_cast<std::size_t>(pi) * m->rank + r] +
                 m->h_rem_delta[static_cast<std::size_t>(ri) * m->rank + r];
        }
        gate.v[r] = g * m->scale;
    }

    const std::size_t in_elem = (in_prec == LoopPrec::F16) ? 2ULL : 4ULL;
    const std::size_t out_elem = (out_prec == LoopPrec::F16) ? 2ULL : 4ULL;
    const auto* x_bytes = static_cast<const std::uint8_t*>(x);
    auto* y_bytes = static_cast<std::uint8_t*>(y);
    float* z = d_ws1_.as<float>();
    for (int t0 = 0; t0 < T; t0 += kTileCapT) {
        const int tc = std::min(kTileCapT, T - t0);
        const void* xt = x_bytes + static_cast<std::size_t>(t0) * m->in_dim * in_elem;
        void* yt = y_bytes + static_cast<std::size_t>(t0) * m->out_dim * out_elem;
        launch_matmul_nt(xt, in_prec, m->d_a, z, tc, m->rank, m->in_dim, &gate, s);
        launch_matmul_nn(z, m->d_b, yt, out_prec, true, tc, m->out_dim, m->rank, s);
    }
}

void LoopAdapter::apply_dflash_bridge(int layer, float* h, int T, cudaStream_t s) {
    if (!has_dflash_bridge(layer) || T <= 0) return;
    const LoopBridgeParams& b = bridges_[layer];
    ensure_scratch(T);
    const int D = mcfg_.D;
    for (int t0 = 0; t0 < T; t0 += kTileCapT) {
        const int tc = std::min(kTileCapT, T - t0);
        float* ht = h + static_cast<std::size_t>(t0) * D;
        float* u = d_ws1_.as<float>();
        float* hid = u + static_cast<std::size_t>(tc) * D;
        float* delta = d_ws2_.as<float>();
        grouped_rmsnorm_f32_k<<<tc, 256, 0, s>>>(ht, b.d_norm, u, tc, 1, D, mcfg_.eps, D, 0);
        launch_matmul_nt(u, LoopPrec::F32, b.d_proj_a, hid, tc, b.rank, D, nullptr, s);
        launch_matmul_nn(hid, b.d_proj_b, delta, LoopPrec::F32, false, tc, D, b.rank, s);
        const int n = tc * D;
        residual_add_f32_k<<<(n + 255) / 256, 256, 0, s>>>(ht, delta, n);
    }
}

void LoopAdapter::swiglu_f32(const float* gate, const float* up, float* out, int n, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_f32_k<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, n);
}

const float* LoopAdapter::prepare_dflash_tap(int layer, const float* x, int T, int HC,
                                             const float* pend_y, const float* pend_inj, const float* abl_r, cudaStream_t s) {
    if (T > kTileCapT) throw std::runtime_error("LoopAdapter::prepare_dflash_tap: T exceeds kTileCapT");
    ensure_scratch(T);
    const int D = mcfg_.D;
    const std::size_t total = static_cast<std::size_t>(T) * D;
    float* h = d_ws2_.as<float>();
    if (pend_y && pend_inj && abl_r) {
        float* dots = d_ws1_.as<float>();
        dot_row_abl_k<<<T, 256, 0, s>>>(pend_y, abl_r, dots, T, D);
        reduce_hc_tap_abl_k<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(x, pend_y, pend_inj, abl_r, dots, h, T, HC, D);
    } else {
        reduce_hc_tap_k<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(x, pend_y, pend_inj, 0.f, h, T, HC, D);
    }
    if (has_dflash_bridge(layer)) {
        const LoopBridgeParams& b = bridges_[layer];
        float* u = d_ws1_.as<float>();
        float* hid = u + total;
        float* delta = hid + static_cast<std::size_t>(T) * b.rank;
        grouped_rmsnorm_f32_k<<<T, 256, 0, s>>>(h, b.d_norm, u, T, 1, D, mcfg_.eps, D, 0);
        launch_matmul_nt(u, LoopPrec::F32, b.d_proj_a, hid, T, b.rank, D, nullptr, s);
        launch_matmul_nn(hid, b.d_proj_b, delta, LoopPrec::F32, false, T, D, b.rank, s);
        residual_add_f32_k<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(h, delta, static_cast<int>(total));
    }
    return h;
}

}
