#include "model.h"

#include "trellis_engine.h"

#include "slgguf/kernels/native_mmvq.hpp"
#include "host_dequant.h"
#include "ops/kernel/ggml_quant_ref.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>

namespace starlight::flash_next {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("flash_next: " + m); }

void apply_trellis_expert_layout(slgguf::kernels::NativeExpertLayout& L, int gu, int dn, int D, int FF) {
    if (!trellis::type_id(gu)) return;
    const starlight::ggml_ref::TypeInfo* tg = starlight::ggml_ref::find_type(gu);
    const starlight::ggml_ref::TypeInfo* td = starlight::ggml_ref::find_type(dn);
    if (!tg || !td) fail("trellis expert: ggml type not in ggml_quant_ref");
    L.gu_type = gu;
    L.d_type = dn;
    L.n_embd = D;
    L.n_ff = FF;
    L.gu_row = (static_cast<std::size_t>(D) / static_cast<std::size_t>(tg->block_elems)) * static_cast<std::size_t>(tg->block_bytes);
    L.d_row = (static_cast<std::size_t>(FF) / static_cast<std::size_t>(td->block_elems)) * static_cast<std::size_t>(td->block_bytes);
    L.up_off = static_cast<std::size_t>(FF) * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + static_cast<std::size_t>(D) * L.d_row;
}

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr std::uint32_t kF32 = 0, kF16 = 1, kBF16 = 30, kI8 = 24;

struct OverlayEntry {
    std::shared_ptr<const artifact::GgufModel> model;
    bool filtered = false;
    std::regex re;
    bool takes(const std::string& name) const { return !filtered || std::regex_search(name, re); }
};
std::vector<OverlayEntry> g_overlays;
std::string g_experts_sidecar_path;

const artifact::GgufTensorInfo* overlay_find(const std::string& name) {
    for (auto it = g_overlays.rbegin(); it != g_overlays.rend(); ++it) {
        if (!it->takes(name)) continue;
        if (const artifact::GgufTensorInfo* t = it->model->find(name)) return t;
    }
    return nullptr;
}

struct Uploader {
    const artifact::GgufModel& g;
    std::vector<DeviceBuffer>& bufs;
    std::size_t& bytes;
    bool no_overlay = false;

    const artifact::GgufTensorInfo& info(const std::string& name) const {
        const artifact::GgufTensorInfo* t = nullptr;
        if (!no_overlay) t = overlay_find(name);
        if (!t) t = g.find(name);
        if (!t) fail("tensor missing: " + name);
        if (!t->available || !t->data) fail("tensor not available in the mapping: " + name);
        return *t;
    }
    const void* up(const artifact::GgufTensorInfo& t) {
        DeviceBuffer b(t.nbytes);
        cuda_ok(cudaMemcpy(b.data(), t.data, t.nbytes, cudaMemcpyHostToDevice), "upload");
        const void* p = b.data();
        bytes += t.nbytes;
        bufs.push_back(std::move(b));
        return p;
    }
    const float* vec_f32(const std::string& name, std::uint64_t n) {
        const auto& t = info(name);
        if (t.type_id != kF32 || t.n_elements != n) fail(name + ": expected F32 with " + std::to_string(n) + " elements");
        return static_cast<const float*>(up(t));
    }
    const std::uint16_t* f16_matrix(const std::string& name, std::uint64_t n) {
        const auto& t = info(name);
        if (t.type_id != kF16 || t.n_elements != n) fail(name + ": expected F16 with " + std::to_string(n) + " elements");
        return static_cast<const std::uint16_t*>(up(t));
    }
    BMat bf16(const std::string& name, int n_in, int n_out) {
        const auto& t = info(name);
        if (t.type_id != kBF16 || t.dims.empty() || t.dims[0] != static_cast<std::uint64_t>(n_in) || t.rows() != static_cast<std::uint64_t>(n_out))
            fail(name + ": expected BF16 [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "]");
        BMat m;
        m.d = static_cast<const std::uint16_t*>(up(t));
        m.n_in = n_in;
        m.n_out = n_out;
        return m;
    }
    bool has_fp8(const std::string& name) const {
        const artifact::GgufTensorInfo* t = overlay_find(name + ".scale");
        if (!t) t = g.find(name + ".scale");
        return t != nullptr;
    }
    Fp8Mat fp8(const std::string& name, int n_in, int n_out) {
        const auto& t = info(name);
        const auto& s = info(name + ".scale");
        const auto nin = static_cast<std::uint64_t>(n_in), nout = static_cast<std::uint64_t>(n_out);
        if (t.type_id != kI8 || t.dims.empty() || t.dims[0] != nin || t.rows() != nout || t.nbytes != nin * nout)
            fail(name + ": expected an I8 [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "] tensor of E4M3 codes");
        if (n_in % 32 != 0 || s.type_id != kI8 || s.dims.empty() || s.dims[0] != nin / 32 || s.rows() != nout || s.nbytes != nin / 32 * nout)
            fail(name + ".scale: expected an I8 [" + std::to_string(n_in / 32) + " x " + std::to_string(n_out) + "] tensor of UE8M0 scales");
        Fp8Mat m;
        m.q = static_cast<const std::uint8_t*>(up(t));
        m.sc = static_cast<const std::uint8_t*>(up(s));
        m.n_in = n_in;
        m.n_out = n_out;
        return m;
    }
    bool has(const std::string& name) const {
        const artifact::GgufTensorInfo* t = nullptr;
        if (!no_overlay) t = overlay_find(name);
        if (!t) t = g.find(name);
        return t != nullptr && t->available && t->data;
    }
    BMat bf16_stack(const std::string& a, const std::string& b, int n_in, int n_a, int n_b) {
        const auto& ta = info(a);
        const auto& tb = info(b);
        if (ta.type_id != kBF16 || ta.dims.empty() || ta.dims[0] != static_cast<std::uint64_t>(n_in) || ta.rows() != static_cast<std::uint64_t>(n_a))
            fail(a + ": expected BF16 [" + std::to_string(n_in) + " x " + std::to_string(n_a) + "]");
        if (tb.type_id != kBF16 || tb.dims.empty() || tb.dims[0] != static_cast<std::uint64_t>(n_in) || tb.rows() != static_cast<std::uint64_t>(n_b))
            fail(b + ": expected BF16 [" + std::to_string(n_in) + " x " + std::to_string(n_b) + "]");
        DeviceBuffer buf(ta.nbytes + tb.nbytes);
        cuda_ok(cudaMemcpy(buf.data(), ta.data, ta.nbytes, cudaMemcpyHostToDevice), "upload stack a");
        cuda_ok(cudaMemcpy(static_cast<std::uint8_t*>(buf.data()) + ta.nbytes, tb.data, tb.nbytes, cudaMemcpyHostToDevice), "upload stack b");
        BMat m;
        m.d = static_cast<const std::uint16_t*>(buf.data());
        m.n_in = n_in;
        m.n_out = n_a + n_b;
        bytes += ta.nbytes + tb.nbytes;
        bufs.push_back(std::move(buf));
        return m;
    }
    void indexer(LayerWeights& w, const std::string& p, const Config& c) {
        if (!has(p + "indexer.q_proj.weight") || !has(p + "indexer.k_proj.weight")) return;
        w.idx_qk = bf16_stack(p + "indexer.q_proj.weight", p + "indexer.k_proj.weight", c.D, 4 * 128, 128);
        w.idx_qn = vec_f32(p + "indexer.q_norm.weight", 128);
        w.idx_kn = vec_f32(p + "indexer.k_norm.weight", 128);
    }
    QMat quant(const std::string& name, int n_in, int n_out) {
        const auto& t = info(name);
        const int ty = static_cast<int>(t.type_id);
        if (!slgguf::kernels::native_mmvq_supported(ty) && !slgguf::kernels::iq_supported(ty) && !trellis::type_id(ty))
            fail(name + ": no matvec kernel for type " + t.type_name);
        if (t.dims.empty() || t.dims[0] != static_cast<std::uint64_t>(n_in) || t.rows() != static_cast<std::uint64_t>(n_out))
            fail(name + ": expected [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "] got dims[0]=" + std::to_string(t.dims.empty() ? 0 : t.dims[0]));
        QMat m;
        m.type = ty;
        m.n_in = n_in;
        m.n_out = n_out;
        m.d = up(t);
        return m;
    }
    using Ranges = std::vector<std::pair<int, int>>;
    static int ranges_total(const Ranges& rs) {
        int n = 0;
        for (const auto& r : rs) n += r.second;
        return n;
    }
    const void* up_host(const std::vector<std::uint8_t>& host) {
        DeviceBuffer b(host.size());
        cuda_ok(cudaMemcpy(b.data(), host.data(), host.size(), cudaMemcpyHostToDevice), "upload (shard)");
        const void* p = b.data();
        bytes += host.size();
        bufs.push_back(std::move(b));
        return p;
    }
    QMat quant_rows(const std::string& name, int n_in, int n_out, const Ranges& rows) {
        const auto& t = info(name);
        const int ty = static_cast<int>(t.type_id);
        if (!slgguf::kernels::native_mmvq_supported(ty) && !slgguf::kernels::iq_supported(ty) && !trellis::type_id(ty))
            fail(name + ": no matvec kernel for type " + t.type_name);
        if (t.dims.empty() || t.dims[0] != static_cast<std::uint64_t>(n_in) || t.rows() != static_cast<std::uint64_t>(n_out))
            fail(name + ": expected [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "] got dims[0]=" + std::to_string(t.dims.empty() ? 0 : t.dims[0]));
        const std::size_t rb = static_cast<std::size_t>(t.row_bytes());
        std::vector<std::uint8_t> host(static_cast<std::size_t>(ranges_total(rows)) * rb);
        std::size_t o = 0;
        for (const auto& [first, count] : rows) {
            if (first < 0 || count < 0 || first + count > n_out) fail(name + ": shard row range out of bounds");
            std::memcpy(host.data() + o, t.data + static_cast<std::size_t>(first) * rb, static_cast<std::size_t>(count) * rb);
            o += static_cast<std::size_t>(count) * rb;
        }
        QMat m;
        m.type = ty;
        m.n_in = n_in;
        m.n_out = ranges_total(rows);
        m.d = up_host(host);
        return m;
    }
    static QMat rows_view(const std::string& name, const QMat& m, int first, int count) {
        const ggml_ref::TypeInfo* ti = ggml_ref::find_type(m.type);
        if (!ti || !m.d || m.n_in <= 0 || static_cast<std::size_t>(m.n_in) % static_cast<std::size_t>(ti->block_elems)) fail(name + ": no block geometry for a row view (type " + std::to_string(m.type) + ")");
        if (first < 0 || count < 0 || first + count > m.n_out) fail(name + ": row view out of bounds");
        const std::size_t rb = static_cast<std::size_t>(m.n_in) / static_cast<std::size_t>(ti->block_elems) * static_cast<std::size_t>(ti->block_bytes);
        QMat v = m;
        v.n_out = count;
        v.d = static_cast<const std::uint8_t*>(m.d) + static_cast<std::size_t>(first) * rb;
        return v;
    }
    QMat quant_cols(const std::string& name, int n_in, int n_out, const Ranges& cols) {
        const auto& t = info(name);
        const int ty = static_cast<int>(t.type_id);
        if (!slgguf::kernels::native_mmvq_supported(ty) && !slgguf::kernels::iq_supported(ty) && !trellis::type_id(ty))
            fail(name + ": no matvec kernel for type " + t.type_name);
        if (t.dims.empty() || t.dims[0] != static_cast<std::uint64_t>(n_in) || t.rows() != static_cast<std::uint64_t>(n_out))
            fail(name + ": expected [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "] got dims[0]=" + std::to_string(t.dims.empty() ? 0 : t.dims[0]));
        const ggml_ref::TypeInfo* ti = ggml_ref::find_type(ty);
        if (!ti) fail(name + ": no block geometry for type " + t.type_name + " (a K slice needs it)");
        const std::size_t be = static_cast<std::size_t>(ti->block_elems), bb = static_cast<std::size_t>(ti->block_bytes);
        const std::size_t rb = static_cast<std::size_t>(t.row_bytes());
        const int k_new = ranges_total(cols);
        const std::size_t rb_new = static_cast<std::size_t>(k_new) / be * bb;
        for (const auto& [first, count] : cols)
            if (first < 0 || count < 0 || first + count > n_in || static_cast<std::size_t>(first) % be || static_cast<std::size_t>(count) % be)
                fail(name + ": shard K range [" + std::to_string(first) + ", +" + std::to_string(count) + ") is not aligned to the " + std::to_string(be) + "-element blocks of " + t.type_name);
        std::vector<std::uint8_t> host(static_cast<std::size_t>(n_out) * rb_new);
        for (int r = 0; r < n_out; ++r) {
            const std::uint8_t* src = t.data + static_cast<std::size_t>(r) * rb;
            std::uint8_t* dst = host.data() + static_cast<std::size_t>(r) * rb_new;
            for (const auto& [first, count] : cols) {
                const std::size_t nb = static_cast<std::size_t>(count) / be * bb;
                std::memcpy(dst, src + static_cast<std::size_t>(first) / be * bb, nb);
                dst += nb;
            }
        }
        QMat m;
        m.type = ty;
        m.n_in = k_new;
        m.n_out = n_out;
        m.d = up_host(host);
        return m;
    }
    BMat bf16_rows(const std::string& name, int n_in, int n_out, const Ranges& rows) {
        const auto& t = info(name);
        if (t.type_id != kBF16 || t.dims.empty() || t.dims[0] != static_cast<std::uint64_t>(n_in) || t.rows() != static_cast<std::uint64_t>(n_out))
            fail(name + ": expected BF16 [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "]");
        const std::size_t rb = static_cast<std::size_t>(n_in) * 2;
        std::vector<std::uint8_t> host(static_cast<std::size_t>(ranges_total(rows)) * rb);
        std::size_t o = 0;
        for (const auto& [first, count] : rows) {
            if (first < 0 || count < 0 || first + count > n_out) fail(name + ": shard row range out of bounds");
            std::memcpy(host.data() + o, t.data + static_cast<std::size_t>(first) * rb, static_cast<std::size_t>(count) * rb);
            o += static_cast<std::size_t>(count) * rb;
        }
        BMat m;
        m.d = static_cast<const std::uint16_t*>(up_host(host));
        m.n_in = n_in;
        m.n_out = ranges_total(rows);
        return m;
    }
    const float* vec_f32_ranges(const std::string& name, int n_total, int per, const Ranges& rs) {
        const auto& t = info(name);
        if (t.type_id != kF32 || t.n_elements != static_cast<std::uint64_t>(n_total) * static_cast<std::uint64_t>(per)) fail(name + ": expected F32 with " + std::to_string(std::uint64_t(n_total) * std::uint64_t(per)) + " elements");
        const std::size_t eb = static_cast<std::size_t>(per) * 4;
        std::vector<std::uint8_t> host(static_cast<std::size_t>(ranges_total(rs)) * eb);
        std::size_t o = 0;
        for (const auto& [first, count] : rs) {
            if (first < 0 || count < 0 || first + count > n_total) fail(name + ": shard range out of bounds");
            std::memcpy(host.data() + o, t.data + static_cast<std::size_t>(first) * eb, static_cast<std::size_t>(count) * eb);
            o += static_cast<std::size_t>(count) * eb;
        }
        return static_cast<const float*>(up_host(host));
    }
    static float half_to_f32(std::uint16_t h) {
        const std::uint32_t sign = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
        std::uint32_t u;
        if (e == 0) {
            if (m == 0) u = sign << 31;
            else {
                int sh = 0;
                std::uint32_t mm = m;
                while (!(mm & 0x400u)) { mm <<= 1; ++sh; }
                mm &= 0x3ffu;
                u = (sign << 31) | (std::uint32_t(127 - 15 - sh + 1) << 23) | (mm << 13);
            }
        } else if (e == 31) u = (sign << 31) | 0x7f800000u | (m << 13);
        else u = (sign << 31) | ((e + 127 - 15) << 23) | (m << 13);
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    static std::uint16_t bf16_rn(float f) {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
        u += 0x7fffu + ((u >> 16) & 1u);
        return static_cast<std::uint16_t>(u >> 16);
    }
    std::vector<std::uint16_t> to_bf16_host(const artifact::GgufTensorInfo& t, int n_in, int n_out, int col0, int ncols) {
        if (t.dims.empty() || t.dims[0] != static_cast<std::uint64_t>(n_in) || t.rows() != static_cast<std::uint64_t>(n_out))
            fail(t.name + ": expected [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "]");
        std::vector<std::uint16_t> out(static_cast<std::size_t>(n_out) * static_cast<std::size_t>(ncols));
        for (int r = 0; r < n_out; ++r) {
            std::uint16_t* o = out.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(ncols);
            if (t.type_id == kF32) {
                const float* row = reinterpret_cast<const float*>(t.data) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_in);
                for (int j = 0; j < ncols; ++j) o[j] = bf16_rn(row[col0 + j]);
            } else if (t.type_id == kBF16) {
                const std::uint16_t* row = reinterpret_cast<const std::uint16_t*>(t.data) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_in);
                for (int j = 0; j < ncols; ++j) o[j] = row[col0 + j];
            } else if (t.type_id == 8) {
                if (n_in % 32 != 0 || col0 % 32 != 0 || ncols % 32 != 0) fail(t.name + ": Q8_0 column range is not block aligned");
                const std::uint8_t* row = t.data + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_in / 32) * 34;
                for (int b = col0 / 32; b < (col0 + ncols) / 32; ++b) {
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
                    std::uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const float d = half_to_f32(dh);
                    for (int j = 0; j < 32; ++j) o[(b - col0 / 32) * 32 + j] = bf16_rn(d * static_cast<float>(static_cast<std::int8_t>(blk[2 + j])));
                }
            } else if (int be = 0, bb = 0; hostq::block_geometry(static_cast<int>(t.type_id), be, bb)) {
                if (n_in % be != 0 || col0 % be != 0 || ncols % be != 0) fail(t.name + ": " + t.type_name + " column range is not block aligned");
                const std::uint8_t* row = t.data + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_in / be) * static_cast<std::size_t>(bb);
                float tmp[256];
                for (int b = col0 / be; b < (col0 + ncols) / be; ++b) {
                    hostq::dequant_block(static_cast<int>(t.type_id), row + static_cast<std::size_t>(b) * static_cast<std::size_t>(bb), tmp);
                    for (int j = 0; j < be; ++j) o[(b - col0 / be) * be + j] = bf16_rn(tmp[j]);
                }
            } else fail(t.name + ": cannot convert type " + t.type_name + " to BF16");
        }
        return out;
    }
    BMat any_to_bf16(const std::string& name, int n_in, int n_out, int col0 = 0, int ncols = -1) {
        const auto& t = info(name);
        if (ncols < 0) ncols = n_in;
        const auto host = to_bf16_host(t, n_in, n_out, col0, ncols);
        DeviceBuffer b(host.size() * 2);
        cuda_ok(cudaMemcpy(b.data(), host.data(), host.size() * 2, cudaMemcpyHostToDevice), "upload bf16");
        BMat m;
        m.d = static_cast<const std::uint16_t*>(b.data());
        m.n_in = ncols;
        m.n_out = n_out;
        bytes += host.size() * 2;
        bufs.push_back(std::move(b));
        return m;
    }
    HcWeights hc_any(const std::string& prefix, const Config& c, bool with_inject) {
        HcWeights h;
        h.norm = vec_f32(prefix + "_norm.weight", static_cast<std::uint64_t>(c.stream_elems()));
        h.down = any_to_bf16(prefix + "_down.weight", c.stream_elems(), c.rank);
        h.up = any_to_bf16(prefix + "_up.weight", c.rank, c.stream_elems());
        if (with_inject) h.inject = any_to_bf16(prefix + "_inject.weight", c.stream_elems(), c.HC);
        return h;
    }
    const float* vec_f32_plus1(const std::string& name, std::uint64_t n) {
        const auto& t = info(name);
        if (t.type_id != kF32 || t.n_elements != n) fail(name + ": expected F32 with " + std::to_string(n) + " elements");
        std::vector<float> v(n);
        std::memcpy(v.data(), t.data, n * 4);
        for (auto& x : v) x += 1.f;
        DeviceBuffer b(n * 4);
        cuda_ok(cudaMemcpy(b.data(), v.data(), n * 4, cudaMemcpyHostToDevice), "upload w+1");
        const float* p = static_cast<const float*>(b.data());
        bytes += n * 4;
        bufs.push_back(std::move(b));
        return p;
    }
    HcWeights hc(const std::string& prefix, const Config& c) {
        HcWeights h;
        h.norm = vec_f32(prefix + "_norm.weight", static_cast<std::uint64_t>(c.stream_elems()));
        hc_mats(h, prefix, c);
        h.inject = bf16(prefix + "_inject.weight", c.stream_elems(), c.HC);
        return h;
    }
#if !defined(STARLIGHT_FN_DENSE_DECODE)
    BMat fp8_as_bf16(const std::string& name, int n_in, int n_out) {
        const auto& t = info(name);
        const auto& s = info(name + ".scale");
        const auto nin = static_cast<std::uint64_t>(n_in), nout = static_cast<std::uint64_t>(n_out);
        if (t.type_id != kI8 || t.dims.empty() || t.dims[0] != nin || t.rows() != nout || t.nbytes != nin * nout)
            fail(name + ": expected an I8 [" + std::to_string(n_in) + " x " + std::to_string(n_out) + "] tensor of E4M3 codes");
        if (n_in % 32 != 0 || s.type_id != kI8 || s.dims.empty() || s.dims[0] != nin / 32 || s.rows() != nout || s.nbytes != nin / 32 * nout)
            fail(name + ".scale: expected an I8 [" + std::to_string(n_in / 32) + " x " + std::to_string(n_out) + "] tensor of UE8M0 scales");
        std::vector<std::uint16_t> host(static_cast<std::size_t>(n_in) * static_cast<std::size_t>(n_out));
        hostq::mxfp8_to_bf16(static_cast<const std::uint8_t*>(t.data), static_cast<const std::uint8_t*>(s.data), n_in, n_out, host.data());
        DeviceBuffer b(host.size() * 2);
        cuda_ok(cudaMemcpy(b.data(), host.data(), host.size() * 2, cudaMemcpyHostToDevice), "upload bf16 (from mxfp8)");
        BMat m;
        m.d = static_cast<const std::uint16_t*>(b.data());
        m.n_in = n_in;
        m.n_out = n_out;
        bytes += host.size() * 2;
        bufs.push_back(std::move(b));
        return m;
    }
#endif
    void hc_mats(HcWeights& h, const std::string& prefix, const Config& c) {
#if defined(STARLIGHT_FN_DENSE_DECODE)
        if (has_fp8(prefix + "_down.weight")) h.down8 = fp8(prefix + "_down.weight", c.stream_elems(), c.rank);
        else h.down = bf16(prefix + "_down.weight", c.stream_elems(), c.rank);
        if (has_fp8(prefix + "_up.weight")) h.up8 = fp8(prefix + "_up.weight", c.rank, c.stream_elems());
        else h.up = bf16(prefix + "_up.weight", c.rank, c.stream_elems());
#else
#if defined(STARLIGHT_FN_CUDA_HCFP8)
        static const bool keep_fp8 = !(std::getenv("STARLIGHT_FN_HC_FP8") && std::getenv("STARLIGHT_FN_HC_FP8")[0] == '0');
        if (keep_fp8) {
            if (has_fp8(prefix + "_down.weight")) h.down8 = fp8(prefix + "_down.weight", c.stream_elems(), c.rank);
            else h.down = bf16(prefix + "_down.weight", c.stream_elems(), c.rank);
            if (has_fp8(prefix + "_up.weight")) h.up8 = fp8(prefix + "_up.weight", c.rank, c.stream_elems());
            else h.up = bf16(prefix + "_up.weight", c.rank, c.stream_elems());
            return;
        }
#endif
        if (has_fp8(prefix + "_down.weight")) h.down = fp8_as_bf16(prefix + "_down.weight", c.stream_elems(), c.rank);
        else h.down = bf16(prefix + "_down.weight", c.stream_elems(), c.rank);
        if (has_fp8(prefix + "_up.weight")) h.up = fp8_as_bf16(prefix + "_up.weight", c.rank, c.stream_elems());
        else h.up = bf16(prefix + "_up.weight", c.rank, c.stream_elems());
#endif
    }
};

}

void attach_experts_sidecar(const std::filesystem::path& path) {
    auto side = std::make_shared<const artifact::GgufModel>(artifact::GgufModel::open({path}));
    g_experts_sidecar_path = path.string();
    OverlayEntry e;
    e.model = side;
    try {
        e.re = std::regex(R"(ffn_(gate|up|down)_exps\.weight)", std::regex::ECMAScript | std::regex::optimize);
    } catch (const std::regex_error& ex) {
        fail(std::string("experts sidecar overlay regex: ") + ex.what());
    }
    e.filtered = true;
    g_overlays.push_back(std::move(e));
    trellis::register_rotation_from_gguf(*side);
}

void register_base_trellis_rotation(const artifact::GgufModel& base) { trellis::register_rotation_from_gguf(base); }

const artifact::GgufModel* experts_sidecar_model() {
    for (auto it = g_overlays.rbegin(); it != g_overlays.rend(); ++it) {
        if (!it->filtered || !it->model) continue;
        if (it->takes("blk.0.ffn_gate_exps.weight")) return it->model.get();
    }
    return nullptr;
}

const std::string& experts_sidecar_path() { return g_experts_sidecar_path; }

void set_weight_overlays(std::vector<WeightOverlay> overlays) {
    std::vector<OverlayEntry> next;
    for (auto& o : overlays) {
        OverlayEntry e;
        e.model = std::move(o.model);
        if (!o.only.empty()) {
            try {
                e.re = std::regex(o.only, std::regex::ECMAScript | std::regex::optimize);
            } catch (const std::regex_error& ex) {
                fail("overlay filter '" + o.only + "' is not a regular expression: " + ex.what());
            }
            e.filtered = true;
        }
        next.push_back(std::move(e));
    }
    g_overlays = std::move(next);
}
const artifact::GgufTensorInfo* find_weight_tensor(const artifact::GgufModel& base, const std::string& name) {
    if (const artifact::GgufTensorInfo* t = overlay_find(name)) return t;
    return base.find(name);
}
std::size_t weight_overlay_tensor_count() {
    std::size_t n = 0;
    for (const auto& o : g_overlays) {
        if (!o.filtered) {
            n += o.model->tensors().size();
            continue;
        }
        for (const auto& t : o.model->tensors()) n += o.takes(t.name) ? 1 : 0;
    }
    return n;
}

DeviceBuffer::DeviceBuffer(std::size_t bytes) : n_(bytes) {
    cuda_ok(cudaMalloc(&p_, bytes ? bytes : 1), "cudaMalloc");
}
DeviceBuffer::~DeviceBuffer() { reset(); }
void DeviceBuffer::reset() {
    if (p_ && !view_) cudaFree(p_);
    p_ = nullptr;
    n_ = 0;
    view_ = false;
}

std::unique_ptr<LayerWeights> load_layer(const artifact::GgufModel& g, const Config& c, int layer, const TpShard* tp) {
    if (layer < 0 || layer >= c.L) fail("layer out of range");
    if (tp && !tp->on()) tp = nullptr;
    if (tp && (tp->world != 2 || tp->rank < 0 || tp->rank >= tp->world)) fail("load_layer: a tensor split is two ranks (rank 0 or 1 of 2)");
    auto w = std::make_unique<LayerWeights>();
    w->index = layer;
    w->qsa = c.is_qsa(layer);
    Uploader u{g, w->bufs, w->bytes};
    const std::string p = "blk." + std::to_string(layer) + ".";
    const int D = c.D;

    w->hc_attn = u.hc(p + "hc_attn", c);
    w->hc_ffn = u.hc(p + "hc_ffn", c);

    if (w->qsa) {
        w->q = u.quant(p + "attn_q.weight", D, c.H * 2 * c.hd);
        w->k = u.quant(p + "attn_k.weight", D, c.KV * c.hd);
        w->v = u.quant(p + "attn_v.weight", D, c.KV * c.hd);
        w->o = u.quant(p + "attn_output.weight", c.H * c.hd, D);
        w->q_scale = u.vec_f32(p + "attn_q_norm.weight", static_cast<std::uint64_t>(c.hd));
        w->k_scale = u.vec_f32(p + "attn_k_norm.weight", static_cast<std::uint64_t>(c.hd));
        u.indexer(*w, p, c);
        if (tp && tp->attn_shard) {
            const int W = tp->world, r = tp->rank;
            if (c.KV != W || c.H % W) fail("load_layer: the QSA heads do not split by kv head over " + std::to_string(W) + " ranks (H=" + std::to_string(c.H) + " KV=" + std::to_string(c.KV) + ")");
            const int Hh = c.H / W;
            w->q_sh = Uploader::rows_view(p + "attn_q.weight", w->q, r * Hh * 2 * c.hd, Hh * 2 * c.hd);
            w->o_sh = u.quant_cols(p + "attn_output.weight", c.H * c.hd, D, {{r * Hh * c.hd, Hh * c.hd}});
        }
    } else if (tp) {
        const int hk = c.ssm_Hk, hv = c.ssm_Hv, dk = c.ssm_dk, dv = c.ssm_dv, W = tp->world, r = tp->rank;
        if (hk % W || hv % W || hv % hk) fail("load_layer: the GDN head counts do not split over " + std::to_string(W) + " ranks");
        const int hk_l = hk / W, reps = hv / hk;
        const int key = hk * dk, val = hv * dv;
        using R = Uploader::Ranges;
        R qkv_rows, v_rows_val, v_cols, head_rows;
        qkv_rows.emplace_back(r * hk_l * dk, hk_l * dk);
        qkv_rows.emplace_back(key + r * hk_l * dk, hk_l * dk);
        for (int m = 0; m < reps; ++m) {
            const int h0 = hk * m + hk_l * r;
            qkv_rows.emplace_back(2 * key + h0 * dv, hk_l * dv);
            v_rows_val.emplace_back(h0 * dv, hk_l * dv);
            v_cols.emplace_back(h0 * dv, hk_l * dv);
            head_rows.emplace_back(h0, hk_l);
        }
        w->qkv = u.quant_rows(p + "attn_qkv.weight", D, 2 * key + val, qkv_rows);
        w->z = u.quant_rows(p + "attn_gate.weight", D, val, v_rows_val);
        w->alpha = u.bf16_rows(p + "ssm_alpha.weight", D, hv, head_rows);
        w->beta = u.bf16_rows(p + "ssm_beta.weight", D, hv, head_rows);
        w->conv_w = u.vec_f32_ranges(p + "ssm_conv1d.weight", 2 * key + val, c.ssm_K, qkv_rows);
        w->dt_bias = u.vec_f32_ranges(p + "ssm_dt.bias", hv, 1, head_rows);
        w->ssm_a = u.vec_f32_ranges(p + "ssm_a", hv, 1, head_rows);
        w->ssm_norm = u.vec_f32(p + "ssm_norm.weight", static_cast<std::uint64_t>(c.ssm_dv));
        w->ssm_out = u.quant_cols(p + "ssm_out.weight", val, D, v_cols);
    } else {
        const int key = c.ssm_Hk * c.ssm_dk, val = c.ssm_Hv * c.ssm_dv;
        w->qkv = u.quant(p + "attn_qkv.weight", D, 2 * key + val);
        w->z = u.quant(p + "attn_gate.weight", D, val);
        w->alpha = u.bf16(p + "ssm_alpha.weight", D, c.ssm_Hv);
        w->beta = u.bf16(p + "ssm_beta.weight", D, c.ssm_Hv);
        w->conv_w = u.vec_f32(p + "ssm_conv1d.weight", static_cast<std::uint64_t>(c.ssm_K) * (2 * key + val));
        w->dt_bias = u.vec_f32(p + "ssm_dt.bias", static_cast<std::uint64_t>(c.ssm_Hv));
        w->ssm_a = u.vec_f32(p + "ssm_a", static_cast<std::uint64_t>(c.ssm_Hv));
        w->ssm_norm = u.vec_f32(p + "ssm_norm.weight", static_cast<std::uint64_t>(c.ssm_dv));
        w->ssm_out = u.quant(p + "ssm_out.weight", val, D);
    }

    w->router = u.bf16(p + "ffn_gate_inp.weight", D, c.NE);
    w->shared_gate = u.bf16(p + "ffn_gate_inp_shexp.weight", D, 1);
    if (tp && tp->shared_split) {
        const int half = c.FF / tp->world;
        if (c.FF % tp->world || half % 32) fail("load_layer: the shared expert's width " + std::to_string(c.FF) + " does not split over " + std::to_string(tp->world) + " ranks on 32-element blocks");
        const Uploader::Ranges fr{{tp->rank * half, half}};
        w->sh_gate = u.quant_rows(p + "ffn_gate_shexp.weight", D, c.FF, fr);
        w->sh_up = u.quant_rows(p + "ffn_up_shexp.weight", D, c.FF, fr);
        w->sh_down = u.quant_cols(p + "ffn_down_shexp.weight", c.FF, D, fr);
    } else if (!tp || tp->rank == 0) {
        w->sh_gate = u.quant(p + "ffn_gate_shexp.weight", D, c.FF);
        w->sh_up = u.quant(p + "ffn_up_shexp.weight", D, c.FF);
        w->sh_down = u.quant(p + "ffn_down_shexp.weight", c.FF, D);
    }

    w->gate_exps = &u.info(p + "ffn_gate_exps.weight");
    w->up_exps = &u.info(p + "ffn_up_exps.weight");
    w->down_exps = &u.info(p + "ffn_down_exps.weight");
    auto dims_are = [](const artifact::GgufTensorInfo& t, std::uint64_t a, std::uint64_t b, std::uint64_t cc) {
        return t.dims.size() == 3 && t.dims[0] == a && t.dims[1] == b && t.dims[2] == cc;
    };
    if (!dims_are(*w->gate_exps, D, c.FF, c.NE) || !dims_are(*w->up_exps, D, c.FF, c.NE) || !dims_are(*w->down_exps, c.FF, D, c.NE))
        fail(p + "expert slabs have unexpected dims");
    if (w->gate_exps->type_id != w->up_exps->type_id) fail(p + "gate/up expert types differ");
    const int gu = static_cast<int>(w->gate_exps->type_id), dn = static_cast<int>(w->down_exps->type_id);
    if (!slgguf::kernels::native_expert_supported(gu, dn, D, c.FF) && !trellis::type_id(gu))
        fail(p + "no grouped expert kernel for (" + w->gate_exps->type_name + ", " + w->down_exps->type_name + ")");
    w->expert_layout = slgguf::kernels::native_expert_layout(gu, dn, D, c.FF);
    apply_trellis_expert_layout(w->expert_layout, gu, dn, D, c.FF);

    if (c.has_ple(layer)) {
        w->has_ple = true;
        const int S = c.stream_elems();
        w->ple_key = u.bf16(p + "ple_key.weight", D, S);
        w->ple_value = u.bf16(p + "ple_value.weight", D, D);
        w->ple_norm_key = u.vec_f32(p + "ple_norm_key.weight", static_cast<std::uint64_t>(S));
        w->ple_norm_query = u.vec_f32(p + "ple_norm_query.weight", static_cast<std::uint64_t>(S));
        w->ple_norm_conv = u.vec_f32(p + "ple_norm_conv.weight", static_cast<std::uint64_t>(S));
        w->ple_conv = u.f16_matrix(p + "ple_conv1d.weight", static_cast<std::uint64_t>(c.ple_conv_k) * S);
    }
    return w;
}

std::unique_ptr<MtpWeights> load_mtp(const artifact::GgufModel& g, const Config& c, const std::vector<int>* hot) {
    auto m = std::make_unique<MtpWeights>();
    auto w = std::make_unique<LayerWeights>();
    Uploader u{g, m->bufs, m->bytes, true};
    const int D = c.D, mi = c.L;
    const std::string p = "blk." + std::to_string(mi) + ".";
    w->index = mi;
    w->qsa = true;
    w->hc_attn = u.hc_any(p + "hc_attn", c, true);
    w->hc_ffn = u.hc_any(p + "hc_ffn", c, true);
    w->q = u.quant(p + "attn_q.weight", D, c.H * 2 * c.hd);
    w->k = u.quant(p + "attn_k.weight", D, c.KV * c.hd);
    w->v = u.quant(p + "attn_v.weight", D, c.KV * c.hd);
    w->o = u.quant(p + "attn_output.weight", c.H * c.hd, D);
    w->q_scale = u.vec_f32(p + "attn_q_norm.weight", static_cast<std::uint64_t>(c.hd));
    w->k_scale = u.vec_f32(p + "attn_k_norm.weight", static_cast<std::uint64_t>(c.hd));
    u.indexer(*w, p, c);
    w->router = u.any_to_bf16(p + "ffn_gate_inp.weight", D, c.NE);
    w->shared_gate = u.any_to_bf16(p + "ffn_gate_inp_shexp.weight", D, 1);
    w->sh_gate = u.quant(p + "ffn_gate_shexp.weight", D, c.FF);
    w->sh_up = u.quant(p + "ffn_up_shexp.weight", D, c.FF);
    w->sh_down = u.quant(p + "ffn_down_shexp.weight", c.FF, D);
    w->gate_exps = &u.info(p + "ffn_gate_exps.weight");
    w->up_exps = &u.info(p + "ffn_up_exps.weight");
    w->down_exps = &u.info(p + "ffn_down_exps.weight");
    auto dims_are = [](const artifact::GgufTensorInfo& t, std::uint64_t a, std::uint64_t b, std::uint64_t cc) {
        return t.dims.size() == 3 && t.dims[0] == a && t.dims[1] == b && t.dims[2] == cc;
    };
    if (!dims_are(*w->gate_exps, D, c.FF, c.NE) || !dims_are(*w->up_exps, D, c.FF, c.NE) || !dims_are(*w->down_exps, c.FF, D, c.NE)) fail(p + "expert slabs have unexpected dims");
    if (w->gate_exps->type_id != w->up_exps->type_id) fail(p + "gate/up expert types differ");
    const int gu = static_cast<int>(w->gate_exps->type_id), dn = static_cast<int>(w->down_exps->type_id);
    if (!slgguf::kernels::native_expert_supported(gu, dn, D, c.FF)) fail(p + "no grouped expert kernel for (" + w->gate_exps->type_name + ", " + w->down_exps->type_name + ")");
    w->expert_layout = slgguf::kernels::native_expert_layout(gu, dn, D, c.FF);
    const auto& L = w->expert_layout;
    const std::size_t gate_b = w->gate_exps->nbytes / c.NE, up_b = w->up_exps->nbytes / c.NE, down_b = w->down_exps->nbytes / c.NE;
    if (gate_b != L.up_off || up_b != L.down_off - L.up_off || gate_b + up_b + down_b != L.bytes) fail(p + "expert slab sizes do not match the native blob layout");
    m->blob_stride = (L.bytes + 255) / 256 * 256;
    m->slot_of.assign(static_cast<std::size_t>(c.NE), -1);
    if (hot) {
        for (std::size_t i = 0; i < hot->size(); ++i) {
            const int e = (*hot)[i];
            if (e < 0 || e >= c.NE || m->slot_of[static_cast<std::size_t>(e)] >= 0) fail(p + "the resident-expert list has an out-of-range or repeated id " + std::to_string(e));
            m->slot_of[static_cast<std::size_t>(e)] = static_cast<int>(i);
        }
    } else {
        for (int e = 0; e < c.NE; ++e) m->slot_of[static_cast<std::size_t>(e)] = e;
    }
    const std::size_t n_res = hot ? hot->size() : static_cast<std::size_t>(c.NE);
    m->experts = DeviceBuffer(m->blob_stride * std::max<std::size_t>(1, n_res));
    for (int e = 0; e < c.NE; ++e) {
        const int slot = m->slot_of[static_cast<std::size_t>(e)];
        if (slot < 0) continue;
        std::uint8_t* blob = m->experts.as<std::uint8_t>() + static_cast<std::size_t>(slot) * m->blob_stride;
        cuda_ok(cudaMemcpy(blob, w->gate_exps->data + static_cast<std::size_t>(e) * gate_b, gate_b, cudaMemcpyHostToDevice), "mtp expert gate");
        cuda_ok(cudaMemcpy(blob + L.up_off, w->up_exps->data + static_cast<std::size_t>(e) * up_b, up_b, cudaMemcpyHostToDevice), "mtp expert up");
        cuda_ok(cudaMemcpy(blob + L.down_off, w->down_exps->data + static_cast<std::size_t>(e) * down_b, down_b, cudaMemcpyHostToDevice), "mtp expert down");
    }
    m->bytes += m->experts.size();
    const std::string n = p + "nextn.";
    m->eh_first = u.any_to_bf16(n + "eh_proj.weight", 2 * D, D, 0, D);
    m->eh_second = u.any_to_bf16(n + "eh_proj.weight", 2 * D, D, D, D);
    m->enorm = u.vec_f32(n + "enorm.weight", static_cast<std::uint64_t>(D));
    m->hnorm = u.vec_f32(n + "hnorm.weight", static_cast<std::uint64_t>(c.stream_elems()));
    m->enorm1 = u.vec_f32_plus1(n + "enorm.weight", static_cast<std::uint64_t>(D));
    m->hnorm1 = u.vec_f32_plus1(n + "hnorm.weight", static_cast<std::uint64_t>(c.stream_elems()));
    m->out_hc = u.hc_any(u.has(p + "output_hc_down.weight") ? p + "output_hc" : std::string("output_hc"), c, false);
    m->layer = std::move(w);
    return m;
}

QMat load_lm_head_rows(const artifact::GgufModel& g, const Config& c, int first, int count, std::vector<DeviceBuffer>& bufs, std::size_t& bytes) {
    Uploader u{g, bufs, bytes};
    return u.quant_rows("output.weight", c.D, c.vocab, {{first, count}});
}

std::unique_ptr<GlobalWeights> load_globals(const artifact::GgufModel& g, const Config& c, int lm_first, int lm_count) {
    auto w = std::make_unique<GlobalWeights>();
    Uploader u{g, w->bufs, w->bytes};
    const auto& emb = u.info("token_embd.weight");
    if (!slgguf::kernels::embed_type_supported(static_cast<int>(emb.type_id))) fail("token_embd type " + emb.type_name + " has no row dequantizer");
    w->embed.type = static_cast<int>(emb.type_id);
    w->embed.n_in = c.D;
    w->embed.n_out = c.vocab;
    w->embed_row_bytes = emb.row_bytes();
    w->embed_info = &emb;
#if defined(STARLIGHT_FN_PREFILL_GEMM) || defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
    const char* eh = std::getenv("STARLIGHT_FN_EMBED_HOST");
    if (!(eh && eh[0] == '0') && emb.data && emb.nbytes) {
        w->embed_host = true;
    } else
#endif
    w->embed.d = u.up(emb);
    if (lm_count >= 0) w->lm_head = u.quant_rows("output.weight", c.D, c.vocab, {{lm_first, lm_count}});
    else w->lm_head = u.quant("output.weight", c.D, c.vocab);
    w->final_hc.norm = u.vec_f32("output_hc_norm.weight", static_cast<std::uint64_t>(c.stream_elems()));
    u.hc_mats(w->final_hc, "output_hc", c);
    return w;
}

}
