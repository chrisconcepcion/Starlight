#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "slgguf/ggml/ggml_common.h"

#include "ple_quant.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <sys/mman.h>
#include "host_pressure.h"

namespace starlight::flash_next::plequant {
namespace {

float h2f(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    float v;
    if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
    return sign ? -v : v;
}

void deq_iq2_xxs(const std::uint8_t* p, float* y) {
    block_iq2_xxs x;
    std::memcpy(&x, p, sizeof x);
    std::uint32_t aux32[2];
    const std::uint8_t* aux8 = reinterpret_cast<const std::uint8_t*>(aux32);
    const float d = h2f(x.d);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        std::memcpy(aux32, x.qs + 4 * ib32, 2 * sizeof(std::uint32_t));
        const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t* grid = reinterpret_cast<const std::uint8_t*>(iq2xxs_grid + aux8[l]);
            const std::uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
            for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

void deq_iq2_xs(const std::uint8_t* p, float* y) {
    block_iq2_xs x;
    std::memcpy(&x, p, sizeof x);
    float db[2];
    const float d = h2f(x.d);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        db[0] = d * (0.5f + (x.scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (x.scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t* grid = reinterpret_cast<const std::uint8_t*>(iq2xs_grid + (x.qs[4 * ib32 + l] & 511));
            const std::uint8_t signs = ksigns_iq2xs[x.qs[4 * ib32 + l] >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

void deq_iq2_s(const std::uint8_t* p, float* y) {
    block_iq2_s x;
    std::memcpy(&x, p, sizeof x);
    float db[2];
    const float d = h2f(x.d);
    const std::uint8_t* qs = x.qs;
    const std::uint8_t* qh = x.qh;
    const std::uint8_t* signs = qs + QK_K / 8;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        db[0] = d * (0.5f + (x.scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (x.scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const std::uint8_t* grid = reinterpret_cast<const std::uint8_t*>(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
            for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

void deq_iq3_xxs(const std::uint8_t* p, float* y) {
    block_iq3_xxs x;
    std::memcpy(&x, p, sizeof x);
    std::uint32_t aux32;
    const float d = h2f(x.d);
    const std::uint8_t* qs = x.qs;
    const std::uint8_t* scales_and_signs = qs + QK_K / 4;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(std::uint32_t));
        const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const std::uint8_t* grid1 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + qs[2 * l + 0]);
            const std::uint8_t* grid2 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

void deq_iq3_s(const std::uint8_t* p, float* y) {
    block_iq3_s x;
    std::memcpy(&x, p, sizeof x);
    const float d = h2f(x.d);
    const std::uint8_t* qs = x.qs;
    const std::uint8_t* qh = x.qh;
    const std::uint8_t* signs = x.signs;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        const float db1 = d * (1 + 2 * (x.scales[ib32 / 2] & 0xf));
        const float db2 = d * (1 + 2 * (x.scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t* grid1 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
            const std::uint8_t* grid2 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t* grid1 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
            const std::uint8_t* grid2 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

void deq_iq1_s(const std::uint8_t* p, float* y) {
    block_iq1_s x;
    std::memcpy(&x, p, sizeof x);
    const float d = h2f(x.d);
    const std::uint8_t* qs = x.qs;
    const std::uint16_t* qh = x.qh;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
        const float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const std::int8_t* grid = reinterpret_cast<const std::int8_t*>(iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
            y += 8;
        }
        qs += 4;
    }
}

void deq_iq1_m(const std::uint8_t* p, float* y) {
    block_iq1_m x;
    std::memcpy(&x, p, sizeof x);
    float delta[4];
    std::uint16_t idx[4];
    iq1m_scale_t scale;
    std::uint16_t sc[4];
    std::memcpy(sc, x.scales, sizeof sc);
    scale.u16 = static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = h2f(scale.u16);
    const std::uint8_t* qs = x.qs;
    const std::uint8_t* qh = x.qh;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        idx[0] = static_cast<std::uint16_t>(qs[0] | ((qh[0] << 8) & 0x700));
        idx[1] = static_cast<std::uint16_t>(qs[1] | ((qh[0] << 4) & 0x700));
        idx[2] = static_cast<std::uint16_t>(qs[2] | ((qh[1] << 8) & 0x700));
        idx[3] = static_cast<std::uint16_t>(qs[3] | ((qh[1] << 4) & 0x700));
        delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 2; ++l) {
            const std::int8_t* grid = reinterpret_cast<const std::int8_t*>(iq1s_grid + idx[l]);
            for (int j = 0; j < 8; ++j) y[j] = dl1 * (grid[j] + delta[l]);
            y += 8;
        }
        for (int l = 2; l < 4; ++l) {
            const std::int8_t* grid = reinterpret_cast<const std::int8_t*>(iq1s_grid + idx[l]);
            for (int j = 0; j < 8; ++j) y[j] = dl2 * (grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

void deq_iq4_xs(const std::uint8_t* p, float* y) {
    block_iq4_xs x;
    std::memcpy(&x, p, sizeof x);
    const std::uint8_t* qs = x.qs;
    const float d = h2f(x.d);
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const int ls = ((x.scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x.scales_h >> 2 * ib) & 3) << 4);
        const float dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32;
        qs += 16;
    }
}

void deq_iq4_nl_row(const std::uint8_t* row, int n, float* out) {
    for (int b = 0; b < n / 32; ++b) {
        const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
        std::uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = h2f(dh);
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * kvalues_iq4nl[blk[2 + j] & 0xf];
            out[b * 32 + j + 16] = d * kvalues_iq4nl[blk[2 + j] >> 4];
        }
    }
}

struct Kind {
    const char* name;
    std::size_t sb_bytes;
    Layout::DeqFn deq;
    int block_elems = QK_K;
};
constexpr Kind kKinds[] = {
    {"IQ2_XXS", sizeof(block_iq2_xxs), deq_iq2_xxs}, {"IQ2_XS", sizeof(block_iq2_xs), deq_iq2_xs}, {"IQ2_S", sizeof(block_iq2_s), deq_iq2_s},
    {"IQ3_XXS", sizeof(block_iq3_xxs), deq_iq3_xxs}, {"IQ3_S", sizeof(block_iq3_s), deq_iq3_s},    {"IQ1_S", sizeof(block_iq1_s), deq_iq1_s},
    {"IQ1_M", sizeof(block_iq1_m), deq_iq1_m},       {"IQ4_XS", sizeof(block_iq4_xs), deq_iq4_xs},
    {"TQ2_T", 34, deq_tq2_t_block, 128}, {"TQ2_K", 42, deq_tqp5_block, 128}, {"TQ3_K", 50, deq_tqp6_block, 128}, {"TQ4_K", 58, deq_tqp7_block, 128},
};

}

bool layout_for(const std::string& type_name, int row_elems, Layout* out) {
    Layout L;
    L.type = type_name;
    L.row_elems = row_elems;
    if (type_name == "IQ4_NL") {
        if (row_elems % 32 != 0) return false;
        L.rows_per_group = 1;
        L.group_bytes = static_cast<std::size_t>(row_elems / 32) * 18;
        *out = L;
        return true;
    }
    for (const Kind& k : kKinds) {
        if (type_name != k.name) continue;
        int a = row_elems, b = QK_K;
        while (b) { const int t = a % b; a = b; b = t; }
        const int g = QK_K / a;
        L.rows_per_group = g;
        L.block_elems = k.block_elems;
        L.sb_bytes = k.sb_bytes;
        if ((g * row_elems) % k.block_elems != 0) return false;
        L.group_bytes = static_cast<std::size_t>(g) * static_cast<std::size_t>(row_elems) / static_cast<std::size_t>(k.block_elems) * k.sb_bytes;
        L.deq = k.deq;
        *out = L;
        return true;
    }
    return false;
}

void decode_grouped_row(const Layout& L, const std::uint8_t* data, std::uint64_t row, float* out) {
    const std::uint64_t g = row / static_cast<std::uint64_t>(L.rows_per_group);
    const int e0 = static_cast<int>(row % static_cast<std::uint64_t>(L.rows_per_group)) * L.row_elems;
    const int be = L.block_elems;
    const int sb0 = e0 / be, sb1 = (e0 + L.row_elems - 1) / be;
    float tmp[4 * QK_K];
    if ((sb1 - sb0 + 1) * be > 4 * QK_K) throw std::runtime_error("per-layer table: a row spans more blocks than the decoder buffer holds");
    const std::uint8_t* grp = data + static_cast<std::size_t>(g) * L.group_bytes;
    for (int sb = sb0; sb <= sb1; ++sb) L.deq(grp + static_cast<std::size_t>(sb) * L.sb_bytes, tmp + (sb - sb0) * be);
    std::memcpy(out, tmp + (e0 - sb0 * be), static_cast<std::size_t>(L.row_elems) * sizeof(float));
}

static inline bool fn_ple_pin_enabled(const char* pe) {
#if defined(STARLIGHT_FN_GFX1100) || (!defined(STARLIGHT_FN_CUDA_FLASH) && !defined(STARLIGHT_FN_DENSE_DECODE))
    return !(pe != nullptr && pe[0] == '0');
#else
    return pe != nullptr && pe[0] == '1';
#endif
}

Table Table::open(const artifact::GgufModel& m, int row_elems) {
    Table T;
    T.row_elems_ = row_elems;
    std::vector<std::uint64_t> firsts{0};
    if (const auto* kv = m.meta("starlight.ple.seg_rows"); kv && kv->is_array()) {
        firsts.assign(kv->au.begin(), kv->au.end());
        if (firsts.empty() || firsts[0] != 0) throw std::runtime_error("per-layer table: starlight.ple.seg_rows must start with row 0");
    }
    std::uint64_t at = 0;
    for (std::size_t k = 0; k < firsts.size(); ++k) {
        Seg sg;
        const std::string tname = k == 0 ? std::string("per_layer_token_embd.weight") : "per_layer_token_embd.weight.seg" + std::to_string(k);
        sg.t = m.find(tname);
        if (!sg.t || !sg.t->available) throw std::runtime_error(tname + " missing" + (k == 0 ? " (is the second shard next to the first?)" : " (starlight.ple.seg_rows names " + std::to_string(firsts.size()) + " segments)"));
        if (!layout_for(sg.t->type_name, row_elems, &sg.layout) || sg.t->dims.empty() ||
            sg.t->dims[0] != static_cast<std::uint64_t>(sg.layout.rows_per_group) * static_cast<std::uint64_t>(row_elems))
            throw std::runtime_error(tname + ": expected IQ4_NL rows of " + std::to_string(row_elems) + ", or groups of 8 rows (" + std::to_string(8 * row_elems) +
                                     " elements) in IQ4_XS / IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS / IQ2_XXS / IQ1_S / IQ1_M / TQ2_T / TQ2_K / TQ3_K / TQ4_K; this tensor is " + sg.t->type_name + " with rows of " +
                                     (sg.t->dims.empty() ? std::string("?") : std::to_string(sg.t->dims[0])));
        if (sg.t->row_bytes() != sg.layout.group_bytes)
            throw std::runtime_error(tname + ": a stored group is " + std::to_string(sg.t->row_bytes()) + " bytes, " + sg.t->type_name + " needs " + std::to_string(sg.layout.group_bytes));
        sg.first = firsts[k];
        sg.nrows = sg.t->rows() * static_cast<std::uint64_t>(sg.layout.rows_per_group);
        if (sg.first != at) throw std::runtime_error(tname + ": segment starts at row " + std::to_string(sg.first) + " but the previous one ends at " + std::to_string(at));
        if (k + 1 < firsts.size() && firsts[k + 1] != sg.first + sg.nrows)
            throw std::runtime_error(tname + ": holds " + std::to_string(sg.nrows) + " rows but the next segment starts at " + std::to_string(firsts[k + 1]));
        at = sg.first + sg.nrows;
        T.segs_.push_back(std::move(sg));
    }
    T.nrows_ = at;
    const char* pe = std::getenv("STARLIGHT_FN_PLE_PIN");
    static bool pin_said_refusal = false;
    double pinned_gib = 0.0;
    double cap_gib = 32.0;
    if (const char* pc = std::getenv("STARLIGHT_FN_PLE_PIN_GIB")) {
        char* endp = nullptr;
        const double v = std::strtod(pc, &endp);
        if (endp == pc || *endp != '\0' || v < 0) {
            std::fprintf(stderr, "[flash_next] STARLIGHT_FN_PLE_PIN_GIB=%s is refused (a number of GiB >= 0 was expected): the default 32 GiB cap stands\n", pc);
        } else {
            cap_gib = v;
        }
    }
    if (fn_ple_pin_enabled(pe)) {
        for (auto& sg : T.segs_) {
            sg.datap = sg.t->data;
            if (!sg.layout.grouped()) continue;
            const std::size_t n = static_cast<std::size_t>(sg.t->nbytes);
            if (!sg.t->data || n == 0) continue;
            const double gib = static_cast<double>(n) / (1024.0 * 1024.0 * 1024.0);
            if (cap_gib > 0.0 && pinned_gib + gib > cap_gib) {
                if (!pin_said_refusal) { std::fprintf(stderr, "[flash_next] per-layer table pin: STARLIGHT_FN_PLE_PIN_GIB cap %.1f GiB reached (locked %.2f, next segment %.2f); the rest reads the mmap\n", cap_gib, pinned_gib, gib); pin_said_refusal = true; }
                continue;
            }
            std::string budget_why;
            if (auto* m = ::starlight::flash_next::hostpressure::engine_manager())
                if (!m->may_lock(n, &budget_why, "per-layer table segment")) {
                    if (!pin_said_refusal) { std::fprintf(stderr, "[flash_next] per-layer table pin declined by the host-pressure budget: %s\n", budget_why.c_str()); pin_said_refusal = true; }
                    continue;
                }
            std::shared_ptr<std::uint8_t[]> buf(new std::uint8_t[n], std::default_delete<std::uint8_t[]>());
            std::memcpy(buf.get(), sg.t->data, n);
            if (mlock(buf.get(), n) == 0) {
                sg.pin = buf;
                sg.datap = buf.get();
                sg.pin_n = n;
                pinned_gib += gib;
                if (auto* m = ::starlight::flash_next::hostpressure::engine_manager()) m->register_range("per-layer table segment", buf.get(), n);
                std::fprintf(stderr, "[flash_next] per-layer table segment pinned: %s, %.2f GiB locked in RAM (mlock)\n", sg.t->name.c_str(), gib);
            } else if (!pin_said_refusal) {
                pin_said_refusal = true;
                std::fprintf(stderr, "[flash_next] per-layer table pin: mlock refused (RLIMIT_MEMLOCK) at %s (%.2f GiB); the rest of the table reads the mmap (raise it with ulimit -l unlimited)\n", sg.t->name.c_str(), gib);
            }
        }
        std::fprintf(stderr, "[flash_next] per-layer table pin: %.2f GiB locked in RAM (cap %.1f GiB, STARLIGHT_FN_PLE_PIN_GIB)\n", pinned_gib, cap_gib);
    } else {
        for (auto& sg : T.segs_) sg.datap = sg.t->data;
    }
    return T;
}

void Table::decode(std::uint64_t row, float* out) const {
    const Seg& sg = seg_of(row);
    const std::uint8_t* d = sg.datap ? sg.datap : sg.t->data;
    if (sg.layout.grouped()) decode_grouped_row(sg.layout, d, row - sg.first, out);
    else deq_iq4_nl_row(d + (row - sg.first) * sg.layout.group_bytes, row_elems_, out);
}

void Table::span(std::uint64_t row, const std::uint8_t** p, std::size_t* n) const {
    const Seg& sg = seg_of(row);
    const std::uint8_t* d = sg.datap ? sg.datap : sg.t->data;
    *p = d + group_begin(sg.layout, row - sg.first);
    *n = sg.layout.group_bytes;
}

const std::uint8_t* Table::iq4nl_row(std::uint64_t row) const {
    const Seg& sg = seg_of(row);
    const std::uint8_t* d = sg.datap ? sg.datap : sg.t->data;
    return sg.layout.grouped() ? nullptr : d + (row - sg.first) * sg.layout.group_bytes;
}

}
