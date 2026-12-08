#pragma once

#include "artifact/gguf_reader.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::flash_next {

struct Config {
    int D = 0, L = 0, HC = 0, rank = 0;
    int H = 0, KV = 0, hd = 0, rd = 0, interval = 0;
    int NE = 0, K = 0, FF = 0;
    int ssm_K = 0, ssm_dk = 0, ssm_Hk = 0, ssm_Hv = 0, ssm_dv = 0;
    int vocab = 0;
    float eps = 0.f;
    double theta = 0.0;
    std::vector<int> ple_layers;
    int ple_ngram = 0, ple_hp = 0, ple_row = 0, ple_conv_k = 0;
    std::int64_t ple_eos = 0;
    std::vector<std::int64_t> ple_mult, ple_sizes, ple_offs;
    std::vector<std::int64_t> vocab_old_ids;
    std::vector<int> rope_sections = {11, 11, 10, 0};

    bool is_qsa(int i) const { return (i + 1) % interval == 0; }
    bool has_ple(int i) const {
        for (int l : ple_layers)
            if (l == i) return true;
        return false;
    }
    int stream_elems() const { return HC * D; }

    static Config from_gguf(const artifact::GgufModel& g) {
        const std::string A = "qwen4exp.";
        auto u = [&](const char* k) -> int {
            const auto* v = g.meta(A + k);
            if (!v) throw std::runtime_error(std::string("flash_next: GGUF metadata key missing: ") + A + k);
            return static_cast<int>(v->u);
        };
        auto f = [&](const char* k) -> double {
            const auto* v = g.meta(A + k);
            if (!v) throw std::runtime_error(std::string("flash_next: GGUF metadata key missing: ") + A + k);
            return v->f;
        };
        auto arr = [&](const char* k) -> const artifact::GgufValue& {
            const auto* v = g.meta(A + k);
            if (!v || !v->is_array()) throw std::runtime_error(std::string("flash_next: GGUF metadata array missing: ") + A + k);
            return *v;
        };
        Config c;
        c.D = u("embedding_length");
        c.L = u("block_count");
        c.HC = u("hyper_connection.count");
        c.rank = u("hyper_connection.low_rank");
        c.H = u("attention.head_count");
        c.KV = u("attention.head_count_kv");
        c.hd = u("attention.key_length");
        c.rd = u("rope.dimension_count");
        c.interval = u("full_attention_interval");
        c.NE = u("expert_count");
        c.K = u("expert_used_count");
        c.FF = u("expert_feed_forward_length");
        c.ssm_K = u("ssm.conv_kernel");
        c.ssm_dk = u("ssm.state_size");
        c.ssm_Hk = u("ssm.group_count");
        c.ssm_Hv = u("ssm.time_step_rank");
        c.ssm_dv = u("ssm.inner_size") / c.ssm_Hv;
        c.eps = static_cast<float>(f("attention.layer_norm_rms_epsilon"));
        c.theta = f("rope.freq_base");
        for (auto v : arr("ple.layers").au) c.ple_layers.push_back(static_cast<int>(v));
        c.ple_ngram = u("ple.ngram_size");
        c.ple_hp = u("ple.heads_per_ngram");
        c.ple_row = u("embedding_length_per_layer_input");
        c.ple_conv_k = u("ple.conv_kernel");
        c.ple_eos = static_cast<std::int64_t>(g.meta(A + "ple.eos_token_id")->u);
        for (auto v : arr("ple.layer_multipliers").au) c.ple_mult.push_back(static_cast<std::int64_t>(v));
        for (auto v : arr("ple.head_vocab_sizes").au) c.ple_sizes.push_back(static_cast<std::int64_t>(v));
        for (auto v : arr("ple.head_offsets").au) c.ple_offs.push_back(static_cast<std::int64_t>(v));
        const auto* out = g.find("output.weight");
        if (!out) throw std::runtime_error("flash_next: output.weight missing");
        c.vocab = static_cast<int>(out->rows());
        if (const auto* m = g.meta("starlight.vocab.old_ids"); m && m->is_array()) {
            if (static_cast<std::int64_t>(m->au.size()) != static_cast<std::int64_t>(c.vocab))
                throw std::runtime_error("flash_next: starlight.vocab.old_ids has " + std::to_string(m->au.size()) + " entries, the LM head has " + std::to_string(c.vocab) + " rows");
            for (auto v : m->au) c.vocab_old_ids.push_back(static_cast<std::int64_t>(v));
        }
        if (const auto* m = g.meta(A + "rope.dimension_sections"); m && m->is_array() && m->au.size() >= 3) {
            c.rope_sections.clear();
            for (auto v : m->au) c.rope_sections.push_back(static_cast<int>(v));
        }
        c.validate();
        return c;
    }

    void validate() const {
        auto need = [](bool ok, const char* what) {
            if (!ok) throw std::runtime_error(std::string("flash_next: unsupported geometry: ") + what);
        };
        need(D == 2560, "hidden size 2560");
        need(HC == 4, "4 hyper-connection streams");
        need(rank == 320, "hyper-connection rank 320");
        need(hd == 256 && rd == 64, "head dim 256 / rotary dims 64");
        need(H % KV == 0, "heads divisible by kv heads");
        need(NE == 512 && K == 10 && FF == 640, "512 experts, top-10, width 640");
        need(ssm_K == 4 && ssm_dk == 128 && ssm_dv == 128 && ssm_Hk == 16 && ssm_Hv == 48, "GDN geometry 16/48 heads of 128, conv 4");
        need(ssm_Hv % ssm_Hk == 0, "GDN value heads divisible by key heads");
        need(ple_ngram == 3 && ple_hp * (ple_ngram - 1) * ple_row == D && ple_conv_k == 4, "PLE geometry (3-gram, 16 x 160 = 2560, conv 4)");
        need(static_cast<int>(ple_mult.size()) == ple_ngram && static_cast<int>(ple_sizes.size()) == ple_hp * (ple_ngram - 1) &&
                 static_cast<int>(ple_offs.size()) == ple_hp * (ple_ngram - 1),
             "PLE tables sized for the n-gram heads");
        need(interval > 0 && L > 0, "layer pattern");
    }
};

}
