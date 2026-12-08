#pragma once

#include "serve/engine_options_from_serve.h"
#include "serve/serve_options.h"
#include "product/engine_admission.h"
#include "starlight/types.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

namespace starlight::serve {

inline constexpr int kServesTableSchema = 1;

struct ServesShape {
    int cards                 = 1;
    std::string spec          = "off";
    KvCacheStorage kv         = KvCacheStorage::BFloat16;
    bool pictures             = false;
    int chats                 = 1;
    int draft                 = 0;
};

[[nodiscard]] inline std::vector<std::string> serves_shape_argv(const ServesShape& shape) {
    std::vector<std::string> args = {"starlight-serve", "model.starlight", "--devices", shape.cards >= 2 ? "0,1" : "0", "--kv-dtype",
                                     kv_cache_storage_name(shape.kv), "--max-concurrency", std::to_string(shape.chats)};
    if (shape.pictures) { args.emplace_back("--vision"); }
    if (shape.spec != "off") {
        args.insert(args.end(), {"--spec", shape.spec, "--draft-tokens", std::to_string(shape.draft)});
    }
    if (shape.spec == "dflash2") { args.insert(args.end(), {"--dflash2-sidecar", "drafter.sidecar.json"}); }
    return args;
}

[[nodiscard]] inline std::optional<std::string> serves_argv_refusal(int argc, char** argv) {
    try {
        const ServeOptions options = parse_serve_options(argc, argv);
        return product::engine_refusal(engine_options_from_serve(options));
    } catch (const std::exception& e) {
        return std::string(e.what());
    }
}

[[nodiscard]] inline std::optional<std::string> serves_shape_refusal(const ServesShape& shape) {
    std::vector<std::string> args = serves_shape_argv(shape);
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& arg : args) { argv.push_back(arg.data()); }
    return serves_argv_refusal(static_cast<int>(argv.size()), argv.data());
}

[[nodiscard]] inline std::string serves_draft_ranges(const std::vector<int>& drafts) {
    std::string out;
    for (std::size_t i = 0; i < drafts.size();) {
        std::size_t j = i;
        while (j + 1 < drafts.size() && drafts[j + 1] == drafts[j] + 1) { ++j; }
        if (!out.empty()) { out += ","; }
        out += std::to_string(drafts[i]);
        if (j > i) { out += "-" + std::to_string(drafts[j]); }
        i = j + 1;
    }
    return out;
}

[[nodiscard]] inline nlohmann::json serves_table() {
    using nlohmann::json;
    static const KvCacheStorage kvs[] = {KvCacheStorage::BFloat16,   KvCacheStorage::Int8Group64, KvCacheStorage::Int4Group64, KvCacheStorage::Nvfp4Group16,
                                         KvCacheStorage::KvarnK4V2,  KvCacheStorage::KvarnK5V4,   KvCacheStorage::KvarnK4V4,   KvCacheStorage::KvarnK3V3};
    struct SpecAxis { const char* name; int lo; int hi; };
    static const SpecAxis specs[] = {{"off", 0, 0}, {"mtp", 1, 5}, {"dflash", 1, 15}, {"dflash2", 1, 7}};

    json rows = json::array();
    for (const int cards : {1, 2}) {
        for (const SpecAxis& spec : specs) {
            for (const KvCacheStorage kv : kvs) {
                for (const bool pictures : {false, true}) {
                    for (int chats = 1; chats <= static_cast<int>(kMaximumConcurrency); ++chats) {
                        std::vector<int> served;
                        std::string why_first;
                        std::string draft_limit;
                        for (int draft = spec.lo; draft <= spec.hi; ++draft) {
                            const ServesShape shape{cards, spec.name, kv, pictures, chats, draft};
                            if (const auto why = serves_shape_refusal(shape)) {
                                if (why_first.empty()) { why_first = *why; }
                                if (!served.empty() && draft_limit.empty()) { draft_limit = *why; }
                            } else {
                                served.push_back(draft);
                            }
                        }
                        json row = {{"cards", cards}, {"spec", spec.name}, {"kv", kv_cache_storage_name(kv)}, {"pictures", pictures}, {"chats", chats},
                                    {"serves", !served.empty()}, {"draft", spec.hi == 0 ? std::string() : serves_draft_ranges(served)}};
                        if (served.empty()) { row["why"] = why_first; }
                        if (!draft_limit.empty()) { row["draft_limit"] = draft_limit; }
                        rows.push_back(std::move(row));
                    }
                }
            }
        }
    }
#if defined(STARLIGHT_USE_HIP)
    const char* build = "hip";
#else
    const char* build = "cuda";
#endif
    return json{{"schema", kServesTableSchema},
                {"program", "starlight-serve"},
                {"build", build},
                {"family", "27b"},
                {"seam_dflash2_k7", product::dflash2_allow_k7_seam()},
                {"about", "The start shapes this program's own rules accept (command line only: no model file, no card, no memory; a served row is not a measured window). "
                          "The test suite boots every served row; the Launcher offers a start only if its row is served."},
                {"rows", std::move(rows)}};
}

[[nodiscard]] inline std::string serves_table_dump(const nlohmann::json& table) {
    std::string out = "{\n";
    for (auto it = table.begin(); it != table.end(); ++it) {
        if (it.key() == "rows") { continue; }
        out += " " + nlohmann::json(it.key()).dump() + ": " + it.value().dump() + ",\n";
    }
    out += " \"rows\": [\n";
    const nlohmann::json& rows = table.at("rows");
    for (std::size_t i = 0; i < rows.size(); ++i) { out += "  " + rows[i].dump() + (i + 1 < rows.size() ? ",\n" : "\n"); }
    out += " ]\n}\n";
    return out;
}

}
