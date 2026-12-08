#include "product/engine_admission.h"
#include "serve/serves_table.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using namespace starlight;
using namespace starlight::serve;
using nlohmann::json;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

const json* row(const json& table, int cards, const std::string& spec, const std::string& kv, bool pictures, int chats) {
    for (const json& r : table.at("rows")) {
        if (r.at("cards") == cards && r.at("spec") == spec && r.at("kv") == kv && r.at("pictures") == pictures && r.at("chats") == chats) { return &r; }
    }
    return nullptr;
}

bool contains(const json& r, const char* key, const std::string& needle) {
    return r.contains(key) && r.at(key).get<std::string>().find(needle) != std::string::npos;
}

void expect_served(const json& table, int cards, const std::string& spec, const std::string& kv, bool pictures, int chats, const std::string& draft) {
    const json* r = row(table, cards, spec, kv, pictures, chats);
    const std::string name = std::to_string(cards) + " card(s) " + spec + " " + kv + (pictures ? " +pictures " : " ") + std::to_string(chats) + " chat(s)";
    check(r != nullptr, name + ": no such row");
    if (r == nullptr) { return; }
    check(r->at("serves").get<bool>(), name + ": should be served" + (r->contains("why") ? " (refused: " + r->at("why").get<std::string>() + ")" : ""));
    check(r->at("draft").get<std::string>() == draft, name + ": drafted words should be '" + draft + "', are '" + r->at("draft").get<std::string>() + "'");
}

void expect_refused(const json& table, int cards, const std::string& spec, const std::string& kv, bool pictures, int chats, const std::string& words) {
    const json* r = row(table, cards, spec, kv, pictures, chats);
    const std::string name = std::to_string(cards) + " card(s) " + spec + " " + kv + (pictures ? " +pictures " : " ") + std::to_string(chats) + " chat(s)";
    check(r != nullptr, name + ": no such row");
    if (r == nullptr) { return; }
    check(!r->at("serves").get<bool>(), name + ": should be refused");
    check(contains(*r, "why", words), name + ": the refusal should say '" + words + "', says '" + (r->contains("why") ? r->at("why").get<std::string>() : std::string("(nothing)")) + "'");
}

}

int main() {
    unsetenv("STARLIGHT_DFLASH2_ALLOW_K7");
    const json table = serves_table();

    check(table.at("schema") == kServesTableSchema && table.at("program") == "starlight-serve", "the table names itself");
    check(table.at("rows").size() == 2u * 4u * 8u * 2u * 8u, "one row per (cards, speed, cache type, pictures, chats): 1024");
    for (const json& r : table.at("rows")) {
        check(r.contains("serves") && r.contains("draft") && (r.at("serves").get<bool>() || contains(r, "why", "")), "a refused row says why");
        check(!r.at("serves").get<bool>() || !r.at("draft").get<std::string>().empty() || r.at("spec") == "off", "a served row with a speed names its drafted words");
    }

    for (int chats = 1; chats <= 3; ++chats) {
        for (const bool pictures : {false, true}) {
            expect_served(table, 2, "dflash2", "q4_0", pictures, chats, "1-7");
            expect_served(table, 2, "dflash2", "kvarn_k3v3", pictures, chats, "1-5");
            expect_served(table, 2, "dflash2", "kvarn_k4v2", pictures, chats, "1-5");
        }
    }
    check(contains(*row(table, 2, "dflash2", "kvarn_k3v3", false, 1), "draft_limit", "drafting window 6 is above what this cache type serves"),
          "the cap on KVarN names itself (6 is refused with the engine's words)");
    for (int chats = 4; chats <= 8; ++chats) { expect_refused(table, 2, "dflash2", "q4_0", false, chats, "outside [1,3]"); }
    for (int chats = 1; chats <= 3; ++chats) {
        for (const char* kv : {"bf16", "int8"}) {
            expect_served(table, 2, "dflash2", kv, false, chats, "1-5");
        }
    }
    for (int chats = 1; chats <= 3; ++chats) {
        for (const bool pictures : {false, true}) {
            for (const char* kv : {"nvfp4", "kvarn_k5v4", "kvarn_k4v4"}) { expect_served(table, 2, "dflash2", kv, pictures, chats, "1-5"); }
        }
    }
    for (const char* kv : {"bf16", "int8", "q4_0", "nvfp4", "kvarn_k4v2", "kvarn_k5v4", "kvarn_k4v4", "kvarn_k3v3"}) {
        expect_served(table, 2, "mtp", kv, true, 1, "1-3");
    }
    expect_served(table, 2, "mtp", "q4_0", false, 8, "1-3");
    check(contains(*row(table, 2, "mtp", "q4_0", false, 1), "draft_limit", "TP2 MTP draft_tokens=4 is not supported"), "MTP's cap on two cards names itself");
    expect_refused(table, 2, "dflash", "q4_0", false, 1, "not served by TP2");
    expect_refused(table, 2, "dflash", "q4_0", true, 1, "cannot be combined with --vision");
    expect_served(table, 2, "off", "bf16", true, 1, "");
    expect_served(table, 2, "off", "kvarn_k3v3", false, 8, "");

    expect_served(table, 1, "dflash2", "q4_0", false, 1, "1-7");
    expect_served(table, 1, "dflash2", "kvarn_k3v3", false, 1, "1-7");
    expect_served(table, 1, "dflash2", "q4_0", true, 1, "1-7");
    expect_refused(table, 1, "dflash2", "q4_0", false, 2, "requires --max-concurrency 1");
    expect_refused(table, 1, "dflash2", "q4_0", false, 3, "requires --max-concurrency 1");
    expect_served(table, 1, "mtp", "q4_0", true, 1, "1-5");
    expect_served(table, 1, "mtp", "q4_0", false, 8, "1-5");
    expect_refused(table, 1, "dflash", "q4_0", false, 1, "not supported by this target");
    expect_served(table, 1, "off", "int8", true, 1, "");

    setenv("STARLIGHT_DFLASH2_ALLOW_K7", "1", 1);
    const json seam = serves_table();
    expect_served(seam, 2, "dflash2", "kvarn_k3v3", false, 1, "1-7");
    check(seam.at("seam_dflash2_k7").get<bool>(), "the table says the seam was open");
    unsetenv("STARLIGHT_DFLASH2_ALLOW_K7");

    EngineOptions two;
    two.devices                      = {0, 1};
    two.speculative.backend          = SpeculativeBackend::DFlash2;
    two.speculative.draft_tokens     = 7;
    two.max_concurrency              = 2;
    two.kv_cache                     = KvCacheStorage::Nvfp4Group16;
    two.dflash2_sidecar              = "x.sidecar.json";
    two.speculative.draft_tokens     = 5;
    check(!product::engine_refusal(two).has_value(), "nvfp4, two chats, five drafted words: served (9 Nov 2026)");
    two.max_concurrency = 1;
    check(!product::engine_refusal(two).has_value(), "nvfp4, ONE chat, five drafted words: served (9 Nov 2026)");
    two.max_concurrency = 2;
    two.speculative.draft_tokens     = 7;
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::KvarnK4V2, KvCacheStorage::Int4Group64, KvCacheStorage::KvarnK5V4, KvCacheStorage::KvarnK4V4,
                                    KvCacheStorage::KvarnK3V3, KvCacheStorage::Nvfp4Group16}) {
        check(product::dflash2_two_card_kv_served(kv), "every cache type the engine has is served by DFlash2 on two cards");
    }
    two.max_concurrency = 2;
    two.kv_cache = KvCacheStorage::Int4Group64;
    check(!product::engine_refusal(two).has_value(), "q4_0, two chats, seven drafted words: served");
    two.speculative.draft_tokens = 8;
    check(product::engine_refusal(two).has_value(), "eight drafted words: refused");

    EngineOptions mtp;
    mtp.devices                  = {0, 1};
    mtp.speculative.backend      = SpeculativeBackend::Mtp;
    mtp.speculative.draft_tokens = 3;
    mtp.max_concurrency          = 2;
    mtp.kv_cache                 = KvCacheStorage::Int4Group64;
    check(!product::engine_refusal(mtp).has_value(), "MTP k=3 on two cards: served");
    mtp.speculative.mtp_adaptive = true;
    {
        const auto r = product::engine_refusal(mtp);
        check(r.has_value() && r->find("--mtp-adaptive") != std::string::npos && r->find("not served by the two-card engine") != std::string::npos, "--mtp-adaptive on two cards is refused in the engine's words");
    }
    mtp.speculative.mtp_adaptive = false;
    mtp.speculative.mtp_ngram_mod = true;
    check(product::engine_refusal(mtp).has_value(), "--mtp-ngram-mod on two cards is refused");
    mtp.speculative.mtp_ngram_mod = false;
    mtp.speculative.ngram_mod_seed = "seed.txt";
    check(product::engine_refusal(mtp).has_value(), "--ngram-mod-seed on two cards is refused");

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "engine admission table: all checks passed (" << table.at("rows").size() << " rows)\n";
    return 0;
}
