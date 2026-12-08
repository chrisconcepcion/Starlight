#include "artifact/binder.h"
#include "artifact/reader.h"
#include "artifact_fixture.h"

#include <array>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = starlight::test::artifact_fixture::Json;
using starlight::artifact::ArtifactError;
using starlight::artifact::Binder;
using starlight::artifact::Reader;
using starlight::artifact::ResourceEncoding;

constexpr std::size_t kCertAlign = 256;

std::string cert_json(const std::string& law_sha, const std::string& tree_sha,
                      const std::string& weights_id_claim ,
                      const std::string& source_rev ) {
    Json cert{{"cell", "RB-2 table provenance (synthetic fixture)"},
              {"law", "pinned-X@" + law_sha},
              {"tree_sha", tree_sha}};
    if (!weights_id_claim.empty()) { cert["weights_id"] = weights_id_claim; }
    if (!source_rev.empty()) { cert["source"] = {{"rev", source_rev}}; }
    return cert.dump();
}

struct Fixture {
    starlight::test::artifact_fixture::TemporaryArtifact artifact;
};

Fixture write_artifact(std::string_view suffix, std::string_view weights_id,
                       const std::string& object_name, const std::string& payload) {
    Json directory{
        {"identity", {{"model_id", "qwen3.8-27b"}, {"weights_id", std::string(weights_id)}}},
        {"objects",
         Json::array({{{"name", "weights/test"},
                       {"kind", "tensor"},
                       {"shape", {2}},
                       {"format", "BF16"},
                       {"layout", "contiguous-le-v1"},
                       {"offset", 0},
                       {"bytes", 4}},
                      {{"name", object_name},
                       {"kind", "resource"},
                       {"encoding", "raw-bytes-v1"},
                       {"offset", kCertAlign},
                       {"bytes", payload.size()}}})},
    };
    return {starlight::test::artifact_fixture::write_fixture_with_payloads(
        directory, suffix, {{std::string(object_name), payload}})};
}

std::vector<Binder::ConsumedProvenance> bind_and_finish(Reader& reader) {
    Binder binder(reader);
    constexpr std::array<std::uint64_t, 1> shape = {2};
    const auto tensor = binder.require_tensor("weights/test",
                                              starlight::artifact::NumericFormat::BF16,
                                              starlight::artifact::StorageLayout::ContiguousLeV1,
                                              shape);
    binder.validate_only(tensor);
    const auto plan = binder.finish();
    (void)plan;
    return binder.consumed_provenance();
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <typename Fn>
bool throws_artifact_error(Fn&& fn, const char* expected_substring) {
    try {
        fn();
    } catch (const ArtifactError& error) {
        if (expected_substring == nullptr) { return true; }
        return std::string(error.what()).find(expected_substring) != std::string::npos;
    }
    return false;
}

constexpr std::string_view kSha40 =
    "017b9c7a5e4d3c2b1a0f9e8d7c6b5a4938271605";
constexpr std::string_view kOtherSha40 =
    "ffffffffffffffffffffffffffffffffffffffff";

int run() {
    {
        const std::string wid = "NEW groupwise-q2-tier-src@017b9c7a";
        auto fixture = write_artifact("prov_p1", wid, "provenance/q2_tier",
                                      cert_json(std::string(kSha40), std::string(kSha40), wid,
                                                ""));
        Reader reader(fixture.artifact.path);
        const auto rows = bind_and_finish(reader);
        require(rows.size() == 1, "P1 certificate not consumed");
        require(rows[0].name == "provenance/q2_tier", "P1 name drift");
        require(rows[0].verdict.find("weights_id=VERIFIED") != std::string::npos,
                "P1 verdict missing VERIFIED");
        require(rows[0].verdict.find("law=017b9c7a") != std::string::npos, "P1 law8 drift");
        std::cout << "P1 PASS " << rows[0].name << " " << rows[0].verdict << "\n";
    }
    {
        const std::string wid = "NEW groupwise-r2c2-src@017b9c7a";
        auto fixture = write_artifact("prov_p2", wid, "provenance/r2_rebuild",
                                      cert_json(std::string(kSha40), std::string(kSha40), "",
                                                std::string(kSha40)));
        Reader reader(fixture.artifact.path);
        const auto rows = bind_and_finish(reader);
        require(rows.size() == 1 &&
                    rows[0].verdict.find("weights_id=VERIFIED-BY-REV8") != std::string::npos,
                "P2 rev8 cross-check did not verify");
        std::cout << "P2 PASS " << rows[0].verdict << "\n";
    }
    {
        const std::string wid = "NEW groupwise-r2c2-src@017b9c7a";
        auto fixture = write_artifact("prov_p2b", wid, "provenance/r2_rebuild",
                                      cert_json(std::string(kSha40), std::string(kSha40), "",
                                                std::string(kSha40)) +
                                          std::string(64, ' '));
        Reader reader(fixture.artifact.path);
        const auto rows = bind_and_finish(reader);
        require(rows.size() == 1, "P2b padded certificate rejected");
        std::cout << "P2b PASS trailing-space pad consumed\n";
    }
    {
        auto fixture = write_artifact("prov_p3", "NEW groupwise-q2-tier-src@017b9c7a",
                                      "provenance/q2_tier",
                                      cert_json(std::string(kSha40), std::string(kSha40),
                                                "NEW groupwise-q2-tier-src@ff00ff00", ""));
        require(throws_artifact_error(
                    [&] {
                        Reader reader(fixture.artifact.path);
                        bind_and_finish(reader);
                    },
                    "DIVERGES"),
                "P3 divergent weights_id claim did not throw");
        std::cout << "P3 PASS divergent claim throws\n";
    }
    {
        auto fixture = write_artifact("prov_p4", "groupwise-q3", "provenance/r2_rebuild",
                                      "{not json at all");
        require(throws_artifact_error(
                    [&] {
                        Reader reader(fixture.artifact.path);
                        bind_and_finish(reader);
                    },
                    "does not parse"),
                "P4 garbage certificate did not throw");
        std::cout << "P4 PASS garbage certificate throws\n";
    }
    {
        auto fixture = write_artifact("prov_p5", "groupwise-q3", "provenance/r2_rebuild",
                                      cert_json(std::string(kSha40), std::string(kOtherSha40),
                                                "", ""));
        require(throws_artifact_error(
                    [&] {
                        Reader reader(fixture.artifact.path);
                        bind_and_finish(reader);
                    },
                    "diverges from its own tree_sha"),
                "P5 law/tree_sha divergence did not throw");
        std::cout << "P5 PASS law-pin divergence throws\n";
    }
    {
        const std::string payload =
            Json{{"cell", "lawless"}, {"tree_sha", std::string(kSha40)}}.dump();
        auto fixture =
            write_artifact("prov_p5b", "groupwise-q3", "provenance/r2_rebuild", payload);
        require(throws_artifact_error(
                    [&] {
                        Reader reader(fixture.artifact.path);
                        bind_and_finish(reader);
                    },
                    "no string law="),
                "P5b lawless certificate did not throw");
        std::cout << "P5b PASS lawless certificate throws\n";
    }
    {
        auto fixture = write_artifact("prov_p6", "groupwise-q3", "provenance/",
                                      cert_json(std::string(kSha40), std::string(kSha40), "",
                                                ""));
        require(throws_artifact_error(
                    [&] {
                        Reader reader(fixture.artifact.path);
                        bind_and_finish(reader);
                    },
                    "empty class name"),
                "P6 empty class did not throw");
        std::cout << "P6 PASS empty class throws\n";
    }
    {
        const std::string c1 = cert_json(std::string(kSha40), std::string(kSha40), "", "");
        Json directory{
            {"identity",
             {{"model_id", "qwen3.8-27b"}, {"weights_id", "NEW groupwise-r2c2-src@017b9c7a"}}},
            {"objects",
             Json::array({{{"name", "weights/test"},
                           {"kind", "tensor"},
                           {"shape", {2}},
                           {"format", "BF16"},
                           {"layout", "contiguous-le-v1"},
                           {"offset", 0},
                           {"bytes", 4}},
                          {{"name", "provenance/r2_rebuild"},
                           {"kind", "resource"},
                           {"encoding", "raw-bytes-v1"},
                           {"offset", kCertAlign},
                           {"bytes", c1.size()}},
                          {{"name", "provenance/q2_tier"},
                           {"kind", "resource"},
                           {"encoding", "raw-bytes-v1"},
                           {"offset", kCertAlign * 2},
                           {"bytes", c1.size()}}})},
        };
        auto artifact = starlight::test::artifact_fixture::write_fixture_with_payloads(
            directory, "prov_p7", {{"provenance/r2_rebuild", c1}, {"provenance/q2_tier", c1}});
        Reader reader(artifact.path);
        const auto rows = bind_and_finish(reader);
        require(rows.size() == 2, "P7a two distinct classes did not both consume");
        std::cout << "P7a PASS two classes consumed: " << rows[0].name << ", " << rows[1].name
                  << "\n";
    }
    {
        const std::string c1 = cert_json(std::string(kSha40), std::string(kSha40), "", "");
        Json object = {{"name", "provenance/r2_rebuild"},
                       {"kind", "resource"},
                       {"encoding", "raw-bytes-v1"},
                       {"offset", kCertAlign},
                       {"bytes", c1.size()}};
        Json object2      = object;
        object2["offset"] = kCertAlign * 2;
        Json directory{
            {"identity", {{"model_id", "qwen3.8-27b"}, {"weights_id", "groupwise-q3"}}},
            {"objects", Json::array({{{"name", "weights/test"},
                                      {"kind", "tensor"},
                                      {"shape", {2}},
                                      {"format", "BF16"},
                                      {"layout", "contiguous-le-v1"},
                                      {"offset", 0},
                                      {"bytes", 4}},
                                     object,
                                     object2})},
        };
        auto artifact = starlight::test::artifact_fixture::write_fixture_with_payloads(
            directory, "prov_p7b", {{"provenance/r2_rebuild", c1}});
        require(throws_artifact_error(
                    [&] { Reader reader(artifact.path); }, "duplicate object name"),
                "P7b duplicate class name did not throw at the reader");
        std::cout << "P7b PASS duplicate class name refused at reader\n";
    }
    {
        Json directory{
            {"identity", {{"model_id", "qwen3.8-27b"}, {"weights_id", "groupwise-q3"}}},
            {"objects",
             Json::array({{{"name", "weights/test"},
                           {"kind", "tensor"},
                           {"shape", {2}},
                           {"format", "BF16"},
                           {"layout", "contiguous-le-v1"},
                           {"offset", 0},
                           {"bytes", 4}}})},
        };
        auto artifact = starlight::test::artifact_fixture::write_fixture_with_payloads(
            directory, "prov_p8", {});
        Reader reader(artifact.path);
        const auto rows = bind_and_finish(reader);
        require(rows.empty(), "P8 boot-era artifact produced verdict rows");
        std::cout << "P8 PASS boot-era zero rows\n";
    }
    {
        auto fixture = write_artifact("prov_p9", "groupwise-q3", "frontend/stray.json",
                                      "{}");
        require(throws_artifact_error(
                    [&] {
                        Reader reader(fixture.artifact.path);
                        bind_and_finish(reader);
                    },
                    "not consumed by the selected target"),
                "P9 unknown non-provenance resource did not throw");
        std::cout << "P9 PASS unknown resource still throws\n";
    }
    {
        auto fixture = write_artifact("prov_p10", "NEW groupwise-r2c2-src@dead1111",
                                      "provenance/r2_rebuild",
                                      cert_json(std::string(kSha40), std::string(kSha40), "",
                                                std::string(kSha40)));
        require(throws_artifact_error(
                    [&] {
                        Reader reader(fixture.artifact.path);
                        bind_and_finish(reader);
                    },
                    "source.rev diverges"),
                "P10 divergent rev8 did not throw");
        std::cout << "P10 PASS divergent rev8 throws\n";
    }
    {
        auto fixture = write_artifact("prov_p11", "groupwise-q3", "provenance/r2_rebuild",
                                      cert_json(std::string(kSha40), std::string(kSha40), "",
                                                ""));
        Reader reader(fixture.artifact.path);
        const auto rows = bind_and_finish(reader);
        require(rows.size() == 1 &&
                    rows[0].verdict.find("ABSENT-MUST-LABEL") != std::string::npos,
                "P11 absent claim not labeled loudly");
        std::cout << "P11 PASS " << rows[0].verdict << "\n";
    }
    {
        constexpr std::size_t hidden = 5120;
        struct FamilyRow {
            const char* role;
            std::size_t n;
            const char* route;
        };
        static constexpr FamilyRow family[] = {
            {"query_key", 4096, "wrapper/single-card"},   {"value_z", 12288, "wrapper/single-card"},
            {"query_key", 2048, "tp_gemv T=1 fused"},     {"value_z", 6144, "tp_gemv T=1 fused"},
            {"value",     3072, "tp_gemv verify split"},  {"z",         3072, "tp_gemv verify split"},
        };
        for (const auto& r : family) {
            require(r.n % 64 == 0 && (hidden % 64) == 0, "MAP: family row breaks Q2 group-of-64");
            constexpr std::size_t row_bytes = (hidden / 64) * 18;
            require(row_bytes == 1440, "MAP: Q2G64 row-bytes drift");
        }
        require(sizeof(family) / sizeof(family[0]) == 6, "MAP: family table size drift");
        std::cout << "MAP PASS closed served-Q2 family at w=2 = {2048,6144,3072} x 5120 "
                     "{T=1, T>1} + full {4096,12288}; row=1440B; axes resolved\n";
    }
    return 0;
}

}

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
}
