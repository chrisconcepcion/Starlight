#include "runtime/tp2/vocab_output_counter.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Bin {
    std::uint32_t version = 0;
    std::uint32_t vocab_size = 0;
    std::uint64_t n_tokens = 0;
    std::vector<std::uint32_t> counts;
};

bool read_bin(const std::string& path, Bin& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { return false; }
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "NINFCOUT", 8) != 0) { return false; }
    if (!f.read(reinterpret_cast<char*>(&out.version), 4)) { return false; }
    if (!f.read(reinterpret_cast<char*>(&out.vocab_size), 4)) { return false; }
    if (!f.read(reinterpret_cast<char*>(&out.n_tokens), 8)) { return false; }
    out.counts.resize(out.vocab_size);
    f.read(reinterpret_cast<char*>(out.counts.data()),
           static_cast<std::streamsize>(out.counts.size() * 4));
    return f.good();
}

std::vector<std::string> list_bins(const std::string& dir) {
    std::vector<std::string> out;
    DIR* d = opendir(dir.c_str());
    if (!d) { return out; }
    while (dirent* e = readdir(d)) {
        const char* n = e->d_name;
        if (std::string(n).find("output_counts_") == 0 &&
            std::string(n).rfind(".bin") == std::strlen(n) - 4) {
            out.push_back(dir + "/" + n);
        }
    }
    closedir(d);
    return out;
}

}

int main() {
    char tmpl[] = "/tmp/vocout_XXXXXX";
    char* dir = mkdtemp(tmpl);
    if (!dir) { std::fprintf(stderr, "mkdtemp failed\n"); return 2; }

    const std::vector<int> draft_vocab = {0, 1};

    {
        starlight::runtime::tp2::VocabOutputCounter c;
        c.init(10, &draft_vocab, "");
        check(!c.enabled(), "empty dir stays disabled");
        const int ids[3] = {0, 1, 2};
        c.add(ids, 3);
        check(c.total() == 0, "disabled add is a no-op");
        check(c.flush("shutdown").empty(), "disabled flush returns empty");
    }

    {
        starlight::runtime::tp2::VocabOutputCounter c;
        c.init(10, &draft_vocab, dir, 4, 0);
        check(c.enabled(), "init enables");
        const int ids[4] = {0, 1, 2, 3};
        c.add(ids, 4);
        check(c.total() == 4, "total counts all ids");
        check(std::abs(c.coverage_pct() - 50.0) < 1e-9, "coverage 50%");
        const int bad[2] = {-1, 99999};
        c.add(bad, 2);
        check(c.total() == 4, "out-of-range ids dropped");
        check(std::abs(c.coverage_pct() - 50.0) < 1e-9, "coverage unchanged by bad ids");
    }

    {
        starlight::runtime::tp2::VocabOutputCounter c;
        c.init(10, &draft_vocab, dir, 4, 0);
        const int b1[4] = {0, 1, 2, 3};
        const int b2[4] = {0, 0, 1, 2};
        const int b3[4] = {5, 6, 7, 8};
        c.add(b1, 4);
        c.add(b2, 4);
        c.add(b3, 4);
        auto bins = list_bins(dir);
        check(bins.size() == 3, "3 periodic flush files");
        std::uint64_t union_total = 0;
        std::vector<std::uint32_t> union_counts(10, 0);
        for (auto& p : bins) {
            Bin b;
            check(read_bin(p, b), "bin readable");
            check(b.version == 1, "bin version 1");
            check(b.vocab_size == 10, "bin vocab size");
            union_total += b.n_tokens;
            for (int i = 0; i < 10; ++i) { union_counts[i] += b.counts[i]; }
        }
        check(union_total == 12, "delta union == 12 tokens");
        check(union_counts[0] == 3 && union_counts[1] == 2 && union_counts[2] == 2 &&
                  union_counts[3] == 1 && union_counts[5] == 1 && union_counts[8] == 1,
              "delta union counts correct");
        auto before = list_bins(dir).size();
        check(c.flush("shutdown").empty(), "empty flush returns empty");
        check(list_bins(dir).size() == before, "empty flush writes nothing");
        const int b4[2] = {1, 1};
        c.add(b4, 2);
        auto path = c.flush("shutdown");
        check(!path.empty(), "shutdown flush writes file");
        Bin b;
        check(read_bin(path, b), "shutdown bin readable");
        check(b.n_tokens == 2 && b.counts[1] == 2, "shutdown delta correct");
        check(std::abs(c.coverage_pct() - 50.0) < 1e-9,
              "coverage 7/14 (b1:2 + b2:3 + b3:0 + b4:2 in vocab)");
    }

    {
        starlight::runtime::tp2::VocabOutputCounter c;
        c.init(10, &draft_vocab, dir, 4, 0);
        c.init(99, nullptr, dir, 4, 0);
        check(c.enabled(), "still enabled");
        const int ids[1] = {50};
        c.add(ids, 1);
        check(c.total() == 0, "vocab_size from first init (id 50 out of domain)");
        c.flush("shutdown");
    }

    {
        starlight::runtime::tp2::VocabOutputCounter c;
        c.init(10, nullptr, dir, 4, 0);
        const int ids[1] = {0};
        c.add(ids, 1);
        check(c.coverage_pct() < 0, "no vocab -> coverage undefined");
        c.flush("shutdown");
    }

    if (failures == 0) { std::printf("vocab_output_counter: all checks passed\n"); return 0; }
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
}
