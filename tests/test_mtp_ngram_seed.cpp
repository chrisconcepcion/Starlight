#include "runtime/tp2/mtp_ngram_seed.h"

#undef NDEBUG

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using starlight::runtime::tp2::MtpNgramMod;

static void write_stream(const std::string& path, const std::vector<std::uint32_t>& toks) {
    std::ofstream f(path, std::ios::binary);
    assert(f.good());
    if (!toks.empty()) {
        f.write(reinterpret_cast<const char*>(toks.data()),
                static_cast<std::streamsize>(toks.size() * 4));
    }
}

static void write_raw(const std::string& path, const std::vector<unsigned char>& bytes) {
    std::ofstream f(path, std::ios::binary);
    assert(f.good());
    if (!bytes.empty()) {
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
}

static void test_round_trip(void) {
    const std::size_t n = 24;
    std::vector<std::uint32_t> toks(200);
    for (std::size_t i = 0; i < toks.size(); ++i) { toks[i] = static_cast<std::uint32_t>(i); }
    const std::string path = "/tmp/ngram_seed_rt.bin";
    write_stream(path, toks);

    MtpNgramMod pool(n, 100000);
    const std::size_t replayed = starlight::runtime::tp2::load_ngram_seed(pool, path, 1u << 20);
    assert(replayed == 200);
    assert(pool.get_used() == 200 - n);

    std::vector<int> key(n);
    for (std::size_t j = 0; j < n; ++j) { key[j] = static_cast<int>(50 + j); }
    assert(pool.get(key.data()) == static_cast<int>(50 + n));

    std::remove(path.c_str());
}

static void test_determinism(void) {
    const std::size_t n = 24;
    std::vector<std::uint32_t> toks(200);
    for (std::size_t i = 0; i < toks.size(); ++i) { toks[i] = static_cast<std::uint32_t>(i * 7 % 500); }
    const std::string path = "/tmp/ngram_seed_det.bin";
    write_stream(path, toks);

    MtpNgramMod a(n, 100000);
    const std::size_t replayed = starlight::runtime::tp2::load_ngram_seed(a, path, 1u << 20);
    assert(replayed == 200);

    MtpNgramMod b(n, 100000);
    std::vector<MtpNgramMod::entry_t> w(toks.size());
    for (std::size_t i = 0; i < toks.size(); ++i) { w[i] = static_cast<MtpNgramMod::entry_t>(toks[i]); }
    for (std::size_t i = n; i < toks.size(); ++i) { b.add(&w[i - n]); }

    assert(a.get_used() == b.get_used());
    for (int probe = 50; probe < 150; ++probe) {
        std::vector<int> key(n);
        for (std::size_t j = 0; j < n; ++j) { key[j] = static_cast<int>(toks[probe + j]); }
        assert(a.get(key.data()) == b.get(key.data()));
    }
    std::remove(path.c_str());
}

static void test_truncation(void) {
    const std::size_t n = 3;
    std::vector<std::uint32_t> toks(500);
    for (std::size_t i = 0; i < toks.size(); ++i) { toks[i] = static_cast<std::uint32_t>(i); }
    const std::string path = "/tmp/ngram_seed_trunc.bin";
    write_stream(path, toks);

    MtpNgramMod pool(n, 100);
    const std::size_t replayed = starlight::runtime::tp2::load_ngram_seed(pool, path, 1u << 20);
    assert(replayed == 103);

    std::vector<int> head{0, 1, 2};
    assert(pool.get(head.data()) != 3);

    std::vector<int> tail_last{496, 497, 498};
    assert(pool.get(tail_last.data()) == 499);

    std::remove(path.c_str());
}

static void test_domain(void) {
    const std::size_t n = 24;
    const std::size_t domain = 248077;

    std::vector<std::uint32_t> bad(domain < 30 ? 30 : 30);
    for (std::size_t i = 0; i < bad.size(); ++i) { bad[i] = static_cast<std::uint32_t>(i); }
    bad[5] = static_cast<std::uint32_t>(domain);
    const std::string badpath = "/tmp/ngram_seed_dom_bad.bin";
    write_stream(badpath, bad);
    bool threw = false;
    try {
        MtpNgramMod pool(n, 100000);
        starlight::runtime::tp2::load_ngram_seed(pool, badpath, domain);
    } catch (const std::runtime_error& e) {
        threw = true;
        assert(std::string(e.what()).find(badpath) != std::string::npos);
    }
    assert(threw);
    std::remove(badpath.c_str());

    std::vector<std::uint32_t> good(30);
    for (std::size_t i = 0; i < good.size(); ++i) { good[i] = static_cast<std::uint32_t>(i); }
    good[5] = static_cast<std::uint32_t>(domain - 1);
    const std::string goodpath = "/tmp/ngram_seed_dom_good.bin";
    write_stream(goodpath, good);
    MtpNgramMod pool2(n, 100000);
    const std::size_t replayed = starlight::runtime::tp2::load_ngram_seed(pool2, goodpath, domain);
    assert(replayed == 30);
    std::remove(goodpath.c_str());
}

static void test_malformed(void) {
    const std::size_t n = 24;
    const std::string p10 = "/tmp/ngram_seed_10b.bin";
    write_raw(p10, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    bool threw = false;
    try {
        MtpNgramMod pool(n, 100000);
        starlight::runtime::tp2::load_ngram_seed(pool, p10, 1u << 20);
    } catch (const std::runtime_error& e) {
        threw = true;
        assert(std::string(e.what()).find(p10) != std::string::npos);
    }
    assert(threw);
    std::remove(p10.c_str());

    const std::string pempty = "/tmp/ngram_seed_empty.bin";
    write_raw(pempty, {});
    threw = false;
    try {
        MtpNgramMod pool(n, 100000);
        starlight::runtime::tp2::load_ngram_seed(pool, pempty, 1u << 20);
    } catch (const std::runtime_error& e) {
        threw = true;
        assert(std::string(e.what()).find(pempty) != std::string::npos);
    }
    assert(threw);
    std::remove(pempty.c_str());

    const std::string pshort = "/tmp/ngram_seed_short.bin";
    std::vector<std::uint32_t> s(20);
    for (std::size_t i = 0; i < s.size(); ++i) { s[i] = static_cast<std::uint32_t>(i); }
    write_stream(pshort, s);
    threw = false;
    try {
        MtpNgramMod pool(n, 100000);
        starlight::runtime::tp2::load_ngram_seed(pool, pshort, 1u << 20);
    } catch (const std::runtime_error& e) {
        threw = true;
        assert(std::string(e.what()).find(pshort) != std::string::npos);
    }
    assert(threw);
    std::remove(pshort.c_str());

    const std::string pmissing = "/tmp/ngram_seed_does_not_exist_xyz.bin";
    threw = false;
    try {
        MtpNgramMod pool(n, 100000);
        starlight::runtime::tp2::load_ngram_seed(pool, pmissing, 1u << 20);
    } catch (const std::runtime_error& e) {
        threw = true;
        assert(std::string(e.what()).find(pmissing) != std::string::npos);
    }
    assert(threw);
}

int main(void) {
    test_round_trip();
    test_determinism();
    test_truncation();
    test_domain();
    test_malformed();
    std::printf("test-mtp-ngram-seed: all tests OK\n\n");
    return 0;
}
