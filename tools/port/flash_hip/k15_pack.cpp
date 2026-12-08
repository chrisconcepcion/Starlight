#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "k15_sidecar.h"

namespace art = starlight::artifact;
namespace k15 = starlight::flash_next::k15;

static bool g_fault = false;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static bool write_all(int fd, const void* p, std::size_t n, std::uint64_t off) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    while (n) {
        const ssize_t w = ::pwrite(fd, b, std::min<std::size_t>(n, 1u << 30), static_cast<off_t>(off));
        if (w <= 0) return false;
        b += w;
        off += static_cast<std::uint64_t>(w);
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

static bool read_all(int fd, void* p, std::size_t n, std::uint64_t off) {
    auto* b = static_cast<std::uint8_t*>(p);
    while (n) {
        const ssize_t r = ::pread(fd, b, std::min<std::size_t>(n, 1u << 30), static_cast<off_t>(off));
        if (r <= 0) return false;
        b += r;
        off += static_cast<std::uint64_t>(r);
        n -= static_cast<std::size_t>(r);
    }
    return true;
}

struct LayerTensors {
    int layer;
    const art::GgufTensorInfo* slab[3];
};

static std::vector<LayerTensors> find_layers(const art::GgufModel& m) {
    std::vector<LayerTensors> out;
    for (int i = 0; i < k15::kMaxLayers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const auto* g = m.find(p + "ffn_gate_exps.weight");
        const auto* u = m.find(p + "ffn_up_exps.weight");
        const auto* d = m.find(p + "ffn_down_exps.weight");
        if (g && u && d) out.push_back({i, {g, u, d}});
    }
    return out;
}

static bool verify(const art::GgufModel& m, const std::string& path, int n) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::fprintf(stderr, "verify: cannot open %s\n", path.c_str()); return false; }
    k15::Header h;
    if (!read_all(fd, &h, sizeof h, 0) || std::memcmp(h.magic, k15::kMagic, 8) != 0 || h.version != k15::kVersion) { std::fprintf(stderr, "verify: bad header\n"); return false; }
    const auto layers = find_layers(m);
    if (layers.size() != h.n_layers) { std::fprintf(stderr, "verify: layer count %zu vs %u\n", layers.size(), h.n_layers); return false; }
    std::mt19937_64 rng(12345);
    std::vector<std::uint8_t> rec;
    std::uint64_t cmp_bytes = 0;
    std::uint64_t fp = k15::mix_model(0xcbf29ce484222325ULL, m);
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const auto& L = layers[li];
        const auto& en = h.entries[li];
        if (static_cast<int>(en.layer) != L.layer) { std::fprintf(stderr, "verify: entry %zu layer %u vs %d\n", li, en.layer, L.layer); return false; }
        fp = k15::mix_layer(fp, L.slab);
        const std::uint64_t NE = h.n_expert;
        const std::uint64_t gb = L.slab[0]->nbytes / NE, ub = L.slab[1]->nbytes / NE, db = L.slab[2]->nbytes / NE;
        if (gb != en.gate_b || ub != en.up_b || db != en.down_b || gb + ub + db != en.rec_bytes) { std::fprintf(stderr, "verify: layer %d slab sizes differ\n", L.layer); return false; }
        rec.resize(en.rec_bytes);
        for (int k = 0; k < n; ++k) {
            const std::uint64_t e = (k == 0) ? 0 : (k == 1) ? NE - 1 : rng() % NE;
            if (!read_all(fd, rec.data(), rec.size(), en.offset + e * en.rec_bytes)) { std::fprintf(stderr, "verify: short read layer %d expert %llu\n", L.layer, (unsigned long long)e); return false; }
            if (g_fault && li == layers.size() / 2 && k == 1) rec[rec.size() / 2] ^= 0x01;
            if (std::memcmp(rec.data(), L.slab[0]->data + e * gb, gb) || std::memcmp(rec.data() + gb, L.slab[1]->data + e * ub, ub) || std::memcmp(rec.data() + gb + ub, L.slab[2]->data + e * db, db)) {
                std::fprintf(stderr, "verify: MISMATCH layer %d expert %llu\n", L.layer, (unsigned long long)e);
                return false;
            }
            cmp_bytes += rec.size();
        }
    }
    if (fp != h.fingerprint) { std::fprintf(stderr, "verify: fingerprint %016llx vs header %016llx\n", (unsigned long long)fp, (unsigned long long)h.fingerprint); return false; }
    std::printf("verify: OK -- %zu layers, %d experts each (incl. first and last), %.2f GiB compared byte-for-byte, fingerprint %016llx\n", layers.size(), n, double(cmp_bytes) / 1073741824.0,
                (unsigned long long)fp);
    ::close(fd);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s GGUF OUT.k15 [--verify N | --verify-only [N]] [--fault]\n", argv[0]);
        return 2;
    }
    const std::string in = argv[1], out = argv[2];
    int verify_n = 0;
    bool only = false;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--verify") && i + 1 < argc) verify_n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--fault")) g_fault = true;
        else if (!std::strcmp(argv[i], "--verify-only")) { only = true; verify_n = (i + 1 < argc && argv[i + 1][0] != '-') ? std::atoi(argv[++i]) : 64; }
    }
    const art::GgufModel m = art::GgufModel::open_split(in);
    if (only) return verify(m, out, verify_n) ? 0 : 1;

    const auto layers = find_layers(m);
    if (layers.empty()) { std::fprintf(stderr, "no layer with the three expert tensors found\n"); return 1; }
    k15::Header* hp = new k15::Header();
    k15::Header& h = *hp;
    std::memset(&h, 0, sizeof h);
    std::memcpy(h.magic, k15::kMagic, 8);
    h.version = k15::kVersion;
    h.n_layers = static_cast<std::uint32_t>(layers.size());
    const std::uint64_t NE = layers[0].slab[0]->dims.size() >= 3 ? layers[0].slab[0]->dims[2] : 0;
    if (NE == 0) { std::fprintf(stderr, "expert tensor is not [D, FF, NE]\n"); return 1; }
    h.n_expert = static_cast<std::uint32_t>(NE);
    std::uint64_t off = k15::kHeaderBytes, fp = k15::mix_model(0xcbf29ce484222325ULL, m), total = 0;
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const auto& L = layers[li];
        for (int s = 0; s < 3; ++s) {
            if (!L.slab[s]->data || L.slab[s]->dims.size() < 3 || L.slab[s]->dims[2] != NE || L.slab[s]->nbytes % NE) { std::fprintf(stderr, "layer %d slab %d: not an [.., .., %llu] tensor with whole experts\n", L.layer, s, (unsigned long long)NE); return 1; }
        }
        auto& en = h.entries[li];
        en.layer = static_cast<std::uint32_t>(L.layer);
        en.gate_b = L.slab[0]->nbytes / NE;
        en.up_b = L.slab[1]->nbytes / NE;
        en.down_b = L.slab[2]->nbytes / NE;
        en.rec_bytes = en.gate_b + en.up_b + en.down_b;
        en.offset = off;
        off += (en.rec_bytes * NE + k15::kAlign - 1) / k15::kAlign * k15::kAlign;
        total += en.rec_bytes * NE;
        fp = k15::mix_layer(fp, L.slab);
    }
    h.fingerprint = fp;
    h.file_bytes = off;
    std::printf("k15_pack: %zu layers x %llu experts, %.2f GiB of records, fingerprint %016llx -> %s\n", layers.size(), (unsigned long long)NE, double(total) / 1073741824.0, (unsigned long long)fp, out.c_str());

    const std::string tmp = out + ".tmp";
    const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { std::perror("open"); return 1; }
    if (::ftruncate(fd, static_cast<off_t>(off)) != 0) { std::perror("ftruncate (disk full?)"); return 1; }
    const double t0 = now_s();
    std::vector<std::uint8_t> buf;
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const auto& L = layers[li];
        const auto& en = h.entries[li];
        for (int s = 0; s < 3; ++s) m.advise(*L.slab[s], art::GgufModel::Advice::Sequential);
        buf.resize(en.rec_bytes * NE);
        for (std::uint64_t e = 0; e < NE; ++e) {
            std::uint8_t* r = buf.data() + e * en.rec_bytes;
            std::memcpy(r, L.slab[0]->data + e * en.gate_b, en.gate_b);
            std::memcpy(r + en.gate_b, L.slab[1]->data + e * en.up_b, en.up_b);
            std::memcpy(r + en.gate_b + en.up_b, L.slab[2]->data + e * en.down_b, en.down_b);
        }
        if (!write_all(fd, buf.data(), buf.size(), en.offset)) { std::perror("pwrite"); return 1; }
        for (int s = 0; s < 3; ++s) m.advise(*L.slab[s], art::GgufModel::Advice::DontNeed);
        if (li % 4 == 3 || li + 1 == layers.size()) std::printf("  layer %2d done (%zu / %zu), %.1f s\n", L.layer, li + 1, layers.size(), now_s() - t0);
        std::fflush(stdout);
    }
    if (!write_all(fd, &h, sizeof h, 0)) { std::perror("pwrite header"); return 1; }
    if (::fsync(fd) != 0) { std::perror("fsync"); return 1; }
    ::close(fd);
    std::filesystem::rename(tmp, out);
    std::printf("k15_pack: wrote %s (%.2f GiB) in %.1f s\n", out.c_str(), double(off) / 1073741824.0, now_s() - t0);
    if (verify_n > 0) return verify(m, out, verify_n) ? 0 : 1;
    return 0;
}
