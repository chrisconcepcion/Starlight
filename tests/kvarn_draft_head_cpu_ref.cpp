#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>

#include "artifact/reader.h"
#include "phase_gate_pinned_input.h"

namespace {

constexpr int kRows = 131072;
constexpr int kHidden = 5120;
constexpr int kGroups = 80;
constexpr int kGroupBytes = 32;

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15) & 1u;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t man = h & 0x3FFu;
    std::uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            int e = 0;
            while (!(man & 0x400u)) { man <<= 1; ++e; }
            man &= 0x3FFu;
            f = (sign << 31) | ((127u - 15u + 1u - static_cast<std::uint32_t>(e)) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp + 127u - 15u) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

float logit_f32(const std::uint8_t* codes, const std::uint16_t* scales, const float* h) {
    float acc = 0.0f;
    for (int g = 0; g < kGroups; ++g) {
        const float sc = half_to_float(scales[g]);
        const std::uint8_t* gc = codes + g * kGroupBytes;
        const float* gh = h + g * 64;
        float gsum = 0.0f;
        for (int b = 0; b < kGroupBytes; ++b) {
            const std::uint8_t byte = gc[b];
            const int q0 = (static_cast<int>(byte & 0x0Fu) ^ 0x08) - 0x08;
            const int q1 = (static_cast<int>(byte >> 4) ^ 0x08) - 0x08;
            gsum += static_cast<float>(q0) * gh[2 * b] + static_cast<float>(q1) * gh[2 * b + 1];
        }
        acc += gsum * sc;
    }
    return acc;
}

double logit_f64(const std::uint8_t* codes, const std::uint16_t* scales, const float* h) {
    double acc = 0.0;
    for (int g = 0; g < kGroups; ++g) {
        const double sc = half_to_float(scales[g]);
        const std::uint8_t* gc = codes + g * kGroupBytes;
        const float* gh = h + g * 64;
        double gsum = 0.0;
        for (int b = 0; b < kGroupBytes; ++b) {
            const std::uint8_t byte = gc[b];
            const int q0 = (static_cast<int>(byte & 0x0Fu) ^ 0x08) - 0x08;
            const int q1 = (static_cast<int>(byte >> 4) ^ 0x08) - 0x08;
            gsum += static_cast<double>(q0) * gh[2 * b] + static_cast<double>(q1) * gh[2 * b + 1];
        }
        acc += gsum * sc;
    }
    return acc;
}

std::string sha_hex(const void* data, std::size_t n) {
    std::uint8_t d[SHA256_DIGEST_LENGTH];
    SHA256(static_cast<const std::uint8_t*>(data), n, d);
    static const char* hx = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < SHA256_DIGEST_LENGTH; ++i) { s.push_back(hx[d[i] >> 4]); s.push_back(hx[d[i] & 0xF]); }
    return s;
}

}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/home/alice/models/qwen3_8_27b.ninfer";
    std::printf("[D3] artifact: %s\n", path);
    starlight::artifact::Reader reader(path);
    const auto* obj_head = reader.find("text/draft_head");
    const auto* obj_vocab = reader.find("text/draft_head_token_ids");
    if (!obj_head || !obj_vocab) { std::printf("[D3] FAIL: tensors not found\n"); return 1; }
    const auto* t_head = std::get_if<starlight::artifact::TensorDescriptor>(obj_head);
    const auto* t_vocab = std::get_if<starlight::artifact::TensorDescriptor>(obj_vocab);
    if (!t_head || t_head->shape.size() != 2 || t_head->shape[0] != kRows || t_head->shape[1] != kHidden) {
        std::printf("[D3] FAIL: draft_head shape mismatch\n"); return 1;
    }
    auto head_pl = reader.payload(*obj_head);
    auto vocab_pl = reader.payload(*obj_vocab);
    const auto* codes = reinterpret_cast<const std::uint8_t*>(head_pl.data.data());
    const std::size_t code_bytes = static_cast<std::size_t>(kRows) * kGroups * kGroupBytes;
    const auto* scales = reinterpret_cast<const std::uint16_t*>(head_pl.data.data() + code_bytes);
    const auto* vocab_ids = reinterpret_cast<const std::int32_t*>(vocab_pl.data.data());
    const int vocab_rows = static_cast<int>(vocab_pl.data.size() / sizeof(std::int32_t));

    auto pin = phasegate::PinnedInputCpu::make(0x5eedu, 16, 16);
    std::printf("[D3] pinned sha %s… ; h_f[0]=%.6f h_f[5119]=%.6f\n",
                pin.sha_hex.substr(0, 8).c_str(), pin.h_f[0], pin.h_f[kHidden - 1]);

    std::vector<float> lg32(kRows);
    std::vector<double> lg64(kRows);
    for (int r = 0; r < kRows; ++r) {
        lg32[r] = logit_f32(codes + static_cast<std::size_t>(r) * 2560,
                            scales + static_cast<std::size_t>(r) * kGroups, pin.h_f.data());
        lg64[r] = logit_f64(codes + static_cast<std::size_t>(r) * 2560,
                            scales + static_cast<std::size_t>(r) * kGroups, pin.h_f.data());
    }

    auto top3 = [](const auto& lg) {
        std::vector<int> idx(kRows);
        for (int i = 0; i < kRows; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(),
                          [&](int a, int b) { return lg[a] > lg[b]; });
        return std::vector<int>(idx.begin(), idx.begin() + 3);
    };
    const auto rows32 = top3(lg32);
    const auto rows64 = top3(lg64);

    auto to_tokens = [&](const std::vector<int>& rows) {
        std::vector<int> tok(3);
        for (int i = 0; i < 3; ++i) tok[i] = rows[i] < vocab_rows ? vocab_ids[rows[i]] : rows[i];
        return tok;
    };
    const auto tok32 = to_tokens(rows32);
    const auto tok64 = to_tokens(rows64);

    {
        std::vector<int> idx(kRows);
        for (int i = 0; i < kRows; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 4, idx.end(),
                          [&](int a, int b) { return lg64[a] > lg64[b]; });
        std::printf("[D3] rank margin #3-#4 = %.6e (rows %d vs %d)\n",
                    lg64[idx[2]] - lg64[idx[3]], idx[2], idx[3]);
    }

    const std::vector<int> expect = {20026, 35138, 40950};
    const std::string expect_sha = "a7505509dfe6ef1308d5d6aed95b8978c0df2151fe3424d7eb85d8d407e16b1d";
    const auto sha32 = sha_hex(tok32.data(), tok32.size() * sizeof(int));

    std::printf("[D3] fp32-emul top rows = {%d,%d,%d} tokens = {%d,%d,%d}\n",
                rows32[0], rows32[1], rows32[2], tok32[0], tok32[1], tok32[2]);
    std::printf("[D3] fp64-oracle tokens  = {%d,%d,%d}\n", tok64[0], tok64[1], tok64[2]);
    std::printf("[D3] tokens sha256       = %s\n", sha32.c_str());

    bool ok = (tok32 == expect) && (tok64 == expect) && (sha32 == expect_sha);
    std::printf("[D3] %s (baseline [20026,35138,40950] / a7505509…)\n",
                ok ? "MATCH — independent CPU reproduction of G's D3" : "MISMATCH");
    return ok ? 0 : 1;
}
