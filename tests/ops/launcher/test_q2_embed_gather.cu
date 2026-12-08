#include "ops/launcher/embed_gather.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace starlight;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++failures; }
}

Weight make_table(std::int32_t vocab, std::int32_t d, std::uint32_t seed,
                  std::vector<std::uint8_t>& code_blob, std::vector<std::uint8_t>& scale_blob) {
    const std::int32_t kg    = (d + 127) / 64;
    const std::size_t groups = static_cast<std::size_t>(vocab) * kg;
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    code_blob.resize(groups * 16);
    for (auto& b : code_blob) { b = std::uint8_t(byte_dist(gen)); }
    scale_blob.resize(groups * 2);
    std::uniform_int_distribution<int> exp_dist(114, 126);
    for (std::size_t i = 0; i < groups; ++i) {
        const std::uint16_t h = static_cast<std::uint16_t>(
            (exp_dist(gen) & 0x1f) << 10 | (byte_dist(gen) & 0x3ff));
        scale_blob[i * 2]     = std::uint8_t(h & 0xff);
        scale_blob[i * 2 + 1] = std::uint8_t(h >> 8);
    }
    Weight w{};
    w.qtype  = QType::Q2G64_F16S;
    w.layout = QuantLayout::RowSplit;
    w.n      = vocab;
    w.k      = d;
    w.padded_shape[0] = vocab;
    w.padded_shape[1] = kg * 64;
    w.group_size = 64;
    w.group      = 64;
    w.scale_dtype = DType::FP16;
    w.qdata  = code_blob.data();
    w.scales = scale_blob.data();
    w.qhigh  = nullptr;
    w.payload_bytes = code_blob.size() + scale_blob.size();
    return w;
}
}

int main() {
    const std::int32_t vocab = 997;
    void (*run_case)(const char*, std::int32_t d) = nullptr;
    (void)run_case;

    for (std::int32_t d : {5120, 5000}) {
        const bool grouped = (d % 64 == 0);
        std::vector<std::uint8_t> code_blob, scale_blob;
        Weight w = make_table(vocab, d, 20260921u + static_cast<std::uint32_t>(d),
                              code_blob, scale_blob);

        std::mt19937 idgen(7u + static_cast<std::uint32_t>(d));
        std::vector<std::int32_t> ids{0, vocab - 1, 5, 5, 5, vocab / 2, 1, vocab - 2, 0};
        for (int i = 0; i < 64; ++i) { ids.push_back(static_cast<std::int32_t>(idgen() % vocab)); }
        const std::int32_t T = static_cast<std::int32_t>(ids.size());

        std::vector<__nv_bfloat16> host_out(static_cast<std::size_t>(d) * T);
        std::vector<__nv_bfloat16> dev_out(static_cast<std::size_t>(d) * T);

        std::int32_t* d_ids; __nv_bfloat16* d_out;
        cudaMalloc(&d_ids, ids.size() * 4);
        cudaMalloc(&d_out, dev_out.size() * 2);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);

        Tensor ids_t{}; ids_t.dtype = DType::I32; ids_t.data = d_ids; ids_t.ne[0] = T;
        Tensor out_t{}; out_t.dtype = DType::BF16; out_t.data = d_out; out_t.ne[0] = d; out_t.ne[1] = T;

        const std::int32_t kg = w.padded_shape[1] / 64;
        for (std::int32_t t = 0; t < T; ++t) {
            for (std::int32_t k = 0; k < d; ++k) {
                const std::int32_t g = k / 64, lane = k - g * 64;
                const std::size_t gi = static_cast<std::size_t>(ids[t]) * kg + g;
                const float scale = __half2float(*reinterpret_cast<const __half*>(&scale_blob[gi * 2]));
                host_out[static_cast<std::size_t>(t) * d + k] = __float2bfloat16(
                    ops::detail::q2_decode_one(&code_blob[gi * 16], lane, scale));
            }
        }

        ops::detail::embed_gather_q2_launch(ids_t, w, out_t, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(dev_out.data(), d_out, dev_out.size() * 2, cudaMemcpyDeviceToHost);

        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < host_out.size(); ++i) {
            if (host_out[i] != dev_out[i]) { ++mismatches; }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s path (d=%d): device == CPU q2_decode_one, bf16 bit-exact (%zu mismatches)",
                      grouped ? "grouped" : "scalar ", d, mismatches);
        check(mismatches == 0, buf);
        cudaFree(d_ids); cudaFree(d_out);
    }

    std::printf("%s\n", failures ? "CELL RED" : "CELL GREEN");
    return failures ? 1 : 0;
}
