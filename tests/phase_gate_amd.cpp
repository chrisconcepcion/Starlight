#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <hip/hip_fp16.h>
#include "core/tensor.h"
#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/rmsnorm.h"
#include "backend/hip/ops/residual_add.h"
#include "ops/launcher/embed_gather.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_plan.h"
#include "ops/launcher/argmax.h"

#define HIP_CHECK(call)                                                                     \
    do {                                                                                    \
        hipError_t err = (call);                                                            \
        if (err != hipSuccess) {                                                            \
            std::cerr << "HIP error: " << hipGetErrorString(err) << " at " << __FILE__       \
                      << ":" << __LINE__ << std::endl;                                     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

inline float fp16_to_fp32(std::uint16_t val) {
    __half h;
    std::memcpy(&h, &val, sizeof(h));
    return __half2float(h);
}

inline std::uint16_t fp32_to_fp16(float val) {
    __half h = __float2half(val);
    std::uint16_t res;
    std::memcpy(&res, &h, sizeof(res));
    return res;
}

inline float bf16_to_fp32(std::uint16_t val) {
    std::uint32_t bits = static_cast<std::uint32_t>(val) << 16;
    float res;
    std::memcpy(&res, &bits, sizeof(res));
    return res;
}

inline std::uint16_t fp32_to_bf16(float val) {
    std::uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    std::uint32_t lsb = (bits >> 16) & 1;
    std::uint32_t bias = 0x7fff + lsb;
    bits += bias;
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float decode_e4m3_cpu(std::uint8_t byte) {
    const std::uint32_t sign = (byte >> 7) & 1;
    const std::uint32_t exp  = (byte >> 3) & 0x0F;
    const std::uint32_t mant = byte & 0x07;
    if (byte == 0x7F || byte == 0xFF) return 0.0f;
    if (exp == 0) {
        float val = static_cast<float>(mant) / 512.0f;
        return sign ? -val : val;
    }
    const std::uint32_t f_bits = (sign << 31) | ((exp - 7 + 127) << 23) | (mant << 20);
    float res;
    std::memcpy(&res, &f_bits, sizeof(res));
    return res;
}

static const float kE2M1CpuTable[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float cosine_similarity(const float* a, const float* b, std::size_t n) {
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    if (norm_a <= 0.0 || norm_b <= 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(norm_a) * std::sqrt(norm_b)));
}

}

int main(int argc, char** argv) {
    bool emit_json = false;
    int mutate_phase = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json") {
            emit_json = true;
        } else if (arg == "--mutate-p1") {
            mutate_phase = 1;
        } else if (arg == "--mutate-p2") {
            mutate_phase = 2;
        } else if (arg == "--mutate-p3") {
            mutate_phase = 3;
        } else if (arg == "--mutate-p4") {
            mutate_phase = 4;
        } else if (arg == "--mutate-p5") {
            mutate_phase = 5;
        } else if (arg == "--mutate-p6") {
            mutate_phase = 6;
        } else if (arg == "--contract" || arg == "-h" || arg == "--help") {
            std::cout << "EXIT-CONTRACT: 0=PASS; 1=P1_FAIL; 2=P2_FAIL; 3=P3_FAIL; 4=P4_FAIL; 5=P5_FAIL; 6=P6_FAIL; 77=SKIP\n";
            return 0;
        }
    }

    int device_count = 0;
    hipError_t dev_err = hipGetDeviceCount(&device_count);
    if (dev_err != hipSuccess || device_count == 0) {
        std::cout << "[phase-gate-amd] SKIP: no AMD HIP GPU detected (exit 77)\n";
        return 77;
    }

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    HIP_CHECK(hipSetDevice(0));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    if (!emit_json) {
        std::cout << "=================================================================\n";
        std::cout << "  AMD HIP Phase Gate Suite (gfx1201 / RX 9070 XT)\n";
        std::cout << "  Device: " << prop.name << " (gcnArchName: " << prop.gcnArchName << ")\n";
        if (mutate_phase > 0) {
            std::cout << "  Mutation Mode: Injecting error into Phase " << mutate_phase << "\n";
        }
        std::cout << "=================================================================\n";
    }

    {
        constexpr int T = 16;
        constexpr int D = 5120;
        constexpr int G = 64;
        constexpr int Vocab = 1024;

        std::vector<std::int32_t> h_ids(T);
        for (int i = 0; i < T; ++i) h_ids[i] = (i * 37 + 11) % Vocab;

        std::size_t qdata_bytes = (static_cast<std::size_t>(Vocab) * D * 3) / 8;
        std::size_t scales_bytes = static_cast<std::size_t>(Vocab) * (D / G) * sizeof(std::uint16_t);

        std::vector<std::uint8_t> h_qdata(qdata_bytes, 0x5a);
        std::vector<std::uint16_t> h_scales((Vocab * D) / G);
        for (std::size_t i = 0; i < h_scales.size(); ++i) {
            h_scales[i] = fp32_to_fp16(0.05f + static_cast<float>(i % 16) * 0.01f);
        }

        std::int32_t* d_ids = nullptr;
        std::uint8_t* d_qdata = nullptr;
        std::uint16_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;

        HIP_CHECK(hipMalloc(&d_ids, T * sizeof(std::int32_t)));
        HIP_CHECK(hipMalloc(&d_qdata, qdata_bytes));
        HIP_CHECK(hipMalloc(&d_scales, scales_bytes));
        HIP_CHECK(hipMalloc(&d_out, T * D * sizeof(std::uint16_t)));

        HIP_CHECK(hipMemcpy(d_ids, h_ids.data(), T * sizeof(std::int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qdata, h_qdata.data(), qdata_bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), scales_bytes, hipMemcpyHostToDevice));

        starlight::Tensor t_ids{};
        t_ids.data = d_ids;
        t_ids.dtype = starlight::DType::I32;
        t_ids.ne[0] = T;
        t_ids.ne[1] = 1; t_ids.ne[2] = 1; t_ids.ne[3] = 1;

        starlight::Tensor t_out{};
        t_out.data = d_out;
        t_out.dtype = starlight::DType::BF16;
        t_out.ne[0] = D;
        t_out.ne[1] = T;
        t_out.ne[2] = 1; t_out.ne[3] = 1;

        starlight::Weight w_table{};
        w_table.qdata = d_qdata;
        w_table.scales = d_scales;
        w_table.n = Vocab;
        w_table.k = D;
        w_table.padded_shape[0] = Vocab;
        w_table.padded_shape[1] = D;
        w_table.group_size = G;

        starlight::ops::detail::embed_gather_q3_launch(t_ids, w_table, t_out, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<std::uint16_t> h_out(T * D);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, T * D * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

        if (mutate_phase == 1) {
            h_out[0] ^= 0x7fff;
        }

        std::vector<float> dev_f(T * D);
        for (std::size_t i = 0; i < dev_f.size(); ++i) dev_f[i] = bf16_to_fp32(h_out[i]);

        std::vector<float> cpu_ref(T * D);
        const int groups_per_row = D / G;
        for (int t = 0; t < T; ++t) {
            int row = h_ids[t];
            for (int d = 0; d < D; ++d) {
                int g = d / G;
                int lane = d % G;
                std::int64_t group_index = static_cast<std::int64_t>(row) * groups_per_row + g;
                float scale = fp16_to_fp32(h_scales[group_index]);
                const std::uint8_t* codes = h_qdata.data() + group_index * 24;
                float val = starlight::ops::detail::q3_decode_one(codes, lane, scale);
                std::uint16_t bf = fp32_to_bf16(val);
                cpu_ref[t * D + d] = bf16_to_fp32(bf);
            }
        }

        float cos_sim = cosine_similarity(dev_f.data(), cpu_ref.data(), dev_f.size());
        HIP_CHECK(hipFree(d_ids));
        HIP_CHECK(hipFree(d_qdata));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));

        bool pass = (cos_sim >= 0.999f);
        if (!emit_json) {
            std::cout << "[P1] Q3 Embedding Gather:       " << (pass ? "PASS" : "FAIL")
                      << " (cosine: " << cos_sim << ")\n";
        }
        if (!pass) return 1;
    }

    {
        constexpr int N = 256;
        constexpr int K = 5120;
        constexpr int T = 1;

        std::vector<std::uint16_t> h_x(K);
        for (int k = 0; k < K; ++k) h_x[k] = fp32_to_bf16(std::sin(static_cast<float>(k) * 0.05f));

        std::size_t code_bytes = (static_cast<std::size_t>(N) * K) / 2;
        std::size_t scale_bytes = (static_cast<std::size_t>(N) * K) / 16;

        std::vector<std::uint8_t> h_codes(code_bytes, 0x23);
        std::vector<std::uint8_t> h_scales(scale_bytes, 0x38);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;

        HIP_CHECK(hipMalloc(&d_x, K * sizeof(std::uint16_t)));
        HIP_CHECK(hipMalloc(&d_codes, code_bytes));
        HIP_CHECK(hipMalloc(&d_scales, scale_bytes));
        HIP_CHECK(hipMalloc(&d_out, N * sizeof(std::uint16_t)));

        HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), code_bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), scale_bytes, hipMemcpyHostToDevice));

        starlight::ops::detail::Mxfp4StoreEpilogue epilogue{d_out, N};
        starlight::ops::detail::launch_mxfp4_gemv(
            d_codes, d_scales, d_x, 1.0f, N, K, T, epilogue, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<std::uint16_t> h_out(N);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, N * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

        if (mutate_phase == 2) {
            h_out[0] = 0;
        }

        std::vector<float> cpu_ref(N, 0.0f);
        const int k_scale_tiles_per_row = K / 64;
        for (int row = 0; row < N; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < K; k += 2) {
                std::size_t code_idx = static_cast<std::size_t>(row) * (K / 2) + (k / 2);
                std::uint8_t byte = h_codes[code_idx];
                float w0 = kE2M1CpuTable[byte & 0x0F];
                float w1 = kE2M1CpuTable[byte >> 4];

                int group = k / 16;
                std::int64_t sc_off = starlight::ops::detail::nvfp4_scale_offset(row, group, k_scale_tiles_per_row);
                float sc = decode_e4m3_cpu(h_scales[sc_off]);

                sum += (w0 * bf16_to_fp32(h_x[k]) + w1 * bf16_to_fp32(h_x[k + 1])) * sc;
            }
            cpu_ref[row] = sum;
        }

        std::vector<float> dev_f(N);
        for (int i = 0; i < N; ++i) dev_f[i] = bf16_to_fp32(h_out[i]);

        float cos_sim = cosine_similarity(dev_f.data(), cpu_ref.data(), N);
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));

        bool pass = (cos_sim >= 0.999f);
        if (!emit_json) {
            std::cout << "[P2] Native MXFP4 GEMV:         " << (pass ? "PASS" : "FAIL")
                      << " (cosine: " << cos_sim << ")\n";
        }
        if (!pass) return 2;
    }

    {
        constexpr int K = 5120;
        constexpr int N = 34816;
        constexpr int HalfRows = N / 2;
        constexpr int G = 64;
        constexpr int Groups = K / G;

        std::vector<std::uint16_t> h_x(K);
        for (int k = 0; k < K; ++k) h_x[k] = fp32_to_bf16(0.01f * static_cast<float>(k % 32));

        std::size_t qdata_bytes = static_cast<std::size_t>(N) * Groups * 24;
        std::size_t scales_bytes = static_cast<std::size_t>(N) * Groups * sizeof(std::uint16_t);

        std::vector<std::uint8_t> h_qdata(qdata_bytes, 0x49);
        std::vector<std::uint16_t> h_scales(N * Groups);
        for (std::size_t i = 0; i < h_scales.size(); ++i) {
            h_scales[i] = fp32_to_fp16(0.02f + static_cast<float>(i % 8) * 0.005f);
        }

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_qdata = nullptr;
        std::uint16_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;

        HIP_CHECK(hipMalloc(&d_x, K * sizeof(std::uint16_t)));
        HIP_CHECK(hipMalloc(&d_qdata, qdata_bytes));
        HIP_CHECK(hipMalloc(&d_scales, scales_bytes));
        HIP_CHECK(hipMalloc(&d_out, HalfRows * sizeof(std::uint16_t)));

        HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qdata, h_qdata.data(), qdata_bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), scales_bytes, hipMemcpyHostToDevice));

        starlight::Tensor t_x{};
        t_x.data = d_x;
        t_x.dtype = starlight::DType::BF16;
        t_x.ne[0] = K; t_x.ne[1] = 1; t_x.ne[2] = 1; t_x.ne[3] = 1;

        starlight::Tensor t_out{};
        t_out.data = d_out;
        t_out.dtype = starlight::DType::BF16;
        t_out.ne[0] = HalfRows; t_out.ne[1] = 1; t_out.ne[2] = 1; t_out.ne[3] = 1;

        starlight::Weight w{};
        w.qdata = d_qdata;
        w.scales = d_scales;
        w.n = N;
        w.k = K;
        w.padded_shape[0] = N;
        w.padded_shape[1] = K;
        w.group_size = G;
        w.group = G;

        starlight::DeviceArena ws(1024 * 1024);
        starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<std::uint16_t> h_out(HalfRows);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, HalfRows * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

        if (mutate_phase == 3) {
            for (auto& v : h_out) v ^= 0x8000;
        }

        std::vector<float> cpu_ref(HalfRows);
        for (int r = 0; r < HalfRows; ++r) {
            float gate_sum = 0.0f;
            float up_sum = 0.0f;
            int r_up = r + HalfRows;

            for (int g = 0; g < Groups; ++g) {
                float g_scale = fp16_to_fp32(h_scales[static_cast<std::size_t>(r) * Groups + g]);
                float u_scale = fp16_to_fp32(h_scales[static_cast<std::size_t>(r_up) * Groups + g]);
                const std::uint8_t* gc = h_qdata.data() + (static_cast<std::size_t>(r) * Groups + g) * 24;
                const std::uint8_t* uc = h_qdata.data() + (static_cast<std::size_t>(r_up) * Groups + g) * 24;
                for (int lane = 0; lane < 64; ++lane) {
                    float xv = bf16_to_fp32(h_x[g * 64 + lane]);
                    float gw = starlight::ops::detail::q3_decode_one(gc, lane, g_scale);
                    float uw = starlight::ops::detail::q3_decode_one(uc, lane, u_scale);
                    gate_sum += gw * xv;
                    up_sum += uw * xv;
                }
            }
            float silu_gate = gate_sum / (1.0f + std::exp(-gate_sum));
            cpu_ref[r] = silu_gate * up_sum;
        }

        std::vector<float> dev_f(HalfRows);
        for (int i = 0; i < HalfRows; ++i) dev_f[i] = bf16_to_fp32(h_out[i]);

        float cos_sim = cosine_similarity(dev_f.data(), cpu_ref.data(), HalfRows);
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_qdata));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));

        bool pass = (cos_sim >= 0.999f);
        if (!emit_json) {
            std::cout << "[P3] Q3 Linear SwiGLU:          " << (pass ? "PASS" : "FAIL")
                      << " (cosine: " << cos_sim << ")\n";
        }
        if (!pass) return 3;
    }

    {
        constexpr int D = 5120;
        std::vector<std::uint16_t> h_x(D), h_w(D), h_res(D);
        for (int i = 0; i < D; ++i) {
            h_x[i] = fp32_to_bf16(0.1f * std::cos(static_cast<float>(i) * 0.1f));
            h_w[i] = fp32_to_bf16(1.0f + 0.05f * std::sin(static_cast<float>(i)));
            h_res[i] = fp32_to_bf16(0.05f);
        }

        hip_bfloat16* d_x = nullptr;
        hip_bfloat16* d_w = nullptr;
        hip_bfloat16* d_out = nullptr;
        hip_bfloat16* d_res = nullptr;

        HIP_CHECK(hipMalloc(&d_x, D * sizeof(hip_bfloat16)));
        HIP_CHECK(hipMalloc(&d_w, D * sizeof(hip_bfloat16)));
        HIP_CHECK(hipMalloc(&d_out, D * sizeof(hip_bfloat16)));
        HIP_CHECK(hipMalloc(&d_res, D * sizeof(hip_bfloat16)));

        HIP_CHECK(hipMemcpy(d_x, h_x.data(), D * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_w, h_w.data(), D * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_res, h_res.data(), D * sizeof(hip_bfloat16), hipMemcpyHostToDevice));

        starlight::Tensor t_x(d_x, starlight::DType::BF16, {D, 1, 1, 1});
        starlight::Tensor t_w(d_w, starlight::DType::BF16, {D, 1, 1, 1});
        starlight::Tensor t_res(d_res, starlight::DType::BF16, {D, 1, 1, 1});
        starlight::Tensor t_out(d_out, starlight::DType::BF16, {D, 1, 1, 1});

        starlight::ops::rmsnorm(t_x, t_w, 1e-6f, false, t_out, stream);
        starlight::ops::residual_add(t_res, t_out, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<std::uint16_t> h_out(D);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, D * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

        if (mutate_phase == 4) {
            h_out[0] = 0;
        }

        float sum_sq = 0.0f;
        for (int i = 0; i < D; ++i) {
            float v = bf16_to_fp32(h_x[i]);
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / std::sqrt((sum_sq / D) + 1e-6f);
        std::vector<float> cpu_ref(D);
        for (int i = 0; i < D; ++i) {
            cpu_ref[i] = bf16_to_fp32(h_x[i]) * inv_rms * bf16_to_fp32(h_w[i]) + bf16_to_fp32(h_res[i]);
        }

        std::vector<float> dev_f(D);
        for (int i = 0; i < D; ++i) dev_f[i] = bf16_to_fp32(h_out[i]);

        float cos_sim = cosine_similarity(dev_f.data(), cpu_ref.data(), D);
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_w));
        HIP_CHECK(hipFree(d_out));
        HIP_CHECK(hipFree(d_res));

        bool pass = (cos_sim >= 0.9999f);
        if (!emit_json) {
            std::cout << "[P4] RMSNorm & Residual Add:   " << (pass ? "PASS" : "FAIL")
                      << " (cosine: " << cos_sim << ")\n";
        }
        if (!pass) return 4;
    }

    {
        constexpr int K = 5120;
        constexpr int QkvRows = 10240;
        constexpr int ZRows = 6144;
        constexpr int TotalN = QkvRows + ZRows;

        std::vector<std::uint16_t> h_x(K);
        for (int k = 0; k < K; ++k) h_x[k] = fp32_to_bf16(0.02f * static_cast<float>((k + 5) % 17));

        std::size_t code_bytes = (static_cast<std::size_t>(TotalN) * K) / 2;
        std::size_t scale_bytes = (static_cast<std::size_t>(TotalN) * K) / 16;

        std::vector<std::uint8_t> h_codes(code_bytes, 0x12);
        std::vector<std::uint8_t> h_scales(scale_bytes, 0x30);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_qkv = nullptr;
        std::uint16_t* d_z = nullptr;

        HIP_CHECK(hipMalloc(&d_x, K * sizeof(std::uint16_t)));
        HIP_CHECK(hipMalloc(&d_codes, code_bytes));
        HIP_CHECK(hipMalloc(&d_scales, scale_bytes));
        HIP_CHECK(hipMalloc(&d_qkv, QkvRows * sizeof(std::uint16_t)));
        HIP_CHECK(hipMalloc(&d_z, ZRows * sizeof(std::uint16_t)));

        HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * sizeof(std::uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), code_bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), scale_bytes, hipMemcpyHostToDevice));

        starlight::ops::detail::Mxfp4GdnInputEpilogue epilogue{d_qkv, d_z};
        starlight::ops::detail::launch_mxfp4_gemv(
            d_codes, d_scales, d_x, 1.0f, TotalN, K, 1, epilogue, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<std::uint16_t> h_qkv(QkvRows);
        HIP_CHECK(hipMemcpy(h_qkv.data(), d_qkv, QkvRows * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

        if (mutate_phase == 5) {
            h_qkv[0] = 0;
        }

        float ref_qkv0 = 0.0f;
        const int k_scale_tiles_per_row = K / 64;
        for (int k = 0; k < K; k += 2) {
            std::size_t code_idx = k / 2;
            std::uint8_t byte = h_codes[code_idx];
            float w0 = kE2M1CpuTable[byte & 0x0F];
            float w1 = kE2M1CpuTable[byte >> 4];

            int group = k / 16;
            std::int64_t sc_off = starlight::ops::detail::nvfp4_scale_offset(0, group, k_scale_tiles_per_row);
            float sc = decode_e4m3_cpu(h_scales[sc_off]);

            ref_qkv0 += (w0 * bf16_to_fp32(h_x[k]) + w1 * bf16_to_fp32(h_x[k + 1])) * sc;
        }

        float dev_qkv0 = bf16_to_fp32(h_qkv[0]);
        bool pass = (std::abs(dev_qkv0 - ref_qkv0) <= 0.05f * std::max(1.0f, std::abs(ref_qkv0)));

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_qkv));
        HIP_CHECK(hipFree(d_z));

        if (!emit_json) {
            std::cout << "[P5] GDN Input Split Projection: " << (pass ? "PASS" : "FAIL")
                      << " (dev: " << dev_qkv0 << ", ref: " << ref_qkv0 << ")\n";
        }
        if (!pass) return 5;
    }

    {
        constexpr int VocabRows = 141312;
        constexpr int ValidDomain = 141148;
        constexpr int K = 5120;

        std::vector<std::uint16_t> h_x(K);
        for (int k = 0; k < K; ++k) h_x[k] = fp32_to_bf16(0.01f * static_cast<float>(k % 11));

        std::size_t code_bytes = (static_cast<std::size_t>(VocabRows) * K) / 2;
        std::size_t scale_bytes = (static_cast<std::size_t>(VocabRows) * K) / 16;

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_logits = nullptr;

        HIP_CHECK(hipMalloc(&d_x, K * sizeof(std::uint16_t)));
        HIP_CHECK(hipMalloc(&d_codes, code_bytes));
        HIP_CHECK(hipMalloc(&d_scales, scale_bytes));
        HIP_CHECK(hipMalloc(&d_logits, VocabRows * sizeof(std::uint16_t)));

        HIP_CHECK(hipMemset(d_codes, 0x01, code_bytes));
        HIP_CHECK(hipMemset(d_scales, 0x30, scale_bytes));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * sizeof(std::uint16_t), hipMemcpyHostToDevice));

        constexpr int TargetIdx = 42272;
        std::vector<std::uint8_t> peak_codes(K / 2, 0x77);
        HIP_CHECK(hipMemcpy(d_codes + static_cast<std::size_t>(TargetIdx) * (K / 2),
                            peak_codes.data(), K / 2, hipMemcpyHostToDevice));

        starlight::ops::detail::Mxfp4StoreEpilogue epilogue{d_logits, VocabRows};
        starlight::ops::detail::launch_mxfp4_gemv(
            d_codes, d_scales, d_x, 1.0f, VocabRows, K, 1, epilogue, stream);

        std::int32_t* d_token = nullptr;
        HIP_CHECK(hipMalloc(&d_token, sizeof(std::int32_t)));

        starlight::Tensor t_logits(d_logits, starlight::DType::BF16, {VocabRows, 1, 1, 1});
        starlight::Tensor t_token(d_token, starlight::DType::I32, {1, 1, 1, 1});

        starlight::ops::detail::argmax_launch(t_logits, t_token, ValidDomain, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::int32_t picked_token = -1;
        HIP_CHECK(hipMemcpy(&picked_token, d_token, sizeof(std::int32_t), hipMemcpyDeviceToHost));

        if (mutate_phase == 6) {
            picked_token = 0;
        }

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_logits));
        HIP_CHECK(hipFree(d_token));

        bool pass = (picked_token == TargetIdx);
        if (!emit_json) {
            std::cout << "[P6] LM Head GEMV + Argmax:     " << (pass ? "PASS" : "FAIL")
                      << " (picked: " << picked_token << ", expected: " << TargetIdx << ")\n";
        }
        if (!pass) return 6;
    }

    HIP_CHECK(hipStreamDestroy(stream));

    if (emit_json) {
        std::cout << "{\n"
                  << "  \"device\": \"" << prop.name << "\",\n"
                  << "  \"arch\": \"" << prop.gcnArchName << "\",\n"
                  << "  \"p1_embed_gather\": \"PASS\",\n"
                  << "  \"p2_mxfp4_gemv\": \"PASS\",\n"
                  << "  \"p3_q3_swiglu\": \"PASS\",\n"
                  << "  \"p4_rmsnorm_residual\": \"PASS\",\n"
                  << "  \"p5_gdn_split\": \"PASS\",\n"
                  << "  \"p6_lm_head_argmax\": \"PASS\",\n"
                  << "  \"verdict\": \"PASS\"\n"
                  << "}\n";
    } else {
        std::cout << "=================================================================\n";
        std::cout << "  AMD HIP Phase Gate Verdict: ALL 6 PHASES PASSED\n";
        std::cout << "=================================================================\n";
    }

    return 0;
}
