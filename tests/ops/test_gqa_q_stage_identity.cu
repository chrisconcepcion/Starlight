#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace starlight::ops;

namespace {

constexpr int kD = kGqaHeadDim;

#define CHECK_CUDA(x)                                                                          \
    do {                                                                                       \
        const cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                               \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

template <typename Geometry, int Br, int Threads>
__global__ void stage_reference(const __nv_bfloat16* q, int tokens, int kv_head, int row_count,
                                std::uint16_t* out) {
    __shared__ __align__(16) __nv_bfloat16 qkv_s[Br * kD];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < Br * kD; i += Threads) {
        reinterpret_cast<std::uint16_t*>(qkv_s)[i] = 0xDEADu;
    }
    __syncthreads();
    for (int idx = tid; idx < Br * kD; idx += Threads) {
        const int row = idx / kD, d = idx - row * kD;
        int q_head = 0, token = 0;
        gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
        __nv_bfloat16 value = __float2bfloat16(0.0f);
        if (row < row_count && gqa_valid_q_head<Geometry>(kv_head, q_head)) {
            value = q[gqa_q_index<Geometry>(q_head, d, token)];
        }
        qkv_s[row * kD + gqa_small_t_tc_swz(row, d)] = value;
    }
    __syncthreads();
    for (int i = tid; i < Br * kD; i += Threads) {
        out[i] = reinterpret_cast<const std::uint16_t*>(qkv_s)[i];
    }
}

template <typename Geometry, int Br, int Threads>
__global__ void stage_helper(const __nv_bfloat16* q, int tokens, int kv_head, int row_count,
                             std::uint16_t* out) {
    __shared__ __align__(16) __nv_bfloat16 qkv_s[Br * kD];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < Br * kD; i += Threads) {
        reinterpret_cast<std::uint16_t*>(qkv_s)[i] = 0xDEADu;
    }
    __syncthreads();
    gqa_stage_q_tile<Geometry, Br, Threads>(qkv_s, q, kv_head, tokens, row_count, tid);
    __syncthreads();
    for (int i = tid; i < Br * kD; i += Threads) {
        out[i] = reinterpret_cast<const std::uint16_t*>(qkv_s)[i];
    }
}

struct Totals {
    long cases = 0, failing_cases = 0, words = 0, mismatches = 0;
};

template <typename Geometry, int Br, int Threads>
void run_geometry(const char* name, Totals& totals, std::mt19937& rng) {
    constexpr int kMaxTokens = 8;
    constexpr int kColumns = 3 + kMaxTokens;
    const std::size_t q_elems = static_cast<std::size_t>(kColumns) * Geometry::QHeads * kD;
    std::vector<std::uint16_t> h_q(q_elems);
    for (auto& v : h_q) { v = static_cast<std::uint16_t>(rng()); }
    __nv_bfloat16* d_q = nullptr;
    std::uint16_t *d_ref = nullptr, *d_new = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, q_elems * sizeof(std::uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_ref, static_cast<std::size_t>(Br) * kD * sizeof(std::uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_new, static_cast<std::size_t>(Br) * kD * sizeof(std::uint16_t)));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice));

    std::vector<std::uint16_t> h_ref(static_cast<std::size_t>(Br) * kD), h_new(h_ref.size());
    for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
        const int row_count = tokens * Geometry::GroupSize;
        if (row_count > Br) { continue; }
        for (int kv_head = 0; kv_head < Geometry::KVHeads; ++kv_head) {
            for (const int column_offset : {0, 3}) {
                const __nv_bfloat16* q = d_q + static_cast<std::size_t>(column_offset) * Geometry::QHeads * kD;
                CHECK_CUDA(cudaMemset(d_ref, 0xAB, h_ref.size() * sizeof(std::uint16_t)));
                CHECK_CUDA(cudaMemset(d_new, 0xCD, h_new.size() * sizeof(std::uint16_t)));
                stage_reference<Geometry, Br, Threads><<<1, Threads>>>(q, tokens, kv_head, row_count, d_ref);
                stage_helper<Geometry, Br, Threads><<<1, Threads>>>(q, tokens, kv_head, row_count, d_new);
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_new.data(), d_new, h_new.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
                long mismatches = 0;
                for (std::size_t i = 0; i < h_ref.size(); ++i) {
                    if (h_ref[i] != h_new[i]) { ++mismatches; }
                }
                ++totals.cases;
                totals.words += static_cast<long>(h_ref.size());
                totals.mismatches += mismatches;
                if (mismatches != 0) {
                    ++totals.failing_cases;
                    std::printf("FAIL %s Br=%d Threads=%d tokens=%d kv_head=%d col_off=%d: %ld / %zu words differ\n",
                                name, Br, Threads, tokens, kv_head, column_offset, mismatches, h_ref.size());
                }
            }
        }
    }
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_ref));
    CHECK_CUDA(cudaFree(d_new));
}

template <int Br, int Threads>
void run_shape(Totals& totals, std::mt19937& rng) {
    run_geometry<Gqa27TpGeometry, Br, Threads>("Gqa27Tp(12/2)", totals, rng);
    run_geometry<Gqa27Geometry, Br, Threads>("Gqa27(24/4)", totals, rng);
    run_geometry<Gqa27Tp4Geometry, Br, Threads>("Gqa27Tp4(6/1)", totals, rng);
    run_geometry<Gqa35Geometry, Br, Threads>("Gqa35(16/2)", totals, rng);
}

}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(0x5eed1234u);
    Totals totals;
    run_shape<16, 32>(totals, rng);
    run_shape<32, 64>(totals, rng);
    run_shape<64, 128>(totals, rng);
    run_shape<64, 256>(totals, rng);
    run_shape<32, 128>(totals, rng);
    std::printf("gqa_stage_q_tile identity: %ld cases, %ld words compared, %ld mismatching words, %ld failing cases\n",
                totals.cases, totals.words, totals.mismatches, totals.failing_cases);
    if (totals.failing_cases != 0 || totals.mismatches != 0) {
        std::printf("RESULT: FAIL\n");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
