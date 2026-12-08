#include "core/multi_gpu/r1_argmax.h"
#include "core/multi_gpu/argmax_reduce.h"
#include "core/multi_gpu/argmax_r1.h"
#include "core/multi_gpu/one_shot_argmax.h"
#include "core/device.h"

#include <cuda_bf16.h>
#include <nccl.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::multi_gpu {
namespace {

static_assert(kR1MaxTokens == OneShotArgmax::kMaxTokens,
              "R1 token wire bound diverged from the ring's — arithmetic mirroring is broken");
static_assert(kR1ConfSlots == OneShotArgmax::kNumSlots,
              "R1 conf ring depth diverged from the ring's — step-indexed readback would differ");

void r1_nccl_check(ncclResult_t res, const char* expr, int line) {
    if (res != ncclSuccess) {
        throw std::runtime_error(std::string("R1 NCCL error at r1_argmax.cu:") +
                                 std::to_string(line) + " (" + expr + "): " +
                                 ncclGetErrorString(res));
    }
}
#define R1_NCCL(expr) r1_nccl_check((expr), #expr, __LINE__)

static void* r1_dbg_dev_stage(int slot, std::size_t bytes) {
    static thread_local void* p[2]      = {nullptr, nullptr};
    static thread_local std::size_t cap[2] = {0, 0};
    if (slot < 0 || slot > 1) {
        throw std::runtime_error(
            "r1_dbg_dev_stage: slot " + std::to_string(slot) +
            " outside the registered witness kinds {0=lg0 first-value, 1=pre-remap reduce "
            "champion} — a third kind must be REGISTERED here (array+cap+this bound) before "
            "it can be staged; a rank/world-derived index is the family-#8 class, refuse it");
    }
    if (cap[slot] < bytes) {
#if defined(__HIP__)
        if (p[slot]) { const hipError_t freed = hipFree(p[slot]); (void)freed; }
#else
        if (p[slot]) { const cudaError_t freed = cudaFree(p[slot]); (void)freed; }
#endif
        CUDA_CHECK(cudaMalloc(&p[slot], bytes));
        cap[slot] = bytes;
    }
    return p[slot];
}

static thread_local std::uint64_t s_r1_prompt_tag = 0;
static thread_local int s_c_pass = -1;

__global__ void r1_shard_argmax_kernel(const __nv_bfloat16* __restrict__ logits, int n_rows,
                                       int T, int rank, ArgmaxChampion* __restrict__ out,
                                       float* __restrict__ dbg_lg0) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const __nv_bfloat16* row = logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_rows);

    if (dbg_lg0 != nullptr && t == 0 && tid == 0) {
        dbg_lg0[0] = __bfloat162float(logits[0]);
    }

    float max_v = -1e30f;
    int   max_idx = -1;
    float lse_m = -1e30f;
    float lse_s = 0.0f;

    for (int i = tid; i < n_rows; i += static_cast<int>(blockDim.x)) {
        const float v = __bfloat162float(row[i]);
        if (v > max_v || (v == max_v && i < max_idx)) { max_v = v; max_idx = i; }
        if (v > lse_m) { lse_s = lse_s * __expf(lse_m - v) + 1.0f; lse_m = v; }
        else           { lse_s += __expf(v - lse_m); }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        const float ov  = __shfl_xor_sync(0xffffffffu, max_v, mask);
        const int   oi  = __shfl_xor_sync(0xffffffffu, max_idx, mask);
        const float oms = __shfl_xor_sync(0xffffffffu, lse_m, mask);
        const float oss = __shfl_xor_sync(0xffffffffu, lse_s, mask);
        const bool  take = (ov > max_v || (ov == max_v && oi < max_idx));
        const float hi   = take ? ov : max_v;
        const float s_hi = take ? oss : lse_s;
        const float m_hi = take ? oms : lse_m;
        const float s_lo = take ? lse_s : oss;
        const float m_lo = take ? lse_m : oms;
        lse_s = s_hi * __expf(m_hi - hi) + s_lo * __expf(m_lo - hi);
        lse_m = hi;
        if (take) { max_v = ov; max_idx = oi; }
    }

    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    __shared__ float s_lse[32];
    if (lane == 0) { s_val[warp] = max_v; s_idx[warp] = max_idx; s_lse[warp] = lse_s; }
    __syncthreads();

    if (warp == 0) {
        max_v   = (lane < num_warps) ? s_val[lane] : -1e30f;
        max_idx = (lane < num_warps) ? s_idx[lane] : -1;
        #pragma unroll
        for (int mask = 16; mask > 0; mask /= 2) {
            const float ov  = __shfl_xor_sync(0xffffffffu, max_v, mask);
            const int   oi  = __shfl_xor_sync(0xffffffffu, max_idx, mask);
            const bool  take = (ov > max_v || (ov == max_v && oi < max_idx));
            if (take) { max_v = ov; max_idx = oi; }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float sumexp = 0.0f;
        for (int w = 0; w < num_warps; ++w) {
            sumexp += s_lse[w] * __expf(s_val[w] - max_v);
        }
        ArgmaxChampion c;
        c.val    = max_v;
        c.tok    = max_idx + rank * n_rows;
        c.sumexp = sumexp;
        out[t] = c;
    }
}

__global__ void r1_gather_reduce_kernel(const ArgmaxChampion* __restrict__ gathered, int world,
                                        int T, const int* __restrict__ draft_vocab_ids,
                                        int* __restrict__ out_token,
                                        float* __restrict__ conf_ring_mapped,
                                        std::uint64_t step,
                                        ArgmaxChampion* __restrict__ dbg_raw) {
    const int t = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (t >= T) return;
    ArgmaxChampion c[kR1MaxWorld];
    for (int r = 0; r < world; ++r) c[r] = gathered[r1_gather_index(static_cast<std::size_t>(T), r,
                                                                    static_cast<std::size_t>(t))];
    const ArgmaxChampion w = reduce_champions(c, static_cast<std::size_t>(world));
    out_token[t] = draft_vocab_ids ? draft_vocab_ids[w.tok] : w.tok;
    if (t == 0) {
        if (conf_ring_mapped != nullptr) {
            conf_ring_mapped[static_cast<std::size_t>(step % kR1ConfSlots)] =
                champion_softmax_conf(c, static_cast<std::size_t>(world));
        }
        if (dbg_raw != nullptr) *dbg_raw = w;
    }
}

}

void set_r1_prompt_tag(std::uint64_t tag) { s_r1_prompt_tag = tag; }
std::uint64_t get_r1_prompt_tag()         { return s_r1_prompt_tag; }
void c_reset_pass()   { s_c_pass = -1; }
void c_advance_pass() { ++s_c_pass; }
int  c_pass()         { return s_c_pass < 0 ? 0 : s_c_pass; }

void c_dump_bf16(const char* phase, int round, int lane, const void* dev_bf16, int n_elem,
                 void* vstream) {
    const char* dir = getenv("STARLIGHT_C_DUMP");
    if (dir == nullptr || dev_bf16 == nullptr || n_elem <= 1) { return; }
    static thread_local bool c_tap_armed = false;
    if (!c_tap_armed) {
        std::fprintf(stderr, "[C-DUMP] armed tap=%s dir=%s rank=%d\n", phase, dir, lane);
        std::fflush(stderr);
        c_tap_armed = true;
    }
    std::vector<int> pl(static_cast<std::size_t>(n_elem) / 2, 0);
    cudaStream_t stream = static_cast<cudaStream_t>(vstream);
    CUDA_CHECK(cudaMemcpyAsync(pl.data(), dev_bf16,
                               pl.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    char path[1024];
    std::snprintf(path, sizeof(path), "%s/%s_r%04d_p%02d_l%02d_n%08d_s%016llx.bin", dir, phase,
                  round, c_pass(), lane, n_elem, (unsigned long long)s_r1_prompt_tag);
    FILE* f = std::fopen(path, "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "[C-DUMP] REFUSED-WRITE %s: %s (%s)\n", path, std::strerror(errno), phase);
        return;
    }
    const std::uint32_t magic = 0x3150424du;
    const std::uint32_t ver   = 0;
    const std::uint32_t cnt   = static_cast<std::uint32_t>(pl.size());
    const std::uint64_t sha   = s_r1_prompt_tag;
    std::fwrite(&magic, 4, 1, f);
    std::fwrite(&ver, 4, 1, f);
    std::fwrite(&sha, 8, 1, f);
    std::fwrite(&cnt, 4, 1, f);
    if (!pl.empty()) { std::fwrite(pl.data(), 4, pl.size(), f); }
    std::fclose(f);
}

void r1_allreduce_argmax(void* comm, int rank, int world, const void* logits_bf16, int n_rows,
                         std::size_t T, const int* draft_vocab_ids, void* out_token_i32,
                         bool emit_conf, std::uint64_t step, const R1RankBuffers& bufs,
                         void* vstream) {
    require_r1_shape(world, T, n_rows);
    cudaStream_t stream = static_cast<cudaStream_t>(vstream);
    ArgmaxChampion* send = static_cast<ArgmaxChampion*>(bufs.send);
    ArgmaxChampion* recv = static_cast<ArgmaxChampion*>(bufs.recv);
    constexpr int kThreads = 256;
    const bool r1_trace = getenv("STARLIGHT_R1_TRACE") != nullptr;

    r1_shard_argmax_kernel<<<static_cast<unsigned>(T), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf16), n_rows, static_cast<int>(T), rank, send,
        r1_trace ? static_cast<float*>(r1_dbg_dev_stage(0, sizeof(float))) : nullptr);
    CUDA_CHECK(cudaGetLastError());
    if (r1_trace) {
        ArgmaxChampion host_send{};
        float host_lg0 = 0.0f;
        float* dbg_lg0 = static_cast<float*>(r1_dbg_dev_stage(0, sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(&host_send, send, sizeof host_send, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&host_lg0, dbg_lg0, sizeof(host_lg0), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::fprintf(stderr,
                     "[R1TRACE] rank=%d step=%llu lane=%p req=%08llx remap=%s local(val=%.6f tok=%d sumexp=%.4e) lg0=%.6f\n",
                     rank, (unsigned long long)step, logits_bf16,
                     (unsigned long long)(s_r1_prompt_tag & 0xffffffffull),
                     draft_vocab_ids ? "DRAFT-VOCAB" : "NONE",
                     host_send.val, host_send.tok, host_send.sumexp, host_lg0);
        std::fflush(stderr);
    }

    R1_NCCL(ncclAllGather(send, recv, static_cast<size_t>(r1_send_bytes(T)), ncclInt8,
                          static_cast<ncclComm_t>(comm), stream));

    void* dbg_raw = r1_trace ? r1_dbg_dev_stage(1, sizeof(ArgmaxChampion)) : nullptr;
    r1_gather_reduce_kernel<<<static_cast<unsigned>((T + 31) / 32), 32, 0, stream>>>(
        recv, world, static_cast<int>(T), draft_vocab_ids, static_cast<int*>(out_token_i32),
        emit_conf ? bufs.conf_dev : nullptr, step,
        static_cast<ArgmaxChampion*>(dbg_raw));
    CUDA_CHECK(cudaGetLastError());
    if (r1_trace) {
        ArgmaxChampion host_gather[kR1MaxWorld * 1];
        ArgmaxChampion host_raw{};
        char rec[1024];
        int trunc = 0;
        int rn = std::snprintf(rec, sizeof(rec),
                               "[R1TRACE] rank=%d step=%llu lane=%p req=%08llx remap=%s gathered:",
                               rank, (unsigned long long)step, logits_bf16,
                               (unsigned long long)(s_r1_prompt_tag & 0xffffffffull),
                               draft_vocab_ids ? "DRAFT-VOCAB" : "NONE");
        for (int r = 0; r < world; ++r)
            CUDA_CHECK(cudaMemcpyAsync(&host_gather[r], recv + r1_gather_index(T, r, 0),
                                       sizeof(ArgmaxChampion), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&host_raw, dbg_raw, sizeof(ArgmaxChampion),
                                   cudaMemcpyDeviceToHost, stream));
        int host_tok = -1;
        CUDA_CHECK(cudaMemcpyAsync(&host_tok, out_token_i32, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int r = 0; r < world; ++r) {
            if (rn >= (int)sizeof(rec) - 96) { trunc = world - r; break; }
            const int base  = r * n_rows;
            const int local = host_gather[r].tok - base;
            rn += std::snprintf(rec + rn, sizeof(rec) - rn, " (v=%.6f t=%d=(%d)+(%d))",
                                host_gather[r].val, host_gather[r].tok, base, local);
        }
        const int pad_leg = (host_raw.tok >= 248077 ? 1 : 0) + (host_tok >= 248077 ? 1 : 0);
        std::snprintf(rec + (rn > 0 ? rn : 0), sizeof(rec) - (rn > 0 ? rn : 0),
                      " -> tok=%d out[0]=%d pad=%d trunc=%d\n", host_raw.tok, host_tok, pad_leg, trunc);
        rec[sizeof(rec) - 1] = '\0';
        std::fprintf(stderr, "%s", rec);
        std::fflush(stderr);
    }
}

}
