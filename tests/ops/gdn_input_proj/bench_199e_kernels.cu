#include "ops/common/rowsplit_grouped_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"

#include <cuda_runtime.h>

namespace a5e5 {

using namespace starlight::ops::detail;

extern "C" int grouped_threads() { return GemmCfg<64, 128, 64, 64, 16, 2, 1, false, true, true>::THREADS; }
extern "C" int q3_threads()      { return Q3MmaR64C16S2W4::kThreads; }

struct GroupedJobRaw {
    const unsigned char* codes;
    const unsigned char* high;
    const unsigned char* scales;
    unsigned short* out;
    int rows;
    int out_ld;
    int out_row_offset;
    int q5;
};

extern "C" void launch_grouped_arm(const unsigned short* x, const GroupedJobRaw j0,
                                   const GroupedJobRaw j1, const GroupedJobRaw j2,
                                   int k, int t, int padded_k, cudaStream_t stream) {
    using Schedule = GemmCfg<64, 128, 64, 64, 16, 2, 1, false, true, true>;
    auto conv = [](const GroupedJobRaw& r) {
        return RowSplitGroupedMmaJob{reinterpret_cast<const std::uint8_t*>(r.codes),
                                     reinterpret_cast<const std::uint8_t*>(r.high),
                                     reinterpret_cast<const std::uint8_t*>(r.scales),
                                     reinterpret_cast<__nv_bfloat16*>(r.out), r.rows, r.out_ld,
                                     r.out_row_offset, r.q5 != 0};
    };
    const RowSplitGroupedMmaJob qk = conv(j0), value = conv(j1), gate = conv(j2), empty{};
    const int tiles = (j0.rows + Schedule::BM - 1) / Schedule::BM +
                      (j1.rows + Schedule::BM - 1) / Schedule::BM +
                      (j2.rows + Schedule::BM - 1) / Schedule::BM;
    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>((t + Schedule::BN - 1) / Schedule::BN));
    rowsplit_grouped_mma_kernel<Schedule, true, RowSplitGroupedMmaCodec::Mixed, 4>
        <<<grid, Schedule::THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), qk, value, gate, empty, k, t, padded_k);
}

extern "C" void launch_q3_arm(const unsigned short* x, const unsigned char* codes,
                              const unsigned short* scales, unsigned short* out, int rows, int k,
                              int cols, int padded_k, cudaStream_t stream) {
    using Schedule = Q3MmaR64C16S2W4;
    const dim3 grid(static_cast<unsigned>((rows + Schedule::kBlockRows - 1) / Schedule::kBlockRows),
                    static_cast<unsigned>((cols + Schedule::kBlockCols - 1) / Schedule::kBlockCols));
    q3_rowsplit_gemm_mma_kernel<Schedule, true, Q3MmaEpilogue::Store>
        <<<grid, Schedule::kThreads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes,
                                                  reinterpret_cast<const std::uint16_t*>(scales),
                                                  nullptr, reinterpret_cast<__nv_bfloat16*>(out),
                                                  rows, k, cols, padded_k);
}

}
