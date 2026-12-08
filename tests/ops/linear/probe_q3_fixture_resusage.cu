#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_pair_ksplit.cuh"

#include <cstdio>

namespace detail = starlight::ops::detail;
using namespace starlight::ops;

template <class S>
using MmaStoreF = void (*)(const __nv_bfloat16*, const std::uint8_t*, const std::uint16_t*,
                           const __nv_bfloat16*, __nv_bfloat16*, std::int32_t, std::int32_t,
                           std::int32_t, std::int32_t);

int main() {
    #pragma clang diagnostic push
    #pragma clang diagnostic ignored "-Wunused-variable"
    MmaStoreF<detail::Q3MmaR64C16S2W4>  c16ca_f  = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C16S2W4,  true,  detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C16S2W4>  c16ca_t  = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C16S2W4,  false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C16S2W4CG> c16cg_f = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C16S2W4CG, true,  detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C16S2W4CG> c16cg_t = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C16S2W4CG, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4>  c32ca_f  = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S2W4,  true,  detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4>  c32ca_t  = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S2W4,  false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4CG> c32cg_f = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S2W4CG, true,  detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4CG> c32cg_t = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S2W4CG, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C64S2W4>  c64      = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C64S2W4,  false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C128S2W4> c128     = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C128S2W4, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaC128VerifyW64N16> c128v = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaC128VerifyW64N16, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C8S2W4>   c8       = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C8S2W4,   false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C16S2W4CAPRMT> c16cap = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C16S2W4CAPRMT, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C16S2W4CGPRMT> c16cgp = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C16S2W4CGPRMT, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4CAPRMT> c32cap = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S2W4CAPRMT, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4CGPRMT> c32cgp = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S2W4CGPRMT, false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4CGV2> c32v2   = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S2W4CGV2,  false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4CGPRMT> c32s3  = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S3W4CG,  false, detail::Q3MmaEpilogue::Store>;
    MmaStoreF<detail::Q3MmaR64C32S2W4CGPRMT> c32s4  = &detail::q3_rowsplit_gemm_mma_kernel<detail::Q3MmaR64C32S4W4CG,  false, detail::Q3MmaEpilogue::Store>;
    void (*ks_ca)(const __nv_bfloat16*, const std::uint8_t*, const std::uint16_t*,
                  __nv_bfloat16*, std::int32_t, std::int32_t, std::int32_t, std::int32_t) =
        &detail::q3_rowsplit_gemm_pair_ksplit_kernel<detail::Q3PairKSplitSchedule>;
    void (*ks_cg)(const __nv_bfloat16*, const std::uint8_t*, const std::uint16_t*,
                  __nv_bfloat16*, std::int32_t, std::int32_t, std::int32_t, std::int32_t) =
        &detail::q3_rowsplit_gemm_pair_ksplit_kernel<detail::Q3PairKSplitScheduleCG>;
    void (*ks_cap)(const __nv_bfloat16*, const std::uint8_t*, const std::uint16_t*,
                   __nv_bfloat16*, std::int32_t, std::int32_t, std::int32_t, std::int32_t) =
        &detail::q3_rowsplit_gemm_pair_ksplit_kernel<detail::Q3PairKSplitScheduleCAPRMT>;
    void (*ks_cgp)(const __nv_bfloat16*, const std::uint8_t*, const std::uint16_t*,
                   __nv_bfloat16*, std::int32_t, std::int32_t, std::int32_t, std::int32_t) =
        &detail::q3_rowsplit_gemm_pair_ksplit_kernel<detail::Q3PairKSplitScheduleCGPRMT>;
    #pragma clang diagnostic pop

    std::printf("C16ca=%d C16CG=%d C32ca=%d C32CG=%d C64=%d C128=%d C128v=%d C8=%d "
                "C16CAPRMT=%d C16CGPRMT=%d C32CAPRMT=%d C32CGPRMT=%d V2=%d S3=%d S4=%d "
                "KSca=%d KScg=%d\n",
                detail::Q3MmaR64C16S2W4::kSharedBytes, detail::Q3MmaR64C16S2W4CG::kSharedBytes,
                detail::Q3MmaR64C32S2W4::kSharedBytes, detail::Q3MmaR64C32S2W4CG::kSharedBytes,
                detail::Q3MmaR64C64S2W4::kSharedBytes, detail::Q3MmaR64C128S2W4::kSharedBytes,
                detail::Q3MmaC128VerifyW64N16::kSharedBytes, detail::Q3MmaR64C8S2W4::kSharedBytes,
                detail::Q3MmaR64C16S2W4CAPRMT::kSharedBytes,
                detail::Q3MmaR64C16S2W4CGPRMT::kSharedBytes,
                detail::Q3MmaR64C32S2W4CAPRMT::kSharedBytes,
                detail::Q3MmaR64C32S2W4CGPRMT::kSharedBytes,
                detail::Q3MmaR64C32S2W4CGV2::kSharedBytes,
                detail::Q3MmaR64C32S3W4CG::kSharedBytes, detail::Q3MmaR64C32S4W4CG::kSharedBytes,
                detail::Q3PairKSplitSchedule::kSharedBytes,
                detail::Q3PairKSplitScheduleCG::kSharedBytes);
    if (c16ca_f == nullptr) { std::printf("impossible\n"); }
    return 0;
}
