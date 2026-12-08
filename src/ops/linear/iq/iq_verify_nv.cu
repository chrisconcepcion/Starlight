#include "ops/common/iq_verify_scope.h"
#include "ops/linear/iq/iq_format.h"
#include "ops/linear/iq/iq_gemv.cuh"
#include "ops/linear/iq/iq_mma.cuh"
#include "ops/linear/iq/iq_wide.cuh"

namespace starlight::ops::detail::iq {

template <int FMT, int NT, int NS, class Epilogue>
inline void launch_verify_canonical_nt(const std::uint8_t* w, const std::uint8_t* act,
                                      int n, int k, int t_valid, const Epilogue& ep,
                                      cudaStream_t stream) {
    const int ntiles = n >> 4;
    const MmaShape sh = mma_shape(FMT, NS, ntiles, 1);
    const std::size_t smem = mma_smem_bytes<FMT>(NS, sh.warps, NT);
    mma_configure<FMT, NT, NS, Epilogue>();
    const int tiles_per_block = sh.warps / sh.ks;
    const int grid = (ntiles + tiles_per_block - 1) / tiles_per_block;
    if (iq_pdl_enabled()) {
        (void)pdl::launch_dependent(
            pdl::LaunchConfig{dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(32 * sh.warps)), smem, stream},
            iq_mma_kernel<FMT, NT, NS, Epilogue>, w, act, n, k, t_valid, sh.ks, ep);
    } else {
        iq_mma_kernel<FMT, NT, NS, Epilogue><<<grid, 32 * sh.warps, smem, stream>>>(w, act, n, k, t_valid, sh.ks, ep);
    }
}

template <int FMT, int NS, class Epilogue>
inline void launch_verify_canonical_fmt(int tokpad, const std::uint8_t* w, const std::uint8_t* act,
                                       int n, int k, int t_valid, const Epilogue& ep,
                                       cudaStream_t stream) {
    if (tokpad == 32) {
        launch_verify_canonical_nt<FMT, 4, NS>(w, act, n, k, t_valid, ep, stream);
    } else {
        launch_verify_canonical_nt<FMT, 8, NS>(w, act, n, k, t_valid, ep, stream);
    }
}

template <int NS, class Epilogue>
inline void launch_verify_aware_mma(int fmt, int tokpad, const std::uint8_t* w, const std::uint8_t* act,
                                  int n, int k, int t_valid, const Epilogue& ep,
                                  cudaStream_t stream) {
    if (!::starlight::ops::iq_verify_canonical_k() || tokpad <= 16) {
        launch_mma<NS>(fmt, tokpad, w, act, n, k, t_valid, ep, stream);
        return;
    }
    if (fmt == kFmtIq4Xs) {
        launch_verify_canonical_fmt<kFmtIq4Xs, NS>(tokpad, w, act, n, k, t_valid, ep, stream);
    } else if (fmt == kFmtIq3S) {
        launch_verify_canonical_fmt<kFmtIq3S, NS>(tokpad, w, act, n, k, t_valid, ep, stream);
    } else {
        launch_verify_canonical_fmt<kFmtIq3Xxs, NS>(tokpad, w, act, n, k, t_valid, ep, stream);
    }
}

}

#define launch_mma launch_verify_aware_mma
#include "ops/linear/iq/iq_linear.cu"
#undef launch_mma
