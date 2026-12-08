#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "core/multi_gpu/status_transport.h"

__global__ void transport_kernel(unsigned* d_atomic, unsigned* d_both, unsigned* d_alias,
                                 unsigned* d_vonly, unsigned* d_fix) {
    atomicOr(d_atomic, 1u);
    *((volatile unsigned*)d_both) |= 2u;
    atomicOr(d_both, 1u);
    *((volatile unsigned*)d_alias) = 4u;
    *((volatile unsigned*)d_vonly) = 8u;
    starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(d_fix), 16u);
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    std::printf("HIP-ERROR %s @%d: %s\n", #x, __LINE__, hipGetErrorString(e)); exit(3); } } while (0)

int main(int argc, char** argv) {
    const char* ack = getenv("STAMP_ACK");
    if (!ack || !*ack) { std::printf("REFUSE: STAMP_ACK required (law #5). No device touched.\n"); return 77; }
    std::printf("GRANT-ACK %s — G-AMD-30a status-word transport cell\n", ack);
    if (argc > 1) { int dev = atoi(argv[1]); CK(hipSetDevice(dev)); std::printf("device=%d\n", dev); }

    unsigned *h_atomic, *h_both, *h_alias, *h_vonly, *h_fix;
    CK(hipHostMalloc(&h_atomic, sizeof(unsigned), hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&h_both,   sizeof(unsigned), hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&h_alias,  sizeof(unsigned), hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&h_vonly,  sizeof(unsigned), hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&h_fix,    sizeof(unsigned), hipHostMallocMapped | hipHostMallocPortable));
    *h_atomic = *h_both = *h_alias = *h_vonly = *h_fix = 0u;

    unsigned *d_atomic, *d_both, *d_alias, *d_vonly, *d_fix;
    CK(hipHostGetDevicePointer((void**)&d_atomic, h_atomic, 0));
    CK(hipHostGetDevicePointer((void**)&d_both,   h_both,   0));
    CK(hipHostGetDevicePointer((void**)&d_alias,  h_alias,  0));
    CK(hipHostGetDevicePointer((void**)&d_vonly,  h_vonly,  0));
    CK(hipHostGetDevicePointer((void**)&d_fix,    h_fix,    0));
    std::printf("alias-identity: d_atomic==h_atomic ? %s ; d_alias==h_alias ? %s\n",
                (void*)d_atomic == (void*)h_atomic ? "YES" : "NO",
                (void*)d_alias  == (void*)h_alias  ? "YES" : "NO");

    transport_kernel<<<1, 1>>>(d_atomic, d_both, d_alias, d_vonly, d_fix);
    CK(hipPeekAtLastError());
    CK(hipDeviceSynchronize());

    std::printf("RESULT: W_ATOMIC=%u (want 1)  W_BOTH=%u (want 3)  W_ALIAS=%u (want 4)  W_VONLY=%u (want 8)  W_FIX=%u (want 16)\n",
                *h_atomic, *h_both, *h_alias, *h_vonly, *h_fix);
    const bool atomic_ok = *h_atomic == 1u;
    const bool both_ok   = *h_both == 3u;
    const bool alias_ok  = *h_alias == 4u;
    const bool vonly_ok  = *h_vonly == 8u;
    const bool fix_ok    = *h_fix == 16u;
    const char* verdict =
        (fix_ok && atomic_ok && both_ok && alias_ok && vonly_ok) ? "ALL-LAND incl W_FIX: M1 DEAD — guards weak-not-dead; silence-arms certified"
        : (fix_ok && vonly_ok && alias_ok && !atomic_ok && !both_ok) ? "ATOMIC-TRANSPORT-FAIL + FIX-SHAPE CROSSES (W_FIX=16): volatile RMW is the repair, GREEN leg earned"
        : (vonly_ok && !alias_ok) ? "MAPPED-VOLATILE-DEAD: nothing crosses via alias — M1 strongest form; printf channel load-bearing"
        : "MIXED: bank this row verbatim, adjudicate at the chair — no fitting";
    std::printf("VERDICT: %s\n", verdict);
    for (int r = 0; r < 5; ++r) {
        *h_atomic = *h_both = *h_alias = *h_vonly = 0u;
        *h_fix = 0u;
        transport_kernel<<<1, 1>>>(d_atomic, d_both, d_alias, d_vonly, d_fix);
        CK(hipDeviceSynchronize());
        std::printf("rep%d: %u/%u/%u/%u/%u\n", r, *h_atomic, *h_both, *h_alias, *h_vonly, *h_fix);
    }
    hipHostFree(h_atomic); hipHostFree(h_both); hipHostFree(h_alias); hipHostFree(h_vonly); hipHostFree(h_fix);
    return 0;
}
