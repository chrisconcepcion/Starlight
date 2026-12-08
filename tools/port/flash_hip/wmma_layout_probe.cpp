#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef int int2v __attribute__((ext_vector_type(2)));
typedef int int8v __attribute__((ext_vector_type(8)));
typedef short short8 __attribute__((ext_vector_type(8)));

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)

__global__ void f16_kernel(const _Float16* A, const _Float16* B, float* D) {
    const int L = threadIdx.x;
    half8 a, b;
    for (int i = 0; i < 8; ++i) {
        a[i] = A[(L % 16) * 16 + 8 * (L / 16) + i];
        b[i] = B[(8 * (L / 16) + i) * 16 + (L % 16)];
    }
    float8 c = {0, 0, 0, 0, 0, 0, 0, 0};
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    for (int i = 0; i < 8; ++i) D[(8 * (L / 16) + i) * 16 + (L % 16)] = c[i];
}

__global__ void i8_kernel(const signed char* A, const signed char* B, int* D) {
    const int L = threadIdx.x;
    int2v a, b;
    unsigned char ab[8], bb[8];
    for (int i = 0; i < 8; ++i) {
        ab[i] = (unsigned char)A[(L % 16) * 16 + 8 * (L / 16) + i];
        bb[i] = (unsigned char)B[(8 * (L / 16) + i) * 16 + (L % 16)];
    }
    a[0] = *(int*)&ab[0]; a[1] = *(int*)&ab[4];
    b[0] = *(int*)&bb[0]; b[1] = *(int*)&bb[4];
    int8v c = {0, 0, 0, 0, 0, 0, 0, 0};
    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    for (int i = 0; i < 8; ++i) D[(8 * (L / 16) + i) * 16 + (L % 16)] = c[i];
}

int main() {
    std::vector<_Float16> A(256), B(256);
    std::vector<float> Dref(256), Dh(256);
    std::srand(1);
    for (int i = 0; i < 256; ++i) { A[i] = (_Float16)((std::rand() % 17 - 8) * 0.25f); B[i] = (_Float16)((std::rand() % 17 - 8) * 0.5f); }
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) { float s = 0; for (int k = 0; k < 16; ++k) s += (float)A[m * 16 + k] * (float)B[k * 16 + n]; Dref[m * 16 + n] = s; }
    _Float16 *dA, *dB; float* dD;
    CK(hipMalloc(&dA, 512)); CK(hipMalloc(&dB, 512)); CK(hipMalloc(&dD, 1024));
    CK(hipMemcpy(dA, A.data(), 512, hipMemcpyHostToDevice)); CK(hipMemcpy(dB, B.data(), 512, hipMemcpyHostToDevice));
    f16_kernel<<<1, 32>>>(dA, dB, dD);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(Dh.data(), dD, 1024, hipMemcpyDeviceToHost));
    double e = 0;
    for (int i = 0; i < 256; ++i) e = std::fmax(e, std::fabs(Dh[i] - Dref[i]));
    std::printf("f16 wmma, guessed layout: max abs err %.3g (%s)\n", e, e < 1e-3 ? "LAYOUT OK" : "LAYOUT WRONG");

    std::vector<signed char> Ai(256), Bi(256);
    std::vector<int> Dri(256), Dhi(256);
    for (int i = 0; i < 256; ++i) { Ai[i] = (signed char)(std::rand() % 255 - 127); Bi[i] = (signed char)(std::rand() % 255 - 127); }
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) { int s = 0; for (int k = 0; k < 16; ++k) s += (int)Ai[m * 16 + k] * (int)Bi[k * 16 + n]; Dri[m * 16 + n] = s; }
    signed char *dAi, *dBi; int* dDi;
    CK(hipMalloc(&dAi, 256)); CK(hipMalloc(&dBi, 256)); CK(hipMalloc(&dDi, 1024));
    CK(hipMemcpy(dAi, Ai.data(), 256, hipMemcpyHostToDevice)); CK(hipMemcpy(dBi, Bi.data(), 256, hipMemcpyHostToDevice));
    i8_kernel<<<1, 32>>>(dAi, dBi, dDi);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(Dhi.data(), dDi, 1024, hipMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < 256; ++i) bad += Dhi[i] != Dri[i];
    std::printf("i8 wmma, guessed layout: %d / 256 elements differ (%s)\n", bad, bad == 0 ? "LAYOUT OK" : "LAYOUT WRONG");
    return (e < 1e-3 && bad == 0) ? 0 : 1;
}
