#include "starlight/ops/causal_conv1d_silu.h"
#include <cuda_bf16.h>
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace starlight;

#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e = (x);                                                                   \
        if (e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA err %s @%d\n", cudaGetErrorString(e), __LINE__);        \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static int failures = 0;

static void run_case(std::int32_t C, std::int32_t Cq, std::int32_t Ck, std::int32_t T) {
    const std::int32_t Cv = C - Cq - Ck;
    std::vector<__nv_bfloat16> hx((std::size_t)C * T);
    std::vector<__nv_bfloat16> hw((std::size_t)C * 4);
    std::vector<__nv_bfloat16> hs((std::size_t)C * 3);
    srand(1234 + C * 31 + T);
    for (auto& v : hx) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f) * 4.0f);
    for (auto& v : hw) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f));
    for (auto& v : hs) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f) * 2.0f);

    auto alloc = [](std::size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        return p;
    };
    void* dx = alloc(hx.size() * 2);
    void* dw = alloc(hw.size() * 2);
    void* ds = alloc(hs.size() * 2);
    void* ds2 = alloc(hs.size() * 2);
    void* dout = alloc((std::size_t)C * T * 2);
    std::size_t dq = (std::size_t)Cq * T * 2, dk = (std::size_t)Ck * T * 2, dv = (std::size_t)Cv * T * 2;
    void* aq = alloc(dq); void* ak = alloc(dk); void* av = alloc(dv);
    void* bq = alloc(dq); void* bk = alloc(dk); void* bv = alloc(dv);
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds2, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));

    Tensor x(dx, DType::BF16, {C, T});
    Tensor w(dw, DType::BF16, {C, 4});
    Tensor st_in(ds, DType::BF16, {C, 3});
    Tensor st_out(ds2, DType::BF16, {C, 3});
    Tensor out(dout, DType::BF16, {C, T});

    ops::causal_conv1d_silu(x, w, st_in, st_out, out, 0);
    CK(cudaMemcpy2DAsync(aq, dq / T, dout, C * 2, Cq * 2, T, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2DAsync(ak, dk / T, (char*)dout + Cq * 2, C * 2, Ck * 2, T, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2DAsync(av, dv / T, (char*)dout + (Cq + Ck) * 2, C * 2, Cv * 2, T,
                         cudaMemcpyDeviceToDevice));

    Tensor oq(aq, DType::BF16, {Cq, T});
    Tensor oq2(bq, DType::BF16, {Cq, T});
    Tensor ok2(bk, DType::BF16, {Ck, T});
    Tensor ov2(bv, DType::BF16, {Cv, T});
    Tensor st_in2(ds, DType::BF16, {C, 3});
    Tensor st_out3(ds2, DType::BF16, {C, 3});
    ops::causal_conv1d_silu_split3(x, w, st_in2, st_out3, oq2, ok2, ov2, 0);
    CK(cudaDeviceSynchronize());

    auto cmp = [&](void* a, void* b, std::size_t bytes, const char* what) {
        std::vector<unsigned char> ha(bytes), hb(bytes);
        CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
            std::printf("FAIL C=%d T=%d %s\n", C, T, what);
            ++failures;
        }
    };
    cmp(aq, bq, dq, "q");
    cmp(ak, bk, dk, "k");
    cmp(av, bv, dv, "v");
    std::vector<unsigned char> h1(hs.size() * 2), h2(hs.size() * 2);
    CK(cudaMemcpy(h1.data(), ds, hs.size() * 2, cudaMemcpyDeviceToHost));
    (void)h1; (void)h2;
    std::printf("case C=%d T=%d done\n", C, T);
    cudaFree(dx); cudaFree(dw); cudaFree(ds); cudaFree(ds2); cudaFree(dout);
    cudaFree(aq); cudaFree(ak); cudaFree(av); cudaFree(bq); cudaFree(bk); cudaFree(bv);
}


static void run_snapshot_case(std::int32_t C, std::int32_t Cq, std::int32_t Ck, std::int32_t W,
                              std::int32_t B, bool masked) {
    const std::int32_t Cv = C - Cq - Ck;
    const std::int32_t T = W * B;
    const std::int32_t S = B * (W + 1) + 1;
    srand(997 + C * 7 + W * 13 + B * 29 + (masked ? 5 : 0));
    std::vector<__nv_bfloat16> hx((std::size_t)C * T), hw((std::size_t)C * 4),
        hs((std::size_t)C * 3 * S);
    for (auto& v : hx) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f) * 4.0f);
    for (auto& v : hw) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f));
    for (auto& v : hs) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f) * 2.0f);
    std::vector<int> init(B), base(B), valid(B);
    for (int b = 0; b < B; ++b) {
        init[b] = b * (W + 1);
        base[b] = b * (W + 1);
        valid[b] = masked ? 1 + rand() % W : W;
    }
    auto alloc = [](std::size_t bytes) { void* p = nullptr; CK(cudaMalloc(&p, bytes)); return p; };
    void *dx = alloc(hx.size() * 2), *dw = alloc(hw.size() * 2);
    void *ds_a = alloc(hs.size() * 2), *ds_b = alloc(hs.size() * 2);
    void *di = alloc(B * 4), *db = alloc(B * 4), *dv = alloc(B * 4);
    void* dout = alloc((std::size_t)C * T * 2);
    std::size_t dq = (std::size_t)Cq * T * 2, dk = (std::size_t)Ck * T * 2, dvb = (std::size_t)Cv * T * 2;
    void *aq = alloc(dq), *ak = alloc(dk), *av = alloc(dvb);
    void *bq = alloc(dq), *bk = alloc(dk), *bv = alloc(dvb);
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds_a, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds_b, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(di, init.data(), B * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, base.data(), B * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, valid.data(), B * 4, cudaMemcpyHostToDevice));

    Tensor x(dx, DType::BF16, {C, W, B});
    Tensor w(dw, DType::BF16, {C, 4});
    Tensor st_a(ds_a, DType::BF16, {C, 3, S});
    Tensor st_b(ds_b, DType::BF16, {C, 3, S});
    Tensor tin(di, DType::I32, {B}), tbase(db, DType::I32, {B});
    Tensor vld = masked ? Tensor(dv, DType::I32, {B}) : Tensor(nullptr, DType::I32, {B});
    Tensor out(dout, DType::BF16, {C, W, B});

    ops::causal_conv1d_silu_snapshot(x, w, st_a, vld, tin, tbase, out, 0);
    CK(cudaMemcpy2DAsync(aq, dq / T, dout, C * 2, Cq * 2, T, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2DAsync(ak, dk / T, (char*)dout + Cq * 2, C * 2, Ck * 2, T, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2DAsync(av, dvb / T, (char*)dout + (Cq + Ck) * 2, C * 2, Cv * 2, T,
                         cudaMemcpyDeviceToDevice));

    Tensor oq(bq, DType::BF16, {Cq, T});
    Tensor ok(bk, DType::BF16, {Ck, T});
    Tensor ov(bv, DType::BF16, {Cv, T});
    ops::causal_conv1d_silu_snapshot_split3(x, w, st_b, vld, tin, tbase, oq, ok, ov, 0);
    CK(cudaDeviceSynchronize());

    auto cmp = [&](void* a, void* b, std::size_t bytes, const char* what) {
        std::vector<unsigned char> ha(bytes), hb(bytes);
        CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
            std::printf("FAIL snapshot C=%d W=%d B=%d masked=%d %s\n", C, W, B, (int)masked, what);
            ++failures;
        }
    };
    cmp(aq, bq, dq, "q"); cmp(ak, bk, dk, "k"); cmp(av, bv, dvb, "v");
    std::vector<unsigned char> hsa(hs.size() * 2), hsb(hs.size() * 2);
    CK(cudaMemcpy(hsa.data(), ds_a, hs.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hsb.data(), ds_b, hs.size() * 2, cudaMemcpyDeviceToHost));
    if (hsa != hsb) { std::printf("FAIL snapshot C=%d W=%d B=%d masked=%d state\n", C, W, B, (int)masked); ++failures; }
    std::printf("snapshot case C=%d W=%d B=%d masked=%d done\n", C, W, B, (int)masked);
    cudaFree(dx); cudaFree(dw); cudaFree(ds_a); cudaFree(ds_b); cudaFree(di); cudaFree(db);
    cudaFree(dv); cudaFree(dout); cudaFree(aq); cudaFree(ak); cudaFree(av);
    cudaFree(bq); cudaFree(bk); cudaFree(bv);
}

int main() {
    int dev_count = 0;
    CK(cudaGetDeviceCount(&dev_count));
    if (dev_count == 0) { std::printf("SKIP no CUDA device\n"); return 0; }
    run_case(5120, 1024, 1024, 1);
    run_case(5120, 1024, 1024, 4);
    run_case(5120, 1024, 1024, 16);
    run_case(5120, 1024, 1024, 64);
    run_case(5120, 1024, 1024, 300);
    run_case(10240, 2048, 2048, 512);
    run_snapshot_case(5120, 1024, 1024, 4, 1, false);
    run_snapshot_case(5120, 1024, 1024, 4, 2, true);
    run_snapshot_case(5120, 1024, 1024, 8, 4, true);
    run_snapshot_case(5120, 1024, 1024, 1, 2, false);
    run_snapshot_case(5120, 1024, 1024, 1, 8, true);
    run_snapshot_case(5120, 1024, 1024, 17, 1, false);
    if (failures) { std::printf("FAILURES=%d\n", failures); return 1; }
    std::printf("OK conv_split3 equivalence\n");
    return 0;
}
