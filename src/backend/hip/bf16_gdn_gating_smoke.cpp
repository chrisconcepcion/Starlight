#include "core/tensor.h"
#include "core/device.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((u >> 16) | 0x40U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

static float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static float dot_wave32(
    const uint16_t* w,
    const uint16_t* x)
{
    constexpr int K = 5120;
    constexpr int WAVE = 32;
    constexpr int PAIRS = K / 2;

    float lane[WAVE] = {};

    for (int l = 0; l < WAVE; ++l) {
        float acc = 0.0f;

        for (int p = l; p < PAIRS; p += WAVE) {
            const int k0 = p * 2;
            const int k1 = k0 + 1;

            acc = std::fma(
                bf16_to_f32(w[k0]),
                bf16_to_f32(x[k0]),
                acc);

            acc = std::fma(
                bf16_to_f32(w[k1]),
                bf16_to_f32(x[k1]),
                acc);
        }

        lane[l] = acc;
    }

    for (int d = 16; d > 0; d >>= 1)
        for (int l = 0; l < d; ++l)
            lane[l] += lane[l+d];

    return lane[0];
}

int main() {
    constexpr int H = 48;
    constexpr int K = 5120;
    constexpr int MAX_T = 512;

    std::vector<uint16_t> x(size_t(K) * MAX_T);
    std::vector<uint16_t> aw(size_t(H)*K);
    std::vector<uint16_t> bw(size_t(H)*K);

    std::vector<float> A_log(H);
    std::vector<float> dt_bias(H);

    for (int token=0;token<MAX_T;++token)
        for (int k=0;k<K;++k)
            x[size_t(token)*K+k] = f32_to_bf16(
                float((k*7+token*11+3)%37-18) * 0.013f);

    for (int h=0;h<H;++h) {
        A_log[h] =
            -2.0f + 0.017f * float(h);

        dt_bias[h] =
            -0.8f + 0.031f * float(h);

        for (int k=0;k<K;++k) {
            aw[size_t(h)*K+k] =
                f32_to_bf16(
                    float((h*11+k*5+7)%31-15) *
                    0.006f);

            bw[size_t(h)*K+k] =
                f32_to_bf16(
                    float((h*13+k*3+2)%29-14) *
                    0.007f);
        }
    }

    std::vector<float> ref_g(H);
    std::vector<float> ref_beta(H);

    for (int h=0;h<H;++h) {
        const float a =
            dot_wave32(
                &aw[size_t(h)*K],
                x.data());

        const float b =
            dot_wave32(
                &bw[size_t(h)*K],
                x.data());

        ref_g[h] =
            -std::exp(A_log[h]) *
            softplus(a + dt_bias[h]);

        ref_beta[h] =
            sigmoid(b);
    }

    uint16_t *dx=nullptr,*daw=nullptr,*dbw=nullptr;
    float *dA=nullptr,*ddt=nullptr,*dg=nullptr,*dbeta=nullptr;
    void* dws=nullptr;

    hipMalloc(&dx,x.size()*2);
    hipMalloc(&daw,aw.size()*2);
    hipMalloc(&dbw,bw.size()*2);
    hipMalloc(&dA,A_log.size()*4);
    hipMalloc(&ddt,dt_bias.size()*4);
    hipMalloc(&dg,size_t(H)*MAX_T*4);
    hipMalloc(&dbeta,size_t(H)*MAX_T*4);
    hipMalloc(&dws,1);

    hipMemcpy(dx,x.data(),x.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(daw,aw.data(),aw.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dbw,bw.data(),bw.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dA,A_log.data(),A_log.size()*4,hipMemcpyHostToDevice);
    hipMemcpy(ddt,dt_bias.data(),dt_bias.size()*4,hipMemcpyHostToDevice);

    Tensor xt(dx,DType::BF16,{K,1});
    Tensor At(dA,DType::FP32,{H});
    Tensor dt(ddt,DType::FP32,{H});
    Tensor gt(dg,DType::FP32,{H,1});
    Tensor bt(dbeta,DType::FP32,{H,1});

    Weight wa{};
    wa.qtype=QType::BF16_CTRL;
    wa.layout=QuantLayout::Contiguous;
    wa.ndim=2;
    wa.n=H;
    wa.k=K;
    wa.shape[0]=H;
    wa.shape[1]=K;
    wa.padded_shape[0]=H;
    wa.padded_shape[1]=K;
    wa.payload=daw;
    wa.qdata=daw;
    wa.payload_bytes=aw.size()*2;

    Weight wb=wa;
    wb.payload=dbw;
    wb.qdata=dbw;
    wb.payload_bytes=bw.size()*2;

    WorkspaceArena ws{DeviceSpan{dws,1}};

    starlight::ops::detail::bf16_gdn_gating_dispatch(
        xt,wa,wb,At,dt,ws,gt,bt,nullptr);

    hipDeviceSynchronize();

    std::vector<float> got_g(H);
    std::vector<float> got_beta(H);

    hipMemcpy(got_g.data(),dg,H*4,hipMemcpyDeviceToHost);
    hipMemcpy(got_beta.data(),dbeta,H*4,hipMemcpyDeviceToHost);

    size_t bad=0;
    float max_g_abs=0.0f;
    float max_beta_abs=0.0f;

    for (int h=0;h<H;++h) {
        const float ge=
            std::abs(got_g[h]-ref_g[h]);

        const float be=
            std::abs(got_beta[h]-ref_beta[h]);

        max_g_abs=std::max(max_g_abs,ge);
        max_beta_abs=std::max(max_beta_abs,be);

        const float gtol=
            2.0e-6f + 2.0e-5f*std::abs(ref_g[h]);

        const float btol=
            2.0e-6f + 2.0e-5f*std::abs(ref_beta[h]);

        if (ge>gtol || be>btol) {
            if (bad<8)
                std::cerr
                    << "h=" << h
                    << " g got=" << got_g[h]
                    << " ref=" << ref_g[h]
                    << " abs=" << ge
                    << " beta got=" << got_beta[h]
                    << " ref=" << ref_beta[h]
                    << " abs=" << be
                    << "\n";
            ++bad;
        }
    }

    std::cout
        << (bad ? "FAIL" : "PASS")
        << " BF16 GDN gating T=1"
        << " bad=" << bad
        << " max_g_abs=" << max_g_abs
        << " max_beta_abs=" << max_beta_abs
        << "\n";

    constexpr std::array<int, 10> sample_heads{{0,1,7,8,15,16,31,32,47,23}};
    auto run_native_case = [&](int tokens) {
        hipMemset(dg,0xff,size_t(H)*tokens*4);
        hipMemset(dbeta,0xff,size_t(H)*tokens*4);
        Tensor case_x(dx,DType::BF16,{K,tokens});
        Tensor case_g(dg,DType::FP32,{H,tokens});
        Tensor case_beta(dbeta,DType::FP32,{H,tokens});
        starlight::ops::detail::bf16_gdn_gating_dispatch(
            case_x,wa,wb,At,dt,ws,case_g,case_beta,nullptr);
        hipDeviceSynchronize();

        std::vector<float> case_g_host(size_t(H)*tokens);
        std::vector<float> case_beta_host(size_t(H)*tokens);
        hipMemcpy(case_g_host.data(),dg,case_g_host.size()*4,hipMemcpyDeviceToHost);
        hipMemcpy(case_beta_host.data(),dbeta,case_beta_host.size()*4,hipMemcpyDeviceToHost);
        size_t case_bad=0;
        float case_max_g=0.0f;
        float case_max_beta=0.0f;
        for (int token=0;token<tokens;++token) {
            for (int head:sample_heads) {
                const float a=dot_wave32(&aw[size_t(head)*K],&x[size_t(token)*K]);
                const float b=dot_wave32(&bw[size_t(head)*K],&x[size_t(token)*K]);
                const float ref_g_value=-std::exp(A_log[head])*softplus(a+dt_bias[head]);
                const float ref_beta_value=sigmoid(b);
                const float actual_g=case_g_host[size_t(token)*H+head];
                const float actual_beta=case_beta_host[size_t(token)*H+head];
                const float ge=std::abs(actual_g-ref_g_value);
                const float be=std::abs(actual_beta-ref_beta_value);
                case_max_g=std::max(case_max_g,ge);
                case_max_beta=std::max(case_max_beta,be);
                const float gtol=2.0e-4f+2.0e-3f*std::abs(ref_g_value);
                const float btol=2.0e-4f+2.0e-3f*std::abs(ref_beta_value);
                if (!std::isfinite(actual_g) || !std::isfinite(actual_beta) ||
                    ge>gtol || be>btol) {
                    if (case_bad<8)
                        std::cerr<<"T="<<tokens<<" token="<<token<<" head="<<head
                                 <<" g="<<actual_g<<" ref_g="<<ref_g_value
                                 <<" beta="<<actual_beta<<" ref_beta="<<ref_beta_value<<"\n";
                    ++case_bad;
                }
            }
        }
        std::cout<<(case_bad?"FAIL":"PASS")<<" BF16 GDN gating T="<<tokens
                 <<" samples="<<sample_heads.size()*tokens<<" bad="<<case_bad
                 <<" max_g_abs="<<case_max_g
                 <<" max_beta_abs="<<case_max_beta<<"\n";
        bad += case_bad;
    };

    run_native_case(4);
    run_native_case(25);
    run_native_case(32);
    run_native_case(128);
    run_native_case(512);

    hipFree(dx);
    hipFree(daw);
    hipFree(dbw);
    hipFree(dA);
    hipFree(ddt);
    hipFree(dg);
    hipFree(dbeta);
    hipFree(dws);

    return bad ? 1 : 0;
}
