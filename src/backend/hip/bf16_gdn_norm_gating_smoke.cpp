#include "core/tensor.h"
#include "core/device.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"

#include <hip/hip_runtime.h>

#include <algorithm>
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
    float lane[32] = {};

    for (int l=0;l<32;++l) {
        float acc=0.0f;

        for (int p=l;p<K/2;p+=32) {
            int k0=p*2;
            int k1=k0+1;

            acc=std::fma(
                bf16_to_f32(w[k0]),
                bf16_to_f32(x[k0]),
                acc);

            acc=std::fma(
                bf16_to_f32(w[k1]),
                bf16_to_f32(x[k1]),
                acc);
        }

        lane[l]=acc;
    }

    for (int d=16;d>0;d>>=1)
        for (int l=0;l<d;++l)
            lane[l]+=lane[l+d];

    return lane[0];
}

int main() {
    constexpr int K=5120;
    constexpr int H=48;
    constexpr float eps=1.0e-6f;

    std::vector<uint16_t> x(K);
    std::vector<uint16_t> nw(K);
    std::vector<uint16_t> aw(size_t(H)*K);
    std::vector<uint16_t> bw(size_t(H)*K);

    std::vector<float> A_log(H);
    std::vector<float> dt_bias(H);

    for (int i=0;i<K;++i) {
        x[i]=f32_to_bf16(
            float((i*7+3)%41-20)*0.021f);

        nw[i]=f32_to_bf16(
            float((i*5+11)%19-9)*0.015f);
    }

    for (int h=0;h<H;++h) {
        A_log[h]=-1.8f+0.013f*float(h);
        dt_bias[h]=-0.7f+0.027f*float(h);

        for (int k=0;k<K;++k) {
            aw[size_t(h)*K+k]=f32_to_bf16(
                float((h*11+k*5+7)%31-15)*0.005f);

            bw[size_t(h)*K+k]=f32_to_bf16(
                float((h*13+k*3+2)%29-14)*0.006f);
        }
    }

    float ss=0.0f;

    for (int i=0;i<K;++i) {
        float f=bf16_to_f32(x[i]);
        ss += f*f;
    }

    const float inv=
        1.0f/std::sqrt(ss/float(K)+eps);

    std::vector<uint16_t> ref_h(K);

    for (int i=0;i<K;++i) {
        float xf=bf16_to_f32(x[i]);
        float wf=bf16_to_f32(nw[i]);

        ref_h[i]=f32_to_bf16(
            xf*inv*(1.0f+wf));
    }

    std::vector<float> ref_g(H);
    std::vector<float> ref_beta(H);

    for (int h=0;h<H;++h) {
        float a=dot_wave32(
            &aw[size_t(h)*K],
            ref_h.data());

        float b=dot_wave32(
            &bw[size_t(h)*K],
            ref_h.data());

        ref_g[h]=
            -std::exp(A_log[h]) *
            softplus(a+dt_bias[h]);

        ref_beta[h]=sigmoid(b);
    }

    uint16_t *dx=nullptr,*dnw=nullptr,*dh=nullptr;
    uint16_t *daw=nullptr,*dbw=nullptr;
    float *dA=nullptr,*ddt=nullptr,*dg=nullptr,*dbeta=nullptr;
    void* dws=nullptr;

    hipMalloc(&dx,K*2);
    hipMalloc(&dnw,K*2);
    hipMalloc(&dh,K*2);
    hipMalloc(&daw,aw.size()*2);
    hipMalloc(&dbw,bw.size()*2);
    hipMalloc(&dA,H*4);
    hipMalloc(&ddt,H*4);
    hipMalloc(&dg,H*4);
    hipMalloc(&dbeta,H*4);
    hipMalloc(&dws,1);

    hipMemcpy(dx,x.data(),K*2,hipMemcpyHostToDevice);
    hipMemcpy(dnw,nw.data(),K*2,hipMemcpyHostToDevice);
    hipMemcpy(daw,aw.data(),aw.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dbw,bw.data(),bw.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dA,A_log.data(),H*4,hipMemcpyHostToDevice);
    hipMemcpy(ddt,dt_bias.data(),H*4,hipMemcpyHostToDevice);

    Tensor xt(dx,DType::BF16,{K,1});
    Tensor nwt(dnw,DType::BF16,{K});
    Tensor ht(dh,DType::BF16,{K,1});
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

    starlight::ops::detail::bf16_gdn_norm_gating_dispatch(
        xt,nwt,eps,ht,
        wa,wb,
        At,dt,
        ws,
        gt,bt,
        nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got_h(K);
    std::vector<float> got_g(H);
    std::vector<float> got_beta(H);

    hipMemcpy(got_h.data(),dh,K*2,hipMemcpyDeviceToHost);
    hipMemcpy(got_g.data(),dg,H*4,hipMemcpyDeviceToHost);
    hipMemcpy(got_beta.data(),dbeta,H*4,hipMemcpyDeviceToHost);

    size_t h_bad=0;
    size_t gb_bad=0;

    float max_g_abs=0.0f;
    float max_beta_abs=0.0f;

    for (int i=0;i<K;++i) {
        if (got_h[i]!=ref_h[i]) {
            if (h_bad<6)
                std::cerr
                    << "h mismatch i=" << i
                    << " got=0x" << std::hex << got_h[i]
                    << " ref=0x" << ref_h[i]
                    << std::dec << "\n";
            ++h_bad;
        }
    }

    for (int h=0;h<H;++h) {
        float ge=std::abs(got_g[h]-ref_g[h]);
        float be=std::abs(got_beta[h]-ref_beta[h]);

        max_g_abs=std::max(max_g_abs,ge);
        max_beta_abs=std::max(max_beta_abs,be);

        float gtol=
            2.0e-6f+
            2.0e-5f*std::abs(ref_g[h]);

        float btol=
            2.0e-6f+
            2.0e-5f*std::abs(ref_beta[h]);

        if (ge>gtol || be>btol) {
            if (gb_bad<6)
                std::cerr
                    << "control mismatch h=" << h
                    << " g_abs=" << ge
                    << " beta_abs=" << be
                    << "\n";
            ++gb_bad;
        }
    }

    std::cout
        << ((h_bad==0 && gb_bad==0) ? "PASS" : "FAIL")
        << " BF16 GDN norm+gating T=1"
        << " h_bad=" << h_bad
        << " control_bad=" << gb_bad
        << " max_g_abs=" << max_g_abs
        << " max_beta_abs=" << max_beta_abs
        << "\n";

    return (h_bad||gb_bad) ? 1 : 0;
}
