#include "core/tensor.h"
#include "core/device.h"
#include "starlight/ops/gated_delta_net.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <algorithm>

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

static void normalize128(
    const uint16_t* src,
    float* dst)
{
    float ss = 0.0f;

    for (int i = 0; i < 128; ++i) {
        dst[i] = bf16_to_f32(src[i]);
        ss += dst[i] * dst[i];
    }

    const float inv =
        1.0f / std::sqrt(ss + 1.0e-6f);

    for (int i = 0; i < 128; ++i)
        dst[i] *= inv;
}

static void cpu_step(
    const std::vector<uint16_t>& q,
    const std::vector<uint16_t>& k,
    const std::vector<uint16_t>& v,
    const std::vector<float>& g,
    const std::vector<float>& beta,
    std::vector<float>& state,
    std::vector<uint16_t>& out)
{
    constexpr int D = 128;
    constexpr int HQ = 16;
    constexpr int HV = 48;
    constexpr float scale =
        1.0f / 11.313708498984761f;

    for (int hv = 0; hv < HV; ++hv) {
        const int hq = hv / 3;

        float kn[D];
        float qn[D];

        normalize128(&k[size_t(hq) * D], kn);
        normalize128(&q[size_t(hq) * D], qn);

        const float alpha = std::exp(g[hv]);

        for (int dv = 0; dv < D; ++dv) {
            float* row =
                &state[
                    (size_t(hv) * D + dv) * D];

            float pred = 0.0f;

            for (int c = 0; c < D; ++c)
                pred += row[c] * kn[c];

            const float vv =
                bf16_to_f32(
                    v[size_t(hv) * D + dv]);

            const float delta =
                beta[hv] *
                (vv - alpha * pred);

            float result = 0.0f;

            for (int c = 0; c < D; ++c) {
                const float next =
                    alpha * row[c] +
                    delta * kn[c];

                row[c] = next;
                result += next * qn[c];
            }

            out[size_t(hv) * D + dv] =
                f32_to_bf16(result * scale);
        }
    }
}


static uint32_t bf16_ordered(uint16_t x) {
    return (x & 0x8000u)
        ? uint32_t(0x8000u - (x & 0x7fffu))
        : uint32_t(0x8000u + x);
}

static uint32_t bf16_ulp_distance(uint16_t a, uint16_t b) {
    uint32_t oa = bf16_ordered(a);
    uint32_t ob = bf16_ordered(b);
    return oa > ob ? oa - ob : ob - oa;
}

int main() {
    constexpr int D = 128;
    constexpr int HQ = 16;
    constexpr int HV = 48;
    constexpr size_t STATE_N =
        size_t(D) * D * HV;

    std::vector<uint16_t> q1(size_t(D)*HQ);
    std::vector<uint16_t> k1(size_t(D)*HQ);
    std::vector<uint16_t> v1(size_t(D)*HV);

    std::vector<uint16_t> q2(size_t(D)*HQ);
    std::vector<uint16_t> k2(size_t(D)*HQ);
    std::vector<uint16_t> v2(size_t(D)*HV);

    std::vector<float> g1(HV), b1(HV);
    std::vector<float> g2(HV), b2(HV);

    std::vector<float> state(STATE_N);

    for (size_t i=0;i<q1.size();++i) {
        q1[i]=f32_to_bf16(
            float(int((i*7+3)%31)-15)*0.019f);
        k1[i]=f32_to_bf16(
            float(int((i*11+5)%29)-14)*0.017f);

        q2[i]=f32_to_bf16(
            float(int((i*13+2)%37)-18)*0.015f);
        k2[i]=f32_to_bf16(
            float(int((i*5+9)%33)-16)*0.018f);
    }

    for (size_t i=0;i<v1.size();++i) {
        v1[i]=f32_to_bf16(
            float(int((i*3+7)%27)-13)*0.021f);
        v2[i]=f32_to_bf16(
            float(int((i*17+1)%35)-17)*0.014f);
    }

    for (int h=0;h<HV;++h) {
        g1[h] = -0.02f - 0.001f * float(h % 13);
        b1[h] =  0.15f + 0.01f  * float(h % 9);

        g2[h] = -0.03f - 0.0015f * float(h % 11);
        b2[h] =  0.11f + 0.008f  * float(h % 7);
    }

    for (size_t i=0;i<state.size();++i)
        state[i] =
            float(int((i*19+7)%41)-20) *
            0.0007f;

    std::vector<float> cpu_state = state;
    std::vector<uint16_t> ref1(size_t(D)*HV);
    std::vector<uint16_t> ref2(size_t(D)*HV);

    cpu_step(q1,k1,v1,g1,b1,cpu_state,ref1);

    const std::vector<float> ref_state1 =
        cpu_state;

    cpu_step(q2,k2,v2,g2,b2,cpu_state,ref2);

    const std::vector<float> ref_state2 =
        cpu_state;

    uint16_t *dq=nullptr,*dk=nullptr,*dv=nullptr,*dout=nullptr;
    float *dg=nullptr,*db=nullptr,*ds=nullptr;
    void* dws=nullptr;

    hipMalloc(&dq,q1.size()*2);
    hipMalloc(&dk,k1.size()*2);
    hipMalloc(&dv,v1.size()*2);
    hipMalloc(&dg,g1.size()*4);
    hipMalloc(&db,b1.size()*4);
    hipMalloc(&ds,state.size()*4);
    hipMalloc(&dout,ref1.size()*2);
    hipMalloc(&dws,1);

    hipMemcpy(ds,state.data(),state.size()*4,
              hipMemcpyHostToDevice);

    Tensor q(dq,DType::BF16,{D,HQ,1});
    Tensor k(dk,DType::BF16,{D,HQ,1});
    Tensor v(dv,DType::BF16,{D,HV,1});
    Tensor gt(dg,DType::FP32,{HV,1});
    Tensor bt(db,DType::FP32,{HV,1});
    Tensor st(ds,DType::FP32,{D,D,HV});
    Tensor out(dout,DType::BF16,{D,HV,1});

    WorkspaceArena ws{DeviceSpan{dws,1}};

    constexpr float scale =
        1.0f / 11.313708498984761f;

    auto upload = [&](const auto& qh,
                      const auto& kh,
                      const auto& vh,
                      const auto& gh,
                      const auto& bh) {
        hipMemcpy(dq,qh.data(),qh.size()*2,
                  hipMemcpyHostToDevice);
        hipMemcpy(dk,kh.data(),kh.size()*2,
                  hipMemcpyHostToDevice);
        hipMemcpy(dv,vh.data(),vh.size()*2,
                  hipMemcpyHostToDevice);
        hipMemcpy(dg,gh.data(),gh.size()*4,
                  hipMemcpyHostToDevice);
        hipMemcpy(db,bh.data(),bh.size()*4,
                  hipMemcpyHostToDevice);
    };

    upload(q1,k1,v1,g1,b1);

    starlight::ops::gated_delta_net(
        q,k,v,gt,bt,
        scale,
        true,
        ws,
        st,
        out,
        nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got1(ref1.size());
    std::vector<float> got_state1(state.size());

    hipMemcpy(got1.data(),dout,got1.size()*2,
              hipMemcpyDeviceToHost);
    hipMemcpy(got_state1.data(),ds,got_state1.size()*4,
              hipMemcpyDeviceToHost);

    upload(q2,k2,v2,g2,b2);

    starlight::ops::gated_delta_net(
        q,k,v,gt,bt,
        scale,
        true,
        ws,
        st,
        out,
        nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got2(ref2.size());
    std::vector<float> got_state2(state.size());

    hipMemcpy(got2.data(),dout,got2.size()*2,
              hipMemcpyDeviceToHost);
    hipMemcpy(got_state2.data(),ds,got_state2.size()*4,
              hipMemcpyDeviceToHost);

    size_t out_bad = 0;
    size_t out_1ulp = 0;
    uint32_t max_out_ulp = 0;
    size_t state_bad = 0;
    float max_state_abs = 0.0f;

    for (size_t i=0;i<got1.size();++i) {
        {
            uint32_t ulp = bf16_ulp_distance(got1[i], ref1[i]);
            max_out_ulp = std::max(max_out_ulp, ulp);

            if (ulp == 1)
                ++out_1ulp;
            else if (ulp > 1) {
                if (out_bad < 6)
                    std::cerr
                        << "out1 mismatch i=" << i
                        << " got=0x" << std::hex << got1[i]
                        << " ref=0x" << ref1[i]
                        << std::dec
                        << " ulp=" << ulp
                        << "\n";
                ++out_bad;
            }
        }

        {
            uint32_t ulp = bf16_ulp_distance(got2[i], ref2[i]);
            max_out_ulp = std::max(max_out_ulp, ulp);

            if (ulp == 1)
                ++out_1ulp;
            else if (ulp > 1) {
                if (out_bad < 6)
                    std::cerr
                        << "out2 mismatch i=" << i
                        << " got=0x" << std::hex << got2[i]
                        << " ref=0x" << ref2[i]
                        << std::dec
                        << " ulp=" << ulp
                        << "\n";
                ++out_bad;
            }
        }
    }

    auto check_state =
        [&](const std::vector<float>& got,
            const std::vector<float>& ref,
            const char* label) {

        for (size_t i=0;i<got.size();++i) {
            float err = std::abs(got[i]-ref[i]);

            max_state_abs =
                std::max(max_state_abs,err);

            const float tol =
                2.0e-6f +
                2.0e-5f * std::abs(ref[i]);

            if (err > tol) {
                if (state_bad < 6)
                    std::cerr
                        << label
                        << " mismatch i=" << i
                        << " got=" << got[i]
                        << " ref=" << ref[i]
                        << " abs=" << err
                        << "\n";
                ++state_bad;
            }
        }
    };

    check_state(
        got_state1,
        ref_state1,
        "state1");

    check_state(
        got_state2,
        ref_state2,
        "state2");

    std::cout
        << ((out_bad==0 && state_bad==0)
                ? "PASS" : "FAIL")
        << " GDN recurrent T=1 x2"
        << " out_bad_gt1ulp=" << out_bad
        << " out_1ulp=" << out_1ulp
        << " max_out_ulp=" << max_out_ulp
        << " state_bad=" << state_bad
        << " max_state_abs=" << max_state_abs
        << "\n";

    return (out_bad || state_bad) ? 1 : 0;
}
