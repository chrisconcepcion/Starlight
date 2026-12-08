#include "core/tensor.h"
#include "starlight/ops/gated_delta_net.h"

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

static uint32_t ordered_bf16(uint16_t x) {
    return (x & 0x8000u)
        ? uint32_t(0x8000u - (x & 0x7fffu))
        : uint32_t(0x8000u + x);
}

static uint32_t ulp_distance(uint16_t a, uint16_t b) {
    uint32_t aa = ordered_bf16(a);
    uint32_t bb = ordered_bf16(b);
    return aa > bb ? aa-bb : bb-aa;
}

int main() {
    constexpr int D = 128;
    constexpr int QH = 16;
    constexpr int VH = 48;
    constexpr int RATIO = 3;
    constexpr int SLOTS = 2;

    constexpr size_t HEAD_STATE = size_t(D)*D;
    constexpr size_t SLOT_STATE = HEAD_STATE*VH;

    const float scale = 1.0f/std::sqrt(128.0f);

    std::vector<uint16_t> q(size_t(D)*QH);
    std::vector<uint16_t> k(size_t(D)*QH);
    std::vector<uint16_t> v(size_t(D)*VH);

    std::vector<float> g(VH);
    std::vector<float> beta(VH);

    for (size_t i=0;i<q.size();++i)
        q[i] = f32_to_bf16(
            float(int((i*7+3)%31)-15)*0.019f);

    for (size_t i=0;i<k.size();++i)
        k[i] = f32_to_bf16(
            float(int((i*11+5)%29)-14)*0.017f);

    for (size_t i=0;i<v.size();++i)
        v[i] = f32_to_bf16(
            float(int((i*13+7)%37)-18)*0.013f);

    for (int h=0;h<VH;++h) {
        g[h] = -1.7f + 0.021f*float(h);
        beta[h] = 0.15f + 0.011f*float(h%23);
    }

    std::vector<float> states(SLOT_STATE*SLOTS);

    for (size_t i=0;i<SLOT_STATE;++i)
        states[i] =
            float(int((i*5+17)%41)-20)*0.0009f;

    for (size_t i=SLOT_STATE;i<states.size();++i)
        states[i] = 1234.5f;

    const std::vector<float> initial_before(
        states.begin(),
        states.begin()+SLOT_STATE);

    std::vector<float> ref_slot(SLOT_STATE);
    std::vector<uint16_t> ref_out(size_t(D)*VH);

    for (int hv=0;hv<VH;++hv) {
        const int qh = hv/RATIO;

        float q_ss=0.0f;
        float k_ss=0.0f;

        for (int c=0;c<D;++c) {
            float qv=bf16_to_f32(q[size_t(qh)*D+c]);
            float kv=bf16_to_f32(k[size_t(qh)*D+c]);

            q_ss=std::fma(qv,qv,q_ss);
            k_ss=std::fma(kv,kv,k_ss);
        }

        const float q_inv =
            1.0f/std::sqrt(q_ss+1.0e-6f);

        const float k_inv =
            1.0f/std::sqrt(k_ss+1.0e-6f);

        const float alpha=std::exp(g[hv]);
        const float b=beta[hv];

        for (int dv=0;dv<D;++dv) {
            const size_t row =
                size_t(hv)*HEAD_STATE+
                size_t(dv)*D;

            float partial=0.0f;

            for (int c=0;c<D;++c) {
                const float kv =
                    bf16_to_f32(k[size_t(qh)*D+c]) *
                    k_inv;

                partial=std::fma(
                    initial_before[row+c],
                    kv,
                    partial);
            }

            const float vv =
                bf16_to_f32(v[size_t(hv)*D+dv]);

            const float delta =
                b*(vv-alpha*partial);

            float dot=0.0f;

            for (int c=0;c<D;++c) {
                const float kv =
                    bf16_to_f32(k[size_t(qh)*D+c]) *
                    k_inv;

                const float qv =
                    bf16_to_f32(q[size_t(qh)*D+c]) *
                    q_inv;

                const float next =
                    std::fma(
                        alpha,
                        initial_before[row+c],
                        delta*kv);

                ref_slot[row+c]=next;
                dot=std::fma(next,qv,dot);
            }

            ref_out[size_t(hv)*D+dv] =
                f32_to_bf16(dot*scale);
        }
    }

    uint16_t *dq=nullptr,*dk=nullptr,*dv=nullptr,*dout=nullptr;
    float *dg=nullptr,*dbeta=nullptr,*dstates=nullptr;
    int32_t *dvalid=nullptr,*dinitial=nullptr,*dsnapshot=nullptr;

    hipMalloc(&dq,q.size()*2);
    hipMalloc(&dk,k.size()*2);
    hipMalloc(&dv,v.size()*2);
    hipMalloc(&dg,g.size()*4);
    hipMalloc(&dbeta,beta.size()*4);
    hipMalloc(&dstates,states.size()*4);
    hipMalloc(&dout,ref_out.size()*2);

    hipMalloc(&dvalid,4);
    hipMalloc(&dinitial,4);
    hipMalloc(&dsnapshot,4);

    hipMemcpy(dq,q.data(),q.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dk,k.data(),k.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dv,v.data(),v.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dg,g.data(),g.size()*4,hipMemcpyHostToDevice);
    hipMemcpy(dbeta,beta.data(),beta.size()*4,hipMemcpyHostToDevice);
    hipMemcpy(dstates,states.data(),states.size()*4,hipMemcpyHostToDevice);

    int32_t valid=1;
    int32_t initial=0;
    int32_t snapshot=1;

    hipMemcpy(dvalid,&valid,4,hipMemcpyHostToDevice);
    hipMemcpy(dinitial,&initial,4,hipMemcpyHostToDevice);
    hipMemcpy(dsnapshot,&snapshot,4,hipMemcpyHostToDevice);

    Tensor qt(dq,DType::BF16,{D,QH,1,1});
    Tensor kt(dk,DType::BF16,{D,QH,1,1});
    Tensor vt(dv,DType::BF16,{D,VH,1,1});

    Tensor gt(dg,DType::FP32,{VH,1,1});
    Tensor bt(dbeta,DType::FP32,{VH,1,1});

    Tensor st(
        dstates,
        DType::FP32,
        {D,D,VH,SLOTS});

    Tensor validt(dvalid,DType::I32,{1});
    Tensor initialt(dinitial,DType::I32,{1});
    Tensor snapshott(dsnapshot,DType::I32,{1});

    Tensor outt(
        dout,
        DType::BF16,
        {D,VH,1,1});

    starlight::ops::gated_delta_net_snapshot(
        qt,
        kt,
        vt,
        gt,
        bt,
        scale,
        true,
        st,
        validt,
        initialt,
        snapshott,
        outt,
        nullptr);

    hipDeviceSynchronize();

    std::vector<float> got_states(states.size());
    std::vector<uint16_t> got_out(ref_out.size());

    hipMemcpy(
        got_states.data(),
        dstates,
        got_states.size()*4,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_out.data(),
        dout,
        got_out.size()*2,
        hipMemcpyDeviceToHost);

    size_t initial_bad=0;
    size_t state_bad=0;
    size_t out_bad_gt1ulp=0;
    size_t out_1ulp=0;

    float max_state_abs=0.0f;
    uint32_t max_out_ulp=0;

    for (size_t i=0;i<SLOT_STATE;++i) {
        if (got_states[i] != initial_before[i]) {
            if (initial_bad<6)
                std::cerr
                    << "initial slot changed i="
                    << i << "\n";
            ++initial_bad;
        }
    }

    for (size_t i=0;i<SLOT_STATE;++i) {
        const float got =
            got_states[SLOT_STATE+i];

        const float ref =
            ref_slot[i];

        const float err =
            std::abs(got-ref);

        max_state_abs =
            std::max(max_state_abs,err);

        const float tol =
            2.0e-6f +
            3.0e-5f*std::abs(ref);

        if (err > tol) {
            if (state_bad<6)
                std::cerr
                    << "state mismatch i=" << i
                    << " got=" << got
                    << " ref=" << ref
                    << " abs=" << err
                    << "\n";
            ++state_bad;
        }
    }

    for (size_t i=0;i<ref_out.size();++i) {
        const uint32_t ulp =
            ulp_distance(
                got_out[i],
                ref_out[i]);

        max_out_ulp =
            std::max(max_out_ulp,ulp);

        if (ulp==1)
            ++out_1ulp;
        else if (ulp>1) {
            if (out_bad_gt1ulp<6)
                std::cerr
                    << "out mismatch i=" << i
                    << " ulp=" << ulp
                    << "\n";
            ++out_bad_gt1ulp;
        }
    }

    const bool pass =
        initial_bad==0 &&
        state_bad==0 &&
        out_bad_gt1ulp==0;

    std::cout
        << (pass ? "PASS" : "FAIL")
        << " GDN snapshot T=1 batch=1"
        << " initial_bad=" << initial_bad
        << " state_bad=" << state_bad
        << " max_state_abs=" << max_state_abs
        << " out_bad_gt1ulp=" << out_bad_gt1ulp
        << " out_1ulp=" << out_1ulp
        << " max_out_ulp=" << max_out_ulp
        << "\n";

    if (!pass) { return 1; }

    constexpr int WIDTH = 4;
    constexpr int SLOTS4 = 5;
    std::vector<uint16_t> q4(size_t(D) * QH * WIDTH);
    std::vector<uint16_t> k4(size_t(D) * QH * WIDTH);
    std::vector<uint16_t> v4(size_t(D) * VH * WIDTH);
    std::vector<float> g4(size_t(VH) * WIDTH);
    std::vector<float> beta4(size_t(VH) * WIDTH);
    for (size_t i = 0; i < q4.size(); ++i)
        q4[i] = f32_to_bf16(float(int((i * 7 + 3) % 31) - 15) * 0.019f);
    for (size_t i = 0; i < k4.size(); ++i)
        k4[i] = f32_to_bf16(float(int((i * 11 + 5) % 29) - 14) * 0.017f);
    for (size_t i = 0; i < v4.size(); ++i)
        v4[i] = f32_to_bf16(float(int((i * 13 + 7) % 37) - 18) * 0.013f);
    for (int t = 0; t < WIDTH; ++t) {
        for (int h = 0; h < VH; ++h) {
            g4[size_t(h) + size_t(VH) * t]    = -1.7f + 0.021f * float(h) + 0.01f * float(t);
            beta4[size_t(h) + size_t(VH) * t] = 0.15f + 0.011f * float(h % 23) + 0.01f * float(t);
        }
    }
    std::vector<float> states4(SLOT_STATE * SLOTS4);
    for (size_t i = 0; i < SLOT_STATE; ++i)
        states4[i] = float(int((i * 5 + 17) % 41) - 20) * 0.0009f;
    for (size_t i = SLOT_STATE; i < states4.size(); ++i) states4[i] = 1234.5f;
    const std::vector<float> initial4(states4.begin(), states4.begin() + SLOT_STATE);

    std::vector<float> ref_slot4(SLOT_STATE * WIDTH);
    std::vector<uint16_t> ref_out4(size_t(D) * VH * WIDTH);
    for (int hv = 0; hv < VH; ++hv) {
        const int qh = hv / RATIO;
        std::vector<float> row(size_t(D) * D);
        for (int dv = 0; dv < D; ++dv)
            for (int c = 0; c < D; ++c)
                row[size_t(dv) * D + c] = initial4[size_t(hv) * HEAD_STATE + size_t(dv) * D + c];
        for (int token = 0; token < WIDTH; ++token) {
            float q_ss = 0.0f;
            float k_ss = 0.0f;
            for (int c = 0; c < D; ++c) {
                const float qv = bf16_to_f32(q4[size_t(qh) * D + c + size_t(token) * D * QH]);
                const float kv = bf16_to_f32(k4[size_t(qh) * D + c + size_t(token) * D * QH]);
                q_ss = std::fma(qv, qv, q_ss);
                k_ss = std::fma(kv, kv, k_ss);
            }
            const float q_inv = 1.0f / std::sqrt(q_ss + 1.0e-6f);
            const float k_inv = 1.0f / std::sqrt(k_ss + 1.0e-6f);
            const float alpha = std::exp(g4[size_t(hv) + size_t(VH) * token]);
            const float b     = beta4[size_t(hv) + size_t(VH) * token];
            for (int dv = 0; dv < D; ++dv) {
                float partial = 0.0f;
                for (int c = 0; c < D; ++c)
                    partial = std::fma(row[size_t(dv) * D + c],
                                       bf16_to_f32(k4[size_t(qh) * D + c + size_t(token) * D * QH]) *
                                           k_inv,
                                       partial);
                const float vv = bf16_to_f32(v4[size_t(hv) * D + dv + size_t(token) * D * VH]);
                const float delta = b * (vv - alpha * partial);
                float dot         = 0.0f;
                for (int c = 0; c < D; ++c) {
                    const float kv =
                        bf16_to_f32(k4[size_t(qh) * D + c + size_t(token) * D * QH]) * k_inv;
                    const float qv =
                        bf16_to_f32(q4[size_t(qh) * D + c + size_t(token) * D * QH]) * q_inv;
                    const float next = std::fma(alpha, row[size_t(dv) * D + c], delta * kv);
                    row[size_t(dv) * D + c] = next;
                    ref_slot4[size_t(token) * SLOT_STATE + size_t(hv) * HEAD_STATE +
                              size_t(dv) * D + c] = next;
                    dot = std::fma(next, qv, dot);
                }
                ref_out4[size_t(hv) * D + dv + size_t(token) * D * VH] = f32_to_bf16(dot * scale);
            }
        }
    }

    uint16_t *dq4 = nullptr, *dk4 = nullptr, *dv4 = nullptr, *dout4 = nullptr;
    float *dg4 = nullptr, *dbeta4 = nullptr, *dstates4 = nullptr;
    hipMalloc(&dq4, q4.size() * 2);
    hipMalloc(&dk4, k4.size() * 2);
    hipMalloc(&dv4, v4.size() * 2);
    hipMalloc(&dg4, g4.size() * 4);
    hipMalloc(&dbeta4, beta4.size() * 4);
    hipMalloc(&dstates4, states4.size() * 4);
    hipMalloc(&dout4, ref_out4.size() * 2);
    hipMemcpy(dq4, q4.data(), q4.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dk4, k4.data(), k4.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dv4, v4.data(), v4.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dg4, g4.data(), g4.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dbeta4, beta4.data(), beta4.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dstates4, states4.data(), states4.size() * 4, hipMemcpyHostToDevice);
    int32_t snapshot4 = 1;
    int32_t valid4    = WIDTH;
    hipMemcpy(dvalid, &valid4, 4, hipMemcpyHostToDevice);
    hipMemcpy(dsnapshot, &snapshot4, 4, hipMemcpyHostToDevice);

    Tensor qt4(dq4, DType::BF16, {D, QH, WIDTH, 1});
    Tensor kt4(dk4, DType::BF16, {D, QH, WIDTH, 1});
    Tensor vt4(dv4, DType::BF16, {D, VH, WIDTH, 1});
    Tensor gt4(dg4, DType::FP32, {VH, WIDTH, 1});
    Tensor bt4(dbeta4, DType::FP32, {VH, WIDTH, 1});
    Tensor st4(dstates4, DType::FP32, {D, D, VH, SLOTS4});
    Tensor outt4(dout4, DType::BF16, {D, VH, WIDTH, 1});
    starlight::ops::gated_delta_net_snapshot(qt4, kt4, vt4, gt4, bt4, scale, true, st4, validt,
                                          initialt, snapshott, outt4, nullptr);
    hipDeviceSynchronize();

    std::vector<float> got_states4(states4.size());
    std::vector<uint16_t> got_out4(ref_out4.size());
    hipMemcpy(got_states4.data(), dstates4, got_states4.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(got_out4.data(), dout4, got_out4.size() * 2, hipMemcpyDeviceToHost);

    size_t state_bad4     = 0;
    size_t out_bad4       = 0;
    float max_state_abs4  = 0.0f;
    uint32_t max_out_ulp4 = 0;
    for (int token = 0; token < WIDTH; ++token) {
        for (size_t i = 0; i < SLOT_STATE; ++i) {
            const float got = got_states4[size_t(token + 1) * SLOT_STATE + i];
            const float ref = ref_slot4[size_t(token) * SLOT_STATE + i];
            const float err = std::abs(got - ref);
            max_state_abs4  = std::max(max_state_abs4, err);
            if (err > 2.0e-6f + 3.0e-5f * std::abs(ref)) { ++state_bad4; }
        }
    }
    for (size_t i = 0; i < ref_out4.size(); ++i) {
        const uint32_t ulp = ulp_distance(got_out4[i], ref_out4[i]);
        max_out_ulp4       = std::max(max_out_ulp4, ulp);
        if (ulp > 1) { ++out_bad4; }
    }
    const bool pass4 = state_bad4 == 0 && out_bad4 == 0;
    std::cout << (pass4 ? "PASS" : "FAIL") << " GDN snapshot T=4 batch=1 state_bad=" << state_bad4
              << " max_state_abs=" << max_state_abs4 << " out_bad_gt1ulp=" << out_bad4
              << " max_out_ulp=" << max_out_ulp4 << "\n";
    return pass4 ? 0 : 1;
}
