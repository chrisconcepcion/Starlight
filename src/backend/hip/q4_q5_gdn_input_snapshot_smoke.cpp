#include "core/tensor.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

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

static float fp16_at(const std::vector<uint16_t>& s, size_t i) {
    __half h;
    uint16_t b = s[i];
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

static int q4_at(const uint8_t* p, int i) {
    uint8_t b = p[i >> 1];
    unsigned u = (i & 1) ? (b >> 4) : (b & 15);
    return (u & 8) ? int(u) - 16 : int(u);
}

static int q5_at(const uint8_t* lo, const uint8_t* hi, int i) {
    uint8_t b = lo[i >> 1];
    unsigned l = (i & 1) ? (b >> 4) : (b & 15);
    unsigned h = (hi[i >> 3] >> (i & 7)) & 1;
    unsigned u = l | (h << 4);
    return (u & 16) ? int(u) - 32 : int(u);
}


int main() {
    constexpr int K = 5120;
    constexpr int G = 64;
    constexpr int NG = K/G;

    constexpr int QR = 2048;
    constexpr int KR = 2048;
    constexpr int QKR = 4096;
    constexpr int VR = 6144;
    constexpr int VZR = 12288;
    constexpr int C = 10240;

    constexpr int SLOTS = 2;
    constexpr int STATE_STRIDE = C * 3;

    std::vector<uint16_t> hx(K);

    for (int k=0;k<K;++k)
        hx[k] = f32_to_bf16(
            float((k*7+5)%37-18)*0.017f);

    std::vector<uint8_t> q4(size_t(QKR)*NG*32);
    std::vector<uint16_t> s4(size_t(QKR)*NG);

    std::vector<uint8_t> q5(size_t(VZR)*NG*32);
    std::vector<uint8_t> q5h(size_t(VZR)*NG*8);
    std::vector<uint16_t> s5(size_t(VZR)*NG);

    for (int r=0;r<QKR;++r) {
        for (int g=0;g<NG;++g) {
            float sf =
                0.001f * float(1 + ((r*3+g*5)%19));

            __half h = __float2half(sf);
            std::memcpy(&s4[size_t(r)*NG+g],&h,2);

            uint8_t* dst =
                &q4[(size_t(r)*NG+g)*32];

            for (int j=0;j<G;++j) {
                int q = ((r*11+g*7+j*5)%16)-8;
                uint8_t u = uint8_t(q & 15);

                if (j&1) dst[j>>1] |= uint8_t(u<<4);
                else     dst[j>>1] |= u;
            }
        }
    }

    for (int r=0;r<VZR;++r) {
        for (int g=0;g<NG;++g) {
            float sf =
                0.0008f * float(1 + ((r*5+g*3)%23));

            __half h = __float2half(sf);
            std::memcpy(&s5[size_t(r)*NG+g],&h,2);

            uint8_t* lo =
                &q5[(size_t(r)*NG+g)*32];

            uint8_t* hi =
                &q5h[(size_t(r)*NG+g)*8];

            for (int j=0;j<G;++j) {
                int q = ((r*13+g*7+j*3)%32)-16;
                uint8_t u = uint8_t(q & 31);

                if (j&1) lo[j>>1] |= uint8_t((u&15)<<4);
                else     lo[j>>1] |= uint8_t(u&15);

                if (u&16)
                    hi[j>>3] |= uint8_t(1u<<(j&7));
            }
        }
    }

    std::vector<uint16_t> hconv(size_t(C)*4);

    for (int plane=0;plane<4;++plane) {
        for (int r=0;r<C;++r) {
            float v =
                0.015f *
                float(((plane*17 + r*7 + 3)%23)-11);

            hconv[size_t(plane)*C+r] =
                f32_to_bf16(v);
        }
    }

    std::vector<uint16_t> hstate(
        size_t(SLOTS)*STATE_STRIDE,
        uint16_t(0x7fc1));

    for (int plane=0;plane<3;++plane) {
        for (int r=0;r<C;++r) {
            float v =
                0.021f *
                float(((plane*19 + r*5 + 9)%29)-14);

            hstate[size_t(plane)*C+r] =
                f32_to_bf16(v);
        }
    }

    const std::vector<uint16_t> initial_before(
        hstate.begin(),
        hstate.begin()+STATE_STRIDE);

    auto projected_row = [&](int row, bool is_q4) {
        long double reference = 0.0L;
        for (int k = 0; k < K; ++k) {
            const int g = k / G;
            const int gi = k % G;
            int q;
            float scale;
            if (is_q4) {
                q = q4_at(&q4[(size_t(row) * NG + g) * 32], gi);
                scale = fp16_at(s4, size_t(row) * NG + g);
            } else {
                q = q5_at(&q5[(size_t(row) * NG + g) * 32],
                          &q5h[(size_t(row) * NG + g) * 8], gi);
                scale = fp16_at(s5, size_t(row) * NG + g);
            }
            reference += static_cast<long double>(bf16_to_f32(hx[k])) *
                         static_cast<long double>(q) * static_cast<long double>(scale);
        }
        return f32_to_bf16(static_cast<float>(reference));
    };

    std::vector<uint16_t> hp(C);
    std::vector<uint16_t> ref_z(VR);

    for (int r=0;r<QKR;++r)
        hp[r]=projected_row(r,true);

    for (int r=0;r<VR;++r)
        hp[QKR+r]=projected_row(r,false);

    for (int r=0;r<VR;++r)
        ref_z[r]=projected_row(VR+r,false);

    std::vector<uint16_t> ref_q(QR);
    std::vector<uint16_t> ref_k(KR);
    std::vector<uint16_t> ref_v(VR);

    std::vector<uint16_t> expected_slot1(
        STATE_STRIDE);

    for (int r=0;r<C;++r) {
        const float s0 =
            bf16_to_f32(
                initial_before[r]);

        const float s1 =
            bf16_to_f32(
                initial_before[C+r]);

        const float s2 =
            bf16_to_f32(
                initial_before[2*C+r]);

        const float p =
            bf16_to_f32(hp[r]);

        const float w0 =
            bf16_to_f32(hconv[r]);

        const float w1 =
            bf16_to_f32(hconv[C+r]);

        const float w2 =
            bf16_to_f32(hconv[2*C+r]);

        const float w3 =
            bf16_to_f32(hconv[3*C+r]);

        float conv =
            std::fma(w0,s0,0.0f);

        conv=std::fma(w1,s1,conv);
        conv=std::fma(w2,s2,conv);
        conv=std::fma(w3,p,conv);

        const float y =
            conv /
            (1.0f + std::exp(-conv));

        const uint16_t by =
            f32_to_bf16(y);

        if (r < QR)
            ref_q[r]=by;
        else if (r < QKR)
            ref_k[r-QR]=by;
        else
            ref_v[r-QKR]=by;

        expected_slot1[r] =
            f32_to_bf16(s1);

        expected_slot1[C+r] =
            f32_to_bf16(s2);

        expected_slot1[2*C+r] =
            f32_to_bf16(p);
    }

    uint16_t
        *dx=nullptr,
        *ds4=nullptr,
        *ds5=nullptr,
        *dconv=nullptr,
        *dstate=nullptr,
        *dq=nullptr,
        *dk=nullptr,
        *dv=nullptr,
        *dz=nullptr;

    uint8_t
        *dq4=nullptr,
        *dq5=nullptr,
        *dq5h=nullptr;

    int32_t
        *dvalid=nullptr,
        *dinitial=nullptr,
        *dsnapshot=nullptr;

    hipMalloc(&dx,hx.size()*2);
    hipMalloc(&dq4,q4.size());
    hipMalloc(&ds4,s4.size()*2);
    hipMalloc(&dq5,q5.size());
    hipMalloc(&dq5h,q5h.size());
    hipMalloc(&ds5,s5.size()*2);

    hipMalloc(&dconv,hconv.size()*2);
    hipMalloc(&dstate,hstate.size()*2);

    hipMalloc(&dq,QR*2);
    hipMalloc(&dk,KR*2);
    hipMalloc(&dv,VR*2);
    hipMalloc(&dz,VR*2);

    hipMalloc(&dvalid,sizeof(int32_t));
    hipMalloc(&dinitial,sizeof(int32_t));
    hipMalloc(&dsnapshot,sizeof(int32_t));

    hipMemcpy(
        dx,hx.data(),hx.size()*2,
        hipMemcpyHostToDevice);

    hipMemcpy(
        dq4,q4.data(),q4.size(),
        hipMemcpyHostToDevice);

    hipMemcpy(
        ds4,s4.data(),s4.size()*2,
        hipMemcpyHostToDevice);

    hipMemcpy(
        dq5,q5.data(),q5.size(),
        hipMemcpyHostToDevice);

    hipMemcpy(
        dq5h,q5h.data(),q5h.size(),
        hipMemcpyHostToDevice);

    hipMemcpy(
        ds5,s5.data(),s5.size()*2,
        hipMemcpyHostToDevice);

    hipMemcpy(
        dconv,hconv.data(),hconv.size()*2,
        hipMemcpyHostToDevice);

    hipMemcpy(
        dstate,hstate.data(),hstate.size()*2,
        hipMemcpyHostToDevice);

    int32_t valid=1;
    int32_t initial=0;
    int32_t snapshot=1;

    hipMemcpy(
        dvalid,&valid,sizeof(valid),
        hipMemcpyHostToDevice);

    hipMemcpy(
        dinitial,&initial,sizeof(initial),
        hipMemcpyHostToDevice);

    hipMemcpy(
        dsnapshot,&snapshot,sizeof(snapshot),
        hipMemcpyHostToDevice);

    Tensor x(
        dx,DType::BF16,{K,1});

    Tensor conv_weight(
        dconv,DType::BF16,{C,4});

    Tensor conv_states(
        dstate,DType::BF16,{C,3,SLOTS});

    Tensor valid_columns(
        dvalid,DType::I32,{1});

    Tensor initial_slot(
        dinitial,DType::I32,{1});

    Tensor snapshot_slot(
        dsnapshot,DType::I32,{1});

    Tensor query(
        dq,DType::BF16,{QR,1});

    Tensor key(
        dk,DType::BF16,{KR,1});

    Tensor value(
        dv,DType::BF16,{VR,1});

    Tensor z(
        dz,DType::BF16,{VR,1});

    Weight w4{};
    w4.qtype=QType::Q4G64_F16S;
    w4.layout=QuantLayout::RowSplit;
    w4.group=w4.group_size=64;
    w4.scale_dtype=DType::FP16;
    w4.n=QKR;
    w4.k=K;
    w4.padded_shape[1]=K;
    w4.qdata=dq4;
    w4.scales=ds4;

    Weight w5{};
    w5.qtype=QType::Q5G64_F16S;
    w5.layout=QuantLayout::RowSplit;
    w5.group=w5.group_size=64;
    w5.scale_dtype=DType::FP16;
    w5.n=VZR;
    w5.k=K;
    w5.padded_shape[1]=K;
    w5.qdata=dq5;
    w5.qhigh=dq5h;
    w5.scales=ds5;

    starlight::ops::detail::
        q4_q5_gdn_input_conv_snapshot_launch(
            x,
            w4,
            w5,
            conv_weight,
            conv_states,
            valid_columns,
            initial_slot,
            snapshot_slot,
            query,
            key,
            value,
            z,
            nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got_q(QR);
    std::vector<uint16_t> got_k(KR);
    std::vector<uint16_t> got_v(VR);
    std::vector<uint16_t> got_z(VR);
    std::vector<uint16_t> got_state(
        hstate.size());

    hipMemcpy(
        got_q.data(),dq,QR*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_k.data(),dk,KR*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_v.data(),dv,VR*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_z.data(),dz,VR*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_state.data(),
        dstate,
        got_state.size()*2,
        hipMemcpyDeviceToHost);

    size_t q_bad=0;
    size_t k_bad=0;
    size_t v_bad=0;
    size_t z_bad=0;
    size_t snapshot_bad=0;
    size_t initial_bad=0;

    auto check =
        [](const std::vector<uint16_t>& got,
           const std::vector<uint16_t>& ref,
           size_t& bad,
           const char* label)
    {
        for (size_t i=0;i<ref.size();++i) {
            const float actual = bf16_to_f32(got[i]);
            const float reference = bf16_to_f32(ref[i]);
            const float abs_error = std::abs(actual - reference);
            const float tolerance = std::max(0.03125f, 0.004f * std::abs(reference));
            if (!std::isfinite(actual) || abs_error > tolerance) {
                if (bad < 6) {
                    std::cerr
                        << label
                        << " mismatch i=" << i
                        << " got=" << actual
                        << " ref=" << reference
                        << " abs=" << abs_error
                        << "\n";
                }
                ++bad;
            }
        }
    };

    check(got_q,ref_q,q_bad,"Q");
    check(got_k,ref_k,k_bad,"K");
    check(got_v,ref_v,v_bad,"V");
    check(got_z,ref_z,z_bad,"Z");

    for (int i=0;i<STATE_STRIDE;++i) {
        if (got_state[i] != initial_before[i]) {
            if (initial_bad < 6)
                std::cerr
                    << "initial state changed i="
                    << i << "\n";

            ++initial_bad;
        }
    }

    const size_t slot1_base =
        STATE_STRIDE;

    for (int i=0;i<STATE_STRIDE;++i) {
        const uint16_t got =
            got_state[slot1_base+i];

        const uint16_t ref =
            expected_slot1[i];

        const float actual = bf16_to_f32(got);
        const float reference = bf16_to_f32(ref);
        const float abs_error = std::abs(actual - reference);
        const float tolerance = std::max(0.03125f, 0.004f * std::abs(reference));
        if (!std::isfinite(actual) || abs_error > tolerance) {
            if (snapshot_bad < 6)
                std::cerr
                    << "snapshot mismatch i="
                    << i
                    << " got=" << actual
                    << " ref=" << reference
                    << " abs=" << abs_error
                    << "\n";

            ++snapshot_bad;
        }
    }

    const size_t total_bad =
        q_bad+k_bad+v_bad+
        z_bad+snapshot_bad+initial_bad;

    std::cout
        << (total_bad ? "FAIL" : "PASS")
        << " Q4Q5 GDN snapshot T=1"
        << " q_bad=" << q_bad
        << " k_bad=" << k_bad
        << " v_bad=" << v_bad
        << " z_bad=" << z_bad
        << " snapshot_bad=" << snapshot_bad
        << " initial_bad=" << initial_bad
        << "\n";

    return total_bad ? 1 : 0;
}
