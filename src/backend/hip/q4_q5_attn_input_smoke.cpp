#include "core/tensor.h"
#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

static uint16_t f32_to_bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return uint16_t(bits >> 16);
}

static float bf16_to_f32(uint16_t x) {
    uint32_t bits = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static int q4_decode(const uint8_t* p, int i) {
    uint8_t b = p[i >> 1];
    unsigned u = (i & 1) ? (b >> 4) : (b & 15);
    return (u & 8) ? int(u) - 16 : int(u);
}

static int q5_decode(const uint8_t* lo, const uint8_t* hi, int i) {
    uint8_t b = lo[i >> 1];
    unsigned l = (i & 1) ? (b >> 4) : (b & 15);
    unsigned h = (hi[i >> 3] >> (i & 7)) & 1;
    unsigned u = l | (h << 4);
    return (u & 16) ? int(u) - 32 : int(u);
}

int main() {
    constexpr int K = 5120;
    constexpr int QR = 6144;
    constexpr int KR = 1024;
    constexpr int N = QR + KR;
    constexpr int G = 64;
    constexpr int NG = K / G;
    constexpr int T = 2;
    constexpr int MAX_T = 512;

    std::vector<uint16_t> hx(K*MAX_T);
    for (int i=0;i<K*MAX_T;i++)
        hx[i] = f32_to_bf16(float((i%17)-8) * 0.03125f);

    std::vector<uint8_t> q4(N*NG*32);
    std::vector<uint8_t> q5(N*NG*32);
    std::vector<uint8_t> q5h(N*NG*8);
    std::vector<uint16_t> s4(N*NG), s5(N*NG);

    for (int r=0;r<N;r++) {
        for (int g=0;g<NG;g++) {
            __half h4 = __float2half(0.002f * (1 + ((r+g)%13)));
            __half h5 = __float2half(0.0015f * (1 + ((r+2*g)%11)));
            std::memcpy(&s4[r*NG+g], &h4, 2);
            std::memcpy(&s5[r*NG+g], &h5, 2);

            for (int j=0;j<G;j++) {
                int v4 = ((r*7 + g*5 + j*3) % 16) - 8;
                uint8_t u4 = uint8_t(v4 & 15);
                auto &b4 = q4[(r*NG+g)*32 + (j>>1)];
                if (j&1) b4 |= uint8_t(u4<<4);
                else     b4 |= u4;

                int v5 = ((r*11 + g*3 + j*5) % 32) - 16;
                uint8_t u5 = uint8_t(v5 & 31);
                auto &b5 = q5[(r*NG+g)*32 + (j>>1)];
                if (j&1) b5 |= uint8_t((u5&15)<<4);
                else     b5 |= uint8_t(u5&15);
                if (u5 & 16)
                    q5h[(r*NG+g)*8 + (j>>3)] |= uint8_t(1u<<(j&7));
            }
        }
    }

    uint16_t *dx,*dq,*dg,*dk,*dv,*ds4,*ds5;
    uint8_t *dq4,*dq5,*dq5h;

    hipMalloc(&dx, hx.size()*2);
    hipMalloc(&dq, QR*MAX_T*2);
    hipMalloc(&dg, QR*MAX_T*2);
    hipMalloc(&dk, KR*MAX_T*2);
    hipMalloc(&dv, KR*MAX_T*2);
    hipMalloc(&dq4, q4.size());
    hipMalloc(&dq5, q5.size());
    hipMalloc(&dq5h, q5h.size());
    hipMalloc(&ds4, s4.size()*2);
    hipMalloc(&ds5, s5.size()*2);

    hipMemcpy(dx,hx.data(),hx.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dq4,q4.data(),q4.size(),hipMemcpyHostToDevice);
    hipMemcpy(dq5,q5.data(),q5.size(),hipMemcpyHostToDevice);
    hipMemcpy(dq5h,q5h.data(),q5h.size(),hipMemcpyHostToDevice);
    hipMemcpy(ds4,s4.data(),s4.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(ds5,s5.data(),s5.size()*2,hipMemcpyHostToDevice);

    Tensor x(dx,DType::BF16,{K,T});
    Tensor q(dq,DType::BF16,{QR,T});
    Tensor gate(dg,DType::BF16,{QR,T});
    Tensor k(dk,DType::BF16,{KR,T});
    Tensor v(dv,DType::BF16,{KR,T});

    Weight w4{}, w5{};
    w4.qtype=QType::Q4G64_F16S; w4.group=w4.group_size=64;
    w4.n=N; w4.k=K; w4.padded_shape[1]=K;
    w4.qdata=dq4; w4.scales=ds4;

    w5.qtype=QType::Q5G64_F16S; w5.group=w5.group_size=64;
    w5.n=N; w5.k=K; w5.padded_shape[1]=K;
    w5.qdata=dq5; w5.qhigh=dq5h; w5.scales=ds5;

    starlight::ops::detail::q4_q5_attn_input_dispatch(
        x,w4,w5,q,gate,k,v,nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> hq(QR*T), hg(QR*T), hk(KR*T), hv(KR*T);
    hipMemcpy(hq.data(),dq,hq.size()*2,hipMemcpyDeviceToHost);
    hipMemcpy(hg.data(),dg,hg.size()*2,hipMemcpyDeviceToHost);
    hipMemcpy(hk.data(),dk,hk.size()*2,hipMemcpyDeviceToHost);
    hipMemcpy(hv.data(),dv,hv.size()*2,hipMemcpyDeviceToHost);

    size_t bad=0;

    auto check = [&](bool q4mode,int row,int token,uint16_t got) {
        float sum=0;
        for(int kk=0;kk<K;kk++) {
            int g=kk/G, lane=kk%G;
            float scale;
            __half hs;
            uint16_t sb = q4mode?s4[row*NG+g]:s5[row*NG+g];
            std::memcpy(&hs,&sb,2);
            scale=__half2float(hs);

            int code=q4mode
                ? q4_decode(&q4[(row*NG+g)*32],lane)
                : q5_decode(&q5[(row*NG+g)*32],
                            &q5h[(row*NG+g)*8],lane);

            sum += bf16_to_f32(hx[token*K+kk]) * float(code) * scale;
        }

        uint16_t ref=f32_to_bf16(sum);
        if(got!=ref) {
            if(bad<8)
                std::cerr<<"mismatch row="<<row<<" token="<<token
                         <<" got=0x"<<std::hex<<got
                         <<" ref=0x"<<ref<<std::dec<<"\n";
            bad++;
        }
    };

    for(int t=0;t<T;t++) {
        for(int r=0;r<QR;r++) {
            check(true,r,t,hq[t*QR+r]);
            check(false,r,t,hg[t*QR+r]);
        }
        for(int r=0;r<KR;r++) {
            check(true,QR+r,t,hk[t*KR+r]);
            check(false,QR+r,t,hv[t*KR+r]);
        }
    }

    std::cout << (bad ? "FAIL" : "PASS")
              << " Q4Q5 attention input T="<<T
              << " Q=6144 K=1024 gate=6144 V=1024"
              << " mismatches="<<bad<<"\n";

    constexpr std::array<int, 9> q_rows{{0, 7, 63, 64, 511, 2047, 4095, 6135, 6143}};
    constexpr std::array<int, 6> kv_rows{{0, 7, 63, 64, 511, 1023}};

    auto reference = [&](bool q4mode, int row, int token) {
        long double sum = 0.0L;
        for (int kk=0;kk<K;kk++) {
            const int group=kk/G;
            __half hs;
            const uint16_t sb=q4mode?s4[row*NG+group]:s5[row*NG+group];
            std::memcpy(&hs,&sb,2);
            const int code=q4mode
                ? q4_decode(&q4[(row*NG+group)*32],kk%G)
                : q5_decode(&q5[(row*NG+group)*32],
                            &q5h[(row*NG+group)*8],kk%G);
            sum += static_cast<long double>(bf16_to_f32(hx[token*K+kk])) *
                   static_cast<long double>(code) *
                   static_cast<long double>(__half2float(hs));
        }
        return static_cast<float>(sum);
    };

    auto run_native_case = [&](int tokens) {
        hipMemset(dq,0xff,size_t(QR)*tokens*2);
        hipMemset(dg,0xff,size_t(QR)*tokens*2);
        hipMemset(dk,0xff,size_t(KR)*tokens*2);
        hipMemset(dv,0xff,size_t(KR)*tokens*2);

        Tensor case_x(dx,DType::BF16,{K,tokens});
        Tensor case_q(dq,DType::BF16,{QR,tokens});
        Tensor case_gate(dg,DType::BF16,{QR,tokens});
        Tensor case_k(dk,DType::BF16,{KR,tokens});
        Tensor case_v(dv,DType::BF16,{KR,tokens});
        starlight::ops::detail::q4_q5_attn_input_dispatch(
            case_x,w4,w5,case_q,case_gate,case_k,case_v,nullptr);
        hipDeviceSynchronize();

        std::vector<uint16_t> case_q_host(size_t(QR)*tokens);
        std::vector<uint16_t> case_gate_host(size_t(QR)*tokens);
        std::vector<uint16_t> case_k_host(size_t(KR)*tokens);
        std::vector<uint16_t> case_v_host(size_t(KR)*tokens);
        hipMemcpy(case_q_host.data(),dq,case_q_host.size()*2,hipMemcpyDeviceToHost);
        hipMemcpy(case_gate_host.data(),dg,case_gate_host.size()*2,hipMemcpyDeviceToHost);
        hipMemcpy(case_k_host.data(),dk,case_k_host.size()*2,hipMemcpyDeviceToHost);
        hipMemcpy(case_v_host.data(),dv,case_v_host.size()*2,hipMemcpyDeviceToHost);

        size_t unwritten=0;
        for (uint16_t value:case_q_host) unwritten += value==0xffffU;
        for (uint16_t value:case_gate_host) unwritten += value==0xffffU;
        for (uint16_t value:case_k_host) unwritten += value==0xffffU;
        for (uint16_t value:case_v_host) unwritten += value==0xffffU;

        size_t case_bad=0;
        float max_abs=0.0f;
        auto check_sample = [&](bool q4mode,int row,int token,uint16_t bits) {
            const float ref=reference(q4mode,row,token);
            const float actual=bf16_to_f32(bits);
            const float error=std::abs(actual-ref);
            max_abs=std::max(max_abs,error);
            const float tolerance=std::max(0.125f,0.015f*std::abs(ref));
            if (!std::isfinite(actual) || error>tolerance) {
                if (case_bad<8)
                    std::cerr<<"mismatch T="<<tokens<<" row="<<row
                             <<" token="<<token<<" got="<<actual
                             <<" ref="<<ref<<" abs="<<error<<"\n";
                ++case_bad;
            }
        };
        for (int token=0;token<tokens;token++) {
            for (int row:q_rows) {
                check_sample(true,row,token,case_q_host[size_t(token)*QR+row]);
                check_sample(false,row,token,case_gate_host[size_t(token)*QR+row]);
            }
            for (int row:kv_rows) {
                check_sample(true,QR+row,token,case_k_host[size_t(token)*KR+row]);
                check_sample(false,QR+row,token,case_v_host[size_t(token)*KR+row]);
            }
        }
        const bool pass=case_bad==0 && unwritten==0;
        std::cout<<(pass?"PASS":"FAIL")<<" Q4Q5 attention input T="<<tokens
                 <<" samples="<<(2*q_rows.size()+2*kv_rows.size())*tokens
                 <<" unwritten="<<unwritten<<" mismatches="<<case_bad
                 <<" max_abs="<<max_abs<<"\n";
        bad += case_bad+unwritten;
    };

    run_native_case(1);
    run_native_case(25);
    run_native_case(32);
    run_native_case(128);
    run_native_case(512);

    hipFree(dx);
    hipFree(dq);
    hipFree(dg);
    hipFree(dk);
    hipFree(dv);
    hipFree(dq4);
    hipFree(dq5);
    hipFree(dq5h);
    hipFree(ds4);
    hipFree(ds5);

    return bad ? 1 : 0;
}
