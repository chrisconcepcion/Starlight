#include "core/tensor.h"
#include "core/paged_kv_cache.h"
#include "ops/launcher/gqa_attention.h"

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

static size_t coff(int d, int slot, int h, int page) {
    constexpr int HD = 256, PAGE = 64, KVH = 4;
    return size_t(d) + size_t(HD) *
        (size_t(slot) + size_t(PAGE) *
        (size_t(h) + size_t(KVH) * size_t(page)));
}

int main() {
    constexpr int HD = 256;
    constexpr int QH = 24;
    constexpr int KVH = 4;
    constexpr int PAGE = 64;
    constexpr int POS = 70;
    constexpr int LOGICAL_PAGES = 2;
    constexpr int PHYSICAL_PAGES = 2;

    std::vector<uint16_t> hq(HD * QH);
    std::vector<uint16_t> hk(HD * KVH);
    std::vector<uint16_t> hv(HD * KVH);

    for (int h=0; h<QH; ++h)
        for (int d=0; d<HD; ++d)
            hq[h*HD+d] =
                f32_to_bf16(((h*7+d*3)%29-14)*0.01f);

    for (int h=0; h<KVH; ++h)
        for (int d=0; d<HD; ++d) {
            hk[h*HD+d] =
                f32_to_bf16(((h*11+d*5)%23-11)*0.015f);
            hv[h*HD+d] =
                f32_to_bf16(((h*13+d*7)%31-15)*0.02f);
        }

    const size_t cache_elems =
        size_t(HD)*PAGE*KVH*PHYSICAL_PAGES;

    std::vector<uint16_t> hkp(cache_elems);
    std::vector<uint16_t> hvp(cache_elems);

    int table[LOGICAL_PAGES] = {1, 0};

    for (int pos=0; pos<POS; ++pos) {
        int lp = pos / PAGE;
        int pp = table[lp];
        int slot = pos % PAGE;

        for (int h=0; h<KVH; ++h)
            for (int d=0; d<HD; ++d) {
                float kval =
                    ((pos*3+h*5+d*7)%37-18)*0.008f;
                float vval =
                    ((pos*5+h*3+d*11)%41-20)*0.009f;

                hkp[coff(d,slot,h,pp)] =
                    f32_to_bf16(kval);
                hvp[coff(d,slot,h,pp)] =
                    f32_to_bf16(vval);
            }
    }

    uint16_t *dq,*dk,*dv,*dkp,*dvp,*dout;
    int32_t *dpos,*drows,*dtable;

    hipMalloc(&dq,hq.size()*2);
    hipMalloc(&dk,hk.size()*2);
    hipMalloc(&dv,hv.size()*2);
    hipMalloc(&dkp,hkp.size()*2);
    hipMalloc(&dvp,hvp.size()*2);
    hipMalloc(&dout,hq.size()*2);
    hipMalloc(&dpos,sizeof(int32_t));
    hipMalloc(&drows,sizeof(int32_t));
    hipMalloc(&dtable,sizeof(table));

    int32_t pos = POS;
    int32_t row = 0;

    hipMemcpy(dq,hq.data(),hq.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dk,hk.data(),hk.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dv,hv.data(),hv.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dkp,hkp.data(),hkp.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dvp,hvp.data(),hvp.size()*2,hipMemcpyHostToDevice);
    hipMemcpy(dpos,&pos,4,hipMemcpyHostToDevice);
    hipMemcpy(drows,&row,4,hipMemcpyHostToDevice);
    hipMemcpy(dtable,table,sizeof(table),hipMemcpyHostToDevice);

    Tensor q(dq,DType::BF16,{HD,QH,1,1});
    Tensor k(dk,DType::BF16,{HD,KVH,1,1});
    Tensor v(dv,DType::BF16,{HD,KVH,1,1});
    Tensor positions(dpos,DType::I32,{1});
    Tensor rows(drows,DType::I32,{1});
    Tensor out(dout,DType::BF16,{HD,QH,1,1});

    PagedKVBatchLayerView cache{};
    cache.k_pages = Tensor(
        dkp,DType::BF16,
        {HD,PAGE,KVH,PHYSICAL_PAGES});
    cache.v_pages = Tensor(
        dvp,DType::BF16,
        {HD,PAGE,KVH,PHYSICAL_PAGES});
    cache.block_tables =
        Tensor(dtable,DType::I32,{LOGICAL_PAGES,1});
    cache.head_dim = HD;
    cache.num_kv_heads = KVH;
    cache.dtype = DType::BF16;
    cache.quant_group = 0;

    Tensor empty{};
    starlight::ops::GqaExecutionEnvelope env{};
    env.min_visible_keys = 1;
    env.max_visible_keys = POS + 1;
    const std::int32_t splits = starlight::ops::detail::gqa_attention_split_capacity(
        QH, 1, DType::BF16, env);
    uint16_t* dacc = nullptr;
    float* dm = nullptr;
    float* dl = nullptr;
    hipMalloc(&dacc, size_t(HD) * QH * splits * 2);
    hipMalloc(&dm, size_t(QH) * splits * 4);
    hipMalloc(&dl, size_t(QH) * splits * 4);
    Tensor partial_acc(dacc, DType::BF16, {HD, QH, 1, splits});
    Tensor partial_m(dm, DType::FP32, {QH, 1, splits});
    Tensor partial_l(dl, DType::FP32, {QH, 1, splits});

    starlight::ops::detail::gqa_attention_small_t_launch(
        q,k,v,positions,empty,rows,
        0.0625f,
        cache,env,
        0,1,
        partial_acc,partial_m,partial_l,
        out,nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> hout(hq.size());
    hipMemcpy(
        hout.data(),dout,
        hout.size()*2,
        hipMemcpyDeviceToHost);

    std::vector<uint16_t> after_k(hkp.size());
    std::vector<uint16_t> after_v(hvp.size());

    hipMemcpy(after_k.data(),dkp,
              after_k.size()*2,
              hipMemcpyDeviceToHost);
    hipMemcpy(after_v.data(),dvp,
              after_v.size()*2,
              hipMemcpyDeviceToHost);

    size_t bad_append = 0;

    for (int h=0; h<KVH; ++h)
        for (int d=0; d<HD; ++d) {
            size_t off = coff(d,6,h,0);

            if (after_k[off] != hk[h*HD+d])
                ++bad_append;
            if (after_v[off] != hv[h*HD+d])
                ++bad_append;
        }

    size_t bad_out = 0;
    float max_abs = 0.0f;

    for (int qh=0; qh<QH; ++qh) {
        int kvh = qh / 6;

        std::vector<float> scores(POS+1);

        float m = -INFINITY;

        for (int p=0; p<=POS; ++p) {
            float dot = 0.0f;

            for (int d=0; d<HD; ++d) {
                float qv = bf16_to_f32(hq[qh*HD+d]);

                float kval;
                if (p == POS) {
                    kval = bf16_to_f32(hk[kvh*HD+d]);
                } else {
                    int pp = table[p/PAGE];
                    int slot = p%PAGE;
                    kval = bf16_to_f32(
                        hkp[coff(d,slot,kvh,pp)]);
                }

                dot += qv*kval;
            }

            scores[p] = dot*0.0625f;
            m = std::max(m,scores[p]);
        }

        float z = 0.0f;
        for (float s: scores)
            z += std::exp(s-m);

        for (int d=0; d<HD; ++d) {
            float ref = 0.0f;

            for (int p=0; p<=POS; ++p) {
                float vv;

                if (p == POS) {
                    vv = bf16_to_f32(hv[kvh*HD+d]);
                } else {
                    int pp = table[p/PAGE];
                    int slot = p%PAGE;
                    vv = bf16_to_f32(
                        hvp[coff(d,slot,kvh,pp)]);
                }

                ref +=
                    std::exp(scores[p]-m)/z * vv;
            }

            float got =
                bf16_to_f32(hout[qh*HD+d]);

            float err = std::abs(got-ref);
            max_abs = std::max(max_abs,err);

            if (err > 0.0025f) {
                if (bad_out < 8)
                    std::cerr
                        << "out mismatch qh="<<qh
                        << " d="<<d
                        << " got="<<got
                        << " ref="<<ref
                        << " err="<<err<<"\n";
                ++bad_out;
            }
        }
    }

    std::cout
        << ((bad_append==0 && bad_out==0)
            ? "PASS" : "FAIL")
        << " GQA T=1 BF16"
        << " pos=" << POS
        << " append_bad=" << bad_append
        << " output_bad=" << bad_out
        << " max_abs=" << max_abs
        << "\n";

    return (bad_append || bad_out) ? 1 : 0;
}
