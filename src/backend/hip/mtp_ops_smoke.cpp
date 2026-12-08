#include "core/arena.h"
#include "core/tensor.h"
#include "starlight/ops/mtp_pack.h"
#include "starlight/ops/mtp_round.h"
#include "starlight/ops/speculative_round.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

namespace {

void hip_or_die(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::cerr << what << ": " << hipGetErrorString(err) << "\n";
        std::abort();
    }
}

template <typename T>
std::vector<T> download(const void* ptr, std::size_t count) {
    std::vector<T> host(count);
    hip_or_die(hipMemcpy(host.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost), "download");
    return host;
}

int fail_if(bool cond, const char* label) {
    if (cond) {
        std::cerr << "FAIL " << label << "\n";
        return 1;
    }
    std::cout << "PASS " << label << "\n";
    return 0;
}

int pack_split() {
    constexpr int D = 5120;
    constexpr int T = 2;
    std::vector<std::uint16_t> emb(static_cast<std::size_t>(D) * T);
    std::vector<std::uint16_t> hid(emb.size());
    for (std::size_t i = 0; i < emb.size(); ++i) {
        emb[i] = static_cast<std::uint16_t>(0x1000 + i);
        hid[i] = static_cast<std::uint16_t>(0x8000 + i);
    }
    void *demb = nullptr, *dhid = nullptr, *dout = nullptr;
    hipMalloc(&demb, emb.size() * 2);
    hipMalloc(&dhid, hid.size() * 2);
    hipMalloc(&dout, emb.size() * 4);
    hipMemcpy(demb, emb.data(), emb.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dhid, hid.data(), hid.size() * 2, hipMemcpyHostToDevice);
    Tensor te(demb, DType::BF16, {D, T});
    Tensor th(dhid, DType::BF16, {D, T});
    Tensor to(dout, DType::BF16, {2 * D, T});
    ops::mtp_pack_fc_input(te, th, to, nullptr);
    hipDeviceSynchronize();
    const auto got = download<std::uint16_t>(dout, static_cast<std::size_t>(2 * D) * T);
    int bad        = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < D; ++r) {
            if (got[static_cast<std::size_t>(t) * 2 * D + r] !=
                emb[static_cast<std::size_t>(t) * D + r]) {
                ++bad;
            }
            if (got[static_cast<std::size_t>(t) * 2 * D + D + r] !=
                hid[static_cast<std::size_t>(t) * D + r]) {
                ++bad;
            }
        }
    }

    constexpr int kAttn = 14336;
    std::vector<std::uint16_t> attn(static_cast<std::size_t>(kAttn) * T);
    for (std::size_t i = 0; i < attn.size(); ++i) { attn[i] = static_cast<std::uint16_t>(i + 3); }
    void *dattn = nullptr, *dq = nullptr, *dk = nullptr, *dgate = nullptr, *dv = nullptr;
    hipMalloc(&dattn, attn.size() * 2);
    hipMalloc(&dq, static_cast<std::size_t>(6144) * T * 2);
    hipMalloc(&dk, static_cast<std::size_t>(1024) * T * 2);
    hipMalloc(&dgate, static_cast<std::size_t>(6144) * T * 2);
    hipMalloc(&dv, static_cast<std::size_t>(1024) * T * 2);
    hipMemcpy(dattn, attn.data(), attn.size() * 2, hipMemcpyHostToDevice);
    Tensor ta(dattn, DType::BF16, {kAttn, T});
    Tensor tq(dq, DType::BF16, {256, 24, T});
    Tensor tk(dk, DType::BF16, {256, 4, T});
    Tensor tg(dgate, DType::BF16, {256, 24, T});
    Tensor tv(dv, DType::BF16, {256, 4, T});
    ops::mtp_split_attn_in(ta, tq, tk, tg, tv, nullptr);
    hipDeviceSynchronize();
    const auto q = download<std::uint16_t>(dq, static_cast<std::size_t>(6144) * T);
    const auto k = download<std::uint16_t>(dk, static_cast<std::size_t>(1024) * T);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 6144; ++r) {
            if (q[static_cast<std::size_t>(t) * 6144 + r] !=
                attn[static_cast<std::size_t>(t) * kAttn + r]) {
                ++bad;
            }
        }
        for (int r = 0; r < 1024; ++r) {
            if (k[static_cast<std::size_t>(t) * 1024 + r] !=
                attn[static_cast<std::size_t>(t) * kAttn + 6144 + r]) {
                ++bad;
            }
        }
    }
    return fail_if(bad != 0, "mtp_pack_fc_input+mtp_split_attn_in");
}

int prepare_and_accept() {
    constexpr int k = 3;
    const std::int32_t anchor = 70003;
    const std::int32_t base   = 1000;
    std::vector<std::int32_t> drafts{37, 7919 + 37, 2 * 7919 + 37};
    void *danchor = nullptr, *ddrafts = nullptr, *dbase = nullptr, *dextent = nullptr,
         *dverify = nullptr, *dpos = nullptr;
    hipMalloc(&danchor, 4);
    hipMalloc(&ddrafts, drafts.size() * 4);
    hipMalloc(&dbase, 4);
    hipMalloc(&dextent, 4);
    hipMalloc(&dverify, (k + 1) * 4);
    hipMalloc(&dpos, (k + 1) * 4);
    hipMemcpy(danchor, &anchor, 4, hipMemcpyHostToDevice);
    hipMemcpy(ddrafts, drafts.data(), drafts.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dbase, &base, 4, hipMemcpyHostToDevice);
    const std::int32_t extent = k;
    hipMemcpy(dextent, &extent, 4, hipMemcpyHostToDevice);
    Tensor t_anchor(danchor, DType::I32, {1});
    Tensor t_drafts(ddrafts, DType::I32, {k});
    Tensor t_base(dbase, DType::I32, {1});
    Tensor t_extent(dextent, DType::I32, {1});
    Tensor t_verify(dverify, DType::I32, {k + 1});
    Tensor t_pos(dpos, DType::I32, {k + 1});
    ops::speculative_prepare_verify_inputs(t_anchor, t_drafts, t_base, t_extent, t_verify, t_pos,
                                           nullptr);
    hipDeviceSynchronize();
    const auto ids  = download<std::int32_t>(dverify, k + 1);
    const auto pos  = download<std::int32_t>(dpos, k + 1);
    int bad         = 0;
    if (ids[0] != anchor) { ++bad; }
    for (int i = 0; i < k; ++i) {
        if (ids[i + 1] != drafts[static_cast<std::size_t>(i)]) { ++bad; }
        if (pos[i] != base + i) { ++bad; }
    }
    if (pos[k] != base + k) { ++bad; }

    std::vector<std::int32_t> targets{drafts[0], drafts[1], 12345, 0};
    void *dtargets = nullptr, *dlen = nullptr, *dacc = nullptr, *dlic = nullptr, *dcount = nullptr,
         *dlogits = nullptr;
    hipMalloc(&dtargets, targets.size() * 4);
    hipMalloc(&dlen, 4);
    hipMalloc(&dacc, 4);
    hipMalloc(&dlic, (k + 1) * 4);
    hipMalloc(&dcount, 4);
    hipMalloc(&dlogits, 8);
    const std::int32_t length0 = 40;
    hipMemcpy(dtargets, targets.data(), targets.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dlen, &length0, 4, hipMemcpyHostToDevice);
    hipMemcpy(danchor, &anchor, 4, hipMemcpyHostToDevice);
    Tensor t_targets(dtargets, DType::I32, {k + 1});
    Tensor t_logits(dlogits, DType::BF16, {1, k + 1});
    Tensor t_len(dlen, DType::I32, {1});
    Tensor t_lic(dlic, DType::I32, {k + 1});
    Tensor t_count(dcount, DType::I32, {1});
    Tensor t_accepted(dacc, DType::I32, {1});
    ops::SamplingConfig cfg{};
    cfg.temperature = 0.0f;
    void* dcfg      = nullptr;
    hipMalloc(&dcfg, sizeof(cfg));
    hipMemcpy(dcfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice);
    WorkspaceArena workspace(256);
    ops::speculative_accept_greedy_drafts(t_targets, t_logits, t_drafts, t_extent, t_len, t_anchor,
                                          t_lic, t_count, t_accepted, 1,
                                          static_cast<const ops::SamplingConfig*>(dcfg), workspace,
                                          nullptr);
    hipDeviceSynchronize();
    const auto licensed = download<std::int32_t>(dlic, k + 1);
    const auto accepted = download<std::int32_t>(dacc, 1);
    const auto length   = download<std::int32_t>(dlen, 1);
    const auto next_tok = download<std::int32_t>(danchor, 1);
    if (accepted[0] != 2) { ++bad; }
    if (licensed[0] != drafts[0] || licensed[1] != drafts[1] || licensed[2] != 12345) { ++bad; }
    if (length[0] != 43) { ++bad; }
    if (next_tok[0] != 12345) { ++bad; }

    std::int32_t map_host[4] = {9, 8, 7, 6};
    void* dmap               = nullptr;
    hipMalloc(&dmap, sizeof(map_host));
    hipMemcpy(dmap, map_host, sizeof(map_host), hipMemcpyHostToDevice);
    std::int32_t ids_in[2] = {1, 3};
    void* dids             = nullptr;
    hipMalloc(&dids, sizeof(ids_in));
    hipMemcpy(dids, ids_in, sizeof(ids_in), hipMemcpyHostToDevice);
    Tensor t_ids(dids, DType::I32, {2});
    ops::proposal_remap_token_ids(t_ids, static_cast<const std::int32_t*>(dmap), 4, nullptr);
    hipDeviceSynchronize();
    const auto remapped = download<std::int32_t>(dids, 2);
    if (remapped[0] != 8 || remapped[1] != 6) { ++bad; }

    return fail_if(bad != 0, "speculative_prepare/accept/remap");
}

int next_round() {
    constexpr int k = 3;
    constexpr int T = 4;
    std::vector<std::int32_t> verify{10, 11, 12, 13};
    std::int32_t anchor = 99, accepted = 2, frontier = 50, budget = 12, licensed = 3, rope = 1;
    void *dverify = nullptr, *danchor = nullptr, *dacc = nullptr, *dfront = nullptr,
         *dbudget = nullptr, *dlic = nullptr, *drope = nullptr, *dalign = nullptr, *dext = nullptr,
         *dpos = nullptr, *dropepos = nullptr, *dvalid = nullptr;
    hipMalloc(&dverify, T * 4);
    hipMalloc(&danchor, 4);
    hipMalloc(&dacc, 4);
    hipMalloc(&dfront, 4);
    hipMalloc(&dbudget, 4);
    hipMalloc(&dlic, 4);
    hipMalloc(&drope, 4);
    hipMalloc(&dalign, T * 4);
    hipMalloc(&dext, 4);
    hipMalloc(&dpos, 8);
    hipMalloc(&dropepos, 8);
    hipMalloc(&dvalid, 8);
    hipMemcpy(dverify, verify.data(), T * 4, hipMemcpyHostToDevice);
    hipMemcpy(danchor, &anchor, 4, hipMemcpyHostToDevice);
    hipMemcpy(dacc, &accepted, 4, hipMemcpyHostToDevice);
    hipMemcpy(dfront, &frontier, 4, hipMemcpyHostToDevice);
    hipMemcpy(dbudget, &budget, 4, hipMemcpyHostToDevice);
    hipMemcpy(dlic, &licensed, 4, hipMemcpyHostToDevice);
    hipMemcpy(drope, &rope, 4, hipMemcpyHostToDevice);
    Tensor t_verify(dverify, DType::I32, {T, 1});
    Tensor t_anchor(danchor, DType::I32, {1});
    Tensor t_acc(dacc, DType::I32, {1});
    Tensor t_front(dfront, DType::I32, {1});
    Tensor t_budget(dbudget, DType::I32, {1});
    Tensor t_lic(dlic, DType::I32, {1});
    Tensor t_rope(drope, DType::I32, {1});
    Tensor t_align(dalign, DType::I32, {T, 1});
    Tensor t_ext(dext, DType::I32, {1});
    Tensor t_pos(dpos, DType::I32, {1, 2});
    Tensor t_ropepos(dropepos, DType::I32, {1, 2});
    Tensor t_valid(dvalid, DType::I32, {1, 2});
    ops::mtp_prepare_next_round(t_verify, t_anchor, t_acc, t_front, t_budget, t_lic, t_rope,
                                t_align, t_ext, t_pos, t_ropepos, t_valid, 128, nullptr);
    hipDeviceSynchronize();
    const auto align = download<std::int32_t>(dalign, T);
    const auto ext   = download<std::int32_t>(dext, 1);
    const auto pos   = download<std::int32_t>(dpos, 2);
    int bad          = 0;
    if (align[0] != 11 || align[1] != 12 || align[2] != 99 || align[3] != 99) { ++bad; }
    const int budget_extent  = std::max(budget - licensed - 1, 0);
    const int context_extent = std::max(128 - frontier - 1, 0);
    const int expected_ext   = std::min(k, std::min(budget_extent, context_extent));
    if (ext[0] != expected_ext) { ++bad; }
    if (pos[0] != frontier || pos[1] != frontier + 1) { ++bad; }
    return fail_if(bad != 0, "mtp_prepare_next_round");
}

}

int main() {
    int failures = 0;
    failures += pack_split();
    failures += prepare_and_accept();
    failures += next_round();
    return failures == 0 ? 0 : 1;
}
