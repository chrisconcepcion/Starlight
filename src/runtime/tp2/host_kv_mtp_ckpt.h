#pragma once

#include "core/tensor.h"
#include "runtime/tp2/host_kv_parked.h"
#include "runtime/tp2/host_kv_step.h"
#include "runtime/tp2/lane_cache_entry.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::runtime::tp2 {

struct FixedRef {
    int kind;
    Tensor t;
};

struct MtpCkptSel {
    bool present = false;
    std::int32_t pages = 0;
    std::size_t pgb[4] = {0, 0, 0, 0};
    std::int32_t kvarn_heads = 0;
    std::size_t kvarn_chunk = 0;
    bool hid = false;
};

inline MtpCkptSel mtp_ckpt_sel_from_entry(const LaneCacheEntry& e) {
    MtpCkptSel s;
    if (!e.mtp_ckpt_valid || e.mtp_ckpt_pages <= 0) { return s; }
    const std::vector<Tensor>* bufs[4] = {&e.mtp_ckpt_k, &e.mtp_ckpt_v, &e.mtp_ckpt_kscale, &e.mtp_ckpt_vscale};
    for (int t = 0; t < 4; ++t) {
        s.pgb[t] = e.mtp_ckpt_pgbytes[t];
        if (s.pgb[t] != 0 && (bufs[t]->empty() || bufs[t]->front().data == nullptr)) { return s; }
    }
    if (s.pgb[0] == 0 || s.pgb[1] == 0) { return s; }
    s.pages = e.mtp_ckpt_pages;
    if (!e.mtp_ckpt_kvarn_scales.empty() && e.mtp_ckpt_kvarn_scales.front().data != nullptr &&
        e.mtp_ckpt_kvarn_heads > 0 && e.mtp_ckpt_kvarn_chunk > 0) {
        s.kvarn_heads = e.mtp_ckpt_kvarn_heads;
        s.kvarn_chunk = e.mtp_ckpt_kvarn_chunk;
    }
    s.hid     = e.mtp_ckpt_hid_valid && e.mtp_ckpt_hid.data != nullptr;
    s.present = true;
    return s;
}

inline MtpCkptSel mtp_ckpt_sel_from_image(const HostKVParkedSlotImage& im) {
    MtpCkptSel s;
    if (!im.mtp_ckpt_present) { return s; }
    s.present     = true;
    s.pages       = im.mtp_ckpt_pages;
    for (int t = 0; t < 4; ++t) { s.pgb[t] = im.mtp_ckpt_pgbytes[t]; }
    s.kvarn_heads = im.mtp_ckpt_kvarn_heads;
    s.kvarn_chunk = im.mtp_ckpt_kvarn_chunk;
    s.hid         = im.mtp_ckpt_hid_valid;
    return s;
}

inline void append_mtp_ckpt_refs(const LaneCacheEntry& e, const MtpCkptSel& mc, std::vector<FixedRef>& out) {
    if (!mc.present) { return; }
    const std::vector<Tensor>* bufs[4] = {&e.mtp_ckpt_k, &e.mtp_ckpt_v, &e.mtp_ckpt_kscale, &e.mtp_ckpt_vscale};
    const int kinds[4] = {HostKVParkedSlotImage::MtpCkptK, HostKVParkedSlotImage::MtpCkptV,
                          HostKVParkedSlotImage::MtpCkptKScale, HostKVParkedSlotImage::MtpCkptVScale};
    for (int t = 0; t < 4; ++t) {
        if (mc.pgb[t] == 0) { continue; }
        if (bufs[t]->empty() || bufs[t]->front().data == nullptr) {
            throw std::runtime_error("host_kv_parked: drafter checkpoint buffer missing (plane " + std::to_string(t) + ")");
        }
        out.push_back({kinds[t], Tensor(bufs[t]->front().data, DType::U8,
                                        {static_cast<std::int32_t>(mc.pgb[t] * static_cast<std::size_t>(mc.pages))})});
    }
    if (mc.kvarn_heads > 0 && mc.kvarn_chunk > 0) {
        if (e.mtp_ckpt_kvarn_scales.empty() || e.mtp_ckpt_kvarn_scales.front().data == nullptr) {
            throw std::runtime_error("host_kv_parked: drafter checkpoint kvarn scale buffer missing");
        }
        out.push_back({HostKVParkedSlotImage::MtpCkptKvarnScales,
                       Tensor(e.mtp_ckpt_kvarn_scales.front().data, DType::U8,
                              {static_cast<std::int32_t>(mc.kvarn_chunk * static_cast<std::size_t>(mc.kvarn_heads) *
                                                         static_cast<std::size_t>(mc.pages))})});
    }
    if (mc.hid) {
        if (e.mtp_ckpt_hid.data == nullptr) { throw std::runtime_error("host_kv_parked: drafter checkpoint sidecar missing"); }
        out.push_back({HostKVParkedSlotImage::MtpCkptHid, e.mtp_ckpt_hid});
    }
}

inline MtpCkptSel mtp_ckpt_sel_for_lane_image(const LaneCacheEntry& e) {
    MtpCkptSel s = mtp_ckpt_sel_from_entry(e);
    if (!host_kv_lane_drafter_saved(s.present, e.mtp_ckpt_tokens, e.gdn_ckpt_token_count)) { s = MtpCkptSel{}; }
    return s;
}

}
