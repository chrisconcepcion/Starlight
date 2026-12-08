#include "runtime/tp2/host_kv_mtp_ckpt.h"
#include "runtime/tp2/host_kv_step.h"
#include "runtime/tp2/mtp_stage_set.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;
using starlight::DType;
using starlight::Tensor;

namespace {

int failures = 0;
long long checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

alignas(16) char g_k[64], g_v[64], g_ks[64], g_vs[64], g_kvarn[64], g_hid[64];

LaneCacheEntry good_entry() {
    LaneCacheEntry e;
    e.gdn_ckpt_token_count = 4096;
    e.mtp_ckpt_tokens      = 4096;
    e.mtp_ckpt_valid       = true;
    e.mtp_ckpt_pages       = 8;
    e.mtp_ckpt_pgbytes[0]  = 100;
    e.mtp_ckpt_pgbytes[1]  = 200;
    e.mtp_ckpt_pgbytes[2]  = 10;
    e.mtp_ckpt_pgbytes[3]  = 20;
    e.mtp_ckpt_k.push_back(Tensor(g_k, DType::U8, {64}));
    e.mtp_ckpt_v.push_back(Tensor(g_v, DType::U8, {64}));
    e.mtp_ckpt_kscale.push_back(Tensor(g_ks, DType::U8, {64}));
    e.mtp_ckpt_vscale.push_back(Tensor(g_vs, DType::U8, {64}));
    e.mtp_ckpt_hid        = Tensor(g_hid, DType::U8, {32});
    e.mtp_ckpt_hid_valid  = true;
    e.mtp_ckpt_hid_tokens = 4096;
    return e;
}

bool is_ptr(const FixedRef& r, const void* p) { return r.t.data == p; }

void part_a() {
    check(host_kv_lane_drafter_saved(true, 4096, 4096), "A1 drafter saved: present, equal counts");
    check(!host_kv_lane_drafter_saved(false, 4096, 4096), "A2 drafter not saved: not present");
    check(!host_kv_lane_drafter_saved(true, 4032, 4096), "A3 drafter behind the GDN checkpoint is not saved");
    check(!host_kv_lane_drafter_saved(true, 4160, 4096), "A4 drafter ahead of the GDN checkpoint is not saved");
    check(!host_kv_lane_drafter_saved(true, 0, 0), "A5 no GDN checkpoint (0 tokens) is not saved even if both are 0");
    check(!host_kv_lane_drafter_saved(true, -1, -1), "A6 no GDN checkpoint (-1: the entry default) is not saved even if both are -1");
    check(host_kv_lane_drafter_saved(true, 64, 64), "A7 the smallest checkpoint (one page) is saved");
    check(!host_kv_lane_drafter_saved(false, 0, 0), "A8 nothing present, nothing saved");

    check(host_kv_lane_savable(false, false), "A9 no drafter needed, none saved: savable (every run but the MTP speed's)");
    check(host_kv_lane_savable(false, true), "A10 no drafter needed, one saved: savable");
    check(!host_kv_lane_savable(true, false), "A11 drafter required, none saved: NOT savable (B2)");
    check(host_kv_lane_savable(true, true), "A12 drafter required, one saved: savable");

    check(host_kv_lane_image_usable(false, false), "A13 no drafter needed, image without: usable");
    check(host_kv_lane_image_usable(false, true), "A14 no drafter needed, image with: usable");
    check(!host_kv_lane_image_usable(true, false), "A15 drafter needed, image without: NOT usable (C2)");
    check(host_kv_lane_image_usable(true, true), "A16 drafter needed, image with: usable");
}

void part_b() {
    {
        const MtpCkptSel s = mtp_ckpt_sel_for_lane_image(good_entry());
        check(s.present, "B1 a good entry carries its drafter checkpoint");
        check(s.pages == 8 && s.pgb[0] == 100 && s.pgb[1] == 200 && s.pgb[2] == 10 && s.pgb[3] == 20, "B2 the selection has the entry's pages and page bytes");
        check(s.hid, "B3 the sidecar rides when valid");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_tokens = 4032;
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B4 drafter behind the GDN checkpoint: no drafter part");
        e.mtp_ckpt_tokens = 4160;
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B5 drafter ahead of the GDN checkpoint: no drafter part");
    }
    {
        LaneCacheEntry e = good_entry();
        e.gdn_ckpt_token_count = -1;
        e.mtp_ckpt_tokens      = -1;
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B6 no GDN checkpoint: no drafter part even when both counts are equal");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_valid = false;
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B7 an invalid drafter checkpoint is not carried");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_pages = 0;
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B8 a checkpoint of 0 pages is not carried");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_k.clear();
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B9 a missing code buffer: not carried");
        e = good_entry();
        e.mtp_ckpt_v[0].data = nullptr;
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B10 a null value buffer: not carried");
        e = good_entry();
        e.mtp_ckpt_kscale.clear();
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B11 a scale plane with page bytes but no buffer: not carried");
        e = good_entry();
        e.mtp_ckpt_pgbytes[2] = 0;
        e.mtp_ckpt_pgbytes[3] = 0;
        e.mtp_ckpt_kscale.clear();
        e.mtp_ckpt_vscale.clear();
        check(mtp_ckpt_sel_for_lane_image(e).present, "B12 no scale planes at all (zero page bytes): still carried");
        e = good_entry();
        e.mtp_ckpt_pgbytes[0] = 0;
        check(!mtp_ckpt_sel_for_lane_image(e).present, "B13 a zero-byte code plane: not carried");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_hid_valid = false;
        const MtpCkptSel s   = mtp_ckpt_sel_for_lane_image(e);
        check(s.present && !s.hid, "B14 sidecar not valid: the checkpoint rides without it");
        e = good_entry();
        e.mtp_ckpt_hid.data = nullptr;
        const MtpCkptSel s2 = mtp_ckpt_sel_for_lane_image(e);
        check(s2.present && !s2.hid, "B15 sidecar pointer null: the checkpoint rides without it");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_kvarn_scales.push_back(Tensor(g_kvarn, DType::U8, {64}));
        e.mtp_ckpt_kvarn_heads = 4;
        e.mtp_ckpt_kvarn_chunk = 16;
        const MtpCkptSel s     = mtp_ckpt_sel_for_lane_image(e);
        check(s.present && s.kvarn_heads == 4 && s.kvarn_chunk == 16, "B16 KVarN scales ride with their heads and chunk");
        e.mtp_ckpt_kvarn_heads = 0;
        const MtpCkptSel s2    = mtp_ckpt_sel_from_entry(e);
        check(s2.present && s2.kvarn_heads == 0 && s2.kvarn_chunk == 0, "B17 KVarN scales without heads: not selected");
    }
    {
        HostKVParkedSlotImage im;
        check(!mtp_ckpt_sel_from_image(im).present, "B18 an image without a drafter part selects nothing");
        im.mtp_ckpt_present       = true;
        im.mtp_ckpt_pages         = 3;
        im.mtp_ckpt_pgbytes[0]    = 5;
        im.mtp_ckpt_pgbytes[1]    = 6;
        im.mtp_ckpt_kvarn_heads   = 2;
        im.mtp_ckpt_kvarn_chunk   = 7;
        im.mtp_ckpt_hid_valid     = true;
        const MtpCkptSel s        = mtp_ckpt_sel_from_image(im);
        check(s.present && s.pages == 3 && s.pgb[0] == 5 && s.pgb[1] == 6 && s.pgb[2] == 0 && s.kvarn_heads == 2 && s.kvarn_chunk == 7 && s.hid,
              "B19 an image selects exactly what it recorded");
    }
}

void part_c() {
    const int K = HostKVParkedSlotImage::MtpCkptK, V = HostKVParkedSlotImage::MtpCkptV, KS = HostKVParkedSlotImage::MtpCkptKScale, VS = HostKVParkedSlotImage::MtpCkptVScale;
    const int KV = HostKVParkedSlotImage::MtpCkptKvarnScales, HID = HostKVParkedSlotImage::MtpCkptHid;
    {
        LaneCacheEntry e = good_entry();
        std::vector<FixedRef> out;
        append_mtp_ckpt_refs(e, mtp_ckpt_sel_for_lane_image(e), out);
        check(out.size() == 5, "C1 four planes and the sidecar: five views");
        if (out.size() == 5) {
            check(out[0].kind == K && out[1].kind == V && out[2].kind == KS && out[3].kind == VS && out[4].kind == HID, "C2 the FIXED order: k, v, kscale, vscale, sidecar");
            check(is_ptr(out[0], g_k) && is_ptr(out[1], g_v) && is_ptr(out[2], g_ks) && is_ptr(out[3], g_vs) && is_ptr(out[4], g_hid), "C3 each view starts at its own buffer");
            check(out[0].t.bytes() == 800 && out[1].t.bytes() == 1600 && out[2].t.bytes() == 80 && out[3].t.bytes() == 160, "C4 each plane is pages x page bytes (the used part, not the buffer's 64)");
            check(out[4].t.bytes() == 32, "C5 the sidecar is the sidecar tensor as it is");
        }
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_pgbytes[2] = 0;
        e.mtp_ckpt_pgbytes[3] = 0;
        e.mtp_ckpt_kscale.clear();
        e.mtp_ckpt_vscale.clear();
        std::vector<FixedRef> out;
        append_mtp_ckpt_refs(e, mtp_ckpt_sel_for_lane_image(e), out);
        check(out.size() == 3 && out[0].kind == K && out[1].kind == V && out[2].kind == HID, "C6 a plane with zero page bytes is skipped, the rest keep their order");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_hid_valid = false;
        std::vector<FixedRef> out;
        append_mtp_ckpt_refs(e, mtp_ckpt_sel_for_lane_image(e), out);
        check(out.size() == 4 && out.back().kind == VS, "C7 no sidecar view when the sidecar is not selected");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_kvarn_scales.push_back(Tensor(g_kvarn, DType::U8, {64}));
        e.mtp_ckpt_kvarn_heads = 4;
        e.mtp_ckpt_kvarn_chunk = 16;
        std::vector<FixedRef> out;
        append_mtp_ckpt_refs(e, mtp_ckpt_sel_for_lane_image(e), out);
        check(out.size() == 6, "C8 with KVarN scales: six views");
        if (out.size() == 6) {
            check(out[4].kind == KV && out[5].kind == HID, "C9 the KVarN scales sit after the four planes and before the sidecar");
            check(is_ptr(out[4], g_kvarn) && out[4].t.bytes() == 16u * 4u * 8u, "C10 the KVarN view is chunk x heads x pages bytes");
        }
    }
    {
        std::vector<FixedRef> out;
        append_mtp_ckpt_refs(good_entry(), MtpCkptSel{}, out);
        check(out.empty(), "C11 a selection that is not present adds nothing");
        MtpCkptSel stale;
        stale.pages = 8;
        stale.pgb[0] = 100;
        stale.pgb[1] = 200;
        stale.hid = true;
        append_mtp_ckpt_refs(good_entry(), stale, out);
        check(out.empty(), "C11b a selection that is not present adds nothing even when its other fields are set");
    }
    {
        LaneCacheEntry e   = good_entry();
        const MtpCkptSel s = mtp_ckpt_sel_for_lane_image(e);
        e.mtp_ckpt_v.clear();
        bool threw = false;
        std::vector<FixedRef> out;
        try { append_mtp_ckpt_refs(e, s, out); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "C12 a plane buffer missing at the walk throws");

        e = good_entry();
        e.mtp_ckpt_hid.data = nullptr;
        MtpCkptSel s2 = s;
        s2.hid        = true;
        threw         = false;
        out.clear();
        try { append_mtp_ckpt_refs(e, s2, out); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "C13 a sidecar missing at the walk throws");

        e = good_entry();
        MtpCkptSel s3 = s;
        s3.kvarn_heads = 2;
        s3.kvarn_chunk = 8;
        threw          = false;
        out.clear();
        try { append_mtp_ckpt_refs(e, s3, out); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "C14 KVarN scales selected but the buffer missing at the walk throws");
    }
    {
        LaneCacheEntry e = good_entry();
        e.mtp_ckpt_kvarn_scales.push_back(Tensor(g_kvarn, DType::U8, {64}));
        e.mtp_ckpt_kvarn_heads = 4;
        e.mtp_ckpt_kvarn_chunk = 16;
        const MtpCkptSel cap   = mtp_ckpt_sel_for_lane_image(e);
        HostKVParkedSlotImage im;
        im.mtp_ckpt_present     = cap.present;
        im.mtp_ckpt_pages       = cap.pages;
        for (int t = 0; t < 4; ++t) { im.mtp_ckpt_pgbytes[t] = cap.pgb[t]; }
        im.mtp_ckpt_kvarn_heads = cap.kvarn_heads;
        im.mtp_ckpt_kvarn_chunk = cap.kvarn_chunk;
        im.mtp_ckpt_hid_valid   = cap.hid;
        std::vector<FixedRef> a, b;
        append_mtp_ckpt_refs(e, cap, a);
        append_mtp_ckpt_refs(e, mtp_ckpt_sel_from_image(im), b);
        bool same = a.size() == b.size();
        for (std::size_t i = 0; same && i < a.size(); ++i) { same = a[i].kind == b[i].kind && a[i].t.data == b[i].t.data && a[i].t.bytes() == b[i].t.bytes(); }
        check(same && !a.empty(), "C15 capture and restore walk the same list of views");
    }
}

int admission_limit(int prompt, int max_context, int kv_capacity) { return prompt > max_context ? kv_capacity : max_context; }

void part_d() {
    static_assert(tp2_longest_prompt_tokens(100, 200) == 200, "constexpr, capacity above the window");
    static_assert(tp2_longest_prompt_tokens(300, 200) == 300, "constexpr, window above the capacity");
    check(tp2_longest_prompt_tokens(100, 200) == 200, "D1 the larger of the two: capacity above the window");
    check(tp2_longest_prompt_tokens(300, 200) == 300, "D2 the larger of the two: window above the capacity");
    check(tp2_longest_prompt_tokens(150, 150) == 150, "D3 equal");
    check(tp2_longest_prompt_tokens(0, 0) == 1 && tp2_longest_prompt_tokens(-5, 0) == 1 && tp2_longest_prompt_tokens(1, 0) == 1, "D4 never below 1");
    check(tp2_longest_prompt_tokens(0, 7) == 7 && tp2_longest_prompt_tokens(7, 0) == 7, "D5 one of the two zero");
    check(tp2_longest_prompt_tokens(100, 200, 0) == 200 && tp2_longest_prompt_tokens(100, 200, 150) == 200, "D6 a pool figure below the window changes nothing");
    check(tp2_longest_prompt_tokens(100, 200, 262144) == 262144 && tp2_longest_prompt_tokens(0, 0, 5) == 5, "D7 a shared pool's longest chat is the longest prompt a lane takes (step S3b)");
    const int geoms[][2] = {{32768, 40960}, {65536, 65536}, {131072, 90112}, {4096, 8192}, {200000, 262144}, {128, 64}, {1, 1}};
    for (const auto& g : geoms) {
        const int mc = g[0], kv = g[1];
        const int cap = tp2_longest_prompt_tokens(mc, kv);
        bool never_longer = true;
        int largest       = 0;
        const int probes[] = {0, 1, mc - 1, mc, mc + 1, kv - 1, kv, kv + 1, cap - 1, cap, cap + 1};
        for (const int p : probes) {
            if (p < 0) { continue; }
            const int lim = admission_limit(p, mc, kv);
            if (p <= lim) {
                if (p > cap) { never_longer = false; }
                if (p > largest) { largest = p; }
            }
        }
        check(never_longer, "D6 no admitted prompt is longer than the lane's longest prompt");
        check(largest == cap, "D7 the longest admitted prompt IS the lane's longest prompt");
        check(cap >= mc && cap >= kv, "D8 the number is at least both limits");
    }
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { return {}; }
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string squash(const std::string& s) {
    std::string out;
    bool sp = false;
    for (const char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { sp = true; continue; }
        if (sp && !out.empty()) { out.push_back(' '); }
        sp = false;
        out.push_back(c);
    }
    return out;
}

std::string code_only(const std::string& s) {
    std::string out;
    std::istringstream in(s);
    std::string line;
    while (std::getline(in, line)) {
        std::size_t q = std::string::npos;
        bool in_str   = false;
        for (std::size_t i = 0; i + 1 < line.size(); ++i) {
            if (line[i] == '"' && (i == 0 || line[i - 1] != '\\')) { in_str = !in_str; }
            if (!in_str && line[i] == '/' && line[i + 1] == '/') { q = i; break; }
        }
        out += (q == std::string::npos ? line : line.substr(0, q));
        out.push_back('\n');
    }
    return out;
}

std::size_t count_of(const std::string& hay, const std::string& needle) {
    std::size_t n = 0, p = 0;
    while ((p = hay.find(needle, p)) != std::string::npos) { ++n; p += needle.size(); }
    return n;
}

std::string body_of(const std::string& text, const std::string& sig) {
    const std::size_t a = text.find(sig);
    if (a == std::string::npos) { return {}; }
    const std::size_t b = text.find("\n}\n", a);
    return text.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

void part_e(const std::string& parked_path, const std::string& backend_path, const std::string& limits_path) {
    const std::string parked_raw = read_file(parked_path), backend_raw = read_file(backend_path), limits_raw = read_file(limits_path);
    check(!parked_raw.empty() && !backend_raw.empty() && !limits_raw.empty(), "E0 the three sources can be read");
    if (parked_raw.empty() || backend_raw.empty() || limits_raw.empty()) { return; }

    {
        const std::string body = squash(code_only(body_of(parked_raw, "void restore_lane_image(")));
        check(!body.empty(), "E1 restore_lane_image is found");
        const std::size_t resize = body.find("ensure_mtp_park_buffers(e, mc_res.pages, mc_res.pgb)");
        const std::size_t v      = body.find("e.mtp_ckpt_valid = false;");
        const std::size_t h      = body.find("e.mtp_ckpt_hid_valid = false;");
        const std::size_t sd     = body.find("e.mtp_ckpt_seed_valid = false;");
        check(resize != std::string::npos, "E2 the lane restore sizes the drafter buffers");
        check(v != std::string::npos && v < resize, "E3 B1: mtp_ckpt_valid is cleared BEFORE the buffers are resized");
        check(h != std::string::npos && h < resize, "E4 B1: mtp_ckpt_hid_valid is cleared BEFORE the buffers are resized");
        check(sd != std::string::npos && sd < resize, "E5 B1: mtp_ckpt_seed_valid is cleared BEFORE the buffers are resized");
        const std::size_t kvarn = body.find("ensure_mtp_park_kvarn_scales(e,");
        const std::size_t hid   = body.find("ensure_mtp_ckpt_hid(e)");
        check(kvarn != std::string::npos && v < kvarn && h < kvarn && sd < kvarn, "E6 B1: all three flags are down before the KVarN scale buffer is sized");
        check(hid != std::string::npos && v < hid && h < hid && sd < hid, "E7 B1: all three flags are down before the sidecar is sized");
        const std::size_t guard = body.find("if (mc_res.present) {");
        check(guard != std::string::npos && guard < v, "E8 B1: the early clear sits inside the branch of an image that has a drafter part");
    }
    {
        const std::size_t def = squash(code_only(parked_raw)).find("HostKVParkedSlotImage& out, bool require_drafter) {");
        check(def != std::string::npos, "E9 capture_lane_image takes require_drafter");
        const std::string all = squash(code_only(parked_raw));
        const std::size_t sel = all.find("const MtpCkptSel mc_cap = mtp_ckpt_sel_for_lane_image(e);", def);
        const std::size_t rule = all.find("if (!host_kv_lane_savable(require_drafter, mc_cap.present)) { return HostKVArena::npos; }", def);
        check(sel != std::string::npos, "E10 B2: the capture takes the lane's selection (token counts equal) and no other");
        check(rule != std::string::npos && sel != std::string::npos && sel < rule, "E11 B2: the capture refuses with the ONE rule, after the selection");
    }
    {
        const std::string b = squash(code_only(backend_raw));
        check(b.find("drafter_ok") == std::string::npos, "E12 B2: the runner has no drafter rule of its own (drafter_ok is gone)");
        check(count_of(b, "net.find_best_lane(prompt, mtp_run)") == 2, "E13 C2: both finds of the lane step ask for the drafter on the MTP speed");
        check(count_of(b, "net.holds_lane_checkpoint(entry.cached_tokens, entry.gdn_ckpt_token_count, mtp_run)") == 1, "E14 C2: the held-copy test asks for the drafter on the MTP speed");
        check(count_of(b, "/*drop_superseded=*/true, static_cast<int>(b), /*require_drafter=*/mtp_run)") == 1, "E15 B2: the lane park of the lane step is asked with require_drafter = mtp_run");
        check(b.find("bool host_kv_lane_image_usable") == std::string::npos && count_of(b, "host_kv_lane_image_usable(need_drafter,") == 2, "E18 C2: the two lookups of a saved lane use the one usable rule");
        const std::size_t park_at  = b.find("void park(TpRankState& st, cudaStream_t s, int rank,");
        const std::size_t guard_at = b.find("if (require_drafter && (park_lane >= st.lane_cache.size() || !starlight::runtime::tp2::host_kv_lane_savable(true, starlight::runtime::tp2::mtp_ckpt_sel_for_lane_image(st.lane_cache[park_lane]).present))) { return; }", park_at);
        const std::size_t drop_at  = b.find("if (drop_superseded) {", park_at);
        const std::size_t evict_at = b.find("while (entries.size() >= max_entries) {", park_at);
        const std::size_t cap_at   = b.find("const auto capture = [&](HostKVParkedSlotImage& out_img) {", park_at);
        check(park_at != std::string::npos && guard_at != std::string::npos, "E24 B2: park refuses a lane without a drafter part with the one rule and the lane's own selection");
        check(guard_at != std::string::npos && drop_at != std::string::npos && evict_at != std::string::npos && cap_at != std::string::npos && guard_at < drop_at && guard_at < evict_at && guard_at < cap_at,
              "E25 B2: park refuses BEFORE it drops the chat's older copies, evicts a saved chat or captures anything (a refusal comes before its side effects)");
        check(count_of(b, "tp2_longest_prompt_tokens(") == 2, "E19 B3 c: both prompt-length sites call tp2_longest_prompt_tokens");
        check(b.find("std::max({1, o.max_context, o.kv_capacity})") == std::string::npos &&
                  b.find("std::max({1, backend.options().max_context, backend.options().kv_capacity})") == std::string::npos,
              "E20 B3 c: neither site keeps its own expression");
        check(b.find("tp2_longest_prompt_tokens(o.max_context, o.kv_capacity, tp2_options_pool_geometry(o).shared ?") != std::string::npos &&
                  b.find("mtp_read_cap = tp2_longest_prompt_tokens(backend.options().max_context, backend.options().kv_capacity, backend.pool_geometry().shared ?") != std::string::npos,
              "E21 B3 c: the arena's prompt term and the read set's cap take the same two options and the same longest chat of a shared pool (step S3b)");
    }
    {
        const std::string b = squash(code_only(backend_raw));
        check(b.find(".backend_pool_pages = st.mtp_pool_shared ? st.pool_pages : 0U") != std::string::npos &&
                  b.find("KvLanePages{want_eff, st.mtp_pool_shared ? want_eff : 0U}") != std::string::npos,
              "S3b-1 the take plans the guessing head's pool with the text pool when the MTP speed shares it");
        check(b.find("l.held_backend = st.mtp_pool_shared ? lane_pool_mtp_alloc(st, i).page_entitlement() : 0U;") != std::string::npos,
              "S3b-2 a lane's held pages in the guessing head's pool are its allocation's own entitlement");
        const std::size_t take_at = b.find("[[nodiscard]] static bool lane_pool_take_begin(");
        const std::size_t end_at  = b.find("static void lane_pool_take_end(");
        check(take_at != std::string::npos && end_at != std::string::npos && take_at < end_at, "S3b-3 the take and the give-back are where the test expects them");
        const std::size_t relayout_in_take = b.find("mtp_arena_relayout(st, s, rank);", take_at);
        const std::size_t relayout_in_end  = b.find("mtp_arena_relayout(st, s, rank);", end_at);
        check(relayout_in_take != std::string::npos && relayout_in_take < end_at && relayout_in_end != std::string::npos,
              "S3b-4 the saved drafter pages are laid out again after a take and after a give-back (the lanes' shares moved)");
        const std::size_t grow_at = b.find("a.materialize_pages(target, s);", b.find("lane_pool_mtp_alloc(st, i);", take_at));
        check(grow_at != std::string::npos && relayout_in_take > grow_at, "S3b-5 the layout comes after the guessing head's pages have been taken");
        const std::size_t ens_k = b.find("void ensure_mtp_park_buffers(LaneCacheEntry& entry, int pages, const std::size_t (&pgb)[4]) {");
        const std::size_t ens_s = b.find("void ensure_mtp_park_kvarn_scales(LaneCacheEntry& entry, int pages, int heads, std::size_t chunk) {");
        check(ens_k != std::string::npos && b.find("if (entry.mtp_ckpt_in_arena) {", ens_k) != std::string::npos && b.find("if (entry.mtp_ckpt_in_arena) {", ens_k) < b.find("cudaMalloc", ens_k),
              "S3b-6 ensure_mtp_park_buffers decides for an arena lane before it can cudaMalloc or cudaFree");
        check(ens_s != std::string::npos && b.find("if (entry.mtp_ckpt_in_arena) {", ens_s) != std::string::npos && b.find("if (entry.mtp_ckpt_in_arena) {", ens_s) < b.find("cudaMalloc", ens_s),
              "S3b-7 ensure_mtp_park_kvarn_scales decides for an arena lane before it can cudaMalloc or cudaFree");
        check(count_of(b, "CUDA_CHECK(cudaMalloc(&a.plane[t], bytes));") == 1 && count_of(b, "mtp_arena_boot(*state, rank,") == 1, "S3b-8 the arena is allocated once, in make_rank");
    }
    {
        const std::string e = squash(code_only(limits_raw));
        check(e.find("return w.pooled ? w.kv_capacity : (prompt_tokens > w.max_context ? w.kv_capacity : w.max_context);") != std::string::npos,
              "E22 B3 c: the admission limit is still `prompt > max_context ? kv_capacity : max_context` on a server that is not pooled (part D models it)");
    }
}

void part_f(const std::string& parked_path, const std::string& backend_path, const std::string& engine_path, const std::string& plan_path) {
    const auto has = [](const char* text, const char* part) { return std::string(text).find(part) != std::string::npos; };
    const char* t = starlight::runtime::tp2::host_kv_capture_refused_text();
    check(has(t, "cache state went empty (guard/capture race)") && has(t, "no drafter checkpoint"), "F1 an empty capture says its two causes (the race, the lane of the MTP speed without a drafter checkpoint)");
    check(!has(t, "does not exist yet") && !has(t, "KVarN"), "F2 ... and no cache is said to be missing its lane copy (the KVarN cache has one since 7 Nov 2026)");
    const std::string b = read_file(backend_path);
    check(!b.empty(), "F6 the runner's source can be read");
    const std::string code = squash(code_only(b));
    check(code.find("host_kv_capture_refused_text()") != std::string::npos, "F7 the park's line takes its words from the function");
    check(code.find("does not exist yet") == std::string::npos, "F8 ... and the runner does not say that a lane copy of the KVarN cache is missing");
    check(code.find("guard/capture race") == std::string::npos, "F9 the runner no longer spells the race into the line itself");
    {
        const std::size_t lane_guard = code.find("if (kvarn_batched && prefix_len > 0 && kvarn_unaligned_gdn_only_restore( prefix_len, snap_restore && entry.kvarn_prefix_snap.token_count == prefix_len,");
        const std::size_t lane_full  = code.find("full_hit = (prefix_len == plen);", lane_guard == std::string::npos ? 0 : lane_guard);
        check(lane_guard != std::string::npos, "G1 the lanes ask kvarn_unaligned_gdn_only_restore for a KVarN restore (exact snapshot = the restored snapshot at the restore point)");
        check(lane_guard != std::string::npos && lane_full != std::string::npos && lane_guard < lane_full, "G2 ... before the lane takes its restore as a full hit or not");
        const std::size_t lane_zero = code.find("prefix_len = 0; snap_restore = false; }", lane_guard == std::string::npos ? 0 : lane_guard);
        check(lane_zero != std::string::npos && lane_full != std::string::npos && lane_zero < lane_full, "G3 ... and a refused restore is a cold read (prefix 0, no snapshot restore)");
        check(code.find("snap_rt.token_count - prefix_len < 64") == std::string::npos && code.find("bsnap.token_count - prefix_len < 64") == std::string::npos, "G7 no restore site spells the partial-snapshot rule out any more");
        std::size_t n = 0, at = 0;
        while ((at = code.find("!snap_restore && entry.gdn_ckpt_valid && prefix_len == static_cast<int>(entry.gdn_ckpt_token_count) && entry.snap_has_mtp == mtp,", at)) != std::string::npos) { ++n; ++at; }
        check(n == 2, "G8 the lane's restore and its guard take the partial snapshot from one function with the same source (twice)");
    }
    {
        using starlight::runtime::tp2::host_kv_lane_pages_committed;
        check(host_kv_lane_pages_committed(13312, 13400) && host_kv_lane_pages_committed(64, 66), "H0a a checkpoint with two or more tokens after it is a committed page");
        check(!host_kv_lane_pages_committed(64, 65) && !host_kv_lane_pages_committed(64, 64) && !host_kv_lane_pages_committed(128, 100) && !host_kv_lane_pages_committed(0, 5000), "H0b one token after it, none, past the ledger and an empty checkpoint are not");
        const std::string pk = squash(code_only(read_file(parked_path)));
        check(!pk.empty(), "H1 the RAM copy's source can be read");
        check(pk.find("layer_view(0).dtype == DType::KVARN_K4V2 && !host_kv_lane_pages_committed(ckpt, e.cached_tokens.size())) { return HostKVArena::npos; }") != std::string::npos,
              "H2 the capture of a lane on the KVarN cache asks host_kv_lane_pages_committed for its checkpoint (the ledger after the checkpoint)");
        check(pk.find("lane_page_plans(st, lane, pages, plans);") != std::string::npos && pk.find("lane_page_plans(st, lane, image.committed_pages, plans);") != std::string::npos,
              "H3 the plans of the capture and of the restore are one function, with no refusal of its own");
        check(pk.find("committed_pages >= pages") == std::string::npos, "H4 no part of the lane copy reads a workspace's committed_pages counter");
    }
    const std::string e = squash(code_only(read_file(engine_path))), p = squash(code_only(read_file(plan_path)));
    check(e.find("rc.planner.kvarn_keeps_whole = cut_kvarn_keeps_whole_prompt(is_kvarn_storage(options.kv_cache), options.speculative.backend != SpeculativeBackend::None);") != std::string::npos &&
          p.find("plan.cache_prefix_tokens = cut_request_cache_prefix(prompt.stable_prefix_tokens, prompt.ids.size(), kvarn_keeps_whole);") != std::string::npos,
          "F13 the engine cuts the KVarN tier for the Fast and the MTP speed (any speed with guessed words); only the plain runner keeps the whole prompt");
}

}

int main(int argc, char** argv) {
    std::string parked, backend, engine, plan, limits;
    if (argc >= 6) {
        parked = argv[1];
        backend = argv[2];
        engine = argv[3];
        plan = argv[4];
        limits = argv[5];
    } else {
#ifdef STARLIGHT_SOURCE_DIR
        const std::string dir = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/";
        parked  = dir + "host_kv_parked.cpp";
        backend = dir + "tp2_backend.cpp";
        engine  = dir + "tp_engine.cpp";
        plan    = dir + "tp_qwen_plan.h";
        limits  = dir + "request_limits.h";
#else
        std::printf("FAIL no source paths: give host_kv_parked.cpp, tp2_backend.cpp, tp_engine.cpp, tp_qwen_plan.h and request_limits.h as arguments\n");
        return 1;
#endif
    }
    const auto run = [](const char* name, auto&& fn) {
        try { fn(); } catch (const std::exception& ex) { check(false, (std::string(name) + " threw: " + ex.what()).c_str()); }
    };
    run("part A", [] { part_a(); });
    run("part B", [] { part_b(); });
    run("part C", [] { part_c(); });
    run("part D", [] { part_d(); });
    run("part E", [&] { part_e(parked, backend, limits); });
    run("part F", [&] { part_f(parked, backend, engine, plan); });
    std::printf("%lld checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
