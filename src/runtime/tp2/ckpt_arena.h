#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace starlight::runtime::tp2 {

struct CkptShare {
    std::uint32_t cap_pages  = 0;
    std::uint32_t used_pages = 0;
};

struct CkptMove {
    std::uint32_t lane  = 0;
    std::uint32_t from  = 0;
    std::uint32_t to    = 0;
    std::uint32_t pages = 0;
};

struct CkptLayout {
    bool ok = false;
    std::string why;
    std::vector<std::uint32_t> offset;
    std::vector<CkptMove> moves;
};

struct CkptLaneNow {
    std::uint32_t cap_pages   = 0;
    std::uint32_t saved_pages = 0;
    bool valid                = false;
};

struct CkptClamp {
    std::vector<CkptShare> share;
    std::uint32_t dropped_mask = 0;
};

[[nodiscard]] inline CkptClamp ckpt_clamp_shares(std::span<const CkptLaneNow> now, std::span<const std::uint32_t> new_caps) {
    CkptClamp out;
    const std::size_t n = now.size();
    out.share.assign(n, CkptShare{});
    for (std::size_t i = 0; i < n && i < new_caps.size() && i < 32; ++i) {
        std::uint32_t used = now[i].valid ? now[i].saved_pages : 0U;
        if (used > new_caps[i]) {
            out.dropped_mask |= 1U << i;
            used = 0;
        }
        out.share[i] = CkptShare{now[i].cap_pages, used};
    }
    return out;
}

[[nodiscard]] inline std::vector<std::uint32_t> ckpt_offsets(std::span<const std::uint32_t> caps) {
    std::vector<std::uint32_t> off(caps.size(), 0U);
    std::uint32_t at = 0;
    for (std::size_t i = 0; i < caps.size(); ++i) {
        off[i] = at;
        at += caps[i];
    }
    return off;
}

[[nodiscard]] inline CkptLayout ckpt_relayout_plan(std::span<const CkptShare> old_share, std::span<const std::uint32_t> new_caps, std::uint32_t arena_pages) {
    CkptLayout out;
    const std::size_t n = old_share.size();
    if (new_caps.size() != n) {
        out.why = "the new layout names " + std::to_string(new_caps.size()) + " lanes and the old one " + std::to_string(n);
        return out;
    }
    std::uint64_t total = 0;
    for (const std::uint32_t c : new_caps) { total += c; }
    if (total > arena_pages) {
        out.why = "the shares add up to " + std::to_string(total) + " pages and the arena has " + std::to_string(arena_pages);
        return out;
    }
    std::vector<std::uint32_t> old_caps(n, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        old_caps[i] = old_share[i].cap_pages;
        if (old_share[i].used_pages > old_share[i].cap_pages) {
            out.why = "lane " + std::to_string(i) + " has " + std::to_string(old_share[i].used_pages) + " saved pages in a share of " + std::to_string(old_share[i].cap_pages);
            return out;
        }
        if (old_share[i].used_pages > new_caps[i]) {
            out.why = "lane " + std::to_string(i) + " has " + std::to_string(old_share[i].used_pages) + " saved pages and its new share is " + std::to_string(new_caps[i]);
            return out;
        }
    }
    const std::vector<std::uint32_t> old_off = ckpt_offsets(old_caps);
    out.offset                               = ckpt_offsets(new_caps);
    for (std::size_t k = n; k-- > 0;) {
        if (old_share[k].used_pages != 0 && out.offset[k] > old_off[k]) {
            out.moves.push_back({static_cast<std::uint32_t>(k), old_off[k], out.offset[k], old_share[k].used_pages});
        }
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (old_share[k].used_pages != 0 && out.offset[k] < old_off[k]) {
            out.moves.push_back({static_cast<std::uint32_t>(k), old_off[k], out.offset[k], old_share[k].used_pages});
        }
    }
    out.ok = true;
    return out;
}

template <class Stage>
inline void ckpt_run_move(const CkptMove& m, std::uint32_t stage_pages, Stage&& stage) {
    const std::uint32_t chunk = stage_pages == 0 ? 1U : stage_pages;
    if (m.to < m.from) {
        for (std::uint32_t done = 0; done < m.pages;) {
            const std::uint32_t n = std::min(chunk, m.pages - done);
            stage(m.from + done, m.to + done, n);
            done += n;
        }
    } else {
        for (std::uint32_t rest = m.pages; rest > 0;) {
            const std::uint32_t n = std::min(chunk, rest);
            stage(m.from + (rest - n), m.to + (rest - n), n);
            rest -= n;
        }
    }
}

}
