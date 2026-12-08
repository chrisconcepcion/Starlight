#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace starlight::runtime {

enum class ChatPhase : std::uint8_t { Idle, Reading, Writing };

struct ChatWork {
    std::uint32_t lane              = 0;
    ChatPhase phase                 = ChatPhase::Idle;
    std::uint32_t read_left         = 0;
    std::uint32_t read_us_per_token = 1000;
    std::uint32_t weight_permille   = 1000;
    std::uint64_t vruntime          = 0;
    std::uint64_t arrival           = 0;
};

struct SchedulerConfig {
    std::uint32_t target_piece_us  = 500'000;
    std::uint32_t min_piece_tokens = 128;
    std::uint32_t max_piece_tokens = 1024;
    std::uint32_t piece_alignment  = 64;
    std::uint32_t write_lead_us    = 500'000;
    std::uint32_t first_read_us_per_token = 0;
};

enum class UnitKind : std::uint8_t { None, ReadPiece, WriteRound };

struct Unit {
    UnitKind kind        = UnitKind::None;
    std::uint32_t lane   = 0;
    std::uint32_t tokens = 0;
};

[[nodiscard]] constexpr bool has_work(const ChatWork& c) noexcept { return c.phase != ChatPhase::Idle; }

[[nodiscard]] constexpr std::uint32_t piece_tokens(const ChatWork& c, const SchedulerConfig& cfg) noexcept {
    if (c.read_left == 0) { return 0; }
    const std::uint32_t per   = std::max<std::uint32_t>(1U, c.read_us_per_token);
    std::uint32_t t           = cfg.target_piece_us / per;
    t                         = std::clamp(t, cfg.min_piece_tokens, cfg.max_piece_tokens);
    const std::uint32_t align = std::max<std::uint32_t>(1U, cfg.piece_alignment);
    t -= t % align;
    if (t == 0) { t = align; }
    return std::min(t, c.read_left);
}

[[nodiscard]] constexpr bool runs_before(const ChatWork& a, const ChatWork& b) noexcept {
    if (a.vruntime != b.vruntime) { return a.vruntime < b.vruntime; }
    if (a.arrival != b.arrival) { return a.arrival < b.arrival; }
    return a.lane < b.lane;
}

[[nodiscard]] constexpr std::uint64_t scaled_charge(std::uint64_t unit_us, std::uint32_t weight_permille) noexcept {
    return unit_us * 1000ULL / std::max<std::uint32_t>(1U, weight_permille);
}

[[nodiscard]] inline Unit choose_unit(std::span<const ChatWork> chats, const SchedulerConfig& cfg) noexcept {
    const ChatWork* best   = nullptr;
    const ChatWork* writer = nullptr;
    std::uint64_t writers  = 0;
    for (const ChatWork& c : chats) {
        if (!has_work(c)) { continue; }
        if (best == nullptr || runs_before(c, *best)) { best = &c; }
        if (c.phase == ChatPhase::Writing) {
            ++writers;
            if (writer == nullptr || runs_before(c, *writer)) { writer = &c; }
        }
    }
    if (best == nullptr) { return {}; }
    if (best->phase == ChatPhase::Reading) {
        if (writer != nullptr && cfg.write_lead_us > cfg.target_piece_us) {
            const std::uint64_t allowance = scaled_charge((cfg.write_lead_us - cfg.target_piece_us) / writers, writer->weight_permille);
            if (writer->vruntime - best->vruntime < allowance) { return Unit{UnitKind::WriteRound, writer->lane, 0}; }
        }
        return Unit{UnitKind::ReadPiece, best->lane, piece_tokens(*best, cfg)};
    }
    return Unit{UnitKind::WriteRound, best->lane, 0};
}

inline void charge_read(ChatWork& c, std::uint64_t unit_us) noexcept { c.vruntime += scaled_charge(unit_us, c.weight_permille); }

inline void charge_round(std::span<ChatWork> chats, std::uint64_t unit_us) noexcept {
    std::uint64_t writers = 0;
    for (const ChatWork& c : chats) { writers += (c.phase == ChatPhase::Writing) ? 1 : 0; }
    if (writers == 0) { return; }
    const std::uint64_t each = unit_us / writers;
    for (ChatWork& c : chats) {
        if (c.phase == ChatPhase::Writing) { c.vruntime += scaled_charge(each, c.weight_permille); }
    }
}

inline constexpr std::uint64_t kArrivalLeadUs = 500'000;

inline void on_work_arrives(std::span<ChatWork> chats, std::size_t i, std::uint64_t lead_us = kArrivalLeadUs) noexcept {
    bool any            = false;
    std::uint64_t least = 0;
    for (std::size_t j = 0; j < chats.size(); ++j) {
        if (j == i || !has_work(chats[j])) { continue; }
        least = any ? std::min(least, chats[j].vruntime) : chats[j].vruntime;
        any   = true;
    }
    if (any) {
        chats[i].vruntime = std::min(std::max(chats[i].vruntime, least), least + lead_us);
    } else {
        for (std::size_t j = 0; j < chats.size(); ++j) {
            if (j != i) { chats[j].vruntime = std::min(chats[j].vruntime, chats[i].vruntime); }
        }
    }
}

}
