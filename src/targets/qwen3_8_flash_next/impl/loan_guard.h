#pragma once


#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace starlight::flash_next::loanguard {

constexpr std::uint8_t kCanary = 0xA5;

inline std::size_t round_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

inline std::size_t carve_bytes(std::size_t logical, std::size_t guard, std::size_t align) { return round_up(logical + guard, align); }

inline std::size_t run_slots(std::size_t carve, std::size_t slot) { return (carve + slot - 1) / slot; }

inline std::size_t room_after(std::size_t logical, std::size_t run_bytes) { return run_bytes - logical; }

inline bool parse_kib(const char* s, std::size_t* bytes, std::string* why) {
    *bytes = 0;
    if (!s || !s[0] || (s[0] == '0' && !s[1])) return true;
    char* endp = nullptr;
    if (s[0] < '1' || s[0] > '9') {
        *why = "STARLIGHT_FN_LOAN_GUARD wants a number of KiB, 64..16384 (unset = the default zone, 256 KiB; the guard cannot be switched off)";
        return false;
    }
    const unsigned long v = std::strtoul(s, &endp, 10);
    if (*endp != '\0' || v < 1 || v > 16384) {
        *why = "STARLIGHT_FN_LOAN_GUARD wants a number of KiB, 64..16384 (unset = the default zone, 256 KiB; the guard cannot be switched off)";
        return false;
    }
    *bytes = static_cast<std::size_t>(v) << 10;
    return true;
}

constexpr std::size_t kDefaultGuardKib = 256;
constexpr std::size_t kMinGuardKib = 64;
constexpr const char* kUnsafeOffAck = "I_ACCEPT_A_CHIP_FAULT";

inline std::size_t default_guard_kib() {
#if defined(STARLIGHT_FN_GFX1100)
    return kMinGuardKib;
#else
    return kDefaultGuardKib;
#endif
}

constexpr std::size_t kFrontGuardKib = 64;
inline int front_slots(std::size_t slot_bytes) { return slot_bytes == 0 ? 0 : static_cast<int>(((kFrontGuardKib << 10) + slot_bytes - 1) / slot_bytes); }

inline std::size_t room_slots(int n_avail, std::size_t slot_bytes, bool guard_on) {
    if (n_avail <= 0) return 0;
    const int keep = guard_on ? front_slots(slot_bytes) : 0;
    return n_avail > keep ? static_cast<std::size_t>(n_avail - keep) : 0;
}
inline std::size_t front_bytes(std::size_t align) { return round_up(kFrontGuardKib << 10, align); }

inline bool resolve_kib(const char* s, const char* unsafe_ack, std::size_t* bytes, std::string* why) {
    if (!s || !s[0]) {
        *bytes = default_guard_kib() << 10;
        return true;
    }
    if (!parse_kib(s, bytes, why)) return false;
    if (*bytes >= (kMinGuardKib << 10)) return true;
    const bool ack = unsafe_ack && std::strcmp(unsafe_ack, kUnsafeOffAck) == 0;
    if (ack) return true;
    *why = std::string("STARLIGHT_FN_LOAN_GUARD=") + s + " is refused: the crash guard is a requirement, \"0\" or a zone under " + std::to_string(kMinGuardKib) + " KiB is not available to the product; "
           "a speed comparison that must run without it names STARLIGHT_FN_LOAN_GUARD_UNSAFE_OFF=" + kUnsafeOffAck + " as well, and a chip fault is then on it";
    *bytes = 0;
    return false;
}

inline bool zone_inside_run(std::uintptr_t run_at, std::size_t run_bytes, std::uintptr_t at, std::size_t logical, std::size_t guard) {
    return at >= run_at && at + logical + guard <= run_at + run_bytes;
}

inline bool sweep_on_host() {
#if defined(STARLIGHT_FN_GFX1100)
    return true;
#else
    return false;
#endif
}

inline std::size_t sample_bytes(std::size_t guard) {
#if defined(STARLIGHT_FN_GFX1100)
    constexpr std::size_t kSampleBytes = 4096;
    return guard < kSampleBytes ? guard : kSampleBytes;
#else
    return guard;
#endif
}

inline bool zone_clean(const std::uint8_t* p, std::size_t n) {
    std::uint64_t pat;
    std::memset(&pat, kCanary, sizeof pat);
    std::uint64_t acc = 0;
    std::size_t i = 0;
    for (; i + sizeof pat <= n; i += sizeof pat) {
        std::uint64_t w;
        std::memcpy(&w, p + i, sizeof w);
        acc |= w ^ pat;
    }
    for (; i < n; ++i) acc |= static_cast<std::uint64_t>(p[i] ^ kCanary);
    return acc == 0;
}

}
