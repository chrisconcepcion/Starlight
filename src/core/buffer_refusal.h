#pragma once

#include <cstdint>
#include <new>
#include <string>

namespace starlight {

class BufferRefusal : public std::bad_alloc {
public:
    BufferRefusal(const char* site, std::uint64_t requested, std::uint64_t cap_or_free,
                  std::uint64_t aux)
        : site_(site), requested_(requested), cap_or_free_(cap_or_free), aux_(aux) {
        message_ = std::string("BufferRefusal[") + site_ + "]: internal bounded buffer refused " +
                   "(NOT host OOM); requested=" + std::to_string(requested_) +
                   " cap_or_free=" + std::to_string(cap_or_free_) +
                   " aux=" + hex16(aux_) +
                   " — measured at throw; aux meaning per src/core/buffer_refusal.h table row '" +
                   site_ + "'";
    }

    const char* what() const noexcept override { return message_.c_str(); }

    [[nodiscard]] const char* site() const noexcept { return site_; }
    [[nodiscard]] std::uint64_t requested() const noexcept { return requested_; }
    [[nodiscard]] std::uint64_t cap_or_free() const noexcept { return cap_or_free_; }
    [[nodiscard]] std::uint64_t aux() const noexcept { return aux_; }

private:
    [[nodiscard]] static std::string hex16(std::uint64_t value) {
        static constexpr char* digits = (char*)"0123456789abcdef";
        std::string out("0x0000000000000000");
        for (int i = 15; i >= 0; --i) {
            out[2 + i] = digits[(value >> (4 * (15 - i))) & 0xF];
        }
        return out;
    }

    const char* site_      = "";
    std::uint64_t requested_   = 0;
    std::uint64_t cap_or_free_ = 0;
    std::uint64_t aux_         = 0;
    std::string message_;
};

}
