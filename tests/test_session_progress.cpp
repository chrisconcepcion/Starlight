#include "runtime/tp2/session_progress.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
int g_checks = 0;
int g_failed = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::printf("FAIL %s\n", what.c_str());
    }
}
using starlight::runtime::tp2::kSessionUnreported;
using starlight::runtime::tp2::session_step_tokens;

void a_chat_read_in_pieces() {
    std::uint32_t reported = kSessionUnreported;
    const std::uint32_t prompt = 35818, restored = 32256;
    std::uint64_t total = 0;
    const std::uint32_t begin = session_step_tokens(reported, restored, prompt, restored);
    check(begin == 0, "the begin of a read reports nothing read (it reports " + std::to_string(begin) + ")");
    total += begin;
    std::uint32_t cursor = restored;
    int pieces           = 0;
    while (cursor + 512 < prompt) {
        cursor += 512;
        const std::uint32_t step = session_step_tokens(reported, cursor, prompt, restored);
        check(step == 512, "a piece of 512 tokens reports 512 (piece " + std::to_string(pieces) + " reports " + std::to_string(step) + ")");
        total += step;
        ++pieces;
    }
    const std::uint32_t last = session_step_tokens(reported, prompt, prompt, restored);
    total += last;
    check(last == prompt - cursor, "the last piece reports what is left (" + std::to_string(last) + " against " + std::to_string(prompt - cursor) + ")");
    check(total == prompt - restored, "the steps add up to the prompt less what the lane gave back (" + std::to_string(total) + " against " + std::to_string(prompt - restored) + ")");
    check(pieces == 6, "six full pieces then the last one (the read of 3,562 tokens)");
}

void a_chat_read_whole() {
    std::uint32_t reported = kSessionUnreported;
    check(session_step_tokens(reported, 5000, 5000, 0) == 5000, "a chat read whole from nothing reports its prompt");
    reported = kSessionUnreported;
    check(session_step_tokens(reported, 5000, 5000, 4096) == 904, "a chat read whole after a restore reports what it read, not what the lane gave back");
    check(session_step_tokens(reported, 5000, 5000, 4096) == 0, "a read that was told complete reports nothing more");
}

void edges() {
    std::uint32_t reported = kSessionUnreported;
    check(session_step_tokens(reported, 100, 100, 5000) == 0, "a restore longer than the prompt reads nothing");
    check(reported == 100, "and what the executor was told never goes beyond the prompt (" + std::to_string(reported) + ")");
    reported = kSessionUnreported;
    check(session_step_tokens(reported, 9000, 100, 0) == 100, "a cursor beyond the prompt is the prompt");
    reported = kSessionUnreported;
    check(session_step_tokens(reported, 0, 0, 0) == 0, "an empty prompt reads nothing");
    reported = 300;
    check(session_step_tokens(reported, 200, 1000, 0) == 0 && reported == 300, "a cursor that went back reports nothing and does not move what was told");
    reported = kSessionUnreported;
    check(session_step_tokens(reported, 512, 2000, 0) == 512 && session_step_tokens(reported, 1024, 2000, 0) == 512, "a new chat is told from its own start");
}
}

int main() {
    a_chat_read_in_pieces();
    a_chat_read_whole();
    edges();
    std::printf("session_progress: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
