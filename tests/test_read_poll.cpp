#include "runtime/tp2/read_poll.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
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
using starlight::runtime::tp2::kReadPollDefaultTokens;
using starlight::runtime::tp2::read_is_polled;
using starlight::runtime::tp2::read_poll_threshold;

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string compact(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') { ++i; }
            continue;
        }
        if (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r') { continue; }
        out.push_back(text[i]);
    }
    return out;
}

std::size_t occurrences(const std::string& text, const std::string& needle) {
    std::size_t n = 0;
    for (std::size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) { ++n; }
    return n;
}

void the_setting() {
    check(kReadPollDefaultTokens == 16384, "the default line is 16384 tokens");
    check(read_poll_threshold(nullptr) == kReadPollDefaultTokens, "not set: the default");
    check(read_poll_threshold("") == kReadPollDefaultTokens, "empty: the default");
    check(read_poll_threshold("0") == 0U, "0 is never");
    check(read_poll_threshold("1") == 1U, "1 is every read of more than one chunk");
    check(read_poll_threshold("4096") == 4096U, "4096 is 4096");
    check(read_poll_threshold("16384") == 16384U, "the default written out");
    check(read_poll_threshold("4294967295") == 4294967295U, "the largest line");
    check(read_poll_threshold("4294967296") == kReadPollDefaultTokens, "a number past 32 bits is the default");
    check(read_poll_threshold("99999999999999999999999") == kReadPollDefaultTokens, "a number past 64 bits is the default, and does not wrap around to something small");
    check(read_poll_threshold("abc") == kReadPollDefaultTokens, "words: the default");
    check(read_poll_threshold("12k") == kReadPollDefaultTokens, "a number with a suffix: the default");
    check(read_poll_threshold("-5") == kReadPollDefaultTokens, "a negative number: the default");
    check(read_poll_threshold(" 5") == kReadPollDefaultTokens, "a number with a blank: the default");
    check(read_poll_threshold("0x10") == kReadPollDefaultTokens, "hexadecimal: the default");
}

void the_rule() {
    const std::uint32_t line = kReadPollDefaultTokens, chunk = 2048;
    check(!read_is_polled(true, 100, chunk, line), "a short prompt is read whole");
    check(!read_is_polled(true, line - 1, chunk, line), "one token under the line is read whole");
    check(read_is_polled(true, line, chunk, line), "a read at the line is looked at");
    check(read_is_polled(true, 146000, chunk, line), "the 146-second read of the card is looked at");
    check(!read_is_polled(false, 146000, chunk, line), "no flag, no look (a run that is not a session, a first order that carries none)");
    check(!read_is_polled(true, 146000, chunk, 0U), "the line 0 turns the look off for every read");
    check(!read_is_polled(false, 146000, chunk, 0U), "no flag and no line");
    check(read_is_polled(true, 2049, chunk, 1U), "line 1: a read of two chunks is looked at");
    check(read_is_polled(true, 4096, chunk, 1U), "line 1: a read of exactly two chunks is looked at");
    check(!read_is_polled(true, 2048, chunk, 1U), "line 1: a read of exactly one chunk has no place between chunks");
    check(!read_is_polled(true, 1, chunk, 1U), "line 1: one token");
    check(!read_is_polled(true, 0, chunk, 1U), "line 1: nothing to read");
    check(!read_is_polled(true, 100000, 0U, line), "a chunk of 0 (a read that was not begun) is never looked at");
    check(read_is_polled(true, 20000, 4096, line), "20,000 tokens in chunks of 4096");
    check(!read_is_polled(true, 20000, 65536, line), "a chunk larger than the read: no boundary, no look");
}

void the_runner_uses_it() {
#ifdef STARLIGHT_SOURCE_DIR
    const std::string root   = STARLIGHT_SOURCE_DIR;
    const std::string runner = read_file(root + "/src/runtime/tp2/tp2_backend.cpp");
    const std::string route  = read_file(root + "/src/runtime/tp2/tp_executor_route.h");
    const std::string rounds = read_file(root + "/src/runtime/tp2/tp2_rounds.h");
    check(!runner.empty() && !route.empty() && !rounds.empty(), "the sources were read");
    const std::string run = compact(runner);
    check(runner.find("#include \"runtime/tp2/read_poll.h\"") != std::string::npos, "the runner includes the rule");
    check(occurrences(run, "read_is_polled(") == 1, "the runner asks the rule in ONE place (it asks " + std::to_string(occurrences(run, "read_is_polled(")) + ")");
    check(occurrences(run, "read_poll_threshold(std::getenv(\"STARLIGHT_READ_POLL_TOKENS\"))") == 1, "the line comes from STARLIGHT_READ_POLL_TOKENS, read once");
    check(compact(route).find("hooks.start_cancel=first.cancel;") != std::string::npos, "the route hands the first order's flag to the run");
    check(compact(rounds).find("conststd::atomic<bool>*start_cancel=nullptr;") != std::string::npos, "the hooks of the run carry the flag, null by default");
    check(occurrences(run, "conststd::atomic<bool>*conststart_flag=session_mode?hooks->start_cancel:nullptr;") == 1, "the first chat's flag comes from the hooks of a session, and from nowhere else");
    check(occurrences(run, "prefill_lane(b,start_flag!=nullptr,start_flag)") == 1, "the first chat is read with its flag, and the other rank is told only that there is one");
    check(occurrences(run, "sess_cancel.store(order.kind==SessionOrder::Kind::Begin?order.cancel:nullptr,std::memory_order_release);") == 1, "rank 0 publishes the flag of a Begin order with the order, and of no other");
    check(occurrences(run, "join_admit(j,sess_cancel.load(std::memory_order_acquire)!=nullptr,order.cancel)") == 1, "a joining chat is read with the flag of its order, and both ranks agree that there is one");
    check(occurrences(run, "if(rank==0){read_poll_left.store(cancel!=nullptr&&cancel->load(std::memory_order_acquire)?1:0,std::memory_order_release);}"
                           "sync_bar.arrive_and_wait();"
                           "constboolleft=read_poll_left.load(std::memory_order_acquire)!=0;"
                           "sync_bar.arrive_and_wait();"
                           "if(left){") == 1,
          "the look is on rank 0, published by a barrier, read by both ranks, and a second barrier follows");
    check(occurrences(run, "cancel->load(") == 1, "the flag is looked at in one place");
    check(occurrences(run, "reply.step=session_step(b,false);") == 1, "the first chat of the run, when its read was cut, is answered as a read that is not finished");
    check(occurrences(run, "reply.step=session_step(j,false);") == 3, "a joining chat whose read was cut or is not finished is answered as a read that is not finished (whole, first piece, next piece: " +
                                                                          std::to_string(occurrences(run, "reply.step=session_step(j,false);")) + ")");
    check(occurrences(run, "if(!start_lanes.empty()){mtp_seed_lanes(start_lanes);}") == 1, "no seed for an MTP run whose first chat left");
    check(occurrences(run, "if(!start_lanes.empty()){d2_seed_lanes(start_lanes);}") == 1, "no seed for a DFlash2 run whose first chat left");
    check(occurrences(run, "if(rank==0&&start_gone!=0u){start_abandoned.fetch_or(start_gone,std::memory_order_release);}") == 1, "rank 0 says which first chat left, before the barrier that publishes it");
    check(occurrences(run, "return(((start_free|start_abandoned.load(std::memory_order_acquire))>>b)&1u)!=0u;") == 1, "a lane whose first chat left is a lane that started without a chat, for every place that asks");
#else
    std::printf("SKIP the runner is read only with STARLIGHT_SOURCE_DIR\n");
#endif
}
}

int main() {
    the_setting();
    the_rule();
    the_runner_uses_it();
    std::printf("read_poll: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
