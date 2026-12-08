#include "serve/compaction.h"

#include <cassert>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight::serve;
using starlight::ChatRole;

namespace {

ChatTurn text_turn(ChatRole role, const std::string& text) {
    ChatTurn turn;
    turn.role = role;
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.text     = text;
    part.type_raw = "text";
    turn.content.push_back(std::move(part));
    return turn;
}

struct FakeWorld {
    int window            = 1000;
    std::vector<int> segment_tokens;
    int summarize_calls   = 0;

    int count(const std::vector<ChatTurn>& msgs) const {
        std::size_t chars = 0;
        for (const ChatTurn& turn : msgs) {
            for (const ContentPart& part : turn.content) {
                if (part.kind == ContentKind::Text) {
                    chars += part.text.size();
                }
            }
        }
        return static_cast<int>(chars / 4 + 1);
    }

    std::string summarize(std::vector<ChatTurn> segment) {
        ++summarize_calls;
        const int tokens = count(segment);
        segment_tokens.push_back(tokens);
        if (tokens > window) {
            throw std::runtime_error("invariant violated: segment exceeds window");
        }
        return "S";
    }
};

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

}

int main() {
    {
        FakeWorld w;
        auto messages = std::vector<ChatTurn>{text_turn(ChatRole::User, "hello world")};
        const CompactResult r = compact_conversation(
            messages, 100, w.window,
            [&](const auto& m) { return w.count(m); },
            [&](auto m) { return w.summarize(std::move(m)); });
        check(r.passes == 0 && r.messages.size() == 1 && r.after_tokens <= 100, "under-target no-op");
    }

    {
        FakeWorld w;
        std::vector<ChatTurn> messages;
        for (int i = 0; i < 40; ++i) {
            messages.push_back(text_turn(i % 2 ? ChatRole::Assistant : ChatRole::User,
                                         std::string(800, 'x')));
        }
        const int total_before = w.count(messages);
        check(total_before > 5000, "test setup: conversation is large");
        const CompactResult r = compact_conversation(
            messages, 2000, w.window,
            [&](const auto& m) { return w.count(m); },
            [&](auto m) { return w.summarize(std::move(m)); });
        check(r.passes >= 1, "over-target runs passes");
        check(r.after_tokens <= 2000, "final total under target");
        check(!r.messages.empty() && r.messages.front().content.front().text.find(
                  "[Earlier conversation, summarized]") == 0,
              "summary note is first message");
        for (int t : w.segment_tokens) {
            check(t <= w.window, "segment fit the window");
        }
    }

    {
        FakeWorld w;
        std::vector<ChatTurn> messages;
        for (int i = 0; i < 200; ++i) {
            messages.push_back(text_turn(ChatRole::User, std::string(400, 'y')));
        }
        const CompactResult r = compact_conversation(
            messages, 500, w.window,
            [&](const auto& m) { return w.count(m); },
            [&](auto m) { return w.summarize(std::move(m)); });
        check(r.passes >= 3 && r.after_tokens <= 500, "terminates on large conversation");
    }

    {
        FakeWorld w;
        auto messages = std::vector<ChatTurn>{text_turn(ChatRole::User, std::string(8000, 'z'))};
        bool threw = false;
        try {
            compact_conversation(messages, 100, w.window,
                                 [&](const auto& m) { return w.count(m); },
                                 [&](auto m) { return w.summarize(std::move(m)); });
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "single un-splittable message throws");
    }

    if (failures == 0) {
        std::printf("compaction: all checks passed\n");
        return 0;
    }
    std::printf("compaction: %d failures\n", failures);
    return 1;
}
