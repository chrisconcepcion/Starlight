#include "serve/compaction.h"

#include <algorithm>
#include <stdexcept>

namespace starlight::serve {
namespace {

constexpr int kMaxPasses          = 64;
constexpr double kChunkFraction   = 0.65;
constexpr const char* kSummaryTag = "[Earlier conversation, summarized] ";

std::size_t turn_chars(const ChatTurn& turn) {
    std::size_t n = 0;
    for (const ContentPart& part : turn.content) {
        if (part.kind == ContentKind::Text) {
            n += part.text.size();
        }
    }
    for (const ToolCall& call : turn.tool_calls) {
        n += call.name.size() + call.arguments_json.size();
    }
    return n;
}

std::size_t list_chars(const std::vector<ChatTurn>& messages) {
    std::size_t n = 0;
    for (const ChatTurn& turn : messages) {
        n += turn_chars(turn);
    }
    return n;
}

}

CompactResult compact_conversation(std::vector<ChatTurn> messages,
                                   int target_tokens,
                                   int window_tokens,
                                   std::function<int(const std::vector<ChatTurn>&)> count,
                                   std::function<std::string(const std::vector<ChatTurn>&)> summarize) {
    if (window_tokens <= 0) {
        throw std::invalid_argument("compaction: window_tokens must be positive");
    }
    CompactResult out;
    if (messages.empty()) {
        return out;
    }
    out.before_tokens = count(messages);
    int total = out.before_tokens;
    if (total <= target_tokens) {
        out.messages   = std::move(messages);
        out.after_tokens = total;
        return out;
    }

    while (total > target_tokens && out.passes < kMaxPasses) {
        const double chars_per_token =
            std::max(1.0, static_cast<double>(list_chars(messages)) / total);
        const std::size_t chunk_budget_chars = static_cast<std::size_t>(
            kChunkFraction * window_tokens * chars_per_token);

        std::size_t i   = 0;
        std::size_t used = 0;
        while (i + 1 < messages.size()) {
            const std::size_t c = turn_chars(messages[i]);
            if (used + c > chunk_budget_chars && i > 0) {
                break;
            }
            used += c;
            ++i;
        }
        if (i == 0) {
            throw std::invalid_argument(
                "compaction: the first message alone exceeds the chunk budget — it cannot be "
                "split at message boundaries");
        }

        auto segment = std::vector<ChatTurn>(messages.begin(), messages.begin() + i);
        const int segment_tokens = count(segment);
        if (segment_tokens > window_tokens) {
            throw std::invalid_argument(
                "compaction: a " + std::to_string(i) + "-message segment is " +
                std::to_string(segment_tokens) + " tokens, exceeding the window of " +
                std::to_string(window_tokens) + " — cannot compact this far");
        }

        const std::string summary = summarize(std::move(segment));
        messages.erase(messages.begin(), messages.begin() + i);

        ChatTurn note;
        note.role     = ChatRole::User;
        ContentPart part;
        part.kind     = ContentKind::Text;
        part.text     = std::string(kSummaryTag) + summary;
        note.content.push_back(std::move(part));
        messages.insert(messages.begin(), std::move(note));

        ++out.passes;
        total = count(messages);
    }

    if (total > target_tokens) {
        throw std::invalid_argument(
            "compaction did not converge after " + std::to_string(out.passes) +
            " passes (" + std::to_string(total) + " tokens remain, target " +
            std::to_string(target_tokens) + ")");
    }

    out.messages     = std::move(messages);
    out.after_tokens = total;
    return out;
}

}
