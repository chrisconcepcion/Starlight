#pragma once

#include <functional>
#include <string>
#include <vector>

#include "serve/request.h"

namespace starlight::serve {

struct CompactResult {
    std::vector<ChatTurn> messages;
    int passes                     = 0;
    int before_tokens              = 0;
    int after_tokens               = 0;
};

CompactResult compact_conversation(std::vector<ChatTurn> messages,
                                   int target_tokens,
                                   int window_tokens,
                                   std::function<int(const std::vector<ChatTurn>&)> count,
                                   std::function<std::string(const std::vector<ChatTurn>&)> summarize);

}
