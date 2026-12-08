#include "starlight/engine.h"

#include <type_traits>

static_assert(std::is_move_constructible_v<starlight::PreparedPrompt>);
static_assert(!std::is_copy_constructible_v<starlight::PreparedPrompt>);
static_assert(std::is_move_constructible_v<starlight::Engine>);
static_assert(!std::is_copy_constructible_v<starlight::Engine>);

int main() {
    const starlight::EngineOptions options;
    return options.enable_vision ? 1 : 0;
}
