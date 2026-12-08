#include "phase_gate_pinned_input.h"
#include <cstdio>
int main() {
    auto p = phasegate::PinnedInputCpu::make(0x5eedu, 16, 16);
    const std::string expect =
        "7cf4b3a65e26c1e877c9ee35c96c71f916b7b50302b0893aaa0eb10bc838fbc2";
    std::printf("prompt_sha256 = %s\n", p.sha_hex.c_str());
    const bool ok = (p.sha_hex == expect);
    std::printf("%s\n", ok ? "PINNED-INPUT MATCH (vs phase_baseline.json)"
                           : "PINNED-INPUT MISMATCH");
    return ok ? 0 : 1;
}
